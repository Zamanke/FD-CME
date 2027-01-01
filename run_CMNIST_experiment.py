"""Sample from the counterfactual distributions of the coloured MNIST DGPs in image_DGPs.py using MMD gradient flow.

The flow runs on raw pixels (no autoencoder). The propensities must have been cached by cache_propensities.py. If any are missing, the commands
to cache them are printed. By default there are 2n = 20000 data points, 2000 particles that start at observed outcomes with A=a0, and
2000 draws from the truth to compare with, and the nuisances are fitted and evaluated on all the data (--n_folds 1). Use --n_folds 2 to crossfit them.

    python run_CMNIST_experiment.py --DGPs cmnist_scalar cmnist_image --kw main
    python run_CMNIST_experiment.py --DGPs cmnist_scalar --n 1000 --n_seeds 1 --m 300 --n_steps 500 --kw quick

--sampler chooses the kernel and the optimiser of the flow: riesz_euler (default), imq_euler or riesz_adamw.

CMNIST.sh submits one such command as a job. submit_CMNIST.sh submits every DGP with every sampler, and their KTE experiments,
after caching the propensities. To cache the ones for the first command yourself (images need more memory than cache_prop.sh
asks for by default):
    sbatch --mem=32G cache_prop.sh --DGP cmnist_scalar --effects 1 --n_list 10000 --n_seeds 10 --u_scales 3 \\
        --x_method logistic --mx_method logistic --n_folds 1
and the same with --DGP cmnist_image.

Saves to results/CMNIST/: {kw}.pkl with one row per (DGP, seed, a0, sample), {kw}_summary.csv, and images/ with a figure for
each (DGP, seed, a0). In these figures, samples of Y(1) should be mostly 6s in every colour, and samples of Y(0) mostly 1s.
Finished runs are checkpointed, so a preempted job continues where it stopped.
"""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from cache_propensities import DGPS, get_propensities, require_propensities
from DGPs import DGP_variant
from image_DGPs import to_images
from kernels import scaled_IMQ_kernel
from KRR_utils import iso_median_heuristic
from metrics import FID, evaluate_images
from mmd_flow import (front_door_target, gradient_flow, initial_particles, plugin_target, riesz_flow,
                      weight_diagnostics)
from run_convergence_experiment import Checkpoint, _save

SAMPLES = ("observed", "flow", "truth")#and "flow (plug-in)" with --plugin

#default --step_factor of each sampler: the step size of euler and the learning rate of adamw, relative to the scale of Y
STEP_FACTORS = {"riesz_euler": 0.5, "imq_euler": 2., "riesz_adamw": 0.02}

class CMNISTCheckpoint(Checkpoint):
    def _key(self, row):
        #everything except the results. The arguments start with "arg_"
        return tuple(sorted((k, v) for k, v in row.items() if k in ("DGP", "seed", "a0", "sample") or k.startswith("arg_")))

def plot_samples(rows, path, n_columns=20):
    """rows: {title: flattened images}. A figure with the first 2*n_columns images of each"""
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(rows), 1, figsize=(0.55 * n_columns, 1.45 * len(rows)), squeeze=False)
    for ax, (title, images) in zip(axes[:, 0], rows.items()):
        grid = to_images(images[:2 * n_columns])
        ax.imshow(np.vstack([np.hstack(grid[:n_columns]), np.hstack(grid[n_columns:])]))
        ax.set_title(title, fontsize=9, loc="left")
        ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)

def get_data(DGP, seed, args):
    """The data and propensities for one seed"""
    with jax.default_device(jax.devices("cpu")[0]):#as in cache_propensities.py: a GPU can round differently
        data = DGP(2 * args.n, seed=seed, u_scale=args.u_scale)
    props = get_propensities(DGP, args.n, seed, data, u_scale=args.u_scale, x_method=args.method, mx_method=args.method,
                             n_folds=args.n_folds, full=args.plugin)
    #put data on GPU
    return [jax.device_put(d, jax.devices()[0]).astype(float) for d in data], props

def sample(target, Y0, sampler, step_factor, n_steps):
    """Move the particles Y0 to the target with one of the samplers in STEP_FACTORS. returns: the final particles"""
    kw = dict(n_steps=n_steps, n_snapshots=1)
    if sampler == "imq_euler":
        kernel = scaled_IMQ_kernel(iso_median_heuristic(target.points, max_points=5000))
        return gradient_flow(target, Y0, kernel, step_factor=step_factor, **kw).particles
    if sampler == "riesz_euler":
        return riesz_flow(target, Y0, method="euler", step_factor=step_factor, **kw).particles
    return riesz_flow(target, Y0, method="adamw", lr_factor=step_factor, **kw).particles

def run(DGP, data, props, seed, a0, args, params, settings, image_path):
    """One run. returns: rows for the observed outcomes with A=a0, the flow, the flow on the plug-in target if args.plugin, and a
    second sample from the truth"""
    A, M, X, Y = data
    truth = DGP(2 * args.m, seed=10**6 + seed, u_scale=args.u_scale, gt=True, a0=a0)[3]
    kw = dict(estimator=args.estimator, n_landmarks=args.n_landmarks, propensities=props, params=params, seed=seed)
    targets = {"flow": front_door_target(A, M, X, Y, a0, **kw)}
    if args.plugin:
        targets["flow (plug-in)"] = plugin_target(A, M, X, Y, a0, **kw)

    #the flow is in single precision, which is much faster on a GPU, and the estimates in double precision
    Y0 = initial_particles(Y, A, a0, args.m, seed).astype(jnp.float32)
    samples = {"observed": Y0}
    for name, target in targets.items():
        target32 = target._replace(points=target.points.astype(jnp.float32), weights=target.weights.astype(jnp.float32))
        samples[name] = sample(target32, Y0, args.sampler, args.step_factor, args.n_steps)
    samples["truth"] = truth[args.m:]
    samples = {k: jnp.asarray(v, float) for k, v in samples.items()}

    #equal sample sizes for every comparison, even if fewer than m observed outcomes have A=a0
    m = Y0.shape[0]
    reference = truth[:m]
    fid = FID(reference) if args.FID else None
    diagnostics = {name: weight_diagnostics(target) for name, target in targets.items()}
    rows = []
    for name, Z in samples.items():
        row = {**settings, "sample": name, **evaluate_images(Z[:m], reference), "n_particles": m,
               "max_outside": float(jnp.maximum(Z - 1., -Z).max()),     #how far pixels are outside [0,1]
               **{f"weights_{k}": float(v) for k, v in diagnostics.get(name, {}).items()}}
        if fid is not None:
            row["FID"] = fid(Z[:m])
        rows.append(row)
    titles = {"observed": f"observed, A={a0}", "flow": f"MMD flow for Y({a0})",
              "flow (plug-in)": f"MMD flow for Y({a0}), plug-in target", "truth": f"truth, Y({a0})"}
    plot_samples({titles[name]: Z for name, Z in samples.items()}, image_path)
    return rows

def summarise(df):
    metrics = ["SW1", "SW2", "MMD2", "FID", "colour_mean", "colour_std", "colour_W2", "sixes", "sixes_blue", "sixes_red", "haze"]
    groups = df.groupby(["DGP", "a0", "sample"], sort=False)[[c for c in metrics if c in df]]
    mean, sd = groups.mean(), groups.std()
    return mean.join(sd, rsuffix="_sd").assign(n_seeds=groups.size()).reset_index()

def parse_args():
    names = [name for name in DGPS if name.startswith("cmnist")]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--DGPs", nargs="+", choices=names, default=["cmnist_scalar", "cmnist_image"], help="DGPs to run")
    parser.add_argument("--effect", type=float, default=1., help="effect size in [0,1], not used by the null DGPs")
    parser.add_argument("--u_scale", type=float, default=3., help="level of unobserved confounding")
    parser.add_argument("--a0s", type=int, nargs="+", choices=[0, 1], default=[0, 1], help="treatments to sample Y(a0) for")
    parser.add_argument("--n", type=int, default=10000, help="sample size n (2n data points)")
    parser.add_argument("--n_seeds", type=int, default=10, help="number of seeds to run")
    parser.add_argument("--estimator", choices=["KRR", "nystrom"], default="nystrom")
    parser.add_argument("--plugin", action="store_true", help="also run the flow on the plug-in target")
    parser.add_argument("--n_landmarks", type=int, help="landmarks for nystrom; default 10*sqrt(training points)")
    parser.add_argument("--method", default="logistic", help="propensity estimation method for p(a|x) and p(a|m,x)")
    parser.add_argument("--n_folds", type=int, default=1, help="folds for crossfitting the propensities and the embedding; 1 for none")
    parser.add_argument("--n_params", type=int, default=3000, help="points of an independent draw used to learn the hyperparameters")
    parser.add_argument("--sampler", choices=list(STEP_FACTORS), default="riesz_euler", help="kernel and optimiser of the flow")
    parser.add_argument("--step_factor", type=float,
                        help="step size relative to the scale of Y: step_factor of riesz_flow or gradient_flow, or lr_factor of "
                             f"riesz_flow for riesz_adamw. Defaults: {STEP_FACTORS}")
    parser.add_argument("--n_steps", type=int, default=1000, help="steps of the flow")
    parser.add_argument("--m", type=int, default=2000, help="number of particles")
    parser.add_argument("--FID", action="store_true", help="also compute the FID (needs torch and torchvision)")
    parser.add_argument("--kw", default="test", help="filename keyword")
    args = parser.parse_args()
    if args.plugin and args.n_folds > 2:
        parser.error("--plugin needs --n_folds 1 or 2")
    if args.step_factor is None:
        args.step_factor = STEP_FACTORS[args.sampler]
    return args

def main():
    jax.config.update("jax_enable_x64", True)
    args = parse_args()
    #stop now if any propensities are not cached
    require_propensities([(name, None if "_null_" in name else args.effect) for name in args.DGPs], [args.n], args.n_seeds,
                         [args.u_scale], [(1., 1.)], x_method=args.method, mx_method=args.method, n_folds=args.n_folds,
                         full=args.plugin)

    out = Path("results") / "CMNIST"
    checkpoint = CMNISTCheckpoint(out / f"{args.kw}.ckpt.jsonl")
    keys = ["u_scale", "n", "estimator", "n_landmarks", "method", "n_folds", "n_params", "sampler", "step_factor", "n_steps",
            "m", "FID", "plugin"]
    names = SAMPLES[:2] + (("flow (plug-in)",) if args.plugin else ()) + SAMPLES[2:]   #in the same order as run
    rows = []
    for name in args.DGPs:
        DGP = DGPS[name] if "_null_" in name else DGP_variant(DGPS[name], effect=args.effect)
        for seed in range(args.n_seeds):
            data = None
            for a0 in args.a0s:
                settings = {"DGP": DGP.__name__, "seed": seed, "a0": a0, **{f"arg_{k}": getattr(args, k) for k in keys}}
                done = [checkpoint.get({**settings, "sample": s}) for s in names]
                if None in done:
                    params = checkpoint.get_params(DGP, 1, args.u_scale, isotropic=True, n=args.n_params)
                    if data is None:
                        data, props = get_data(DGP, seed, args)
                    done = run(DGP, data, props, seed, a0, args, params, settings,
                               out / "images" / f"{args.kw}_{DGP.__name__}_a{a0}_seed{seed}.png")
                    for row in done:
                        checkpoint.add(row)
                    print(f"{DGP.__name__}, seed {seed}, a0={a0}: " + ", ".join(
                        f"SW2 {r['sample']} {r['SW2']:.4f}" for r in done), flush=True)
                rows.extend(done)
    df = pd.DataFrame(rows)
    _save(out / f"{args.kw}.pkl", df, vars(args))
    summary = summarise(df)
    summary.to_csv(out / f"{args.kw}_summary.csv", index=False)
    checkpoint.delete()
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(summary[[c for c in summary if not c.endswith("_sd")]].round(4).to_string(index=False))

if __name__ == "__main__":
    main()
