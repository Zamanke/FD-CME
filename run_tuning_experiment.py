"""Does it matter which data the hyperparameters are learnt on? Compares four ways for the KTE tests and for the MMD flow on CMNIST.

    fixed  : one independent draw of 3000 points, used for every seed. This is what the other experiments do
    fresh  : an independent draw for every seed
    simple : the observed data of the seed, once
    strict : the observed data of the seed, separately on the training points of each crossfitting fold

fixed and fresh are impossible with real data, or waste part of it. fresh, simple and strict all learn from the same number of points:
--n_params, or the size of a training fold if that is smaller. So they only differ in how the hyperparameters depend on the data, and fresh is the baseline.
All four use the same data, propensities, landmarks and particles for a seed, so their differences are much more precise than the results themselves.

    python run_tuning_experiment.py KTE --DGPs null_AM null_MY null_none --effects 1 --n_folds 5 --within_halves --kw nulls
    python run_tuning_experiment.py KTE --DGPs mean --effects 0.25 --n_folds 5 --within_halves --kw mean
    python run_tuning_experiment.py flow --DGPs cmnist_scalar --kw scalar

The propensities must have been cached by cache_propensities.py. If any are missing, the commands to cache them are printed.
Saves one row for each statistic or sample to results/tuning/{KTE,flow}_{kw}.pkl, a summary to ..._summary.csv, and the differences from
fresh to ..._differences.csv. An interrupted job continues where it stopped.
"""
import argparse
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats

from cache_propensities import DGPS, get_propensities, has_effect, require_propensities
from DGPs import DGP_variant
from embeddings import KTE_KRR, KTE_nystrom, _crossfit_splits
from kernels import gaussian_kernel
from KRR_utils import iso_median_heuristic, learn_hyperparams
from metrics import evaluate_images
from mmd_flow import front_door_target, initial_particles, weight_diagnostics
from run_CMNIST_experiment import STEP_FACTORS, get_data, sample
from run_convergence_experiment import Checkpoint, _save, landmark_sizes
from run_KTE_experiment import ALTERNATIVES, NULLS, summarise

TUNINGS = ("fixed", "fresh", "simple", "strict")
BASELINE = "fresh"
ALPHA = 0.05

class TuningCheckpoint(Checkpoint):
    #a row is identified by its settings; the results are in a dictionary under "results"
    _not_key = ("results",)


"""Learning the hyperparameters
-----------------------------------------------------------------------------------------------------------------"""

#compiled once for each size of the data, which is faster when there are many seeds
_learn = jax.jit(partial(learn_hyperparams, subsample=False), static_argnames=("isotropic",))

def training_folds(data, props, within_halves=False):
    """Indices of the training points of each fold, in the order that KTE_KRR and front_door_target use"""
    if props["folds"] is not None and np.unique(props["folds"]).size == 1:
        return [np.arange(data[0].shape[0])]
    return [tr for tr, _, _ in _crossfit_splits(*data[:3], props["a_x"], props["a_mx"], props["folds"], within_halves, 1e-5)]

def tune(tuning, DGP, data, seed, folds, *, u_scale, n_params, isotropic, checkpoint):
    """The hyperparameters for every fold, as a list of outputs of learn_hyperparams.
    folds: from training_folds"""
    if tuning == "fixed":
        return [checkpoint.get_params(DGP, 1, u_scale, isotropic=isotropic)] * len(folds)

    N = data[0].shape[0]
    size = min(n_params, *(len(tr) for tr in folds))
    key = (DGP.__name__, u_scale, N, seed, tuning, size, len(folds), isotropic)
    if key not in checkpoint.params:
        if tuning == "fresh":
            with jax.default_device(jax.devices("cpu")[0]):
                draws = [DGP(size, seed=2 * 10**6 + seed, u_scale=u_scale)]
        else:
            draws = [[d[np.sort(np.random.default_rng([seed, k]).permutation(rows)[:size])] for d in data]
                     for k, rows in enumerate([np.arange(N)] if tuning == "simple" else folds)]
        device = jax.devices()[0]
        params = [[q.tolist() for q in _learn(*(jax.device_put(d, device).astype(float) for d in draw), isotropic=isotropic)] for draw in draws]
        checkpoint._append({"params_key": key, "params": params})
        checkpoint.params[key] = params
    params = [tuple(jnp.asarray(q) for q in p) for p in checkpoint.params[key]]
    return params if len(params) == len(folds) else params * len(folds)


"""KTE
-----------------------------------------------------------------------------------------------------------------"""

def KTE_statistic(test, data, props, params, seed, args, isotropic):
    """T, with the hyperparameters params[k] in fold k"""
    n = data[0].shape[0] // 2
    fold_kw = [dict(lambda_m=p[0], lambda_y=p[1], **{k: gaussian_kernel(s) for k, s in zip(("kA", "kM", "kX", "kA_m", "kX_m"), p[2:])})
               for p in params]
    kw = dict(fold_kw=fold_kw, folds=props["folds"], within_halves=args.within_halves)
    if isotropic:   #as in run_KTE_experiment.py
        kw["kY"] = gaussian_kernel(iso_median_heuristic(data[3][n:], max_points=2000))
    if test == "KRR":
        return float(KTE_KRR(*data, props["a_x"], props["a_mx"], **kw))
    landmarks = landmark_sizes([n])[n]
    return float(KTE_nystrom(*data, props["a_x"], props["a_mx"], n_landmarks=landmarks, n_landmarks_Y=landmarks,
                             rng_key=jax.random.key(seed), **kw))

def run_KTE(args, checkpoint):
    prop_kw = dict(x_method=args.method, mx_method=args.method, n_folds=args.n_folds, within_halves=args.within_halves, full=False)
    rows = []
    for name, effect, DGP in args.configs:
        isotropic = "cmnist" in name
        for u_scale in args.u_scales:
            for n in args.n_list:
                for seed in range(args.n_seeds):
                    settings = [{"DGP": DGP.__name__, "effect": effect, "null": name in NULLS, "u_scale": u_scale, "n": n, "seed": seed, "test": test,
                                 "tuning": tuning, "method": args.method, "n_folds": args.n_folds, "within_halves": args.within_halves,
                                 "n_params": args.n_params} for tuning in args.tunings for test in args.tests]
                    done = [checkpoint.get(s) for s in settings]
                    if None in done:
                        with jax.default_device(jax.devices("cpu")[0]):     #as in cache_propensities.py: a GPU can round differently
                            data = DGP(2 * n, seed=seed, u_scale=u_scale)
                        props = get_propensities(DGP, n, seed, data, u_scale=u_scale, **prop_kw)
                        data = [jax.device_put(d, jax.devices()[0]).astype(float) for d in data]
                        folds = training_folds(data, props, args.within_halves)
                        for i, s in enumerate(settings):
                            if done[i] is None:
                                params = tune(s["tuning"], DGP, data, seed, folds, u_scale=u_scale, n_params=args.n_params,
                                              isotropic=isotropic, checkpoint=checkpoint)
                                done[i] = {**s, "results": {"T": KTE_statistic(s["test"], data, props, params, seed, args, isotropic)}}
                                checkpoint.add(done[i])
                    rows.extend(done)
                    if (seed + 1) % 50 == 0:
                        print(f"{DGP.__name__}, u_scale={u_scale:g}, n={n}: {seed + 1} seeds done", flush=True)
    return pd.DataFrame([{**{k: v for k, v in r.items() if k != "results"}, **r["results"]} for r in rows])

def summarise_KTE(df):
    """Rejection rates and the distribution of T for every way of tuning, as in run_KTE_experiment.py"""
    rates = dict.fromkeys(("y_rate", "m_rate", "a_x_rate", "a_mx_rate"), 1.)
    out = pd.concat([summarise(d.assign(**rates)).assign(tuning=t) for t, d in df.groupby("tuning", sort=False)])
    return out.drop(columns=list(rates)).sort_values(["DGP", "effect", "u_scale", "n", "test"], kind="stable").reset_index(drop=True)


"""Flow
-----------------------------------------------------------------------------------------------------------------"""

def target_error(target, truth):
    """Unbiased in truth: squared MMD between the estimated embedding and that of draws from the truth. It does not involve the flow"""
    kernel = gaussian_kernel(iso_median_heuristic(truth, max_points=2000))
    w, m = target.weights, truth.shape[0]
    K = kernel.make_distance_matrix(truth, truth)
    return float(w @ (kernel.make_distance_matrix(target.points, target.points) @ w)
                 - 2. * (w @ kernel.make_distance_matrix(target.points, truth)).mean() + (K.sum() - jnp.trace(K)) / (m * (m - 1)))

def run_flow(args, checkpoint):
    rows = []
    for name, effect, DGP in args.configs:
        for seed in range(args.n_seeds):
            data = None
            for a0 in args.a0s:
                settings = [{"DGP": DGP.__name__, "effect": effect, "a0": a0, "seed": seed, "tuning": tuning,
                             **{k: getattr(args, k) for k in ("u_scale", "n", "method", "n_folds", "n_params", "sampler", "step_factor", "n_steps", "m")}}
                            for tuning in args.tunings]
                done = [checkpoint.get(s) for s in settings]
                if None in done:
                    if data is None:
                        data, props = get_data(DGP, seed, args)
                        folds = training_folds(data, props)
                    A, M, X, Y = data
                    Y0 = initial_particles(Y, A, a0, args.m, seed).astype(jnp.float32)
                    truth = DGP(Y0.shape[0], seed=10**6 + seed, u_scale=args.u_scale, gt=True, a0=a0)[3].astype(float)
                    for i, s in enumerate(settings):
                        if done[i] is None:
                            params = tune(s["tuning"], DGP, data, seed, folds, u_scale=args.u_scale, n_params=args.n_params,
                                          isotropic=True, checkpoint=checkpoint)
                            target = front_door_target(A, M, X, Y, a0, estimator="nystrom", propensities=props, params=params, seed=seed)
                            #single precision, as in run_CMNIST_experiment.py
                            target32 = target._replace(points=target.points.astype(jnp.float32), weights=target.weights.astype(jnp.float32))
                            Z = sample(target32, Y0, args.sampler, args.step_factor, args.n_steps).astype(float)
                            done[i] = {**s, "results": {"target_MMD2": target_error(target, truth), **evaluate_images(Z, truth),
                                                        "ess": float(weight_diagnostics(target)["ess"])}}
                            checkpoint.add(done[i])
                    print(f"{DGP.__name__}, seed {seed}, a0={a0}: SW2 " + ", ".join(f"{r['tuning']} {r['results']['SW2']:.4f}" for r in done), flush=True)
                rows.extend(done)
    return pd.DataFrame([{**{k: v for k, v in r.items() if k != "results"}, **r["results"]} for r in rows])

FLOW_METRICS = ["target_MMD2", "SW2", "MMD2", "colour_mean", "colour_W2", "sixes", "ess"]

def summarise_flow(df):
    groups = df.groupby(["DGP", "a0", "tuning"], sort=False)[FLOW_METRICS]
    return groups.mean().join(groups.std(), rsuffix="_sd").assign(n_seeds=groups.size()).reset_index()


"""Comparing
-----------------------------------------------------------------------------------------------------------------"""

def differences(df, by, metrics):
    """Mean over seeds of each metric minus its value for the baseline on the same seed, with a 95% t confidence interval.
    by: the columns that identify a setting, without seed and tuning"""
    wide = df.pivot(index=[*by, "seed"], columns="tuning", values=metrics)
    rows = []
    for metric in metrics:
        for tuning in [t for t in TUNINGS if t != BASELINE and t in wide[metric]]:
            change = (wide[metric][tuning] - wide[metric][BASELINE]).dropna()
            for key, d in change.groupby(level=by, sort=False, dropna=False):
                half = stats.t.ppf(0.975, len(d) - 1) * d.std() / np.sqrt(len(d)) if len(d) > 1 else np.nan
                rows.append({**dict(zip(by, key)), "metric": metric, "tuning": tuning, "minus " + BASELINE: d.mean(),
                             "low": d.mean() - half, "high": d.mean() + half, "n_seeds": len(d)})
    return pd.DataFrame(rows)

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_subparsers(dest="part", required=True)
    KTE, flow = parts.add_parser("KTE"), parts.add_parser("flow")
    images = [name for name in DGPS if name.startswith("cmnist")]
    for p, names, n_seeds, method in ((KTE, NULLS + ALTERNATIVES, 500, "reggbm"), (flow, images, 10, "logistic")):
        p.add_argument("--DGPs", nargs="+", choices=names, required=True, help="DGPs to run")
        p.add_argument("--effects", type=float, nargs="+", default=[1.] if p is flow else None,
                       help="effect sizes, for every one of --DGPs that has an effect size")
        p.add_argument("--tunings", nargs="+", choices=TUNINGS, default=list(TUNINGS))
        p.add_argument("--n_params", type=int, default=1000, help="most points to learn the hyperparameters from, except for fixed")
        p.add_argument("--n_seeds", type=int, default=n_seeds, help="number of seeds to run")
        p.add_argument("--method", default=method, help="propensity estimation method for p(a|x) and p(a|m,x)")
        p.add_argument("--n_folds", type=int, default=2, help="crossfitting folds")
        p.add_argument("--kw", default="test", help="filename keyword")
    KTE.add_argument("--n_list", type=int, nargs="+", default=[250, 1000], help="sample sizes n (2n data points)")
    KTE.add_argument("--u_scales", type=float, nargs="+", default=[0.5], help="levels of unobserved confounding")
    KTE.add_argument("--tests", nargs="+", choices=["KRR", "nystrom"], default=["KRR", "nystrom"])
    KTE.add_argument("--within_halves", action="store_true", help="crossfit inside each half of the data separately, see run_KTE_experiment.py")
    flow.add_argument("--u_scale", type=float, default=3., help="level of unobserved confounding")
    flow.add_argument("--n", type=int, default=2500, help="sample size n (2n data points)")
    flow.add_argument("--a0s", type=int, nargs="+", choices=[0, 1], default=[0, 1], help="treatments to sample Y(a0) for")
    flow.add_argument("--sampler", choices=list(STEP_FACTORS), default="riesz_euler", help="kernel and optimiser of the flow")
    flow.add_argument("--step_factor", type=float, help=f"see run_CMNIST_experiment.py. Defaults: {STEP_FACTORS}")
    flow.add_argument("--n_steps", type=int, default=1000, help="steps of the flow")
    flow.add_argument("--m", type=int, default=2000, help="most particles")
    args = parser.parse_args()
    if args.n_folds < 2:
        parser.error("--n_folds must be at least 2: with a single fold, strict is the same as simple")
    args.configs = []
    for name in args.DGPs:
        if has_effect(DGPS[name]) and not args.effects:
            parser.error(f"--effects is required for {name}")
        for effect in args.effects if has_effect(DGPS[name]) else [None]:
            DGP = DGPS[name] if effect is None else DGP_variant(DGPS[name], effect=effect)
            try:
                DGP(2)
            except ValueError as e:
                parser.error(f"{name} with effect {effect:g}: {e}")
            args.configs.append((name, effect, DGP))
    if args.part == "flow":
        args.plugin = False     #for get_data
        args.step_factor = args.step_factor or STEP_FACTORS[args.sampler]
    return args

def main():
    jax.config.update("jax_enable_x64", True)
    args = parse_args()
    KTE = args.part == "KTE"
    require_propensities([(name, effect) for name, effect, _ in args.configs], args.n_list if KTE else [args.n], args.n_seeds,
                         args.u_scales if KTE else [args.u_scale], [(1., 1.)], x_method=args.method, mx_method=args.method,
                         n_folds=args.n_folds, within_halves=KTE and args.within_halves, full=False)
    path = Path("results") / "tuning" / f"{args.part}_{args.kw}.pkl"
    checkpoint = TuningCheckpoint(path.with_suffix(".ckpt.jsonl"))
    if KTE:
        df = run_KTE(args, checkpoint)
        summary = summarise_KTE(df)
        ok = df[np.isfinite(df["T"])]   #T is nan if the propensities of a seed could not be fitted
        change = differences(ok.assign(reject=(stats.norm.sf(ok["T"]) <= ALPHA).astype(float)), ["DGP", "effect", "u_scale", "n", "test"], ["reject", "T"]) \
            if BASELINE in args.tunings else None
        columns = ["DGP", "effect", "u_scale", "n", "test", "tuning", "n_seeds", "n_nan", "reject_0.05", "low_0.05", "high_0.05", "mean", "sd", "KS_p"]
    else:
        df = run_flow(args, checkpoint)
        summary = summarise_flow(df)
        change = differences(df, ["DGP", "a0"], FLOW_METRICS) if BASELINE in args.tunings else None
        columns = ["DGP", "a0", "tuning", "n_seeds", *FLOW_METRICS]
    _save(path, df, {k: v for k, v in vars(args).items() if k != "configs"} | {"DGPs": [c[2].__name__ for c in args.configs]})
    summary.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    checkpoint.delete()
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        print(summary[columns].round(4).to_string(index=False))
        if change is not None:
            change.to_csv(path.with_name(path.stem + "_differences.csv"), index=False)
            print(f"\nDifferences from {BASELINE} on the same seeds, with 95% confidence intervals\n" + change.round(4).to_string(index=False))

if __name__ == "__main__":
    main()
