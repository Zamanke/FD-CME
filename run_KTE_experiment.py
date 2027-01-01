"""Calibration and power of the doubly robust kernel treatment effect tests, KTE_KRR and KTE_nystrom.

Experiments (--exp), each run for every DGP, effect size, u_scale, n and seed:
    calibration, power, confounding : no misspecification. They differ only in the name of the results files: use null DGPs
                  for calibration, several --effects for power, and several --u_scales for confounding
    1, 2, 3, 4  : the misspecifications of run_convergence_experiment.py
                  1 slows down y and m, 2 slows down y and a_x, 3 slows down a_mx and a_x, 4 slows down a_mx, a_x and m

As in run_convergence_experiment.py, n is the size of one half of the data, so each test sees 2n data points.
The propensities must have been cached by cache_propensities.py. If any are missing, the commands to cache them are printed.
Saves one row per test statistic to results/KTE/e{exp}_{kw}.pkl and a summary to results/KTE/e{exp}_{kw}_summary.csv.
"""
import argparse
from pathlib import Path

import jax
import numpy as np
import pandas as pd
from scipy import stats

from cache_propensities import DGPS, cached_checksums, check_same_data, has_effect, load_propensities, require_propensities
from DGPs import DGP_variant
from embeddings import KTE_KRR, KTE_nystrom
from kernels import gaussian_kernel
from KRR_utils import iso_median_heuristic
from run_convergence_experiment import (Checkpoint, _save, check_landmarks, check_rates, landmark_sizes,
                                        rate_settings)

IMAGES = ["cmnist_scalar", "cmnist_image"]
NULLS = ["null_AM", "null_MY", "null_none"] + [name for name in DGPS if name.startswith("cmnist") and "_null_" in name]
ALTERNATIVES = ["mean", "variance", "skewness", "kurtosis"] + IMAGES
EXPERIMENTS = ["calibration", "power", "confounding", "1", "2", "3", "4"]

class KTECheckpoint(Checkpoint):
    #checkpoint allows the job to be preemptible
    _not_key = ("T", "device")

def _statistic(test, data, p_a_x, p_a_mx, folds, within_halves, *, seed, kernels, lambda_m, lambda_y, y_rate, m_rate, clip,
               n_landmarks, n_landmarks_Y, isotropic=False):
    #return the test statistic as a float using the specified methods
    kw = dict(**kernels, lambda_m=lambda_m, lambda_y=lambda_y, clip=clip, folds=folds,
              within_halves=within_halves, y_rate=y_rate, m_rate=m_rate)
    if isotropic:
        #the ARD heuristic of the default kY needs too much memory for images. Like the default, use only the last n points
        n = data[3].shape[0] // 2
        kw["kY"] = gaussian_kernel(iso_median_heuristic(data[3][n:], max_points=2000))
    if test == "KRR":
        return float(KTE_KRR(*data, p_a_x, p_a_mx, **kw))
    return float(KTE_nystrom(*data, p_a_x, p_a_mx, n_landmarks=n_landmarks, n_landmarks_Y=n_landmarks_Y,
                             rng_key=jax.random.key(seed), **kw))

def run_KTE_sweep(DGP, n_list, seeds, *, effect=None, null=False, u_scale=0., tests=("KRR", "nystrom"),
                  y_rate=1, m_rate=1, a_x_rate=1, a_mx_rate=1, x_method="reggbm", mx_method="reggbm", n_folds=2,
                  within_halves=False, n_landmarks=None, n_landmarks_Y=None, clip_propensities=1e-5, cache_root="propensities",
                  isotropic=False, checkpoint):
    """Run every (n, seed, test) for one DGP and return one row for each, with the test statistic in "T".

    effect, null : only recorded in the rows
    *_rate       : fit this nuisance on only the first n^rate of its n points; 1 is no misspecification
    n_landmarks, n_landmarks_Y : {n: number of landmarks} for nystrom; None for the default of landmark_sizes
    n_folds, within_halves : crossfit with n_folds folds, or with n_folds folds inside each half of the data separately
    isotropic    : one lengthscale per variable instead of one per column, see learn_hyperparams. Needed for images
    checkpoint   : KTECheckpoint, which stores the hyperparameters and makes the job preemptible
    """
    n_landmarks = n_landmarks or landmark_sizes(n_list)
    n_landmarks_Y = n_landmarks_Y or landmark_sizes(n_list)
    prop_kw = dict(u_scale=u_scale, dim=1, full=False, root=cache_root, x_method=x_method, mx_method=mx_method,
                   a_x_rate=a_x_rate, a_mx_rate=a_mx_rate, n_folds=n_folds, within_halves=within_halves)
    device = jax.devices()[0]
    kernels = None

    def settings(n, s, test):
        nystrom = test == "nystrom"
        return {"n": n, "seed": s, "test": test, "DGP": DGP.__name__, "effect": effect, "null": null, "u_scale": u_scale,
                "x_method": x_method, "mx_method": mx_method, "y_rate": y_rate, "m_rate": m_rate,
                "a_x_rate": a_x_rate, "a_mx_rate": a_mx_rate, "n_folds": n_folds,
                "n_landmarks": n_landmarks[n] if nystrom else None,
                "n_landmarks_Y": n_landmarks_Y[n] if nystrom else None,
                "clip_propensities": clip_propensities,
                **({"within_halves": True} if within_halves else {})}   #left out otherwise, to match older checkpoints

    rows = []
    for n in n_list:
        #only include (seed, estimator) pairs that have been done
        done = {(s, t): checkpoint.get(settings(n, s, t)) for s in seeds for t in tests}
        done = {k: row for k, row in done.items() if row is not None}

        #list of seeds that have not been done
        todo = [s for s in seeds if any((s, t) not in done for t in tests)]

        if todo:
            #load propensities
            props = load_propensities(DGP, n, todo, **prop_kw)

            #load checksums for data the propensities were fitted on
            cached = cached_checksums(DGP, n, **prop_kw)
            if kernels is None:
                lambda_m, lambda_y, *sigmas = checkpoint.get_params(DGP, 1, u_scale, isotropic=isotropic)
                kernels = {k: gaussian_kernel(s) for k, s in zip(("kA", "kM", "kX", "kA_m", "kX_m"), sigmas)}

        for i, s in enumerate(todo):
            # generate the data on the CPU, as in cache_propensities.py: a GPU can round differently
            with jax.default_device(jax.devices("cpu")[0]):
                data = DGP(2 * n, seed=s, u_scale=u_scale)

            #check that the data the propensities were fitted on is the same as what we generated
            check_same_data(cached, DGP, n, s, *data[:3])

            #move data to GPU
            data = [jax.device_put(d, device) for d in data]
            for test in tests:
                if (s, test) not in done:

                    #compute statistic as float
                    T = _statistic(test, data, props["a_x"][i], props["a_mx"][i], props["folds"], within_halves, seed=s,
                                   kernels=kernels, clip=clip_propensities,
                                   lambda_m=lambda_m, lambda_y=lambda_y, y_rate=y_rate, m_rate=m_rate,
                                   n_landmarks=n_landmarks[n], n_landmarks_Y=n_landmarks_Y[n], isotropic=isotropic)
                    done[s, test] = {"T": T, **settings(n, s, test), "device": device.platform}
                    checkpoint.add(done[s, test])

        #print what has been done to the log
        print(f"{DGP.__name__}, u_scale={u_scale:g}, rates (y, m, a_x, a_mx)=({y_rate:.3g}, {m_rate:.3g}, {a_x_rate:.3g}, "
              f"{a_mx_rate:.3g}), n={n}: {len(todo)} seeds computed, {len(seeds) - len(todo)} from checkpoint", flush=True)
        rows.extend(done[s, t] for t in tests for s in seeds)
    return rows

def summarise(df, alphas=(0.01, 0.05, 0.1)):
    """Summaries of calibration and asymptotic normality, plus some other stats.

    reject_a : proportion of seeds with p-value 1 - Phi(T) <= a. This is the level under a null and the power otherwise
    low_a, high_a : 95% Wilson confidence interval for the rejection probability, given the number of seeds
    KS_p     : p-value of the Kolmogorov-Smirnov test of T ~ N(0,1)
    n_nan    : seeds without a statistic, because their propensities could not be fitted. They are left out of everything else
    """
    def one(T):
        ok = T[np.isfinite(T)].to_numpy()
        out = {"n_seeds": len(ok), "n_nan": len(T) - len(ok)}
        if len(ok) == 0:
            return pd.Series(out)
        p = stats.norm.sf(ok)
        for a in alphas:
            test = stats.binomtest(int(np.sum(p <= a)), len(ok))
            ci = test.proportion_ci(0.95, method="wilson")
            out.update({f"reject_{a:g}": test.statistic, f"low_{a:g}": ci.low, f"high_{a:g}": ci.high})
        out.update(mean=ok.mean(), sd=ok.std(), skewness=stats.skew(ok), excess_kurtosis=stats.kurtosis(ok),
                   KS_p=stats.kstest(ok, "norm").pvalue)
        return pd.Series(out)

    by = ["DGP", "effect", "null", "u_scale", "y_rate", "m_rate", "a_x_rate", "a_mx_rate", "test", "n"]
    out = [{**dict(zip(by, key)), **one(T)} for key, T in df.groupby(by, dropna=False)["T"]]
    return pd.DataFrame(out).astype({"n_seeds": int, "n_nan": int})

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", choices=EXPERIMENTS, required=True, help="experiment to run (see above)")
    parser.add_argument("--DGPs", nargs="+", choices=NULLS + ALTERNATIVES, required=True, help="DGPs to run")
    parser.add_argument("--effects", type=float, nargs="+",
                        help="effect sizes, used for every one of --DGPs that has an effect size (all but null_MY and null_none), "
                        "and required for those")
    parser.add_argument("--n_list", type=int, nargs="+", default=[250,500,1000,2000,4000], help="sample sizes n (2n data points)")
    parser.add_argument("--n_seeds", type=int, default=500, help="number of seeds to run")
    parser.add_argument("--u_scales", type=float, nargs="+", default=[0.], help="levels of unobserved confounding")
    parser.add_argument("--KRR_rates", type=float, nargs="+",
                        help="for --exp 1, 2, 4, which require it: use n^(KRR_rate) data points to fit the kernel ridge regressions")
    parser.add_argument("--prop_rates", type=float, nargs="+",
                        help="for --exp 2, 3, 4, which require it: use n^(prop_rate) data points to fit propensities")
    parser.add_argument("--tests", nargs="+", choices=["KRR", "nystrom"], default=["KRR", "nystrom"], help="tests to run")
    parser.add_argument("--n_folds", type=int, default=2, help="number of crossfitting folds")
    parser.add_argument("--within_halves", action="store_true", help="crossfit inside each half of the data separately, with "
                        "--n_folds folds in each, so that the two halves share no nuisances")
    parser.add_argument("--n_landmarks", type=int, nargs="+", help="landmarks for the regressions in KTE_nystrom: one for each of "
                        "--n_list in the same order, or a single one for every n; default 10*sqrt(n)")
    parser.add_argument("--n_landmarks_Y", type=int, nargs="+", help="landmarks for Y in KTE_nystrom, given in the same way")
    parser.add_argument("--x_method", type=str, default='reggbm', help="propensity estimation method for p(a|x)")
    parser.add_argument("--mx_method", type=str, default='reggbm', help="propensity estimation method for p(a|m,x)")
    parser.add_argument("--kw", type=str, default="test", help="filename keyword")
    args = parser.parse_args()

    # find mistakes now rather than after hours of computation
    check_rates(parser, args.exp, args.KRR_rates, args.prop_rates)
    if args.n_folds < 2:
        parser.error("--n_folds: the test needs at least 2 folds")
    nystrom = "nystrom" in args.tests
    args.n_landmarks = check_landmarks(parser, "--n_landmarks", args.n_list, args.n_landmarks, nystrom)
    args.n_landmarks_Y = check_landmarks(parser, "--n_landmarks_Y", args.n_list, args.n_landmarks_Y, nystrom)
    args.n_list = sorted(set(args.n_list))
    args.rates = rate_settings(args.exp, args.KRR_rates, args.prop_rates)

    args.configs = []
    for name in args.DGPs:
        if has_effect(DGPS[name]) and not args.effects:
            parser.error(f"--effects is required for {name}")
        effects = args.effects if has_effect(DGPS[name]) else [None]
        for effect in effects:
            DGP = DGPS[name] if effect is None else DGP_variant(DGPS[name], effect=effect)
            try:
                DGP(2)
            except ValueError as e:
                parser.error(f"{name} with effect {effect:g}: {e}")
            args.configs.append(dict(name=name, DGP=DGP, effect=effect, null=name in NULLS))
    if args.effects and all(c["effect"] is None for c in args.configs):
        parser.error("--effects: none of these DGPs has an effect size")

    return args

def main():
    jax.config.update('jax_enable_x64', True)
    args = parse_args()
    require_propensities([(c["name"], c["effect"]) for c in args.configs], args.n_list, args.n_seeds, args.u_scales,
                         [(r["a_x_rate"], r["a_mx_rate"]) for r in args.rates], x_method=args.x_method,
                         mx_method=args.mx_method, n_folds=args.n_folds, within_halves=args.within_halves, full=False)

    seeds = range(args.n_seeds)
    path = Path("results") / "KTE" / f"e{args.exp}_{args.kw}.pkl"
    checkpoint = KTECheckpoint(path.with_suffix(".ckpt.jsonl"))

    rows = []
    for config in args.configs:
        for u_scale in args.u_scales:
            for rates in args.rates:
                rows.extend(run_KTE_sweep(config["DGP"], args.n_list, seeds, effect=config["effect"], null=config["null"],
                                          u_scale=u_scale, tests=args.tests, x_method=args.x_method,
                                          mx_method=args.mx_method, n_folds=args.n_folds, within_halves=args.within_halves,
                                          n_landmarks=args.n_landmarks, n_landmarks_Y=args.n_landmarks_Y,
                                          isotropic="cmnist" in config["name"], checkpoint=checkpoint, **rates))

    df = pd.DataFrame(rows)
    meta = {k: v for k, v in vars(args).items() if k != "configs"}
    meta["DGPs"] = [c["DGP"].__name__ for c in args.configs]
    _save(path, df, meta)
    summary = summarise(df)
    summary.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    checkpoint.delete()
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        print(summary.drop(columns=["null", "low_0.01", "high_0.01", "low_0.1", "high_0.1"]).round(3).to_string(index=False))

if __name__=="__main__":
    main()
