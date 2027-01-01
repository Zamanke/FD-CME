"""Summaries of the finished experiments. Run from the repository, with the names of one or more DGPs:

    python check_results.py null_MY
    python check_results.py mean variance skewness kurtosis
    python check_results.py cmnist_scalar cmnist_image

Prints whichever of these have results in results/:
    calibration: for the nulls, one row per setting. A row is ok if the 95% interval of the rejection rate contains 0.05 and
                  the Kolmogorov-Smirnov test does not reject N(0,1) at level 0.01. About 6% of rows fail by chance
    shift: for the nulls, the mean change in T caused by each misspecification, on the same seeds
    power: for the alternatives, the rejection rate at level 0.05
    flow: for the CMNIST DGPs, how close samples from the MMD flow are to the truth
    convergence: mean error of the doubly robust (dr) and plug-in (pi) estimators, and the slope of log(mean error) in
                  log(n), with a 95% bootstrap confidence interval (low, high)
cmnist_scalar and cmnist_image will show flow results and null KTEs
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

RATES = ["y_rate", "m_rate", "a_x_rate", "a_mx_rate"]
CMNIST = ["cmnist_scalar", "cmnist_image"]

def show(df, **kw):
    print(df.to_string(**kw))

def calibration(path):
    #print one table from a summary file and return (number of ok rows, number of rows)
    d = pd.read_csv(path)
    d["ok"] = d["low_0.05"].le(0.05) & d["high_0.05"].ge(0.05) & d["KS_p"].ge(0.01)
    print(f"\n{path}: {d.ok.sum()} of {len(d)} rows ok")
    show(d[["u_scale", *RATES, "test", "n", "n_seeds", "n_nan", "reject_0.05", "low_0.05", "high_0.05", "mean", "sd", "KS_p", "ok"]].round(3),
         index=False)
    return d.ok.sum(), len(d)

def shift(paths):
    """Mean of T minus T with every rate = 1 for the same seed, with its standard error in brackets.
    paths : results of experiments 1-4. Experiment 1 has the rows where every rate is 1"""
    d = pd.concat([pd.read_pickle(p).assign(exp=p.name[:2]) for p in paths])
    well = d[RATES].eq(1).all(axis=1)
    if not well.any():
        print("\nNo shift table: it needs experiment 1")
        return
    key = ["u_scale", "test", "n", "seed"]
    base = d.loc[well, key + ["T"]].drop_duplicates()
    if base.duplicated(key).any():
        print("\nNo shift table: results/KTE mixes results from different versions of the test")
        return
    d = d[~well].merge(base, on=key, suffixes=("", "_well"))
    diff = (d["T"] - d["T_well"]).groupby([d["test"], d["n"], d["exp"], *(d[r] for r in RATES)])
    table = (diff.mean().map("{:+.2f}".format) + " (" + diff.sem().map("{:.2f}".format) + ")").unstack(["exp", *RATES])
    print("\nShift in T caused by misspecification (same seeds, compared with every rate = 1)")
    show(table)

def power(paths):
    d = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates(["effect", "u_scale", *RATES, "test", "n"])
    print("\nPower: rejection rate at level 0.05")
    if d["n_seeds"].max() < 100: #too few seeds to read without the intervals
        show(d[["effect", "u_scale", "test", "n", "n_seeds", "reject_0.05", "low_0.05", "high_0.05", "mean", "sd"]].round(3), index=False)
    else:
        show(d.pivot(index=["effect", "u_scale", "test"], columns="n", values="reject_0.05").round(3))
    if d["n_nan"].sum():
        print(f"{d['n_nan'].sum()} seeds gave no statistic")

def slope(errors, n_boot=2000):
    """Slope of log(mean error) in log(n), and its 95% percentile bootstrap confidence interval.

    errors: one row per seed and one column per n. Seeds are resampled as whole rows, so the interval allows for any
             dependence between the errors of the same seed at different n
    """
    log_n = np.log(errors.columns.to_numpy(float))
    errors = errors.to_numpy()
    fit = lambda means: np.polyfit(log_n, np.log(means).T, 1)[0]
    seeds = np.random.default_rng(0).integers(len(errors), size=(n_boot, len(errors)))
    low, high = np.quantile(fit(np.nanmean(errors[seeds], axis=1)), [0.025, 0.975])
    return pd.Series({"slope": fit(np.nanmean(errors, axis=0)), "low": low, "high": high})

def convergence(path):
    d = pd.read_pickle(path)
    print(f"\n{path}: mean error over {d.seed.nunique()} seeds")
    d = d.melt(id_vars=["u_scale", *RATES, "estimator", "n", "seed"], value_vars=["dr", "pi"], var_name="error")
    by = ["u_scale", *RATES, "estimator", "error"]
    table = d.groupby([*by, "n"])["value"].mean().unstack("n")
    if table.shape[1] > 1:
        slopes = {k: slope(g.pivot(index="seed", columns="n", values="value")) for k, g in d.groupby(by)}
        table = table.join(pd.DataFrame(slopes).T.rename_axis(by))
    show(table.round(4))
    if d["value"].isna().any():
        print(f"{d['value'].isna().sum()} errors are missing")

def flow(paths, DGP):
    """Tables for each Y(a0), with one row for each sampler of the flow. The other rows are the observed outcomes with A=a0, where
    the flow starts, and a second sample from the truth, which has the best values that a flow could be expected to reach"""
    d = pd.concat([pd.read_pickle(p).assign(file=p.stem) for p in paths])
    d = d[d["DGP"].str.startswith(f"DGP_{DGP}_")]
    d = d.drop(columns=["arg_FID", "arg_plugin"]).rename(columns=lambda c: c.removeprefix("arg_"))
    if d.empty:
        return
    #settings that differ between the results, apart from the sampler and its own step size
    options = [c for c in ["u_scale", "n", "estimator", "n_landmarks", "method", "n_folds", "n_params", "n_steps", "m"]
               if d[c].nunique(dropna=False) > 1]
    if d.groupby("sampler")["step_factor"].nunique().max() > 1:
        options.append("step_factor")
    #these two do not depend on the sampler, so every file repeats them
    d.loc[d["sample"].isin(["observed", "truth"]), "sampler"] = ""
    run = ["DGP", "a0", "seed", "sample", "sampler", *options]
    #jobs on different GPUs can differ by rounding, but a larger difference means different versions of the code
    spread = d.groupby(run, dropna=False)["SW2"].agg(["min", "max"])
    if (spread["max"] > 1.01 * spread["min"]).any():
        print("\nWarning: files with the same settings have different results, and the tables below average them: "
              + ", ".join(sorted(d["file"].unique())))
    d = d.groupby(run, dropna=False).mean(numeric_only=True).reset_index()

    d["order"] = d["sample"].map({"observed": 0, "flow": 1, "flow (plug-in)": 2, "truth": 3})
    for (name, a0), g in d.groupby(["DGP", "a0"]):
        groups = g.groupby(["order", "sample", "sampler", *options], dropna=False)
        mean, se = groups.mean(numeric_only=True), groups.sem(numeric_only=True)
        label = lambda table: table.droplevel("order")
        distances = [c for c in ["SW2", "MMD2", "colour_W2", "FID"] if c in mean and mean[c].notna().any()]
        table = pd.DataFrame({c: mean[c].map("{:.4f}".format) + " (" + se[c].map("{:.4f}".format) + ")" for c in distances})
        if not options:
            start, best = (mean["SW2"].xs(k, level="order").iloc[0] for k in (0, 3))
            table.insert(1, "SW2_closed", ((start - mean["SW2"]) / (start - best)).map("{:.0%}".format))
        table.insert(0, "n_seeds", groups.size())
        print(f"\n{name}, Y({a0}): distance from the truth, mean over seeds (standard error)")
        show(label(table))
        print(f"\n{name}, Y({a0}): what the images look like. The flow should match the truth")
        show(label(mean[["sixes", "sixes_blue", "sixes_red", "colour_mean", "colour_std", "haze", "max_outside"]].round(3)))

def check_KTE(DGP):
    #print the KTE results of one DGP. returns: whether there are any, and the checkpoints of unfinished experiments
    KTE = Path("results/KTE")
    #the DGP has to follow the experiment directly, and cmnist_image_null_MY is neither null_MY nor cmnist_image
    name = re.compile(rf"e(calibration|power|confounding|[1-4])_{DGP}(?!_null_)[_.]")
    summaries = sorted(p for p in KTE.glob("*_summary.csv") if name.match(p.name))
    if summaries and pd.read_csv(summaries[0])["null"].all():
        ok = [calibration(p) for p in summaries]
        print(f"\nTotal: {sum(a for a, _ in ok)} of {sum(b for _, b in ok)} rows ok")
        misspec = [p.with_name(p.name.replace("_summary.csv", ".pkl")) for p in summaries if p.name[:3] in ("e1_", "e2_", "e3_", "e4_")]
        if misspec:
            shift(misspec)
    elif summaries:
        power(summaries)
    return bool(summaries), [p for p in KTE.glob("*.ckpt.jsonl") if name.match(p.name)]

def check(DGP):
    print(f"\n========== {DGP} ==========")
    names = [DGP] + ([f"{DGP}_null_{null}" for null in ("MY", "AM", "none")] if DGP in CMNIST else [])
    found, unfinished = zip(*(check_KTE(name) for name in names))
    found, unfinished = any(found), sum(unfinished, [])

    if DGP in CMNIST:
        folder = Path("results/CMNIST")
        paths = [p for p in sorted(folder.glob("*.pkl")) if not p.name.endswith(".tmp.pkl")
                 and pd.read_pickle(p)["DGP"].str.startswith(f"DGP_{DGP}_").any()]
        if paths:
            flow(paths, DGP)
        unfinished += [p for p in folder.glob("*.ckpt.jsonl") if f"DGP_{DGP}_" in p.read_text()]
    else:
        paths = [p for p in sorted(Path("results").glob(f"DGP_{DGP}_*/e*.pkl")) if not p.name.endswith(".tmp.pkl")]
        for p in paths:
            convergence(p)
        unfinished += Path("results").glob(f"DGP_{DGP}_*/*.ckpt.jsonl")

    if not found and not paths:
        print("no finished experiments")
    if unfinished:
        print("\nNot finished: " + ", ".join(sorted(str(p) for p in unfinished)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("DGPs", nargs="+", choices=["mean", "variance", "skewness", "kurtosis", "null_AM", "null_MY", "null_none"] + CMNIST,
                        help="DGPs to summarise")
    for DGP in parser.parse_args().DGPs:
        check(DGP)
