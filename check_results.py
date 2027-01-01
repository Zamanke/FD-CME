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
    convergence: mean and median error of the doubly robust (dr) and plug-in (pi) estimators over seeds, and the slope of
                  log(error) in log(n), with a 95% bootstrap confidence interval (low, high). If the mean is much larger than
                  the median, a few seeds dominate it: a propensity near 0 makes the error of dr very large
cmnist_scalar and cmnist_image will show flow results, KTE power and null KTEs

Two options also write files to figures/:
    --tex: every table that is printed, as a LaTeX tabular. Use them with \\input; they need the booktabs package
    --plots: for the nulls, Q-Q plots of T against N(0,1) and the rejection rate at level 0.05 against n
              for the alternatives, power against n for each effect size, and for each level of confounding
              for the convergence experiments, the median error against n, with the slope and its confidence interval
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

RATES = ["y_rate", "m_rate", "a_x_rate", "a_mx_rate"]
CMNIST = ["cmnist_scalar", "cmnist_image"]
FIGURES = Path("figures")

#set from the command line
options = argparse.Namespace(tex=False, plots=False)

"""Tables
-----------------------------------------------------------------------------------------------------------------"""

#names of columns in the .tex files. Others keep the name that is printed
TEX_NAMES = {"y_rate": "$Y$ rate", "m_rate": "$M$ rate", "a_x_rate": "$p(a|x)$ rate", "a_mx_rate": "$p(a|m,x)$ rate", "n": "$n$",
             "n_seeds": "seeds", "n_nan": "missing", "reject_0.05": "rejection rate", "low_0.05": "low", "high_0.05": "high",
             "KS_p": "KS $p$-value", "u_scale": "confounding", "nystrom": "Nystr\\\"om"}

def file_name(name, extension):
    #LaTeX can take anything after the first dot for the extension
    FIGURES.mkdir(exist_ok=True)
    return FIGURES / f"{name.replace('.', '_')}.{extension}"

def _tex(value, decimals=None):
    #one cell as LaTeX
    if value in TEX_NAMES:
        return TEX_NAMES[value]
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "--"
        value = f"{value:g}" if decimals is None else f"{value:.{decimals}f}"
    value = re.sub(r"([_%&#])", r"\\\1", str(value))
    return re.sub(r"(?<!\w)-(?=\d)", "$-$", value) #minus signs, not hyphens

def save_tex(df, name):
    """Write a table to figures/name.tex. Every column that is not numbers is left-aligned. Index values are only written when they
    change, as in the printed table"""
    def column(values):
        #the same number of decimals for the whole column
        numbers = [v for v in values if isinstance(v, (float, np.floating)) and np.isfinite(v)]
        decimals = max((len(np.format_float_positional(v, trim="-").partition(".")[2]) for v in numbers), default=None)
        return [_tex(v, decimals) for v in values]
    k = df.index.nlevels
    index = [column(df.index.get_level_values(i)) for i in range(k)]
    cells = list(zip(*index, *(column(df.iloc[:, i].tolist()) for i in range(df.shape[1]))))
    body = []
    for i, row in enumerate(cells):
        same = 0
        while i and same < k - 1 and row[same] == cells[i - 1][same]:
            same += 1
        body.append(["" if j < same else cell for j, cell in enumerate(row)])
    #one header row for each level of the columns. The last one also has the names of the index
    levels = df.columns.nlevels
    header = []
    for level in range(levels):
        start = [_tex(x or "") for x in df.index.names] if level == levels - 1 else [""] * k
        if levels > 1:
            start[-1] = _tex(df.columns.names[level]) if level < levels - 1 else f"{start[-1]} / {_tex(df.columns.names[level])}"
        header.append(start + [_tex(c) for c in df.columns.get_level_values(level)])
    align = "l" * k + "".join("r" if pd.api.types.is_numeric_dtype(t) else "l" for t in df.dtypes)
    line = lambda row: " & ".join(row) + r" \\"
    path = file_name(name, "tex")
    path.write_text("\n".join([r"\begin{tabular}{" + align + "}", r"\toprule", *map(line, header), r"\midrule", *map(line, body),
                               r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")
    print(f"saved {path}")

def show(df, name, index=True):
    #print a table, and save it to figures/name.tex with --tex
    print(df.to_string(index=index))
    if options.tex:
        save_tex(df if index else df.set_index(df.columns[0]), name)

def experiment_name(path):
    #e1_null_MY_summary.csv -> exp1_null_MY, and ecalibration_null_MY_summary.csv -> calibration_null_MY
    name = path.name.replace("_summary.csv", "").removesuffix(".pkl").removeprefix("e")
    return f"exp{name}" if name[0].isdigit() else name

def calibration(path):
    #print one table from a summary file and return (number of ok rows, number of rows)
    d = pd.read_csv(path)
    d["ok"] = d["low_0.05"].le(0.05) & d["high_0.05"].ge(0.05) & d["KS_p"].ge(0.01)
    print(f"\n{path}: {d.ok.sum()} of {len(d)} rows ok")
    show(d[["u_scale", *RATES, "test", "n", "n_seeds", "n_nan", "reject_0.05", "low_0.05", "high_0.05", "mean", "sd", "KS_p", "ok"]].round(3),
         "KTE_" + experiment_name(path), index=False)
    return d.ok.sum(), len(d)

def shift(paths, DGP):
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
    show(table, f"shift_{DGP}")

def power(paths, DGP):
    d = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates(["effect", "u_scale", *RATES, "test", "n"])
    print("\nPower: rejection rate at level 0.05")
    if d["n_seeds"].max() < 100: #too few seeds to read without the intervals
        show(d[["effect", "u_scale", "test", "n", "n_seeds", "reject_0.05", "low_0.05", "high_0.05", "mean", "sd"]].round(3),
             f"power_{DGP}", index=False)
    else:
        show(d.pivot(index=["effect", "u_scale", "test"], columns="n", values="reject_0.05").round(3), f"power_{DGP}")
    if d["n_nan"].sum():
        print(f"{d['n_nan'].sum()} seeds gave no statistic")
    if options.plots:
        plot_power(d, DGP)

def slope(errors, average, n_boot=2000):
    """Slope of log(average error) in log(n), and its 95% percentile bootstrap confidence interval.

    errors: one row per seed and one column per n. Seeds are resampled as whole rows, so the interval allows for any
             dependence between the errors of the same seed at different n
    average: np.nanmean or np.nanmedian
    """
    log_n = np.log(errors.columns.to_numpy(float))
    errors = errors.to_numpy()
    fit = lambda averages: np.polyfit(log_n, np.log(averages).T, 1)[0]
    seeds = np.random.default_rng(0).integers(len(errors), size=(n_boot, len(errors)))
    low, high = np.quantile(fit(average(errors[seeds], axis=1)), [0.025, 0.975])
    return pd.Series({"slope": fit(average(errors, axis=0)), "low": low, "high": high})

def convergence(path):
    d = pd.read_pickle(path)
    print(f"\n{path}: error over {d.seed.nunique()} seeds")
    d = d.melt(id_vars=["u_scale", *RATES, "estimator", "n", "seed"], value_vars=["dr", "pi"], var_name="error")
    by = ["u_scale", *RATES, "estimator", "error"]
    rows = {}
    for key, g in d.groupby(by):
        errors = g.pivot(index="seed", columns="n", values="value")
        for name, average in (("mean", np.nanmean), ("median", np.nanmedian)):
            row = pd.Series(average(errors, axis=0), index=errors.columns)
            rows[*key, name] = pd.concat([row, slope(errors, average)]) if errors.shape[1] > 1 else row
    show(pd.DataFrame(rows).T.rename_axis([*by, "average"]).round(4),
         f"convergence_{path.parent.name.removeprefix('DGP_')}_{experiment_name(path)}")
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
    varying = [c for c in ["u_scale", "n", "estimator", "n_landmarks", "method", "n_folds", "n_params", "n_steps", "m"]
               if d[c].nunique(dropna=False) > 1]
    if d.groupby("sampler")["step_factor"].nunique().max() > 1:
        varying.append("step_factor")
    #these two do not depend on the sampler, so every file repeats them
    d.loc[d["sample"].isin(["observed", "truth"]), "sampler"] = ""
    run = ["DGP", "a0", "seed", "sample", "sampler", *varying]
    #jobs on different GPUs can differ by rounding, but a larger difference means different versions of the code
    spread = d.groupby(run, dropna=False)["SW2"].agg(["min", "max"])
    if (spread["max"] > 1.01 * spread["min"]).any():
        print("\nWarning: files with the same settings have different results, and the tables below average them: "
              + ", ".join(sorted(d["file"].unique())))
    d = d.groupby(run, dropna=False).mean(numeric_only=True).reset_index()

    d["order"] = d["sample"].map({"observed": 0, "flow": 1, "flow (plug-in)": 2, "truth": 3})
    for (name, a0), g in d.groupby(["DGP", "a0"]):
        groups = g.groupby(["order", "sample", "sampler", *varying], dropna=False)
        mean, se = groups.mean(numeric_only=True), groups.sem(numeric_only=True)
        label = lambda table: table.droplevel("order")
        distances = [c for c in ["SW2", "MMD2", "colour_W2", "FID"] if c in mean and mean[c].notna().any()]
        table = pd.DataFrame({c: mean[c].map("{:.4f}".format) + " (" + se[c].map("{:.4f}".format) + ")" for c in distances})
        if not varying:
            start, best = (mean["SW2"].xs(k, level="order").iloc[0] for k in (0, 3))
            table.insert(1, "SW2_closed", ((start - mean["SW2"]) / (start - best)).map("{:.0%}".format))
        table.insert(0, "n_seeds", groups.size())
        print(f"\n{name}, Y({a0}): distance from the truth, mean over seeds (standard error)")
        show(label(table), f"flow_distance_{name}_Y{a0}")
        print(f"\n{name}, Y({a0}): what the images look like. The flow should match the truth")
        show(label(mean[["sixes", "sixes_blue", "sixes_red", "colour_mean", "colour_std", "haze", "max_outside"]].round(3)),
             f"flow_images_{name}_Y{a0}")

"""Plots
-----------------------------------------------------------------------------------------------------------------"""

BLUE, ORANGE, GREY, LIGHT_GREY = "#257de0", "#f47230", "#666666", "#e3e3e3"
SHADES = {1: ["#257de0"], 2: ["#84b9f3", "#1757ac"], 3: ["#84b9f3", "#257de0", "#0e3d7e"],#light to dark blue, for ordered values
          4: ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]}
TESTS = {"KRR": ("KRR", BLUE), "nystrom": ("Nyström", ORANGE)}

def new_figure(n_rows, n_columns, width=2., height=2., **kw):
    #a grid of panels. width and height are for one panel, in inches
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.edgecolor": GREY, "axes.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": LIGHT_GREY, "grid.linewidth": 0.5,
                         "axes.axisbelow": True, "xtick.color": GREY, "ytick.color": GREY, "legend.frameon": False,
                         "lines.linewidth": 1.5, "lines.solid_capstyle": "round"})
    return plt.subplots(n_rows, n_columns, figsize=(width * n_columns + 0.6, height * n_rows + 0.7), squeeze=False,
                        layout="constrained", **kw)

def save_figure(fig, name, legend=None):
    """legend: axes whose legend entries go below the figure"""
    import matplotlib.pyplot as plt
    if legend is not None:
        handles, labels = legend.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
    path = file_name(name, "png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"saved {path}")

def n_axis(ax, sizes):
    #logarithmic axis for n with a tick at each sample size
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{n:g}" for n in sizes], rotation=45 if len(sizes) > 4 else 0)
    ax.minorticks_off()
    ax.grid(False, axis="x")

def setting_name(rates):
    #title of a panel, from the four rates
    models = dict(zip(RATES, ("$Y$ regression", "$M$ regression", "$p(a|x)$", "$p(a|m,x)$")))
    poor = {r: models[r] for r, rate in zip(RATES, rates) if rate != 1}
    if not poor:
        return "all well specified"
    values = sorted({rate for rate in rates if rate != 1})
    return f"misspecified (rate {', '.join(f'{v:g}' for v in values)}):\n" + ", ".join(poor.values())

def settings_of(d):
    #[(title, rows)] for each misspecification, in the order of experiments 1-4 with the well-specified one first
    groups = {rates: g for rates, g in d.groupby(RATES)}
    exp = lambda rates: "".join("0" if r == 1 else "1" for r in rates)
    order = ["0000", "1100", "1010", "0011", "0111"]
    return [(setting_name(k), groups[k]) for k in sorted(groups, key=lambda k: (order.index(exp(k)) if exp(k) in order else 9, k))]

def confounding_of(d):
    return [(f"confounding {u:g}", g) for u, g in d.groupby("u_scale")]

def plot_qq(panels, name):
    """Quantiles of T against those of N(0,1). One row for each (title, rows) of panels and one column for each n. T is N(0,1) if the points
    are on the line. The grey region has each point with probability 95% if it is"""
    from scipy import stats
    sizes = sorted({n for _, d in panels for n in d["n"].unique()})
    fig, axes = new_figure(len(panels), len(sizes), 1.35, 1.5, sharex=True, sharey=True)
    for i, (title, d) in enumerate(panels):
        for ax, n in zip(axes[i], sizes):
            for test, (label, colour) in TESTS.items():
                T = d.loc[(d["n"] == n) & (d["test"] == test), "T"].dropna().sort_values().to_numpy()
                if len(T) == 0:
                    continue
                k = np.arange(1, len(T) + 1)
                x = stats.norm.ppf((k - 0.5) / len(T))
                first = not ax.collections
                if first:
                    #the k-th smallest of N uniforms is Beta(k, N+1-k)
                    low, high = (stats.norm.ppf(stats.beta.ppf(q, k, len(T) + 1 - k)) for q in (0.025, 0.975))
                    ax.fill_between(x, low, high, color=LIGHT_GREY, linewidth=0)
                    ax.plot(x[[0, -1]], x[[0, -1]], color=GREY, linewidth=0.8)
                #the two tests nearly agree, so the second is drawn smaller to leave the first visible
                ax.plot(x, T, "o", color=colour, markersize=4. if first else 1.8, markeredgewidth=0, label=label)
            ax.set_aspect("equal")
            ax.set_xticks([-2, 0, 2])
            if i == 0:
                ax.set_title(f"$n={n}$")
        axes[i, 0].set_ylabel(title, fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("quantiles of $N(0,1)$", fontsize=7)
    fig.supylabel("quantiles of $T$", fontsize=8)
    save_figure(fig, name, axes[0, -1])

def rejection_axis(ax, sizes):
    ax.axhline(0.05, color=GREY, linewidth=1., linestyle=(0, (6, 4)), zorder=1, label="level 0.05")
    n_axis(ax, sizes)

def plot_level(panels, name):
    #rejection rate at level 0.05 under the null, with 95% Wilson intervals. panels: [(title, rows of the summaries)]
    fig, axes = new_figure(1, len(panels), 1.9, 1.9, sharey=True)
    for ax, (title, d) in zip(axes[0], panels):
        for j, (test, (label, colour)) in enumerate(TESTS.items()):
            g = d[d["test"] == test].sort_values("n")
            if g.empty:
                continue
            rate = g["reject_0.05"]
            ax.errorbar(g["n"] * (0.96, 1.04)[j], rate, yerr=[rate - g["low_0.05"], g["high_0.05"] - rate], color=colour, marker="o",
                        markersize=4, elinewidth=1., label=label)
        rejection_axis(ax, sorted(d["n"].unique()))
        ax.set_title(title)
        ax.set_xlabel("$n$")
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("rejection rate at level 0.05")
    save_figure(fig, name, axes[0, 0])

def plot_null(summaries, DGP):
    #Q-Q plots and rejection rates: one figure of each for the calibration experiment, and one for experiments 1-4
    for name, kind, split in (("calibration", "calibration", confounding_of), ("misspecification", "[1-4]", settings_of)):
        files = [p for p in summaries if re.match(f"e{kind}_", p.name)]
        if not files:
            continue
        T = pd.concat([pd.read_pickle(p.with_name(p.name.replace("_summary.csv", ".pkl"))) for p in files])
        plot_qq(split(T), f"qq_{name}_{DGP}")
        rates = pd.concat([pd.read_csv(p) for p in files])
        if rates["n"].nunique() > 1:
            plot_level(split(rates), f"level_{name}_{DGP}")

def plot_power(d, DGP):
    """Power against n in two figures: one with a line for each effect size at a fixed level of confounding, and one with a line for
    each level of confounding at a fixed effect size. One panel for each test. d: rows of the summaries"""
    if d["n"].nunique() == 1:
        print("No power curves: there is only one n")
        return
    #the experiments vary the effect size at one level of confounding, and confounding at one effect size
    u = d.groupby("u_scale")["effect"].nunique().idxmax()
    effect = d.groupby("effect")["u_scale"].nunique().idxmax()
    tests = [t for t in TESTS if t in set(d["test"])]
    for column, title, g, fixed in (("effect", "effect size", d[d["u_scale"] == u], f"confounding {u:g}"),
                                    ("u_scale", "confounding", d[d["effect"] == effect], f"effect size {effect:g}")):
        values = sorted(g[column].unique())
        if len(values) == 1:
            continue
        fig, axes = new_figure(1, len(tests), 2.4, 2., sharey=True)
        for ax, test in zip(axes[0], tests):
            for value, colour in zip(values, SHADES[len(values)]):
                line = g[(g[column] == value) & (g["test"] == test)].sort_values("n")
                rate = line["reject_0.05"]
                ax.errorbar(line["n"], rate, yerr=[rate - line["low_0.05"], line["high_0.05"] - rate], color=colour, marker="o",
                            markersize=4, elinewidth=1., label=f"{value:g}")
            rejection_axis(ax, sorted(g["n"].unique()))
            ax.set_title(f"{TESTS[test][0]}, {fixed}")
            ax.set_ylim(0, 1.03)
            ax.set_xlabel("$n$")
        axes[0, 0].set_ylabel("power at level 0.05")
        #without the dashed line, which is not one of the values
        lines = [(h, l) for h, l in zip(*axes[0, -1].get_legend_handles_labels()) if l != "level 0.05"]
        axes[0, -1].legend(*zip(*lines), title=title, loc="center left", bbox_to_anchor=(1.02, 0.5))
        save_figure(fig, f"power_{title.split()[0]}_{DGP}")

def plot_errors(panels, name):
    """Median error over seeds against n, both on logarithmic axes. One row for each estimator and one column for each (title, rows) of
    panels. The shaded regions have the middle half of the seeds, and the numbers are slopes with 95% confidence intervals"""
    from matplotlib.ticker import LogLocator
    from matplotlib.transforms import offset_copy
    estimators = [e for e in TESTS if any(e in set(d["estimator"]) for _, d in panels)]
    fig, axes = new_figure(len(estimators), len(panels), 2.2, 2., sharex=True, sharey=True)
    for i, estimator in enumerate(estimators):
        for ax, (title, d) in zip(axes[i], panels):
            g = d[d["estimator"] == estimator]
            if g.empty:
                ax.set_axis_off()
                continue
            text = []
            for error, label, colour in (("dr", "doubly robust (DR)", BLUE), ("pi", "plug-in", ORANGE)):
                errors = g.pivot(index="seed", columns="n", values=error)
                low, median, high = (errors.quantile(q) for q in (0.25, 0.5, 0.75))
                ax.fill_between(errors.columns, low, high, color=colour, alpha=0.12, linewidth=0)
                ax.plot(errors.columns, median, "-o", color=colour, markersize=4, label=label)
                if errors.shape[1] > 1:
                    fit = slope(errors, np.nanmedian)
                    text.append(f"{'DR' if error == 'dr' else label} slope {fit['slope']:.2f} [{fit['low']:.2f}, {fit['high']:.2f}]")
                if error == "dr":
                    sizes = errors.columns.to_numpy(float)
                    #through the first point of the doubly robust estimator
                    ax.plot(sizes, median.iloc[0] * (sizes / sizes[0]) ** -0.5, color=GREY, linewidth=1., linestyle=(0, (6, 4)), zorder=1,
                            label="slope $-1/2$")
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter("{x:g}")
            n_axis(ax, sorted(d["n"].unique()))
            ax.set_title("\n".join(text).replace(" -", " \N{MINUS SIGN}").replace("[-", "[\N{MINUS SIGN}"), fontsize=7, color=GREY)
            if i == 0:
                #the name of the column, in bold and with a line under it that separates it from the slopes
                ax.annotate(title, (0.5, 1), (0, 36), xycoords="axes fraction", textcoords="offset points", ha="center", va="bottom",
                            fontsize=9, fontweight="bold")
                ax.annotate("", (0, 1), (1, 1), xycoords=offset_copy(ax.transAxes, fig, y=32, units="points"),
                            textcoords=offset_copy(ax.transAxes, fig, y=32, units="points"),
                            arrowprops=dict(arrowstyle="-", color=GREY, linewidth=0.8, shrinkA=0, shrinkB=0))
        axes[i, 0].set_ylabel(f"{TESTS[estimator][0]}: median error (MMD)")
    for ax in axes[-1]:
        ax.set_xlabel("$n$")
    save_figure(fig, name, axes[0, 0])

def plot_convergence(paths, name):
    #one figure for experiments 1-4, and one for the levels of confounding with every model well specified
    d = pd.concat([pd.read_pickle(p) for p in paths]).drop_duplicates(["u_scale", *RATES, "estimator", "n", "seed"])
    well = d[RATES].eq(1).all(axis=1)
    if not well.all():
        for u, g in d[d["u_scale"].isin(d.loc[~well, "u_scale"])].groupby("u_scale"):
            plot_errors(settings_of(g), f"convergence_misspecification_{name}_u{u:g}")
    if d.loc[well, "u_scale"].nunique() > 1 or well.all():
        plot_errors(confounding_of(d[well]), f"convergence_confounding_{name}")

"""Reading the results
-----------------------------------------------------------------------------------------------------------------"""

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
            shift(misspec, DGP)
        if options.plots:
            plot_null(summaries, DGP)
    elif summaries:
        power(summaries, DGP)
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
        if options.plots:
            for folder in sorted({p.parent for p in paths}):
                plot_convergence([p for p in paths if p.parent == folder], folder.name.removeprefix("DGP_"))
        unfinished += Path("results").glob(f"DGP_{DGP}_*/*.ckpt.jsonl")

    if not found and not paths:
        print("no finished experiments")
    if unfinished:
        print("\nNot finished: " + ", ".join(sorted(str(p) for p in unfinished)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("DGPs", nargs="+", choices=["mean", "variance", "skewness", "kurtosis", "null_AM", "null_MY", "null_none"] + CMNIST,
                        help="DGPs to summarise")
    parser.add_argument("--tex", action="store_true", help="save the tables to figures/ as .tex files")
    parser.add_argument("--plots", action="store_true", help="save plots to figures/")
    options = parser.parse_args()
    for DGP in options.DGPs:
        check(DGP)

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

def slope(errors, average, n_boot=2000):
    """Slope of log(average error) in log(n), and its 95% percentile bootstrap confidence interval.

    errors: one row per seed and one column per n. Seeds are resampled as whole rows, so the interval allows for any
             dependence between the errors of the same seed at different n
    average: np.nanmean or np.nanmedian
    """
    log_n = np.log(errors.columns.to_numpy(float))
    errors = errors.to_numpy()
    fit = lambda averages: np.polyfit(log_n, np.log(averages).T, 1)[0]
    seeds = np.random.default_rng(0).integers(len(errors), size=(n_boot, len(errors)))
    low, high = np.quantile(fit(average(errors[seeds], axis=1)), [0.025, 0.975])
    return pd.Series({"slope": fit(average(errors, axis=0)), "low": low, "high": high})

def convergence(path):
    d = pd.read_pickle(path)
    print(f"\n{path}: error over {d.seed.nunique()} seeds")
    d = d.melt(id_vars=["u_scale", *RATES, "estimator", "n", "seed"], value_vars=["dr", "pi"], var_name="error")
    by = ["u_scale", *RATES, "estimator", "error"]
    rows = {}
    for key, g in d.groupby(by):
        errors = g.pivot(index="seed", columns="n", values="value")
        for name, average in (("mean", np.nanmean), ("median", np.nanmedian)):
            row = pd.Series(average(errors, axis=0), index=errors.columns)
            rows[*key, name] = pd.concat([row, slope(errors, average)]) if errors.shape[1] > 1 else row
    show(pd.DataFrame(rows).T.rename_axis([*by, "average"]).round(4))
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
