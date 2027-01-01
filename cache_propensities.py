import hashlib
import inspect
import json
import os
import sys
import warnings
from pathlib import Path

import jax.numpy as jnp
import jax
import numpy as np
import sklearn

import propensities
from propensities import estimate_propensity
import argparse
from joblib import Parallel, delayed
from DGPs import (DGP_univariate, DGP_binary, DGP_null_AM, DGP_null_MY, DGP_null_none,
                  DGP_mean, DGP_variance, DGP_skewness, DGP_kurtosis, DGP_variant)
from image_DGPs import DGP_cmnist_scalar, DGP_cmnist_image

#warn when a propensity model is fitted on fewer points than this: cross-validation is unreliable and can crash
MIN_FIT = 16

#write the propensities to disk each time this many seeds have been fitted, so that a preempted job loses little work
SAVE_EVERY = 50

#DGPs available from the command line
DGPS = {"univariate": DGP_univariate, "binary": DGP_binary,
        "null_AM": DGP_null_AM, "null_MY": DGP_null_MY, "null_none": DGP_null_none,
        "mean": DGP_mean, "variance": DGP_variance, "skewness": DGP_skewness, "kurtosis": DGP_kurtosis,
        "cmnist_scalar": DGP_cmnist_scalar, "cmnist_image": DGP_cmnist_image}
#the null hypotheses of the image DGPs, e.g. cmnist_image_null_MY
DGPS.update({f"{name}_null_{null}": DGP_variant(DGPS[name], null=null)
             for name in ("cmnist_scalar", "cmnist_image") for null in ("MY", "AM", "none")})

def has_effect(DGP):
    """Whether the DGP takes an effect size that has not been fixed with DGP_variant(DGP, effect=...)"""
    return "effect" in inspect.signature(DGP).parameters

def _prop_dir_name(root,DGP,n,dim,u_scale):
    #path for directories in which we will store propensity fitting results
    if has_effect(DGP):
        raise ValueError(f"{DGP.__name__} needs an effect size, which is part of the file names: use DGP_variant({DGP.__name__}, effect=...)")
    return Path(root) / f"{DGP.__name__}_u{float(u_scale):g}_d{dim}" / f"n{n}"

def fold_labels(n, n_folds, within_halves=False):
    """Fold label of each of the 2n points. The folds are interleaved, so every fold is spread over both halves.
    within_halves: n_folds folds in each half instead, labelled 0,...,n_folds-1 and n_folds,...,2*n_folds-1"""
    if within_halves:
        return np.concatenate([np.arange(n) % n_folds, np.arange(n) % n_folds + n_folds])
    return np.arange(2 * n) % n_folds

def _prop_paths(root, DGP, n, *, dim, u_scale, x_method, mx_method, a_x_rate, a_mx_rate, n_folds=2, within_halves=False,
                full=True):
    """Cache file names for propensity fitting results.
    
    Returns dictionary with key -> (path, method, n_fit, kind, use_m).

    'cf' means crossfit, 'full' means learn and predict on the same data, and 'use_m' is whether the model's features include M (features (X, M)) or not (features X)
    With n_folds > 2 or within_halves there are only the two crossfit models, in files of their own.
    With n_folds = 1 there is no sample splitting: both models are 'full', and 'a_x' is the file that 'a_x_full' otherwise uses.
    full=False leaves out 'a_x_full', which only the plug-in estimator needs.
    """
    N = n if within_halves else 2 * n           # points that are split into n_folds folds
    min_folds = 2 if within_halves else 1
    if not min_folds <= n_folds <= N:
        raise ValueError(f"n_folds must be between {min_folds} and {N}")
    d = _prop_dir_name(root, DGP, n, dim, u_scale)
    if n_folds == 1:
        n_ax, n_amx = round(N ** a_x_rate), round(N ** a_mx_rate)
        return {
            "a_x":  (d / f"a_x_full__{x_method}__fit{n_ax}.npy",x_method,n_ax,"full",False),
            "a_mx": (d / f"a_mx_full__{mx_method}__fit{n_amx}.npy",mx_method,n_amx,"full",True),
        }
    if n_folds > 2 or within_halves:
        cf = f"cf{n_folds}" + ("within" if within_halves else "")
        n_tr = N - -(-N // n_folds)     # points outside the largest fold, so that every fold has this many
        n_ax, n_amx = round(n_tr ** a_x_rate), round(n_tr ** a_mx_rate)
        return {
            "a_x":  (d / f"a_x_{cf}__{x_method}__fit{n_ax}.npy",x_method,n_ax,"cf",False),
            "a_mx": (d / f"a_mx_{cf}__{mx_method}__fit{n_amx}.npy",mx_method,n_amx,"cf",True),
        }
    n_ax = round(n ** a_x_rate)
    n_amx = round(n ** a_mx_rate)
    n_ax_full = round((2 * n) ** a_x_rate)
    paths = {
        "a_x":      (d / f"a_x_cf__{x_method}__fit{n_ax}.npy",x_method,n_ax,"cf",False),
        "a_mx":     (d / f"a_mx_cf__{mx_method}__fit{n_amx}.npy",mx_method,n_amx,"cf",True),
        "a_x_full": (d / f"a_x_full__{x_method}__fit{n_ax_full}.npy",x_method,n_ax_full, "full", False),
    }
    if not full:
        del paths["a_x_full"]
    return paths
    
def data_checksum(*arrays):
    """Fingerprint of the arrays a propensity model is fitted on (dtype and shape included)."""
    h = hashlib.sha1()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]

def _fit_version():
    #Hash of propensities.py and sklearn.
    src = Path(propensities.__file__).read_bytes()
    return hashlib.sha1(src + sklearn.__version__.encode()).hexdigest()[:16]
    
def _meta_path(path):
    return path.with_suffix(".json")

def _model_inputs(A, M, X, use_m):
    #for use in the checksums
    return (A, X, M) if use_m else (A, X)

def _data_checksums(data):
    """{use_m: {seed: checksum}}"""
    return {use_m: {s: data_checksum(*_model_inputs(A, M, X, use_m))
                    for s, (A, M, X) in data.items()}
            for use_m in (False, True)}

def _load_existing(path, fit_version):
    """Rows already cached in 'path' as {seed: (row, checksum)}.

    Empty if the file is missing, unreadable, inconsistent with its metadata, or was
    fitted by different code (fit_version), since none of its rows can then be reused.
    """
    if not (path.exists() and _meta_path(path).exists()):
        return {}
    try:
        meta = json.loads(_meta_path(path).read_text())
        arr = np.load(path)
    except (OSError, ValueError):
        return {}
    if meta.get("fit_version") != fit_version or arr.shape[0] != len(meta["seeds"]):
        return {}
    return {int(s): (arr[i], meta["checksums"][str(s)]) for i, s in enumerate(meta["seeds"])}

def _seeds_to_fit(existing, seeds, checksums, overwrite):
    """Requested seeds that are missing from 'existing' or whose data has changed."""
    if overwrite:
        return list(seeds)
    return [s for s in seeds if s not in existing or existing[s][1] != checksums[s]]

def _atomic_save(path, arr, meta):
    #save propensities as .npy file and the json. First save to .tmp.npy and then change the extension.
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)
    tmp_meta = path.with_suffix(".tmp.json")
    tmp_meta.write_text(json.dumps(meta, indent=1))
    os.replace(tmp_meta, _meta_path(path))

def _fit_predict(A, F, F_eval, n_fit, method, n_jobs=1):
    #fit the propensity model on A and F, and predict on F_eval
    #a classifier needs 2 points of each class, which very small fits can lack. NaN marks these, so that the other seeds go on
    if min((A[:n_fit] == 0).sum(), (A[:n_fit] == 1).sum()) < 2:
        return np.full((len(F_eval), 2), np.nan)
    return estimate_propensity(A[:n_fit], F[:n_fit], method=method, jobs=n_jobs).predict_proba(F_eval)

def _generate(DGP, n, seeds, dim, u_scale):
    """Generate Numpy array data from JAX DGP"""
    data = {}
    for s in seeds:
        A, M, X, _ = DGP(2 * n, seed=s, dim=dim, u_scale=u_scale)
        data[s] = (np.asarray(A), np.asarray(M), np.asarray(X))
    return data

def _fit_seed(A, M, X, n, jobs, n_folds=2, within_halves=False):
    """Fit every model for a particular seed.

    jobs: {key: (method, n_fit, kind, use_m)}
    """
    tr, te = slice(0, n), slice(n, 2 * n)
    res = {}
    for key, (method, n_fit, kind, use_m) in jobs.items():
        F = np.concatenate((X, M), axis=1) if use_m else X 
        if kind == "full":
            res[key] = _fit_predict(A, F, F, n_fit, method)
        elif n_folds > 2 or within_halves:
            folds = fold_labels(n, n_folds, within_halves)
            half = np.arange(2 * n) // n
            out = np.empty((2 * n, 2))
            for k in np.unique(folds):
                held_out = folds == k
                train = ~held_out & (half == half[held_out][0]) if within_halves else ~held_out
                out[held_out] = _fit_predict(A[train], F[train], F[held_out], n_fit, method)
            res[key] = out
        else:
            res[key] = np.stack([_fit_predict(A[tr], F[tr], F[te], n_fit, method),
                                 _fit_predict(A[te], F[te], F[tr], n_fit, method)])
    return res

def save_propensities(DGP, n, seeds, *, root="propensities", dim=1, u_scale=0.,
                      x_method="reggbm", mx_method="reggbm",
                      a_x_rate=1., a_mx_rate=1., overwrite=False, n_jobs=-1, n_folds=2, within_halves=False, full=True):
    """Make sure every propensity model is cached and current for `seeds`.

    Only seeds that are missing or stale are fitted; they are merged into the existing
    file, so seeds cached earlier but not requested now are kept. overwrite=True refits
    the requested seeds (other cached seeds are still kept).

    n_folds > 2 caches K-fold out-of-fold predictions for the folds fold_labels(n, n_folds).
    They are stored next to the two-fold files, which are not touched.
    n_folds = 1 caches models fitted and evaluated on all 2n points. The KTE needs crossfitting, so it does not accept these.
    within_halves=True crossfits inside each half of the data separately, with n_folds folds in each.
    full=False skips 'a_x_full', which the KTE does not use.

    Fits run in parallel over seeds (n_jobs worker processes, -1 = all cores), with
    sklearn's own parallelism off inside each fit. Data generation, checksums and
    file writes stay in this process. The files are written after every SAVE_EVERY seeds, so a job that is
    stopped and run again continues from the last write.
    """
    seeds = [int(s) for s in seeds]
    fit_version = _fit_version()

    #key -> (path, method, n_fit, kind, use_m)
    paths = _prop_paths(root, DGP, n, dim=dim, u_scale=u_scale, x_method=x_method,
                        mx_method=mx_method, a_x_rate=a_x_rate, a_mx_rate=a_mx_rate, n_folds=n_folds,
                        within_halves=within_halves, full=full)

    #key -> (A,M,X)
    data = _generate(DGP, n, seeds, dim, u_scale)

    #{use_m: {seed: checksum}}
    checksums = _data_checksums(data)

    #key -> {seed: (row, checksum)} already on disk
    existing = {k: _load_existing(v[0], fit_version) for k, v in paths.items()}

    #key -> seeds that must be (re)fitted for that file
    todo = {k: _seeds_to_fit(existing[k], seeds, checksums[v[4]], overwrite)
            for k, v in paths.items()}
    todo = {k: s for k, s in todo.items() if s}
    if not todo:
        return paths

    for key in todo:
        path, method, n_fit, *_ = paths[key]
        if n_fit < MIN_FIT:
            warnings.warn(f"{DGP.__name__}, n={n}: fitting {key} ({method}) on only {n_fit} points, which is unreliable and "
                          f"can crash. Use at least {MIN_FIT}, with a larger n or rate")

    #seed -> {key: (method, n_fit, kind, use_m)}: only the models that seed needs
    seed_jobs = {s: {k: paths[k][1:] for k in todo if s in todo[k]} for s in seeds}
    seed_jobs = {s: j for s, j in seed_jobs.items() if j}
    #the generator gives each seed's results in order while the workers carry on with later seeds
    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_fit_seed)(*data[s], n, j, n_folds, within_halves) for s, j in seed_jobs.items())

    _prop_dir_name(root, DGP, n, dim, u_scale).mkdir(parents=True, exist_ok=True)
    rows = {key: dict(existing[key]) for key in todo}       #key -> {seed: (row, checksum)} to write to disk
    for i, (s, fitted) in enumerate(zip(seed_jobs, results), start=1):
        for key, row in fitted.items():
            rows[key][s] = (row, checksums[paths[key][4]][s])
        if i % SAVE_EVERY and i < len(seed_jobs):
            continue
        for key in todo:
            path, method, n_fit, kind, use_m = paths[key]
            all_seeds = sorted(rows[key])
            meta = {"seeds": all_seeds,
                    "checksums": {str(s): rows[key][s][1] for s in all_seeds},
                    "inputs": "A,X,M" if use_m else "A,X",
                    "fit_version": fit_version,
                    "DGP": DGP.__name__, "n": n, "dim": dim, "u_scale": u_scale,
                    "method": method, "n_fit": n_fit, "kind": kind, "n_folds": n_folds, "within_halves": within_halves}
            _atomic_save(path, np.stack([rows[key][s][0] for s in all_seeds]), meta)
        print(f"{DGP.__name__}, n={n}, u_scale={u_scale:g}: {i}/{len(seed_jobs)} seeds fitted and saved", flush=True)
    return paths
    
def load_propensities(DGP, n:int, seeds:list, *, root="propensities", dim=1, u_scale=0.,
                      x_method="reggbm", mx_method="reggbm",
                      a_x_rate=1., a_mx_rate=1., n_folds=2, within_halves=False, full=True):
    """Load cached propensities as JAX arrays, rows ordered as `seeds`.
    For S=len(seeds), returns
        n_folds=2 : {'a_x': (S, 2, n, 2), 'a_mx': (S, 2, n, 2), 'a_x_full': (S, 2n, 2), 'folds': None}
        n_folds>2 or within_halves : {'a_x': (S, 2n, 2), 'a_mx': (S, 2n, 2), 'folds': (2n,) numpy array of fold labels}
        n_folds=1 : as for n_folds>2, with a single fold label
    without 'a_x_full' if full=False. For n_folds>1 KTE_KRR and KTE_nystrom take out['a_x'][i], out['a_mx'][i], folds=out['folds'], within_halves=within_halves.
    Enable jax_enable_x64 first, or jnp.asarray downcasts to float32.
    """
    seeds = [int(s) for s in seeds]
    paths = _prop_paths(root, DGP, n, dim=dim, u_scale=u_scale, x_method=x_method,
                        mx_method=mx_method, a_x_rate=a_x_rate, a_mx_rate=a_mx_rate, n_folds=n_folds,
                        within_halves=within_halves, full=full)
    out = {"folds": None if n_folds == 2 and not within_halves else fold_labels(n, n_folds, within_halves)}
    for key, (path, *_) in paths.items():
        meta = json.loads(_meta_path(path).read_text())
        pos = {s: i for i, s in enumerate(meta["seeds"])}
        missing = [s for s in seeds if s not in pos]
        if missing:
            raise KeyError(f"{path.name}: seeds {missing} not cached; run save_propensities first")
        idx = np.array([pos[s] for s in seeds])
        out[key] = jnp.asarray(np.load(path, mmap_mode="r")[idx])   # reads only the requested rows
    return out
    
def cached_checksums(DGP, n, **prop_kw):
    """What is cached and current: {key: (use_m, {seed: checksum of the data that the model was fitted on})}.
    prop_kw: the arguments of _prop_paths. Models fitted by different code are left out, as save_propensities would refit them"""
    out = {}
    for key, (path, *_, use_m) in _prop_paths(n=n, DGP=DGP, **prop_kw).items():
        sums = {}
        if path.exists() and _meta_path(path).exists():
            meta = json.loads(_meta_path(path).read_text())
            if meta.get("fit_version") == _fit_version():
                sums = {int(s): h for s, h in meta["checksums"].items()}
        out[key] = (use_m, sums)
    return out

def check_same_data(cached, DGP, n, seed, A, M, X):
    """Raise an error if the propensities in cached (from cached_checksums) were fitted on data other than A, M, X"""
    now = _data_checksums({seed: tuple(np.asarray(d) for d in (A, M, X))})
    if any(sums[seed] != now[use_m][seed] for use_m, sums in cached.values()):
        raise RuntimeError(f"{DGP.__name__}, n={n}, seed={seed}: the cached propensities were fitted on different data. "
                           "Run cache_propensities.py again, which refits only what has changed")

def get_propensities(DGP, n, seed, data, *, root="propensities", dim=1, u_scale=0., x_method="reggbm", mx_method="reggbm",
                     a_x_rate=1., a_mx_rate=1., n_folds=2, within_halves=False, full=True):
    """load_propensities for one seed, after checking that they were fitted on data = (A, M, X, Y) or (A, M, X).
    Returns the same dictionary without the axis for the seeds. Generate data on the CPU: a GPU can round differently"""
    kw = dict(root=root, dim=dim, u_scale=u_scale, x_method=x_method, mx_method=mx_method, a_x_rate=a_x_rate,
              a_mx_rate=a_mx_rate, n_folds=n_folds, within_halves=within_halves, full=full)
    cached = cached_checksums(DGP, n, **kw)
    if any(seed not in sums for _, sums in cached.values()):
        raise KeyError(f"{DGP.__name__}, n={n}, seed={seed}: propensities not cached; run cache_propensities.py first")
    check_same_data(cached, DGP, n, seed, *data[:3])
    props = load_propensities(DGP, n, [seed], **kw)
    return {k: p if k == "folds" else p[0] for k, p in props.items()}

def _missing_propensities(configs, n_list, n_seeds, u_scales, prop_rates, *, x_method, mx_method, root="propensities",
                          dim=1, n_folds=2, within_halves=False, full=True):
    """Commands that cache whichever propensities are missing for seeds 0,...,n_seeds-1.

    configs    : list of (name in DGPS, effect size or None)
    prop_rates : list of (a_x_rate, a_mx_rate)
    """
    missing = {}        # (name, a_x_rate, a_mx_rate) -> the values of n, u_scale and effect to run
    for name, effect in configs:
        DGP = DGPS[name] if effect is None else DGP_variant(DGPS[name], effect=effect)
        for a_x_rate, a_mx_rate in prop_rates:
            for u_scale in u_scales:
                for n in n_list:
                    cached = cached_checksums(DGP, n, root=root, dim=dim, u_scale=u_scale, x_method=x_method, mx_method=mx_method,
                                              a_x_rate=a_x_rate, a_mx_rate=a_mx_rate, n_folds=n_folds,
                        within_halves=within_halves, full=full)
                    if not all(set(range(n_seeds)) <= set(sums) for _, sums in cached.values()):
                        sets = missing.setdefault((name, a_x_rate, a_mx_rate), (set(), set(), set()))
                        for values, v in zip(sets, (n, u_scale, effect)):
                            values.add(v)

    join = lambda values: " ".join(str(v) for v in sorted(values))
    return [f"sbatch cache_prop.sh --DGP {name}" + (f" --effects {join(effects)}" if None not in effects else "")
            + f" --n_list {join(ns)} --n_seeds {n_seeds} --dims {dim} --u_scales {join(us)}"
            + f" --x_method {x_method} --mx_method {mx_method} --a_x_rate {a_x_rate} --a_mx_rate {a_mx_rate}"
            + f" --n_folds {n_folds}" + (" --within_halves" if within_halves else "") + ("" if full else " --no_full")
            for (name, a_x_rate, a_mx_rate), (ns, us, effects) in missing.items()]

def require_propensities(*args, **kw):
    """Stop with the commands that cache them if any propensities are missing (see _missing_propensities for the arguments)"""
    commands = _missing_propensities(*args, **kw)
    if commands:
        sys.exit("Some propensities are not cached. Run these first; commands for the same DGP one after the other, as they can "
                 "write to the same files:\n" + "\n".join(commands))

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--DGP", type=str, choices=list(DGPS), required=True, help="Data Generating Process")
    parser.add_argument("--n_list", type=int, nargs="+", default=[500,1000,2000,4000], help="sample sizes n")
    parser.add_argument("--n_seeds", type=int, default=200, help="number of seeds to run")
    parser.add_argument("--dims", type=int, nargs="+", default=[1], help="dimensionalities of DGP to run")
    parser.add_argument("--u_scales", type=float, nargs="+", default=[0.], help="u_scales of DGP to run")
    parser.add_argument("--effects", type=float, nargs="+", default=None,
                        help="effect sizes to run, each cached as DGP_variant(DGP, effect=...). Required for the DGPs that have an effect size")
    parser.add_argument("--x_method", type=str, default='reggbm', help="propensity estimation method for p(a|x)")
    parser.add_argument("--mx_method", type=str, default='reggbm', help="propensity estimation method for p(a|m,x)")
    parser.add_argument("--a_x_rate", type=float, default=1, help="use n^(a_x_rate) data points to fit p(a|x)")
    parser.add_argument("--a_mx_rate", type=float, default=1, help="use n^(a_mx_rate) data points to fit p(a|m,x)")
    parser.add_argument("--n_folds", type=int, default=2, help="number of crossfitting folds; 1 to fit and predict on all the data")
    parser.add_argument("--within_halves", action="store_true",
                    help="crossfit inside each half of the data separately, with --n_folds folds in each. Only for the KTE experiments, "
                         "and needs --no_full")
    parser.add_argument("--n_jobs", type=int, default=8, help="number of jobs to run")
    parser.add_argument("--no_full", action="store_true",
                    help="skip the model fitted on the full data, which the KTE experiments do not need")
    parser.add_argument("--overwrite", action="store_true",
                    help="refit and overwrite cached propensities for the requested seeds")
    args = parser.parse_args()
    if args.within_halves and not args.no_full:
        parser.error("--within_halves needs --no_full: the convergence experiments, which use the full model, do not use it")
    if args.effects is None and has_effect(DGPS[args.DGP]):
        parser.error(f"--effects is required for DGP {args.DGP}")
    if args.effects is not None:
        if not has_effect(DGPS[args.DGP]):
            parser.error(f"--effects: DGP {args.DGP} has no effect size")
        for effect in args.effects:
            try:
                DGPS[args.DGP](2, effect=effect)     #fail now rather than after hours of fitting
            except ValueError as e:
                parser.error(f"--effects {effect:g}: {e}")
    return args
    
def main():
    jax.config.update('jax_enable_x64', True)
    args = parse_args()
    n_list = args.n_list
    seeds = range(args.n_seeds)
    dims_list = args.dims
    u_scale_list = args.u_scales
    DGP = DGPS[args.DGP]
    DGP_list = [DGP] if args.effects is None else [DGP_variant(DGP, effect=e) for e in args.effects]

    path_list=[]
    for DGP in DGP_list:
        for n in n_list:
            for dim in dims_list:
                for u_scale in u_scale_list:
                    path_list.append(save_propensities(DGP, n, seeds, 
                                                       dim=dim, u_scale=u_scale,
                                                       x_method=args.x_method, mx_method=args.mx_method,
                                                       a_x_rate=args.a_x_rate, a_mx_rate=args.a_mx_rate, 
                                                       overwrite=args.overwrite, n_jobs=args.n_jobs,
                                                       n_folds=args.n_folds, within_halves=args.within_halves,
                                                       full=not args.no_full)
                                    )
    return path_list


if __name__ == "__main__":
    main()
