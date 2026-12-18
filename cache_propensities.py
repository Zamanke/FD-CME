import hashlib
import json
import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import sklearn

import propensities
from propensities import estimate_propensity
import argparse
from joblib import Parallel, delayed
from DGPs import DGP_univariate, DGP_binary

def _prop_dir_name(root,DGP,n,dim,u_scale):
    #path for directories in which we will store propensity fitting results
    return Path(root) / f"{DGP.__name__}_u{float(u_scale):g}_d{dim}" / f"n{n}"

def _prop_paths(root, DGP, n, *, dim, u_scale, x_method, mx_method, a_x_rate, a_mx_rate):
    """Cache file names for propensity fitting results.
    
    Returns dictionary with key -> (path, method, n_fit, kind, use_m).

    'cf' means crossfit, 'full' means learn and predict on the same data, and 'use_m' is whether the model's features include M (features (X, M)) or not (features X)
    """
    d = _prop_dir_name(root, DGP, n, dim, u_scale)
    n_ax = round(n ** a_x_rate)
    n_amx = round(n ** a_mx_rate)
    n_ax_full = round((2 * n) ** a_x_rate)
    return {
        "a_x":      (d / f"a_x_cf__{x_method}__fit{n_ax}.npy",x_method,n_ax,"cf",False),
        "a_mx":     (d / f"a_mx_cf__{mx_method}__fit{n_amx}.npy",mx_method,n_amx,"cf",True),
        "a_x_full": (d / f"a_x_full__{x_method}__fit{n_ax_full}.npy",x_method,n_ax_full, "full", False),
    }
    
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


def _is_cached(path, seeds, checksums, fit_version):
    """True if the file exists, was fitted by the current code, and covers every seed
    with data identical to what the DGP produces now."""
    if not (path.exists() and _meta_path(path).exists()):
        return False
    meta = json.loads(_meta_path(path).read_text())
    if meta.get("fit_version") != fit_version:
        return False
    stored = meta["checksums"]                      # {str(seed): checksum}
    return all(stored.get(str(s)) == checksums[s] for s in seeds)

def _atomic_save(path, arr, meta):
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)
    tmp_meta = path.with_suffix(".tmp.json")
    tmp_meta.write_text(json.dumps(meta, indent=1))
    os.replace(tmp_meta, _meta_path(path))

def _fit_predict(A, F, F_eval, n_fit, method, n_jobs=1):
    return estimate_propensity(A[:n_fit], F[:n_fit], method=method, jobs=n_jobs).predict_proba(F_eval)

def _generate(DGP, n, seeds, dim, u_scale):
    """Generate Numpy array data from JAX DGP"""
    data = {}
    for s in seeds:
        A, M, X, _ = DGP(2 * n, seed=s, dim=dim, u_scale=u_scale)
        data[s] = (np.asarray(A), np.asarray(M), np.asarray(X))
    return data

def _fit_seed(A, M, X, n, jobs):
    """Fit every model for a particular seed.

    jobs: {key: (method, n_fit, kind, use_m)}
    """
    tr, te = slice(0, n), slice(n, 2 * n)
    res = {}
    for key, (method, n_fit, kind, use_m) in jobs.items():
        F = np.concatenate((X, M), axis=1) if use_m else X 
        if kind == "full":
            res[key] = _fit_predict(A, F, F, n_fit, method)
        else:
            res[key] = np.stack([_fit_predict(A[tr], F[tr], F[te], n_fit, method),
                                 _fit_predict(A[te], F[te], F[tr], n_fit, method)])
    return res

def save_propensities(DGP, n, seeds, *, root="propensities", dim=1, u_scale=0.,
                      x_method="reggbm", mx_method="reggbm",
                      a_x_rate=1., a_mx_rate=1., overwrite=False, n_jobs=-1):
    """Make sure every propensity model is cached and current for `seeds`.

    Only seeds that are missing or stale are fitted; they are merged into the existing
    file, so seeds cached earlier but not requested now are kept. overwrite=True refits
    the requested seeds (other cached seeds are still kept).

    Fits run in parallel over seeds (n_jobs worker processes, -1 = all cores), with
    sklearn's own parallelism off inside each fit. Data generation, checksums and
    file writes stay in this process.
    """
    seeds = [int(s) for s in seeds]
    fit_version = _fit_version()

    #key -> (path, method, n_fit, kind, use_m)
    paths = _prop_paths(root, DGP, n, dim=dim, u_scale=u_scale, x_method=x_method,
                        mx_method=mx_method, a_x_rate=a_x_rate, a_mx_rate=a_mx_rate)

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

    #seed -> {key: (method, n_fit, kind, use_m)}: only the models that seed needs
    seed_jobs = {s: {k: paths[k][1:] for k in todo if s in todo[k]} for s in seeds}
    seed_jobs = {s: j for s, j in seed_jobs.items() if j}
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_seed)(*data[s], n, j) for s, j in seed_jobs.items())
    fitted = dict(zip(seed_jobs, results))

    _prop_dir_name(root, DGP, n, dim, u_scale).mkdir(parents=True, exist_ok=True)
    for key, fit_seeds in todo.items():
        path, method, n_fit, kind, use_m = paths[key]
        rows = dict(existing[key])
        for s in fit_seeds:
            rows[s] = (fitted[s][key], checksums[use_m][s])
        all_seeds = sorted(rows)
        meta = {"seeds": all_seeds,
                "checksums": {str(s): rows[s][1] for s in all_seeds},
                "inputs": "A,X,M" if use_m else "A,X",
                "fit_version": fit_version,
                "DGP": DGP.__name__, "n": n, "dim": dim, "u_scale": u_scale,
                "method": method, "n_fit": n_fit, "kind": kind}
        _atomic_save(path, np.stack([rows[s][0] for s in all_seeds]), meta)
    return paths
    
def load_propensities(DGP, n:int, seeds:list, *, root="propensities", dim=1, u_scale=0.,
                      x_method="logistic", mx_method="logistic",
                      a_x_rate=1., a_mx_rate=1.):
    """Load cached propensities as JAX arrays, rows ordered as `seeds`.
    For S=len(seeds), returns {'a_x': (S, 2, n, 2), 'a_mx': (S, 2, n, 2), 'a_x_full': (S, 2n, 2)}.
    Enable jax_enable_x64 first, or jnp.asarray downcasts to float32.
    """
    seeds = [int(s) for s in seeds]
    paths = _prop_paths(root, DGP, n, dim=dim, u_scale=u_scale, x_method=x_method,
                        mx_method=mx_method, a_x_rate=a_x_rate, a_mx_rate=a_mx_rate)
    out = {}
    for key, (path, *_) in paths.items():
        meta = json.loads(_meta_path(path).read_text())
        pos = {s: i for i, s in enumerate(meta["seeds"])}
        missing = [s for s in seeds if s not in pos]
        if missing:
            raise KeyError(f"{path.name}: seeds {missing} not cached; run save_propensities first")
        idx = np.array([pos[s] for s in seeds])
        out[key] = jnp.asarray(np.load(path, mmap_mode="r")[idx])   # reads only the requested rows
    return out
    
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--DGP", type=str, help="Data Generating Process (binary or univariate)")
    parser.add_argument("--n_list", type=int, nargs="+", default=[500,1000,2000,4000], help="sample sizes n")
    parser.add_argument("--n_seeds", type=int, default=200, help="number of seeds to run")
    parser.add_argument("--dims", type=int, nargs="+", default=[1], help="dimensionalities of DGP to run")
    parser.add_argument("--u_scales", type=float, nargs="+", default=[0.], help="u_scales of DGP to run")
    parser.add_argument("--x_method", type=str, default='reggbm', help="propensity estimation method for p(a|x)")
    parser.add_argument("--mx_method", type=str, default='reggbm', help="propensity estimation method for p(a|m,x)")
    parser.add_argument("--a_x_rate", type=float, default=1, help="use n^(a_x_rate) data points to fit p(a|x)")
    parser.add_argument("--a_mx_rate", type=float, default=1, help="use n^(a_mx_rate) data points to fit p(a|m,x)")
    parser.add_argument("--n_jobs", type=int, default=8, help="number of jobs to run")
    parser.add_argument("--overwrite", type=bool, default=False, help="overwrite existing cached files")
    return parser.parse_args()
    
def main():
    args = parse_args()
    n_list = args.n_list
    seeds = range(args.n_seeds)
    dims_list = args.dims
    u_scale_list = args.u_scales
    if args.DGP == 'univariate':
        DGP=DGP_univariate
    elif args.DGP == 'binary':
        DGP=DGP_binary
    else:
        raise InvalidDGP("DGP must be 'univariate' or 'binary'")

    path_list=[]
    for n in n_list:
        for dim in dims_list:
            for u_scale in u_scale_list:
                path_list.append(save_propensities(DGP, n, seeds, 
                                                   dim=dim, u_scale=u_scale,
                                                   x_method=args.x_method, mx_method=args.mx_method,
                                                   a_x_rate=args.a_x_rate, a_mx_rate=args.a_mx_rate, 
                                                   overwrite=args.overwrite, n_jobs=args.n_jobs)
                                )
    return path_list


if __name__ == "__main__":
    main()
