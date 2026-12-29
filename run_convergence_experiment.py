import jax
import jax.numpy as jnp

from DGPs import DGP_univariate, DGP_high_dim_X, DGP_high_dim_M, DGP_high_dim_MX, DGP_high_dim_Y, DGP_binary, DGP_mean, DGP_variant
from utils import Array,Scalar
from KRR_utils import learn_hyperparams
from embeddings import MMD, MMD_pi, MMD_os, MoG_MMD, MoG_MMD_pi, MoG_MMD_os, one_step_weights_KRR, plugin_weights_KRR, one_step_weights_nystrom, plugin_weights_nystrom, sample_landmarks
from cache_propensities import DGPS, has_effect, cached_checksums, check_same_data, load_propensities, require_propensities
import pandas as pd
import json
import math
import os
from functools import partial
from pathlib import Path
import argparse
import inspect
from kernels import gaussian_kernel

def _mean_shift_effect(DGP):
    """effect size of DGP_mean or DGP_variant(DGP_mean, effect=...), or None for any other DGP"""
    if DGP is DGP_mean:
        return inspect.signature(DGP_mean).parameters["effect"].default
    if getattr(DGP, "DGP", None) is DGP_mean and set(DGP.fixed) == {"effect"}:
        return DGP.fixed["effect"]
    return None

def analytic_DGP_quantities(DGP_name, u_scale, effect=None, treatment=1):
    """means, variances and probabilities of the Gaussian mixture that Y(treatment) follows.
    effect is the mean shift, for DGP_mean and its variants only (treatment is ignored for the other DGPs)"""
    if DGP_name == 'DGP_binary':
        means = jnp.array([0.,1.,2.])
        variances = (u_scale**2+1)*jnp.ones((3,))
        p2 = 0.5/(1+jnp.exp(2))
        probs = jnp.array([0.25, 0.75-p2, p2])

    elif DGP_name == 'DGP_univariate':
        means = jnp.array([3.,])
        variances = (u_scale**2+6)*jnp.ones([1,])
        probs = jnp.ones([1,])

    elif effect is not None:
        #DGP_mean: Y(a0) = effect*a0 + X + N(0,1) + 0.5*N(0,1), whatever u_scale is
        means = jnp.array([effect*treatment,], dtype=float)
        variances = 2.25*jnp.ones([1,])
        probs = jnp.ones([1,])

    else:
        raise ValueError(f"no analytic ground truth for {DGP_name}")

    return means, variances, probs

#jit compile the settings
_one_step_weights = jax.jit(one_step_weights_KRR)
_plugin_weights = jax.jit(plugin_weights_KRR)
_mog_mmd_os = jax.jit(MoG_MMD_os)
_mog_mmd_pi = jax.jit(MoG_MMD_pi)
_mmd_os = jax.jit(MMD_os)
_mmd_pi = jax.jit(MMD_pi)

class Checkpoint:
    #allows recovery of already calculated seeds and hyperparameters if the job is preempted
    _not_key = ("dr", "pi", "device")

    def __init__(self, path):
        self.path = Path(path)
        self.rows, self.params = {}, {}
        good = 0
        if self.path.exists():
            with open(self.path, "rb") as fh:
                for line in fh:
                    try:
                        if not line.endswith(b"\n"):
                            break
                        rec = json.loads(line)
                    except ValueError:
                        break
                    good += len(line)
                    if "params" in rec:
                        #recover hyperparameters
                        self.params[tuple(rec["params_key"])] = rec["params"]
                    else:
                        #recover rows/seeds that have already been calculated
                        self.rows[self._key(rec["row"])] = rec["row"]
                        
            # drop a line cut short by an interruption, so new lines are not appended to it
            os.truncate(self.path, good)
            print(f"Resuming from {self.path}: {len(self.rows)} results already done", flush=True)

    def _key(self, row):
        #get the key for the results
        return tuple(sorted((k, v) for k, v in row.items() if k not in self._not_key))

    def _append(self, rec):
        #add rec to the end of the checkpoint file
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def get(self, settings):
        #get the entire row (including results) corresponding to settings
        return self.rows.get(self._key(settings))

    def add(self, row):
        self._append({"row": row})
        self.rows[self._key(row)] = row

    def get_params(self, DGP, dim, u_scale):
        #either retrieve or learn hyperparameters for this DGP
        key = (DGP.__name__, dim, u_scale)
        if key not in self.params:
            A, M, X, Y = DGP(3000, seed=1002, dim=dim, gt=False, u_scale=u_scale)
            params = learn_hyperparams(A, M, X, Y, subsample=False, verbose=False, separate_cme_lengthscales=True)
            params = [q.tolist() for q in params]
            self._append({"params_key": key, "params": params})
            self.params[key] = params
        return tuple(jnp.asarray(q) for q in self.params[key])

    def delete(self):
        self.path.unlink(missing_ok=True)

def _clip(p, c):
    #clip propensities to be in range (c, 1-c)
    return jnp.clip(p, c, 1 - c)

def _scaled_lambda(lam, n_tr, rate, min_n):
    return (n_tr / min_n) ** (1 - rate) * lam

def _single_loop(data, *, n, a0, kA, kM, kX, kA_m, kX_m, lambda_os, lambda_pi, clip, crossfit, analytic,
              means, variances, probs, Y_truth, n_landmarks=None, seed=0):
    """data: {'A','M','X','Y': (2n, d), 'p_ax','p_amx': (2, n, 2), 'p_full': (2n, 2)} for one seed.
    n_landmarks: use projected Nystrom regressions with this many landmarks, drawn using seed. None for exact KRR"""
    
    A, M, X, Y = data["A"], data["M"], data["X"], data["Y"]

    #train and test indices
    tr, te = slice(0, n), slice(n, 2 * n)

    #weights for each of the two folds, and for the plug-in on all 2n points
    if n_landmarks is None:
        fold_1 = fold_2 = _one_step_weights
        plugin_weights = _plugin_weights
    else:
        keys = jax.random.split(jax.random.fold_in(jax.random.key(seed), 1), 3)
        fold_1 = partial(one_step_weights_nystrom, landmarks=sample_landmarks(keys[0], n, n_landmarks))
        fold_2 = partial(one_step_weights_nystrom, landmarks=sample_landmarks(keys[1], n, n_landmarks))
        plugin_weights = partial(plugin_weights_nystrom, landmarks=sample_landmarks(keys[2], 2 * n, n_landmarks))

    #clip the propensities
    p_ax, p_amx = _clip(data["p_ax"], clip), _clip(data["p_amx"], clip)
    one_step_kw = dict(kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m, lambda_m=lambda_os[0], lambda_y=lambda_os[1], a0=a0)

    # fold 1: nuisances fitted on tr, evaluated on te
    dr_1, EIF_1 = fold_1(A[tr], M[tr], X[tr], A[te], M[te], X[te],
                         p_ax[0], p_amx[0], **one_step_kw)
    if crossfit:
        # fold 2: nuisances fitted on te, evaluated on tr
        dr_2, EIF_2 = fold_2(A[te], M[te], X[te], A[tr], M[tr], X[tr],
                             p_ax[1], p_amx[1], **one_step_kw)
        w_te, w_tr = 0.5 * (dr_1 + EIF_2), 0.5 * (EIF_1 + dr_2)
    else:
        w_te, w_tr = dr_1, EIF_1

    plugin = plugin_weights(A, M, X, _clip(data["p_full"], clip), kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m,
                            lambda_m=lambda_pi[0], lambda_y=lambda_pi[1], a0=a0)

    if analytic:
        div_dr = jnp.sqrt(_mog_mmd_os(Y[tr], Y[te], w_te, w_tr, means, variances, probs))
        div_pi = jnp.sqrt(_mog_mmd_pi(Y, plugin, means, variances, probs))
    else:
        div_dr = jnp.sqrt(_mmd_os(Y[te], Y[tr], Y_truth, w_tr, w_te))
        div_pi = jnp.sqrt(_mmd_pi(Y, Y_truth, plugin))
    return {"dr": div_dr, "pi": div_pi}

def run_convergence_sweep(DGP, n_list, seeds, *, params, checkpoint, dim=1, treatment=1, u_scale=0.,
                          x_method="reggbm", mx_method="reggbm",
                          y_rate=1, m_rate=1, min_n=None, a_x_rate=1, a_mx_rate=1,
                          analytic=False, true_data=None, crossfit=True,
                          clip_propensities=1e-5,
                          cache_root="propensities",
                          estimators=("KRR",), n_landmarks=None):
    """Run every (n, seed, estimator) and return one result row for each.

    The propensities must have been cached by cache_propensities.py.
    estimators: "KRR" and/or "nystrom"
    n_landmarks: {n: number of landmarks} for nystrom; None for the default of landmark_sizes
    checkpoint: make the job preemptible, to run on low-priority queues
    """

    if analytic and DGP.__name__ not in ("DGP_binary", "DGP_univariate") and _mean_shift_effect(DGP) is None:
        raise Exception("Analytic ground truth only works for binary, univariate or mean-shift DGP.")

    if min_n is None:
        min_n = min(n_list)
    n_landmarks = n_landmarks or landmark_sizes(n_list)

    seeds = [int(s) for s in seeds]

    #hyperparams if given
    lambda_m, lambda_y, sigma_A, sigma_M, sigma_X, sigma_A_m, sigma_X_m = params

    #kernels
    kA, kM, kX, kA_m, kX_m = gaussian_kernel(sigma_A), gaussian_kernel(sigma_M), gaussian_kernel(sigma_X), gaussian_kernel(sigma_A_m), gaussian_kernel(sigma_X_m)

    if analytic:
        means, variances, probs = analytic_DGP_quantities(DGP.__name__, u_scale, _mean_shift_effect(DGP), treatment)
        Y_truth = None
    else:
        means = variances = probs = None
        if true_data is None:
            true_data = DGP(10000, seed=101, dim=dim, gt=True, a0=treatment, u_scale=u_scale)
        Y_truth = true_data[3]

    cache_kw = dict(dim=dim, u_scale=u_scale, x_method=x_method, mx_method=mx_method,
                    a_x_rate=a_x_rate, a_mx_rate=a_mx_rate)
    rows = []
    for n in n_list:
        settings = {(s, e): {"n": n, "seed": s, "DGP": DGP.__name__, "dim": dim,
                        "subsample": None, "a0": treatment, "u_scale": u_scale,
                        "x_method": x_method, "mx_method": mx_method,
                        "tabular_m": False, "tabular_y": False,
                        "y_rate": y_rate, "m_rate": m_rate, "min_n": min_n,
                        "a_x_rate": a_x_rate, "a_mx_rate": a_mx_rate,
                        "analytic": analytic, "crossfit": crossfit,
                        "clip_propensities": clip_propensities,
                        "estimator": e, "n_landmarks": n_landmarks[n] if e == "nystrom" else None}
                    for e in estimators for s in seeds}
        #only include the (seed, estimator) pairs that have been done (no None's)
        done = {key: checkpoint.get(settings[key]) for key in settings}
        done = {key: row for key, row in done.items() if row is not None}

        #seeds to do are ones that are not done for every estimator
        todo = [s for s in seeds if any((s, e) not in done for e in estimators)]

        if todo:
            #load the cached propensities, and the checksums of the data they were fitted on
            props = load_propensities(DGP, n, todo, root=cache_root, **cache_kw)
            cached = cached_checksums(DGP, n, root=cache_root, **cache_kw)

        for i, s in enumerate(todo):
            #Generate data on the CPU even when a GPU is available: the checksums compare
            #exact bytes, and a GPU can round differently
            with jax.default_device(jax.devices("cpu")[0]):
                #same draws as the cache
                data = DGP(2 * n, seed=s, dim=dim, u_scale=u_scale)   
            check_same_data(cached, DGP, n, s, *data[:3])
                
            #move to the default device (the GPU if there is one)
            xs = {k: jax.device_put(d, jax.devices()[0]) for k, d in zip("AMXY", data)}
            
            #put in the propensities as well
            xs.update(p_ax=props["a_x"][i], p_amx=props["a_mx"][i], p_full=props["a_x_full"][i])

            for e in estimators:
                if (s, e) in done:
                    continue
                #get a dictionary with the MMDs
                out = _single_loop(xs, n=n, a0=treatment, kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m,
                                   lambda_os=(_scaled_lambda(lambda_m, n, m_rate, min_n),
                                              _scaled_lambda(lambda_y, n, y_rate, min_n)),
                                   lambda_pi=(_scaled_lambda(lambda_m, 2*n, m_rate, 2*min_n),
                                              _scaled_lambda(lambda_y, 2*n, y_rate, 2*min_n)),
                                   clip=clip_propensities, crossfit=crossfit, analytic=analytic,
                                   means=means, variances=variances, probs=probs, Y_truth=Y_truth,
                                   n_landmarks=settings[s, e]["n_landmarks"], seed=s)

                #make a row of the dictionary with all settings and results
                row = {"dr": float(out["dr"]), "pi": float(out["pi"]), **settings[s, e],
                       "device": jax.devices()[0].platform}
            
                #write the row to the checkpoint file and add it to the dictionary in checkpoints class
                checkpoint.add(row)

                #add the row to the done dictionary
                done[s, e] = row
        print(f"n={n}: {len(todo)} seeds computed, {len(seeds) - len(todo)} from checkpoint", flush=True)

        #this will be converted to a dataframe and saved
        rows.extend(done[key] for key in settings)
    return rows

def rate_settings(exp, KRR_rates, prop_rates):
    """Rates to run for each experiment: the ridge penalties decay as n^(-rate) relative to well-specified ones, and the
    propensities are fitted on n^rate points. Rate 1 is no misspecification."""
    ones = dict(y_rate=1, m_rate=1, a_x_rate=1, a_mx_rate=1)
    if str(exp) == "1":
        return [{**ones, "y_rate": r, "m_rate": r} for r in KRR_rates]
    if str(exp) == "2":
        return [{**ones, "y_rate": r, "a_x_rate": p} for r, p in zip(KRR_rates, prop_rates)]
    if str(exp) == "3":
        return [{**ones, "a_x_rate": p, "a_mx_rate": p} for p in prop_rates]
    if str(exp) == "4":
        return [{**ones, "m_rate": r, "a_x_rate": p, "a_mx_rate": p} for r, p in zip(KRR_rates, prop_rates)]
    return [ones]

def check_rates(parser, exp, KRR_rates, prop_rates):
    """Stop unless exactly the rates that the experiment uses are given"""
    uses_KRR, uses_prop = str(exp) in ("1", "2", "4"), str(exp) in ("2", "3", "4")
    for option, given, used in (("--KRR_rates", KRR_rates, uses_KRR), ("--prop_rates", prop_rates, uses_prop)):
        if given and not used:
            parser.error(f"--exp {exp} does not use {option}")
        if used and not given:
            parser.error(f"--exp {exp} requires {option}")
    if uses_KRR and uses_prop and len(KRR_rates) != len(prop_rates):
        parser.error(f"--exp {exp} requires --KRR_rates and --prop_rates to have the same length")

def landmark_sizes(n_list, sizes=None, c=10):
    """{n: number of landmarks}. sizes has one entry for each n in n_list, or a single one for every n; None gives c*sqrt(n)"""
    if sizes is None:
        return {n: math.ceil(c * math.sqrt(n)) for n in n_list}
    if len(sizes) == 1:
        sizes = sizes * len(n_list)
    if len(sizes) != len(n_list):
        raise ValueError(f"expected 1 or {len(n_list)} landmark sizes, to match --n_list, but got {len(sizes)}")
    if min(sizes) < 1:
        raise ValueError("landmark sizes must be at least 1")
    return dict(zip(n_list, sizes))

def check_landmarks(parser, option, n_list, sizes, nystrom):
    """landmark_sizes, or None without nystrom. Stops if the sizes are not valid"""
    if not nystrom:
        if sizes:
            parser.error(f"{option} is only used by nystrom")
        return None
    try:
        return landmark_sizes(n_list, sizes)
    except ValueError as e:
        parser.error(f"{option}: {e}")

def _dir_name(root,DGP,dim):
    #path for directories in which we will store results as pandas dataframe
    return Path(root) / f"{DGP.__name__}_d{dim}"

def _save(path, df, meta):
    #save dataframe as pickle file and the json. First save to .tmp.pkl and then change the extension.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.pkl")
    df.to_pickle(tmp)
    os.replace(tmp, path)
    tmp_meta = path.with_suffix(".tmp.json")
    tmp_meta.write_text(json.dumps(meta, indent=1))
    os.replace(tmp_meta, _meta_path(path))

def _meta_path(path):
    return path.with_suffix(".json")

def _path(root, DGP, *, dim, exp, kw):
    #path for the .pkl file the dataframe is stored in
    d = _dir_name(root, DGP, dim)
    return d / f"e{exp}_{kw}.pkl"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--DGP", choices=["univariate", "binary", "mean"], required=True, help="Data Generating Process")
    parser.add_argument("--effect", type=float, default=None,
                        help="mean shift, required for --DGP mean; cached as DGP_variant(DGP_mean, effect=...)")
    parser.add_argument("--n_list", type=int, nargs="+", default=[500,1000,2000,4000], help="sample sizes n")
    parser.add_argument("--n_seeds", type=int, default=200, help="number of seeds to run")
    parser.add_argument("--dim", type=int, default=1, help="dimensionality of DGP to run")
    parser.add_argument("--u_scales", type=float, nargs="+", default=[0.], help="u_scales of DGP to run")
    parser.add_argument("--x_method", type=str, default='reggbm', help="propensity estimation method for p(a|x)")
    parser.add_argument("--mx_method", type=str, default='reggbm', help="propensity estimation method for p(a|m,x)")
    parser.add_argument("--prop_rates", type=float, nargs="+",
                        help="for --exp 2, 3, 4, which require it: use n^(prop_rate) data points to fit propensities")
    parser.add_argument("--KRR_rates", type=float, nargs="+",
                        help="for --exp 1, 2, 4, which require it: decay the kernel ridge regression regulariser as n^(-KRR_rate)")
    parser.add_argument("--estimators", nargs="+", choices=["KRR", "nystrom"], default=["KRR"],
                        help="exact kernel ridge regressions, projected Nystrom ones, or both")
    parser.add_argument("--n_landmarks", type=int, nargs="+",
                        help="landmarks for nystrom: one for each of --n_list in the same order, or a single one for every n; default 10*sqrt(n)")
    parser.add_argument("--exp", type=int, choices=[1, 2, 3, 4], required=True,
                        help="experiment to run for each u_scale: 1 for y_rate and m_rate, 2 for y_rate and a_x_rate, 3 for a_mx_rate and a_x_rate, and 4 for a_mx_rate, a_x_rate, and m_rate")
    parser.add_argument("--kw", type=str, default="test", help="filename keyword")
    args = parser.parse_args()

    #find mistakes now rather than after hours of computation
    check_rates(parser, args.exp, args.KRR_rates, args.prop_rates)
    if has_effect(DGPS[args.DGP]) and args.effect is None:
        parser.error(f"--effect is required for {args.DGP}")
    if args.effect is not None and not has_effect(DGPS[args.DGP]):
        parser.error(f"--effect: DGP {args.DGP} has no effect size")
    args.n_landmarks = check_landmarks(parser, "--n_landmarks", args.n_list, args.n_landmarks, "nystrom" in args.estimators)
    args.n_list = sorted(set(args.n_list))
    args.rates = rate_settings(args.exp, args.KRR_rates, args.prop_rates)
    return args

def main():
    jax.config.update('jax_enable_x64', True)
    args = parse_args()
    n_list = args.n_list
    seeds = range(args.n_seeds)
    dim = args.dim
    DGP = DGPS[args.DGP] if args.effect is None else DGP_variant(DGPS[args.DGP], effect=args.effect)

    #stop now if any propensities are not cached
    require_propensities([(args.DGP, args.effect)], n_list, args.n_seeds, args.u_scales,
                         [(r["a_x_rate"], r["a_mx_rate"]) for r in args.rates],
                         x_method=args.x_method, mx_method=args.mx_method, dim=dim)

    rows=[]
    path=_path("results", DGP, dim=dim, exp=args.exp, kw=args.kw)

    #start the checkpoint
    checkpoint = Checkpoint(path.with_suffix(".ckpt.jsonl"))
    for u in args.u_scales:
        #learn or read the hyperparameters from the checkpoint
        params=checkpoint.get_params(DGP, dim, u)
        for rates in args.rates:
            rows.extend(run_convergence_sweep(DGP, n_list, seeds, params=params, dim=dim, u_scale=u,
                                              x_method=args.x_method, mx_method=args.mx_method, min_n=n_list[0],
                                              analytic=True, checkpoint=checkpoint, estimators=args.estimators,
                                              n_landmarks=args.n_landmarks, **rates))

    meta = {"seeds": list(seeds), "n_vals": n_list,
                "DGP": DGP.__name__, "dim": dim, "u_scales": args.u_scales,
                "x_method": args.x_method, "mx_method":args.mx_method, "kind": args.exp,
                "estimators": args.estimators, "n_landmarks": args.n_landmarks}

    df = pd.DataFrame(rows)
    _save(path, df, meta)
    checkpoint.delete()

if __name__=="__main__":
    main()