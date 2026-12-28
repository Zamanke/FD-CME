import jax
import jax.numpy as jnp

from DGPs import DGP_univariate, DGP_high_dim_X, DGP_high_dim_M, DGP_high_dim_MX, DGP_high_dim_Y, DGP_binary, DGP_mean, DGP_variant
from utils import Array,Scalar
from KRR_utils import learn_hyperparams
from embeddings import MMD, MMD_pi, MMD_os, MoG_MMD, MoG_MMD_pi, MoG_MMD_os, one_step_weights_KRR, plugin_weights_KRR
from cache_propensities import load_propensities, save_propensities
import pandas as pd
import json
import os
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
              means, variances, probs, Y_truth):
    """data: {'A','M','X','Y': (2n, d), 'p_ax','p_amx': (2, n, 2), 'p_full': (2n, 2)} for one seed."""
    
    A, M, X, Y = data["A"], data["M"], data["X"], data["Y"]

    #train and test indices
    tr, te = slice(0, n), slice(n, 2 * n)

    #clip the propensities
    p_ax, p_amx = _clip(data["p_ax"], clip), _clip(data["p_amx"], clip)
    one_step_kw = dict(kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m, lambda_m=lambda_os[0], lambda_y=lambda_os[1], a0=a0)

    # fold 1: nuisances fitted on tr, evaluated on te
    dr_1, EIF_1 = _one_step_weights(A[tr], M[tr], X[tr], A[te], M[te], X[te],
                                   p_ax[0], p_amx[0], **one_step_kw)
    if crossfit:
        # fold 2: nuisances fitted on te, evaluated on tr
        dr_2, EIF_2 = _one_step_weights(A[te], M[te], X[te], A[tr], M[tr], X[tr],
                                       p_ax[1], p_amx[1], **one_step_kw)
        w_te, w_tr = 0.5 * (dr_1 + EIF_2), 0.5 * (EIF_1 + dr_2)
    else:
        w_te, w_tr = dr_1, EIF_1

    plugin = _plugin_weights(A, M, X, _clip(data["p_full"], clip), kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m,
                            lambda_m=lambda_pi[0], lambda_y=lambda_pi[1], a0=a0)

    if analytic:
        div_dr = jnp.sqrt(_mog_mmd_os(Y[tr], Y[te], w_te, w_tr, means, variances, probs))
        div_pi = jnp.sqrt(_mog_mmd_pi(Y, plugin, means, variances, probs))
    else:
        div_dr = jnp.sqrt(_mmd_os(Y[te], Y[tr], Y_truth, w_tr, w_te))
        div_pi = jnp.sqrt(_mmd_pi(Y, Y_truth, plugin))
    return {"dr": div_dr, "pi": div_pi}

def run_convergence_sweep(DGP, n_list, seeds, *, params, dim=1, treatment=1, u_scale=0.,
                          x_method="reggbm", mx_method="reggbm",
                          y_rate=1, m_rate=1, min_n=None, a_x_rate=1, a_mx_rate=1,
                          analytic=False, true_data=None, crossfit=True,
                          clip_propensities=1e-5,
                          cache_root="propensities", n_jobs=-1, checkpoint=None):
    """Run every (n, seed) and return one result row for each.

    checkpoint: make the job preemptible, to run on low-priority queues
    """

    if analytic and DGP.__name__ not in ("DGP_binary", "DGP_univariate") and _mean_shift_effect(DGP) is None:
        raise Exception("Analytic ground truth only works for binary, univariate or mean-shift DGP.")

    if min_n is None:
        min_n = min(n_list)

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
        settings = {s: {"n": n, "seed": s, "DGP": DGP.__name__, "dim": dim,
                        "subsample": None, "a0": treatment, "u_scale": u_scale,
                        "x_method": x_method, "mx_method": mx_method,
                        "tabular_m": False, "tabular_y": False,
                        "y_rate": y_rate, "m_rate": m_rate, "min_n": min_n,
                        "a_x_rate": a_x_rate, "a_mx_rate": a_mx_rate,
                        "analytic": analytic, "crossfit": crossfit,
                        "clip_propensities": clip_propensities} for s in seeds}
        done = {}
        if checkpoint is not None:
            #dictionary with row if the seed has been done and None if it hasn't
            done = {s: checkpoint.get(settings[s]) for s in seeds}

            #only include seeds that have been done (no None's)
            done = {s: row for s, row in done.items() if row is not None}

        #seeds to do are ones that are not done
        todo = [s for s in seeds if s not in done]

        if todo:
            #Generate data on the CPU even when a GPU is available: the propensity cache compares
            #exact bytes, and a GPU can round differently, which would trigger a full refit.
            with jax.default_device(jax.devices("cpu")[0]):
                #will calculate and save propensities if they are not already cached, to guarantee they can be loaded
                save_propensities(DGP, n, todo, root=cache_root, n_jobs=n_jobs, **cache_kw)

            #load existing propensities
            props = load_propensities(DGP, n, todo, root=cache_root, **cache_kw)

        for i, s in enumerate(todo):
            with jax.default_device(jax.devices("cpu")[0]):
                #same draws as the cache
                data = DGP(2 * n, seed=s, dim=dim, u_scale=u_scale)   
                
            #move to the default device (the GPU if there is one)
            xs = {k: jax.device_put(d, jax.devices()[0]) for k, d in zip("AMXY", data)}
            
            #put in the propensities as well
            xs.update(p_ax=props["a_x"][i], p_amx=props["a_mx"][i], p_full=props["a_x_full"][i])

            #get a dictionary with the MMDs
            out = _single_loop(xs, n=n, a0=treatment, kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m,
                               lambda_os=(_scaled_lambda(lambda_m, n, m_rate, min_n),
                                          _scaled_lambda(lambda_y, n, y_rate, min_n)),
                               lambda_pi=(_scaled_lambda(lambda_m, 2*n, m_rate, 2*min_n),
                                          _scaled_lambda(lambda_y, 2*n, y_rate, 2*min_n)),
                               clip=clip_propensities, crossfit=crossfit, analytic=analytic,
                               means=means, variances=variances, probs=probs, Y_truth=Y_truth)

            #make a row of the dictionary with all settings and results
            row = {"dr": float(out["dr"]), "pi": float(out["pi"]), **settings[s],
                   "device": jax.devices()[0].platform}
            
            if checkpoint is not None:
                #write the row to the checkpoint file and add it to the dictionary in checkpoints class
                checkpoint.add(row)

            #add the row to the done dictionary
            done[s] = row
        print(f"n={n}: {len(todo)} seeds computed, {len(seeds) - len(todo)} from checkpoint", flush=True)

        #this will be converted to a dataframe and saved
        rows.extend(done[s] for s in seeds)
    return rows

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
    parser.add_argument("--DGP", type=str, help="Data Generating Process (binary, univariate or mean)")
    parser.add_argument("--effect", type=float, default=None,
                        help="mean shift for --DGP mean, cached as DGP_variant(DGP_mean, effect=...); omit for the default effect")
    parser.add_argument("--n_list", type=int, nargs="+", default=[500,1000,2000,4000], help="sample sizes n")
    parser.add_argument("--n_seeds", type=int, default=200, help="number of seeds to run")
    parser.add_argument("--dim", type=int, default=1, help="dimensionality of DGP to run")
    parser.add_argument("--u_scales", type=float, nargs="+", default=[0.], help="u_scales of DGP to run")
    parser.add_argument("--x_method", type=str, default='reggbm', help="propensity estimation method for p(a|x)")
    parser.add_argument("--mx_method", type=str, default='reggbm', help="propensity estimation method for p(a|m,x)")
    parser.add_argument("--prop_rates", type=float, nargs="+", default=[1], help="use n^(prop_rate) data points to fit propensities")
    parser.add_argument("--KRR_rates", type=float, nargs="+", default=[1], 
                        help="decay the kernel ridge regression regulariser as n^(-KRR_rate)")
    parser.add_argument("--exp", type=int, 
                        help="experiment to run for each u_scale: 1 for y_rate and m_rate, 2 for y_rate and a_x_rate, 3 for a_mx_rate and a_x_rate, and 4 for a_mx_rate, a_x_rate, and m_rate")
    parser.add_argument("--kw", type=str, default="test", help="filename keyword")
    parser.add_argument("--n_jobs", type=int, default=8, help="number of jobs to run")
    return parser.parse_args()

def main():
    jax.config.update('jax_enable_x64', True)
    args = parse_args()
    n_list = sorted(args.n_list)
    seeds = range(args.n_seeds)
    dim = args.dim
    u_scale_list = args.u_scales

    if args.DGP == 'univariate':
        DGP=DGP_univariate
    elif args.DGP == 'binary':
        DGP=DGP_binary
    elif args.DGP == 'mean':
        DGP=DGP_mean if args.effect is None else DGP_variant(DGP_mean, effect=args.effect)
    else:
        raise ValueError("DGP must be 'univariate', 'binary' or 'mean'")
    if args.effect is not None and args.DGP != 'mean':
        raise ValueError("--effect only applies to --DGP mean")

    rows=[]
    exp = args.exp
    path=_path("results", DGP, dim=dim, exp=exp, kw=args.kw)
    
    #start the checkpoint
    checkpoint = Checkpoint(path.with_suffix(".ckpt.jsonl"))
    if exp == 1:
        for u in u_scale_list:
            #learn or read the hyperparameters from the checkpoint
            params=checkpoint.get_params(DGP, dim, u)
            for lam in args.KRR_rates:
                res = run_convergence_sweep(DGP, n_list, seeds, params=params, dim=dim, u_scale=u,
                          x_method=args.x_method, mx_method=args.mx_method,
                          y_rate=lam, m_rate=lam, min_n=n_list[0],
                          analytic=True, n_jobs=args.n_jobs, checkpoint=checkpoint)
                rows.extend(res)
                
    elif exp == 2:
        if len(args.KRR_rates) != len(args.prop_rates):
            raise Exception("Experiment 2 requires KRR_rates and prop_rates to have the same length")
        for u in u_scale_list:
            #learn or read the hyperparameters from the checkpoint
            params=checkpoint.get_params(DGP, dim, u)
            for j in range(len(args.KRR_rates)):
                
                res = run_convergence_sweep(DGP, n_list, seeds, params=params, dim=dim, u_scale=u,
                          x_method=args.x_method, mx_method=args.mx_method,
                          y_rate=args.KRR_rates[j], a_x_rate=args.prop_rates[j], min_n=n_list[0],
                          analytic=True, n_jobs=args.n_jobs, checkpoint=checkpoint)
                rows.extend(res)

    elif exp == 3:
        for u in u_scale_list:
            #learn or read the hyperparameters from the checkpoint
            params=checkpoint.get_params(DGP, dim, u)
            for lam in args.prop_rates:
                res = run_convergence_sweep(DGP, n_list, seeds, params=params, dim=dim, u_scale=u,
                          x_method=args.x_method, mx_method=args.mx_method,
                          a_x_rate=lam, a_mx_rate=lam, min_n=n_list[0],
                          analytic=True, n_jobs=args.n_jobs, checkpoint=checkpoint)
                rows.extend(res)
        
    elif exp == 4:
        if len(args.KRR_rates) != len(args.prop_rates):
            raise Exception("Experiment 4 requires KRR_rates and prop_rates to have the same length")
        for u in u_scale_list:
            #learn or read the hyperparameters from the checkpoint
            params=checkpoint.get_params(DGP, dim, u)
            for j in range(len(args.KRR_rates)):
                
                res = run_convergence_sweep(DGP, n_list, seeds, params=params, dim=dim, u_scale=u,
                          x_method=args.x_method, mx_method=args.mx_method,
                          m_rate=args.KRR_rates[j], a_x_rate=args.prop_rates[j], a_mx_rate=args.prop_rates[j], min_n=n_list[0],
                          analytic=True, n_jobs=args.n_jobs, checkpoint=checkpoint)
                rows.extend(res)
    else:
        raise ValueError("Experiments must be a number between 1 and 4")
        
    meta = {"seeds": list(seeds), "n_vals": n_list,
                "DGP": DGP.__name__, "dim": dim, "u_scales": u_scale_list,
                "x_method": args.x_method, "mx_method":args.mx_method, "kind": args.exp}

    df = pd.DataFrame(rows)
    _save(path, df, meta)
    checkpoint.delete()

if __name__=="__main__":
    main()