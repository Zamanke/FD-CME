import jax
import jax.numpy as jnp
import numpy as np

from DGPs import DGP_univariate, DGP_high_dim_X, DGP_high_dim_M, DGP_high_dim_MX, DGP_high_dim_Y, DGP_binary
from utils import Array,Scalar
from KRR_utils import learn_hyperparams
from embeddings import MMD, MMD_pi, MMD_os, MoG_MMD, MoG_MMD_pi, MoG_MMD_os, one_step_weights_KRR, plugin_weights_KRR
from cache_propensities import load_propensities, save_propensities
import pandas as pd
import json
import os
from pathlib import Path
import argparse
from kernels import gaussian_kernel
from functools import partial

def analytic_DGP_quantities(DGP_name, u_scale):
    if DGP_name == 'DGP_binary':
        means = jnp.array([0.,1.,2.])
        variances = (u_scale**2+1)*jnp.ones((3,))
        p2 = 0.5/(1+jnp.exp(2))
        probs = jnp.array([0.25, 0.75-p2, p2])

    elif DGP_name == 'DGP_univariate':
        means = jnp.array([3.,])
        variances = (u_scale**2+6)*jnp.ones([1,])
        probs = jnp.ones([1,])

    return means, variances, probs

def _clip(p, c):
    #clip propensities to be in range (c, 1-c)
    return jnp.clip(p, c, 1 - c)

def _scaled_lambda(lam, n_tr, rate, min_n):
    return (n_tr / min_n) ** (1 - rate) * lam

def _single_loop(data, *, n, a0, kA, kM, kX, kA_m, kX_m, lambda_os, lambda_pi, clip, crossfit, analytic,
              means, variances, probs, Y_truth):
    """data: {'A','M','X','Y': (2n, d), 'p_ax','p_amx': (2, n, 2), 'p_full': (2n, 2)} for one seed."""
    
    A, M, X, Y = data["A"], data["M"], data["X"], data["Y"]
    tr, te = slice(0, n), slice(n, 2 * n)
    p_ax, p_amx = _clip(data["p_ax"], clip), _clip(data["p_amx"], clip)
    one_step_kw = dict(kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m, lambda_m=lambda_os[0], lambda_y=lambda_os[1], a0=a0)

    # fold 1: nuisances fitted on tr, evaluated on te
    dr_1, EIF_1 = one_step_weights_KRR(A[tr], M[tr], X[tr], A[te], M[te], X[te],
                                   p_ax[0], p_amx[0], **one_step_kw)
    if crossfit:
        # fold 2: nuisances fitted on te, evaluated on tr
        dr_2, EIF_2 = one_step_weights_KRR(A[te], M[te], X[te], A[tr], M[tr], X[tr],
                                       p_ax[1], p_amx[1], **one_step_kw)
        w_te, w_tr = 0.5 * (dr_1 + EIF_2), 0.5 * (EIF_1 + dr_2)
    else:
        w_te, w_tr = dr_1, EIF_1

    plugin = plugin_weights_KRR(A, M, X, _clip(data["p_full"], clip), kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m,
                            lambda_m=lambda_pi[0], lambda_y=lambda_pi[1], a0=a0)

    if analytic:
        div_dr = jnp.sqrt(MoG_MMD_os(Y[tr], Y[te], w_te, w_tr, means, variances, probs))
        div_pi = jnp.sqrt(MoG_MMD_pi(Y, plugin, means, variances, probs))
    else:
        div_dr = jnp.sqrt(MMD_os(Y[te], Y[tr], Y_truth, w_tr, w_te))
        div_pi = jnp.sqrt(MMD_pi(Y, Y_truth, plugin))
    return {"dr": div_dr, "pi": div_pi}

def run_convergence_sweep(DGP, n_list, seeds, *, params, dim=1, treatment=1, u_scale=0.,
                          x_method="reggbm", mx_method="reggbm",
                          y_rate=1, m_rate=1, min_n=250, a_x_rate=1, a_mx_rate=1,
                          analytic=False, true_data=None, crossfit=True,
                          clip_propensities=1e-5, batch_size=None,
                          cache_root="propensities", n_jobs=-1):

    if analytic and DGP.__name__ not in ("DGP_binary", "DGP_univariate"):
        raise Exception("Analytic ground truth only works for binary or univariate DGP.")

    seeds = [int(s) for s in seeds]
    lambda_m, lambda_y, sigma_A, sigma_M, sigma_X, sigma_A_m, sigma_X_m = params
    kA, kM, kX, kA_m, kX_m = gaussian_kernel(sigma_A), gaussian_kernel(sigma_M), gaussian_kernel(sigma_X), gaussian_kernel(sigma_A_m), gaussian_kernel(sigma_X_m)

    if analytic:
        means, variances, probs = analytic_DGP_quantities(DGP.__name__, u_scale)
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
        save_propensities(DGP, n, seeds, root=cache_root, n_jobs=n_jobs, **cache_kw)
        props = load_propensities(DGP, n, seeds, root=cache_root, **cache_kw)

        data = [DGP(2 * n, seed=s, dim=dim, u_scale=u_scale) for s in seeds]   # same draws as the cache
        xs = {"A": jnp.stack([d[0] for d in data]),
              "M": jnp.stack([d[1] for d in data]),
              "X": jnp.stack([d[2] for d in data]),
              "Y": jnp.stack([d[3] for d in data]),
              "p_ax": props["a_x"], "p_amx": props["a_mx"], "p_full": props["a_x_full"]}

        f = partial(_single_loop, n=n, a0=treatment, kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m,
                    lambda_os=(_scaled_lambda(lambda_m, n, m_rate, min_n),
                             _scaled_lambda(lambda_y, n, y_rate, min_n)),
                    lambda_pi=(_scaled_lambda(lambda_m, 2 * n, m_rate, min_n),
                            _scaled_lambda(lambda_y, 2 * n, y_rate, min_n)),
                    clip=clip_propensities, crossfit=crossfit, analytic=analytic,
                    means=means, variances=variances, probs=probs, Y_truth=Y_truth)
        out = jax.jit(lambda xs: jax.lax.map(f, xs, batch_size=batch_size))(xs)
        out = jax.tree.map(np.asarray, out)

        platform = jax.devices()[0].platform
        for i, s in enumerate(seeds):
            rows.append({"dr": float(out["dr"][i]), "pi": float(out["pi"][i]),
                         "n": n, "seed": s, "DGP": DGP.__name__, "dim": dim,
                         "subsample": None, "a0": treatment, "u_scale": u_scale,
                         "x_method": x_method, "mx_method": mx_method,
                         "tabular_m": False, "tabular_y": False,
                         "y_rate": y_rate, "m_rate": m_rate, "min_n": min_n,
                         "a_x_rate": a_x_rate, "a_mx_rate": a_mx_rate,
                         "analytic": analytic, "device": platform, "crossfit": crossfit,
                         "means": means.to_list(), "variances": variances.to_list(), "probs": probs.to_list(),
                         "clip_propensities": clip_propensities})
    return rows

def _dir_name(root,DGP,dim):
    #path for directories in which we will store results as pandas dataframe
    return Path(root) / f"{DGP.__name__}_d{dim}"

def _save(path, df, meta):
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
    d = _dir_name(root, DGP, dim)
    return d / f"e{exp}_{kw}.pkl"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--DGP", type=str, help="Data Generating Process (binary or univariate)")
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
    n_list = args.n_list
    seeds = range(args.n_seeds)
    dim = args.dim
    u_scale_list = args.u_scales

    if args.DGP == 'univariate':
        DGP=DGP_univariate
    elif args.DGP == 'binary':
        DGP=DGP_binary
    else:
        raise ValueError("DGP must be 'univariate' or 'binary'")

    rows=[]
    exp = args.exp
    if exp == 1:
        for u in u_scale_list:
            A,M,X,Y=DGP(3000, seed=1002, dim=dim,gt=False,u_scale=u)
            params=learn_hyperparams(A,M,X,Y,subsample=False,verbose=False,separate_cme_lengthscales=True)
            for lam in args.KRR_rates:
                res = run_convergence_sweep(DGP, n_list, seeds, params=params, dim=dim, u_scale=u,
                          x_method=args.x_method, mx_method=args.mx_method,
                          y_rate=lam, m_rate=lam, min_n=n_list[0],
                          analytic=True, n_jobs=args.n_jobs)
                rows.append(res)
                
    elif exp == 2:
        if len(args.KRR_rates) != len(args.prop_rates):
            raise Exception("Experiment 2 requires KRR_rates and prop_rates to have the same length")
        for u in u_scale_list:
            A,M,X,Y=DGP(3000, seed=1002, dim=dim,gt=False,u_scale=u)
            params=learn_hyperparams(A,M,X,Y,subsample=False,verbose=False,separate_cme_lengthscales=True)
            for j in range(len(args.KRR_rates)):
                
                res = run_convergence_sweep(DGP, n_list, seeds, params=params, dim=dim, u_scale=u,
                          x_method=args.x_method, mx_method=args.mx_method,
                          y_rate=args.KRR_rates[j], a_x_rate=args.prop_rates[j], min_n=n_list[0],
                          analytic=True, n_jobs=args.n_jobs)
                rows.append(res)

    elif exp == 3:
        for u in u_scale_list:
            A,M,X,Y=DGP(3000, seed=1002, dim=dim,gt=False,u_scale=u)
            params=learn_hyperparams(A,M,X,Y,subsample=False,verbose=False,separate_cme_lengthscales=True)
            for lam in args.prop_rates:
                res = run_convergence_sweep(DGP, n_list, seeds, params=params, dim=dim, u_scale=u,
                          x_method=args.x_method, mx_method=args.mx_method,
                          a_x_rate=lam, a_mx_rate=lam, min_n=n_list[0],
                          analytic=True, n_jobs=args.n_jobs)
                rows.append(res)
        
    elif exp == 4:
        if len(args.KRR_rates) != len(args.prop_rates):
            raise Exception("Experiment 4 requires KRR_rates and prop_rates to have the same length")
        for u in u_scale_list:
            A,M,X,Y=DGP(3000, seed=1002, dim=dim,gt=False,u_scale=u)
            params=learn_hyperparams(A,M,X,Y,subsample=False,verbose=False,separate_cme_lengthscales=True)
            for j in range(len(args.KRR_rates)):
                
                res = run_convergence_sweep(DGP, n_list, seeds, params=params, dim=dim, u_scale=u,
                          x_method=args.x_method, mx_method=args.mx_method,
                          m_rate=args.KRR_rates[j], a_x_rate=args.prop_rates[j], a_mx_rate=args.prop_rates[j], min_n=n_list[0],
                          analytic=True, n_jobs=args.n_jobs)
                rows.extend(res)
    else:
        raise ValueError("Experiments must be a number between 1 and 4")
        
    meta = {"seeds": list(seeds), "n_vals": n_list,
                "DGP": DGP.__name__, "dim": dim, "u_scales": u_scale_list,
                "x_method": args.x_method, "mx_method":args.mx_method, "kind": args.exp}

    root="results"
    path=_path(root, DGP, dim=dim, exp=exp, kw=args.kw)
    df = pd.DataFrame(rows)
    _save(path, df, meta)

if __name__=="__main__":
    main()
    

    