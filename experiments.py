import jax
import jax.numpy as jnp
import numpy as np

from DGPs import DGP_univariate, DGP_high_dim_X, DGP_high_dim_M, DGP_high_dim_MX, DGP_high_dim_Y, DGP_binary

from utils import Array,Scalar
from KRR_utils import learn_hyperparams
from embeddings import compute_EIF_a0, compute_plugin_a0, MMD, MMD_pi, MMD_os, MoG_MMD, MoG_MMD_pi, MoG_MMD_os, one_step_weights_KRR, plugin_weights_KRR
from cache_propensities import load_propensities
import pandas as pd
import json
import os
from pathlib import Path
import argparse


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

def run_convergence_experiment(DGP,
                               n:int,
                               seed:int=0,
                               dim:int=1,
                               true_data:Array=None,
                               params=None,
                               subsample:bool=True,
                               treatment:int=1,
                               u_scale:float=0,
                               x_method:str='logistic',
                               mx_method:str='logistic',
                               m:bool=False,
                               y:bool=False,
                               y_rate:Scalar=1,
                               m_rate:Scalar=1,
                               min_n=250,
                               a_x_rate:Scalar=1,
                               a_mx_rate:Scalar=1,
                               analytic:bool=False, 
                               return_dict=True,
                               crossfit=True,
                               clip_propensities=0):
    """For a given data generating process, run the plugin and doubly-robust estimators and 
    compute the MMD between them and the ground truth distribution. If no ground truth is given,
    it will be generated. Variable 'm' is passed to 'explicit_m' in the estimating functions, and 
    'y' is passed to 'explicit_y'.
    Available propensity score estimation techniques are tabular ('table'), logistic regresion
    ('logistic'), gradient-boosted machine ('reggbm'), histogram gradient-boosted machine 
    ('histgbm'), or random forest ('forest')."""
    
    A,M,X,Y = DGP(2*n,seed=seed,dim=dim,u_scale=u_scale)
    A_tr=A[:n,:]
    A_te=A[n:,:]
    M_tr=M[:n,:]
    M_te=M[n:,:]
    X_tr=X[:n,:]
    X_te=X[n:,:]
    Y_tr=Y[:n,:]
    Y_te=Y[n:,:]

    if analytic and not ((DGP.__name__ == 'DGP_binary') or (DGP.__name__ == 'DGP_univariate')):
        raise Exception("Analytic ground truth only works for binary or univariate DGP.")

    if not analytic:
        means,variances,probs=(None,None,None)
        if true_data is None:
            #print('Generating ground truth data')
            A_truth,M_truth,X_truth,Y_truth = DGP(10000,seed=101,dim=dim,gt=True,a0=treatment)
        else:
            A_truth,M_truth,X_truth,Y_truth=true_data
    else:
        means,variances,probs=analytic_DGP_quantities(DGP.__name__,u_scale)

    if params is None:
        #print('Learning hyperparameters')
        params=learn_hyperparams(A_tr,M_tr,X_tr,Y_tr,subsample=subsample)

    if not crossfit:
        dr,EIF = compute_EIF_a0(A_tr,M_tr,X_tr,Y_tr,A_te,M_te,X_te,Y_te,
                            a0=treatment,a_x_method=x_method,a_mx_method=mx_method,
                            params=params,tabular_m=m, tabular_y=y,y_rate=y_rate,m_rate=m_rate,
                            min_n=min_n,a_x_rate=a_x_rate,a_mx_rate=a_mx_rate,clip_propensities=clip_propensities)
    

        plugin = compute_plugin_a0(A,M,X,Y,
                               a0=treatment,a_x_method=x_method,
                               params=params,tabular_m=m, tabular_y=y,y_rate=y_rate,m_rate=m_rate,
                            min_n=min_n,a_x_rate=a_x_rate,clip_propensities=clip_propensities)
        if analytic:
            div_dr = jnp.sqrt(MoG_MMD_os(Y_tr,Y_te,dr,EIF,means,variances,probs))
            div_pi = jnp.sqrt(MoG_MMD_pi(Y,plugin,means,variances,probs))
        else:
            div_dr = jnp.sqrt(MMD_os(Y_te,Y_tr,Y_truth,EIF,dr))
            div_pi = jnp.sqrt(MMD_pi(Y,Y_truth,plugin))

    else:
        dr_1,EIF_1 = compute_EIF_a0(A_tr,M_tr,X_tr,Y_tr,A_te,M_te,X_te,Y_te,
                            a0=treatment,a_x_method=x_method,a_mx_method=mx_method,
                            params=params,tabular_m=m, tabular_y=y,y_rate=y_rate,m_rate=m_rate,
                            min_n=min_n,a_x_rate=a_x_rate,a_mx_rate=a_mx_rate,clip_propensities=clip_propensities)
        dr_2,EIF_2 = compute_EIF_a0(A_te,M_te,X_te,Y_te,A_tr,M_tr,X_tr,Y_tr,
                            a0=treatment,a_x_method=x_method,a_mx_method=mx_method,
                            params=params,tabular_m=m, tabular_y=y,y_rate=y_rate,m_rate=m_rate,
                            min_n=min_n,a_x_rate=a_x_rate,a_mx_rate=a_mx_rate,clip_propensities=clip_propensities)
    
        plugin = compute_plugin_a0(A,M,X,Y,
                               a0=treatment,a_x_method=x_method,
                               params=params,tabular_m=m, tabular_y=y,y_rate=y_rate,m_rate=m_rate,
                            min_n=min_n,a_x_rate=a_x_rate,clip_propensities=clip_propensities)
        if analytic:
            div_dr = jnp.sqrt(MoG_MMD_os(Y_tr,Y_te,0.5*(dr_1+EIF_2),0.5*(dr_2+EIF_1),means,variances,probs))
            div_pi = jnp.sqrt(MoG_MMD_pi(Y,plugin,means,variances,probs))
        else:
            div_dr = jnp.sqrt(MMD_os(Y_te,Y_tr,Y_truth,0.5*(EIF_1+dr_2),0.5*(dr_1+EIF_2)))
            div_pi = jnp.sqrt(MMD_pi(Y,Y_truth,plugin))

    if return_dict:
        result_dict={'dr':div_dr,
                 'pi':div_pi,
                 'n':n,
                 'seed':seed,
                 'DGP':DGP.__name__,
                 'dim':dim,
                 'subsample':subsample,
                 'a0':treatment,
                 'u_scale':u_scale,
                 'x_method':x_method,
                 'mx_method':mx_method,
                 'tabular_m':m,
                 'tabular_y':y,
                 'y_rate':y_rate,
                 'm_rate':m_rate,
                 'min_n':min_n,
                 'a_x_rate':a_x_rate,
                 'a_mx_rate':a_mx_rate,
                 'analytic':analytic,
                 'device':div_dr.device.platform,
                 'crossfit':crossfit,
                 'means':means,
                 'variances':variances,
                 'probs':probs,
                 'clip_propensities':clip_propensities}
        return result_dict
    else:
        return div_dr,div_pi

def _clip(p, c):
    #clip propensities to be in range (c, 1-c)
    return jnp.clip(p, c, 1 - c)

def _scaled_lambda(lam, n_tr, rate, min_n):
    return (n_tr / min_n) ** (1 - rate) * lam

def _single_loop(data, *, n, a0, kA, kM, kX, lambda_os, lambda_pi, clip, crossfit, analytic,
              means, variances, probs, Y_truth):
    """data: {'A','M','X','Y': (2n, d), 'p_ax','p_amx': (2, n, 2), 'p_full': (2n, 2)} for one seed."""
    
    A, M, X, Y = data["A"], data["M"], data["X"], data["Y"]
    tr, te = slice(0, n), slice(n, 2 * n)
    p_ax, p_amx = _clip(data["p_ax"], clip), _clip(data["p_amx"], clip)
    one_step_kw = dict(kA=kA, kM=kM, kX=kX, lambda_m=lambda_os[0], lambda_y=lambda_os[1], a0=a0)

    # fold 0: nuisances fitted on tr, evaluated on te
    dr_1, EIF_1 = one_step_weights_KRR(A[tr], M[tr], X[tr], A[te], M[te], X[te],
                                   p_ax[0], p_amx[0], **one_step_kw)
    if crossfit:
        # fold 1: fitted on te, evaluated on tr
        dr_2, EIF_2 = one_step_weights_KRR(A[te], M[te], X[te], A[tr], M[tr], X[tr],
                                       p_ax[1], p_amx[1], **one_step_kw)
        w_te, w_tr = 0.5 * (dr_1 + EIF_2), 0.5 * (EIF_1 + dr_2)
    else:
        w_te, w_tr = dr_1, EIF_1

    plugin = plugin_weights_KRR(A, M, X, _clip(data["p_full"], clip), kA=kA, kM=kM, kX=kX,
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
    lambda_m, lambda_y, sigma_A, sigma_M, sigma_X = params
    kA, kM, kX = gaussian_kernel(sigma_A), gaussian_kernel(sigma_M), gaussian_kernel(sigma_X)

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
        #save_propensities(DGP, n, seeds, root=cache_root, n_jobs=n_jobs, **cache_kw)
        props = load_propensities(DGP, n, seeds, root=cache_root, **cache_kw)

        data = [DGP(2 * n, seed=s, dim=dim, u_scale=u_scale) for s in seeds]   # same draws as the cache
        xs = {"A": jnp.stack([d[0] for d in data]),
              "M": jnp.stack([d[1] for d in data]),
              "X": jnp.stack([d[2] for d in data]),
              "Y": jnp.stack([d[3] for d in data]),
              "p_ax": props["a_x"], "p_amx": props["a_mx"], "p_full": props["a_x_full"]}

        f = partial(_single_loop, n=n, a0=treatment, kA=kA, kM=kM, kX=kX,
                    lambda_os=(_scaled_lambda(lambda_m, n, m_rate, min_n),
                             _scaled_lambda(lambda_y, n, y_rate, min_n)),
                    lambda_pi=(_scaled_lambda(lambda_m, 2 * n, m_rate, min_n),
                            _scaled_lambda(lambda_y, 2 * n, y_rate, min_n)),
                    clip=clip_propensities, crossfit=crossfit, analytic=analytic,
                    means=means, variances=variances, probs=probs, Y_truth=Y_truth)
        out = jax.jit(lambda xs: jax.lax.map(f, xs, batch_size=batch_size))(xs)
        out = jax.tree.map(np.asarray, out)                     # one device-to-host transfer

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
                         "means": means, "variances": variances, "probs": probs,
                         "clip_propensities": clip_propensities})
    return rows

def _dir_name(root,DGP,dim):
    #path for directories in which we will store results as pandas dataframe
    return Path(root) / f"{DGP.__name__}_d{dim}"

def _save(path, df, meta):
    tmp = path.with_suffix(".tmp.pkl")
    pd.save(tmp, df)
    os.replace(tmp, path)
    tmp_meta = path.with_suffix(".tmp.json")
    tmp_meta.write_text(json.dumps(meta, indent=1))
    os.replace(tmp_meta, _meta_path(path))

def _meta_path(path):
    return path.with_suffix(".json")

def _path(root, DGP, *, kw):
    """Cache file names for propensity fitting results.
    
    Returns dictionary with key -> (path, method, n_fit, kind, use_m).

    'cf' means crossfit, 'full' means learn and predict on the same data, and 'use_m' is whether the model's features include M (features (X, M)) or not (features X)
    """
    d = _dir_name(root, DGP, dim)
    return d / f"{kw}.pkl"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--DGP", type=str, help="Data Generating Process (binary or univariate)")
    parser.add_argument("--n_list", type=int, nargs="+", default=[500,1000,2000,4000], help="sample sizes n")
    parser.add_argument("--n_seeds", type=int, default=200, help="number of seeds to run")
    parser.add_argument("--dims", type=int, nargs="+", default=[1], help="dimensionalities of DGP to run")
    parser.add_argument("--u_scales", type=float, nargs="+", default=[0.], help="u_scales of DGP to run")
    parser.add_argument("--x_method", type=str, default='reggbm', help="propensity estimation method for p(a|x)")
    parser.add_argument("--mx_method", type=str, default='reggbm', help="propensity estimation method for p(a|m,x)")
    parser.add_argument("--a_x_rate", type=float, nargs="+", default=[1], help="use n^(a_x_rate) data points to fit p(a|x)")
    parser.add_argument("--a_mx_rate", type=float, nargs="+", default=[1], help="use n^(a_mx_rate) data points to fit p(a|m,x)")
    parser.add_argument("--y_rate", type=float, nargs="+", default=[1], help="decay the kernel ridge regression regulariser as n^(-y_rate)")
    parser.add_argument("--m_rate", type=float, nargs="+", default=[1], help="decay the kernel ridge regression regulariser as n^(-m_rate)")    
    parser.add_argument("--n_jobs", type=int, default=8, help="number of jobs to run")
    return parser.parse_args()

def main():
    jax.config.update('jax_enable_x64', True)
    
    meta = {"seeds": all_seeds,
                "fit_version": fit_version,
                "DGP": DGP.__name__, "n": n, "dim": dim, "u_scale": u_scale,
                "method": method, "n_fit": n_fit, "kind": kind}