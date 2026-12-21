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

