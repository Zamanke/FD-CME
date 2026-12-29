import jax
import optax
import jax.numpy as jnp
from jax import vmap,grad,random
from flax import struct
import numpy as np
import abc
from kernels import gaussian_kernel,_l2_norm_squared
from utils import Array, Scalar, base_kernel
from jax.scipy.optimize import minimize

def _l2_norm_squared(x: Array) -> Array:
    #helper function for use in kernels
    return jnp.sum(jnp.square(x))

def ard_median_heuristic(X:Array, max_points:int = 2000) -> Array:
    """per-dimension median heuristic, scaled so that it matches the isotropic median heuristic.
    Uses a fixed random subsample of max_points rows if X has more than that (None: always use every row)"""
    if max_points is not None and X.shape[0] > max_points:
        X = X[jax.random.permutation(jax.random.key(0), X.shape[0])[:max_points]]

    def differences(x,y):
        return jnp.square(x-y)

    D2 = vmap(vmap(differences, (None, 0)), (0, None))(X, X)

    ards_ls = vmap(med_from_array, in_axes=-1)(D2)

    iso_ls = iso_median_heuristic(X)+1e-12
    ards_norm = jnp.linalg.norm(ards_ls)+1e-12

    lengthscales = (ards_ls+1e-12) * iso_ls / ards_norm
    return lengthscales
    

def iso_median_heuristic(X:Array) -> Scalar:
    """isotropic median heuristic (i.e., median of overall pairwise distances, not per-dimension)"""
    def differences(x,y):
        return jnp.sum(jnp.square(x-y))

    D2 = vmap(vmap(differences, (None, 0)), (0, None))(X, X)

    return med_from_array(D2)

def med_from_array(D2:Array) -> Scalar:
    """helper function"""
    mask = jnp.tril(jnp.ones(D2.shape, dtype=bool), k=-1)
    median = jnp.nanmedian(jnp.where(mask, D2, jnp.nan))
    return jnp.sqrt(median/2.)

def gaussian_gram(X:Array,Y:Array,sigma:Array) -> Array:
    #Gaussian gram matrix
    def Gaussian(x:Array,y:Array,sigma:Array=sigma):
        return jnp.exp(-0.5 * _l2_norm_squared(jnp.divide((x - y),sigma)))

    return vmap(vmap(Gaussian, (None, 0)), (0, None))(X, Y)

def init_lengthscales(Z: Array) -> Array:
    """ARD median heuristic initial lengthscales from every row of Z, where very small values get replaced by 1."""
    med = ard_median_heuristic(Z, max_points=None)
    return jnp.where(med > 1e-8, med, 1.)

def make_folds(n: int, nfolds: int = 5, rng_key: Array = None):
    """K-fold index lists covering every point exactly once in validation.
    Fold sizes differ by at most one (jnp.array_split of a random permutation),
    so no points are dropped. Returns (tr_idx, va_idx): lists of nfolds 1-D
    index arrays (lists, not stacked arrays, since fold sizes can differ)."""
    nfolds = int(max(2, min(nfolds, n)))
    key = rng_key if rng_key is not None else jax.random.PRNGKey(1001)
    perm = jax.random.permutation(key, n)
    va_idx = jnp.array_split(perm, nfolds)
    tr_idx = [jnp.concatenate([va_idx[j] for j in range(nfolds) if j != k])
              for k in range(nfolds)]
    return tr_idx, va_idx

def cv_loss(Z: Array, K_out: Array, lam: Scalar, sigma: Array,
            tr_idx: list, va_idx: list) -> Scalar:
    """K-fold CV risk of kernel ridge regression of phi_out(y) on z, measured in
    the RKHS of K_out (K_out is the full n x n output Gram matrix), averaged over
    ALL n held-out points (so unequal folds are weighted by their size):
        (1/n) sum_k [ tr K_vv - 2 tr(K_tv^T S) + tr(S^T K_tt S) ],
        S = (K_in,tt + lam I)^{-1} K_in,tv.
    Same per-point loss as KRR.loss; same lambda convention as embeddings.py
    (no factor n). Differentiable in (lam, sigma)."""
    diag_out = jnp.diag(K_out)
    total = 0.
    for t, v in zip(tr_idx, va_idx):        # nfolds is small: unrolled under jit
        K_tt = gaussian_gram(Z[t], Z[t], sigma)
        K_tv = gaussian_gram(Z[t], Z[v], sigma)
        C = jax.scipy.linalg.cho_factor(K_tt + lam * jnp.eye(t.size))
        S = jax.scipy.linalg.cho_solve(C, K_tv)
        Ko_tt = K_out[t][:, t]
        Ko_tv = K_out[t][:, v]
        total += (jnp.sum(diag_out[v]) - 2. * jnp.sum(Ko_tv * S)
                  + jnp.sum((Ko_tt @ S) * S))
    return total / Z.shape[0]

def cv_loss_scan(Z: Array, K_out: Array, lam: Scalar, sigma: Array,
            tr_idx: list, va_idx: list) -> Scalar:
    """K-fold CV risk of kernel ridge regression of phi_out(y) on z, measured in
    the RKHS of K_out (K_out is the full n x n output Gram matrix), averaged over
    ALL n held-out points (so unequal folds are weighted by their size):
        (1/n) sum_k [ tr K_vv - 2 tr(K_tv^T S) + tr(S^T K_tt S) ],
        S = (K_in,tt + lam I)^{-1} K_in,tv.
    Same per-point loss as KRR.loss; same lambda convention as embeddings.py
    (no factor n). Differentiable in (lam, sigma)."""
    diag_out = jnp.diag(K_out)
    total = 0.
    
    def one_step(dummy, i):
        total, zipped, diag_out = dummy
        t,v=zipped[i]
        K_tt = gaussian_gram(Z[t], Z[t], sigma)
        K_tv = gaussian_gram(Z[t], Z[v], sigma)
        C = jax.scipy.linalg.cho_factor(K_tt + lam * jnp.eye(t.size))
        S = jax.scipy.linalg.cho_solve(C, K_tv)
        Ko_tt = K_out[t][:, t]
        Ko_tv = K_out[t][:, v]
        total += (jnp.sum(diag_out[v]) - 2. * jnp.sum(Ko_tv * S)
                  + jnp.sum((Ko_tt @ S) * S))
        dummy=total, zipped, diag_out
        return dummy, total

    init_dummy = (total, [(x,y) for x,y in zip(tr_idx, va_idx)], diag_out)
    _,res = jax.lax.scan(one_step, init_dummy, jnp.arange(len(tr_idx)))
    
    return total / Z.shape[0]

def select_lambda_cv(Z: Array, K_out: Array, sigma: Array,
                     tr_idx: list, va_idx: list,
                     grid: Array = jnp.logspace(-6, 2, 51)):
    """Minimise cv_loss over a log grid of lambda at fixed sigma, then
    refined on a finer grid around the best point."""
    def loss(lam):
        return cv_loss(Z, K_out, lam, sigma, tr_idx, va_idx)

    losses = jax.lax.map(loss, grid)
    i = jnp.argmin(losses)
    lo = jnp.log(grid[jnp.maximum(i - 1, 0)])
    hi = jnp.log(grid[jnp.minimum(i + 1, grid.size - 1)])
    fine = jnp.exp(jnp.linspace(lo, hi, 21))
    fine_losses = jax.lax.map(loss, fine)
    j = jnp.argmin(fine_losses)
    return fine[j] * jnp.ones((1,)), fine_losses[j]


def fit_krr_cv(Z: Array, K_out: Array, sigma0: Array,
               nfolds: int = 5, rng_key: Array = None,
               grid: Array = jnp.logspace(-6, 2, 51), maxiter: int = 200,
               tune_sigma: bool = True, clip: int = 100, verbose: bool = False):
    """Tune (lambda, ARD lengthscales on Z) for KRR into the RKHS of K_out by
    K-fold CV risk.
    1. lambda by exact grid search at the median-heuristic lengthscales;
    2. joint BFGS on (log lambda, log sigma), reparametrised through a sigmoid
       so the iterate can never leave the box
       [grid_min, grid_max] x [sigma0/clip, clip*sigma0];
    3. the BFGS result is kept only if it beats the starting point in CV loss;
    4. safeguard: lambda re-searched on the grid at the final lengthscales,
       keeping whichever of the BFGS / grid lambda has lower CV loss.
    The box guards against flat directions of the CV loss (sigma -> inf makes a
    column irrelevant, sigma -> 0 or lambda -> 0 make the solve ill-conditioned);
    the bounds are a numerical safeguard, not a modelling choice.
    The same folds are used throughout."""
    tr_idx, va_idx = make_folds(Z.shape[0], nfolds, rng_key)
    lam0, loss0 = select_lambda_cv(Z, K_out, sigma0, tr_idx, va_idx, grid)
    if not tune_sigma:
        return lam0, sigma0, loss0

    theta0 = jnp.concatenate([jnp.log(lam0), jnp.log(sigma0)])
    lo = jnp.concatenate([jnp.log(grid[:1]), jnp.log(sigma0) - jnp.log(clip)])
    hi = jnp.concatenate([jnp.log(grid[-1:]), jnp.log(sigma0) + jnp.log(clip)])

    # smooth bijection R^d -> (lo, hi): unlike clipping, it has no flat region,
    # so the gradient never vanishes and the result is always inside the box
    def to_theta(u):
        return lo + (hi - lo) * jax.nn.sigmoid(u)

    def from_theta(theta):
        p = jnp.clip((theta - lo) / (hi - lo), 1e-6, 1. - 1e-6)
        return jnp.log(p) - jnp.log1p(-p)

    def obj(u):
        theta = to_theta(u)
        return cv_loss(Z, K_out, jnp.exp(theta[0]), jnp.exp(theta[1:]), tr_idx, va_idx)

    u0 = from_theta(theta0)
    res = minimize(obj, u0, method='BFGS', options={'maxiter': maxiter})
    u = jnp.where(jnp.all(jnp.isfinite(res.x)), res.x, u0)
    loss_u, loss_u0 = obj(u), obj(u0)
    # never return something worse than the starting point
    # (a NaN loss_u compares False, so it falls back to theta0 too)
    theta = jnp.where(loss_u < loss_u0, to_theta(u), theta0)
    sigma = jnp.exp(theta[1:])

    lam_bfgs = jnp.exp(theta[:1])
    loss_bfgs = cv_loss(Z, K_out, lam_bfgs[0], sigma, tr_idx, va_idx)
    lam_grid, loss_grid = select_lambda_cv(Z, K_out, sigma, tr_idx, va_idx, grid)
    lam, loss = jax.lax.cond(loss_grid < loss_bfgs,
                             lambda: (lam_grid, loss_grid),
                             lambda: (lam_bfgs, loss_bfgs))
    if verbose:
        print(f'{nfolds}-fold CV: init {float(loss0):.4g} -> final {float(loss):.4g}, '
              f'lambda={float(lam[0]):.3g}, BFGS status={int(res.status)}, '
              f'iterations={int(res.nit)}')
    return lam, sigma, loss


def learn_hyperparams(A: Array,
                      M: Array,
                      X: Array,
                      Y: Array,
                      subsample: bool = True,
                      subsamples: int = 1000,
                      nfolds: int = 5,
                      step_num: int = 200,
                      separate_cme_lengthscales: bool = True,
                      rng_key: Array = None,
                      verbose: bool = False):
    """Learn kernel lengthscales and ridge penalties by nfolds-fold CV.

    Outcome regression  Y | A,M,X : (lambda_y, sigma_A, sigma_M, sigma_X), loss in
        the RKHS of a median-heuristic kernel on Y.
    Mediator CME        M | A,X   : (lambda_m, sigma_A_m, sigma_X_m), loss in the
        RKHS of k_M(sigma_M). sigma_M is NOT tuned here: the H_M loss -> 0 as
        sigma_M -> inf, and the CME must live in g's H_M anyway.
    Returns (lambda_m, lambda_y, sigma_A, sigma_M, sigma_X, sigma_A_m, sigma_X_m).
    """
    d_a, d_m = A.shape[1], M.shape[1]
    
    if subsample and Y.shape[0] > subsamples:
        key = rng_key if rng_key is not None else jax.random.key(0)
        idx = jax.random.permutation(key, Y.shape[0])[:subsamples]
        A, M, X, Y = A[idx], M[idx], X[idx], Y[idx]

    # outcome regression
    AMX = jnp.concatenate((A, M, X), axis=1)
    Y_kernel = gaussian_kernel(ard_median_heuristic(Y, max_points=None))
    K_Y = Y_kernel.make_distance_matrix(Y, Y)
    lambda_y, s_AMX, _ = fit_krr_cv(AMX, K_Y, init_lengthscales(AMX),
                                    nfolds=nfolds, rng_key=rng_key,
                                    maxiter=step_num, verbose=verbose)
    sigma_A = s_AMX[:d_a]
    sigma_M = s_AMX[d_a:d_a + d_m]
    sigma_X = s_AMX[d_a + d_m:]

    # mediator CME, output kernel fixed to g's k_M
    AX = jnp.concatenate((A, X), axis=1)
    K_M = gaussian_kernel(sigma_M).make_distance_matrix(M, M)

    if separate_cme_lengthscales:
        sigma0 = init_lengthscales(AX)
    else:
        sigma0 = jnp.concatenate((sigma_A, sigma_X))
    lambda_m, s_AX, _ = fit_krr_cv(AX, K_M, sigma0,
                                   nfolds=nfolds, rng_key=rng_key,
                                   maxiter=step_num,
                                   tune_sigma=separate_cme_lengthscales,
                                   verbose=verbose)
    sigma_A_m, sigma_X_m = s_AX[:d_a], s_AX[d_a:]

    return lambda_m, lambda_y, sigma_A, sigma_M, sigma_X, sigma_A_m, sigma_X_m


class KRR:
    def __init__(self,Y_kernel:base_kernel,jitter:Scalar=1e-6):
        self.Y_kernel = Y_kernel
        self.jitter=jitter

    def __call__(self, x: Array, y: Array, theta: Array) -> Array:
        return jnp.exp(- 0.5*_l2_norm_squared(jnp.divide((x - y),theta)))

    def make_distance_matrix(self, X: Array, Y: Array, theta:Array) -> Array:
        #modified from base_kernel class to include theta
        return vmap(vmap(type(self).__call__, (None, None, 0, None)), (None, 0, None, None))(self, X, Y, theta)

    def linear_weights(self,X_tr:Array, X_te:Array, theta:Array):
        K_Xx=self.make_distance_matrix(X_tr,X_te,theta[1:])
        n = X_tr.shape[0]
        K_XX_reg = self.make_distance_matrix(X_tr,X_tr,theta[1:])+(theta[0]+self.jitter)*jnp.eye(n)
        L=jax.scipy.linalg.cho_factor(K_XX_reg)
        return jax.scipy.linalg.cho_solve(L,K_Xx)
        
        
    def loss(self,X_tr:Array,Y_tr:Array,X_te:Array,Y_te:Array,theta:Array):
        K_Xx=self.make_distance_matrix(X_tr,X_te,theta[1:])
        n = X_tr.shape[0]
        K_XX_reg = self.make_distance_matrix(X_tr,X_tr,theta[1:])+(theta[0]+self.jitter)*jnp.eye(n)
        L=jax.scipy.linalg.cho_factor(K_XX_reg)
        #S = self.linear_weights(X_tr,X_te,theta)
        S=jax.scipy.linalg.cho_solve(L,K_Xx)
        m=X_te.shape[0]

        K_tr_tr = self.Y_kernel.make_distance_matrix(Y_tr,Y_tr)
        K_tr_te = self.Y_kernel.make_distance_matrix(Y_tr,Y_te)
        K_te_te = self.Y_kernel.make_distance_matrix(Y_te,Y_te)

        term_1 = jnp.diag(K_te_te).sum()
        term_2 = jnp.trace(K_tr_te.T@S)
        term_3 = jnp.trace(S.T@K_tr_tr@S)

        return (term_1-2.*term_2+term_3)/m

def subsample_train_fold(X:Array,
                         Y:Array,
                         subsamples:int=1000,
                         rng_key:Array=None):
    """
    Subsample ONLY from the training fold (never from validation).
    """
    n = X.shape[0]
    if subsamples is None or subsamples >= n:
        return X, Y
    if rng_key is None:
        seed = 0
        rng_key = jax.random.PRNGKey(seed)
            
    perm = jax.random.permutation(rng_key,n)[:subsamples]
    return X[perm], Y[perm]

def get_CV_splits(X:Array,
                  Y:Array,
                  nfolds:int=3,
                  rng_key:Array=None):
    """
    Returns list of (train_data, val_data) disjoint folds covering {0,...,n-1}.
    """
    n = X.shape[0]
    nfolds = int(max(1, min(nfolds, n)))

    if rng_key is None:
        seed = 0
        rng_key = jax.random.PRNGKey(seed)
        
    perm = jax.random.permutation(rng_key,n)

    # equal partitions so we can use vmap on resulting datasets
    fold_size = n // nfolds
    folds = []
    start = 0
    for _ in range(nfolds):
        end = start + fold_size
        folds.append(perm[start:end])
        start = end

    splits = []
    for k in range(nfolds):
        val_idx = folds[k]
        train_idx = jnp.concatenate(
            [folds[j] for j in range(nfolds) if j != k], axis=0
        )
        splits.append((train_idx, val_idx))

    X_tr_list=[]
    Y_tr_list=[]
    X_val_list=[]
    Y_val_list=[]
    for train_idx, val_idx in splits:
        X_tr_list.append(X[train_idx])
        Y_tr_list.append(Y[train_idx])
        X_val_list.append(X[val_idx])
        Y_val_list.append(Y[val_idx])

    X_tr = jnp.dstack(X_tr_list)
    Y_tr = jnp.dstack(Y_tr_list)
    X_val = jnp.dstack(X_val_list)
    Y_val = jnp.dstack(Y_val_list)
    return X_tr,Y_tr,X_val,Y_val


def optimise(learner,
             X:Array,
             Y:Array,
             step_num:int = 100,
             nfolds:int = 3,
             step_size:float = 1e-2, 
             subsampling:bool=False,
             subsamples:int=1000,
             rng_key:Array=None,
             verbose=False):
    """
        Gradient-based tuning of functional hyperparameters by K-fold
        kernel-RKHS CV risk.

        - For each epoch, we iterate K folds:
            optionally subsample the training fold,
            fit the functional on the training fold,
            compute RKHS loss on the validation fold using S = linear_weights,
            accumulate mean CV loss,
            backprop once per epoch.
    """
    params = jnp.ones((X.shape[1]+1,))

    optimizer = optax.adam(learning_rate=step_size)
    opt_state = optimizer.init(params)

    if subsampling:
        X,Y=subsample_train_fold(X,Y,subsamples,rng_key)

    X_tr,Y_tr,X_val,Y_val = get_CV_splits(X,Y,nfolds,rng_key)

    @jax.jit
    def loop(dummy, i:Scalar):
        X_tr,Y_tr,X_val,Y_val,theta=dummy
        l=learner.loss(X_tr[:,:,i],Y_tr[:,:,i],X_val[:,:,i],Y_val[:,:,i],jnp.exp(theta))
        return (X_tr,Y_tr,X_val,Y_val,theta),l

    @jax.jit
    def CV_loss(theta:Array,
                X_tr:Array=X_tr,
                Y_tr:Array=Y_tr,
                X_val:Array=X_val,
                Y_val:Array=Y_val):
        dim=X_tr.shape[2]
        _,loss_array=jax.lax.scan(loop, (X_tr,Y_tr,X_val,Y_val,theta), jnp.arange(dim))
        l=jnp.sum(loss_array)
        return l

    @jax.jit
    def one_step(dummy,i: Scalar):
        opt_state, params, step_size = dummy
        optimizer = optax.adam(learning_rate=step_size)

        grads = grad(CV_loss)(params)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        params_next = optax.apply_updates(params, updates)

        dummy_next = (new_opt_state, params_next, step_size)
        return dummy_next, params_next

    dummy=(opt_state, params, step_size)

    _,params_list=jax.lax.scan(one_step,dummy,jnp.arange(step_num))

    if verbose:
        print(CV_loss(params_list[-1]))

    return params_list[-1]
    

def optimise_lambda(learner,
                    X:Array,
                    Y:Array,
                    sigma_X:Array,
                    step_num:int = 100,
                    nfolds:int = 3,
                    step_size:float = 1e-2, 
                    subsampling:bool=False,
                    subsamples:int=1000,
                    rng_key:Array=None,
                    verbose=False):
    """
        Gradient-based tuning of functional hyperparameters by K-fold
        kernel-RKHS CV risk.

        - For each epoch, we iterate K folds:
            optionally subsample the training fold,
            fit the functional on the training fold,
            compute RKHS loss on the validation fold using S = linear_weights,
            accumulate mean CV loss,
            backprop once per epoch.
    """
    params = jnp.ones((1,))

    optimizer = optax.adam(learning_rate=step_size)
    opt_state = optimizer.init(params)

    if subsampling:
        X,Y=subsample_train_fold(X,Y,subsamples,rng_key)

    X_tr,Y_tr,X_val,Y_val = get_CV_splits(X,Y,nfolds,rng_key)
    
    @jax.jit
    def loop(dummy, i:Scalar):
        X_tr,Y_tr,X_val,Y_val,theta=dummy
        l=learner.loss(X_tr[:,:,i],Y_tr[:,:,i],X_val[:,:,i],Y_val[:,:,i],theta)
        return (X_tr,Y_tr,X_val,Y_val,theta),l

    @jax.jit
    def CV_loss(theta:Array,
                sigma_X:Array=sigma_X,
                X_tr:Array=X_tr,
                Y_tr:Array=Y_tr,
                X_val:Array=X_val,
                Y_val:Array=Y_val):
        dim=X_tr.shape[2]
        param=jnp.append(jnp.exp(theta),sigma_X)
        _,loss_array=jax.lax.scan(loop, (X_tr,Y_tr,X_val,Y_val,param), jnp.arange(dim))
        l=jnp.sum(loss_array)
        return l

    @jax.jit
    def one_step(dummy,i: Scalar):
        opt_state, params, step_size = dummy
        optimizer = optax.adam(learning_rate=step_size)

        grads = grad(CV_loss)(params)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        params_next = optax.apply_updates(params, updates)

        dummy_next = (new_opt_state, params_next, step_size)
        return dummy_next, params_next

    dummy=(opt_state, params, step_size)

    _,params_list=jax.lax.scan(one_step,dummy,jnp.arange(step_num))

    if verbose:
        print(CV_loss(params_list[-1]))

    return params_list[-1]

def learn_hyperparams_old(A_tr:Array,
                      M_tr:Array,
                      X_tr:Array,
                      Y_tr:Array,
                      subsample:bool=True,
                      subsamples:int=1000,
                      nfolds:int=3,
                      step_num:int=100,
                      step_size:float=1e-2,
                      verbose=False):
    """automated loop for learning kernel lengthscales and regression regularisation hyperparameters"""
    n_tr=Y_tr.shape[0]
    d_m=M_tr.shape[1]
    d_x=X_tr.shape[1]
    
    AX=jnp.concatenate((A_tr,X_tr),axis=1)
    AMX=jnp.concatenate((A_tr,M_tr,X_tr),axis=1)

    kernel=gaussian_kernel(ard_median_heuristic(Y_tr))
    jax_ridge = KRR(kernel)
    hyperparams=jnp.exp(optimise(jax_ridge,AMX,Y_tr,subsampling=subsample,
                                 nfolds=nfolds,
                                 step_num=step_num,
                                 step_size=step_size,
                                 subsamples=subsamples,verbose=verbose))
    lambda_y=hyperparams[0]*jnp.ones((1,))
    sigma_A=hyperparams[1]*jnp.ones((1,))
    sigma_M=hyperparams[2:2+d_m]*jnp.ones((d_m,))
    sigma_X=hyperparams[2+d_m:]*jnp.ones((d_x,))

    sigma_AX=jnp.concatenate((sigma_A,sigma_X),axis=0)
    sigma_AMX=jnp.concatenate((sigma_A,sigma_M,sigma_X),axis=0)

    A_kernel = gaussian_kernel(sigma_A)
    K_AA=A_kernel.make_distance_matrix(A_tr,A_tr)
    M_kernel = gaussian_kernel(sigma_M)
    K_MM=M_kernel.make_distance_matrix(M_tr,M_tr)
    X_kernel = gaussian_kernel(sigma_X)
    K_XX=X_kernel.make_distance_matrix(X_tr,X_tr)
    
    jax_M_ridge=KRR(M_kernel)
    lambda_m=jnp.exp(optimise_lambda(jax_M_ridge,AX,M_tr,sigma_AX,subsampling=subsample,
                                 nfolds=nfolds,
                                 step_num=step_num,
                                 step_size=step_size,
                                 subsamples=subsamples,verbose=verbose))
    
    return lambda_m,lambda_y,sigma_A,sigma_M,sigma_X


"""Functions below this line are not used in the script
-----------------------------------------------------------------------------------------------------------------"""

def find_best_parameter(X, Y, sigma, reg_grid=[1e1,1e0,1e-1,1e-2,1e-3,1e-4], num_cv=3,Y_sigma=None):
    if Y_sigma is None:
        Y_sigma=ard_median_heuristic(Y)
    kernel=gaussian_kernel(Y_sigma)
    jax_ridge = KRR(kernel)
    lmbda=reg_grid[0]*jnp.ones((1,))
    theta_array=jnp.append(lmbda,sigma)
    for i in range(1,len(reg_grid)):
        l = reg_grid[i]*jnp.ones((1,))
        theta = jnp.append(l,sigma)
        theta_array = jnp.vstack((theta_array,theta))

    best_param=CV_gridsearch(jax_ridge,X,Y,num_cv,theta_array)
    return best_param


def CV_gridsearch(learner,X,Y,nfolds,param_list,subsampling=False,subsamples=1000,rng_key=None):
    #learner must implement learner.loss(X-train,Y-train,X-test,Y-test,params)

    if subsampling:
        X,Y=subsample_train_fold(X,Y,subsamples,rng_key)

    X_tr,Y_tr,X_val,Y_val = get_CV_splits(X,Y,nfolds,rng_key)

    def CV_loss(X_tr,Y_tr,X_val,Y_val,theta):
        loss_array=vmap(learner.loss, (2,2,2,2,None))(X_tr,Y_tr,X_val,Y_val,theta)
        #print(loss_array)
        return loss_array

    def CV_loss_alt(X_tr,Y_tr,X_val,Y_val,theta):
        l = 0
        for i in range(X_tr.shape[2]):
            l+=learner.loss(X_tr[:,:,i],Y_tr[:,:,i],X_val[:,:,i],Y_val[:,:,i],theta)
        return l
    #losses=vmap(CV_loss_alt, (None,None,None,None,0))(X_tr,Y_tr,X_val,Y_val,param_list)
    #print(losses)

    loss_list=[]
    for i in range(param_list.shape[0]):
        #print(CV_loss(X_tr,Y_tr,X_val,Y_val,param_list[i,:]))
        loss_list.append(CV_loss_alt(X_tr,Y_tr,X_val,Y_val,param_list[i,:]))

    losses = jnp.stack(loss_list)
    best_param_index = jnp.argmin(losses)

    best_params = param_list[best_param_index,:]
    
    return best_params