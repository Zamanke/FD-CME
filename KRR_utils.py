import jax
import jax.numpy as jnp
from jax import vmap,random
import numpy as np
from kernels import MATMUL_MIN_DIM, gaussian_kernel, squared_distances
from utils import Array, Scalar
from jax.scipy.optimize import minimize

def _subsample(X: Array, max_points: int) -> Array:
    """a fixed random subsample of max_points rows if X has more than that (None: always use every row)"""
    if max_points is not None and X.shape[0] > max_points:
        X = X[jax.random.permutation(jax.random.key(0), X.shape[0])[:max_points]]
    return X

def ard_median_heuristic(X:Array, max_points:int = 2000) -> Array:
    """per-dimension median heuristic, scaled so that it matches the isotropic median heuristic: they are equal if every column
    has the same scale, so the kernel does not become narrower as the number of columns grows.
    Uses a fixed random subsample of max_points rows if X has more than that (None: always use every row)"""
    X = _subsample(X, max_points)

    def differences(x,y):
        return jnp.square(x-y)

    D2 = vmap(vmap(differences, (None, 0)), (0, None))(X, X)

    ards_ls = vmap(med_from_array, in_axes=-1)(D2)

    iso_ls = iso_median_heuristic(X)+1e-12
    ards_norm = jnp.linalg.norm(ards_ls)+1e-12

    # sqrt(d), so that dimensions with equal spread all get the isotropic lengthscale
    lengthscales = (ards_ls+1e-12) * iso_ls * jnp.sqrt(X.shape[1]) / ards_norm
    return lengthscales
    

def iso_median_heuristic(X:Array, max_points:int = None) -> Scalar:
    """isotropic median heuristic (i.e., median of overall pairwise distances, not per-dimension).
    Uses a fixed random subsample of max_points rows if X has more than that (None: always use every row)"""
    X = _subsample(X, max_points)
    if X.shape[1] >= MATMUL_MIN_DIM:
        return med_from_array(squared_distances(X, X))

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
    return gaussian_kernel(sigma).make_distance_matrix(X, Y)

def init_lengthscales(Z: Array) -> Array:
    """ARD median heuristic initial lengthscales from every row of Z, where very small values get replaced by 1."""
    med = ard_median_heuristic(Z, max_points=None)
    return jnp.where(med > 1e-8, med, 1.)

def init_iso_lengthscales(*variables: Array) -> Array:
    """Isotropic median heuristic of each variable (n, d_i), one lengthscale per variable; very small values get replaced by 1."""
    med = jnp.stack([iso_median_heuristic(Z) for Z in variables])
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
    Same lambda convention as embeddings.py (no factor n). Differentiable in (lam, sigma)."""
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

def select_lambda_cv(Z: Array, K_out: Array, sigma: Array,
                     tr_idx: list, va_idx: list,
                     grid: Array = jnp.logspace(-3, 2, 51)):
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
               grid: Array = jnp.logspace(-3, 2, 51), maxiter: int = 200,
               tune_sigma: bool = True, clip: int = 100, verbose: bool = False,
               groups: Array = None):
    """Tune (lambda, ARD lengthscales on Z) for KRR into the RKHS of K_out by
    K-fold CV risk.
    Steps:
    1. lambda by exact grid search at the median-heuristic lengthscales
    2. joint BFGS on (log lambda, log sigma), reparametrised through a sigmoid
       so the iterate can never leave
       [grid_min, grid_max] x [sigma0/clip, clip*sigma0]
    3. the BFGS result is kept only if it beats the starting point in CV loss
    4. lambda re-searched on the grid at the final lengthscales,
       keeping whichever of the BFGS / grid lambda has lower CV loss
    
    The box guards against flat directions of the CV loss.
    The same folds are used throughout.
    groups is used for lengthscales shared by several columns of Z. groups array gives the index in sigma0 of the lengthscale of each column.
        The returned sigma is then like sigma0. None for one lengthscale per column."""
    tr_idx, va_idx = make_folds(Z.shape[0], nfolds, rng_key)
    per_column = lambda sigma: sigma if groups is None else sigma[groups]
    lam0, loss0 = select_lambda_cv(Z, K_out, per_column(sigma0), tr_idx, va_idx, grid)
    if not tune_sigma:
        return lam0, sigma0, loss0

    theta0 = jnp.concatenate([jnp.log(lam0), jnp.log(sigma0)])
    lo = jnp.concatenate([jnp.log(grid[:1]), jnp.log(sigma0) - jnp.log(clip)])
    hi = jnp.concatenate([jnp.log(grid[-1:]), jnp.log(sigma0) + jnp.log(clip)])

    # smooth bijection R^d -> (lo, hi)
    def to_theta(u):
        return lo + (hi - lo) * jax.nn.sigmoid(u)

    def from_theta(theta):
        p = jnp.clip((theta - lo) / (hi - lo), 1e-6, 1. - 1e-6)
        return jnp.log(p) - jnp.log1p(-p)

    def obj(u):
        theta = to_theta(u)
        return cv_loss(Z, K_out, jnp.exp(theta[0]), per_column(jnp.exp(theta[1:])), tr_idx, va_idx)

    u0 = from_theta(theta0)
    res = minimize(obj, u0, method='BFGS', options={'maxiter': maxiter})
    u = jnp.where(jnp.all(jnp.isfinite(res.x)), res.x, u0)
    loss_u, loss_u0 = obj(u), obj(u0)
    
    # never return something worse than the starting point
    theta = jnp.where(loss_u < loss_u0, to_theta(u), theta0)
    sigma = jnp.exp(theta[1:])

    lam_bfgs = jnp.exp(theta[:1])
    loss_bfgs = cv_loss(Z, K_out, lam_bfgs[0], per_column(sigma), tr_idx, va_idx)
    lam_grid, loss_grid = select_lambda_cv(Z, K_out, per_column(sigma), tr_idx, va_idx, grid)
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
                      verbose: bool = False,
                      grid: Array = jnp.logspace(-3, 2, 51),
                      isotropic: bool = False):
    """Learn kernel lengthscales and ridge penalties by nfolds-fold CV.

    Outcome regression  Y | A,M,X : (lambda_y, sigma_A, sigma_M, sigma_X), loss in
        the RKHS of a median-heuristic kernel on Y.
    Mediator CME        M | A,X   : (lambda_m, sigma_A_m, sigma_X_m), loss in the
        RKHS of k_M(sigma_M). sigma_M is not tuned here, as it was tuned in the outcome regression
    grid: candidate values of both ridge penalties. The bounds of the grid become the box bounds in the BFGS optimisation
    isotropic: one lengthscale for each of A, M and X instead of one for each of their columns, and the isotropic
        median heuristic for Y. Needed for images: there are too many columns to tune, and the ARD
        median heuristic needs an array of size n x n x (number of columns).
    Returns (lambda_m, lambda_y, sigma_A, sigma_M, sigma_X, sigma_A_m, sigma_X_m), where the sigmas have shape (1,) if
        isotropic and (number of columns,) otherwise.
    """
    d_a, d_m = A.shape[1], M.shape[1]
    
    if subsample and Y.shape[0] > subsamples:
        key = rng_key if rng_key is not None else jax.random.key(0)
        idx = jax.random.permutation(key, Y.shape[0])[:subsamples]
        A, M, X, Y = A[idx], M[idx], X[idx], Y[idx]

    # outcome regression
    AMX = jnp.concatenate((A, M, X), axis=1)
    if isotropic:
        d_a, d_m = 1, 1 #numbers of lengthscales from here on
        groups_AMX = np.repeat(np.arange(3), [A.shape[1], M.shape[1], X.shape[1]])
        groups_AX = np.repeat(np.arange(2), [A.shape[1], X.shape[1]])
        sigma_Y = iso_median_heuristic(Y)
    else:
        groups_AMX = groups_AX = None
        sigma_Y = ard_median_heuristic(Y, max_points=None)
    Y_kernel = gaussian_kernel(sigma_Y)
    K_Y = Y_kernel.make_distance_matrix(Y, Y)
    sigma0 = init_iso_lengthscales(A, M, X) if isotropic else init_lengthscales(AMX)
    lambda_y, s_AMX, _ = fit_krr_cv(AMX, K_Y, sigma0, groups=groups_AMX,
                                    nfolds=nfolds, rng_key=rng_key, grid=grid,
                                    maxiter=step_num, verbose=verbose)
    sigma_A = s_AMX[:d_a]
    sigma_M = s_AMX[d_a:d_a + d_m]
    sigma_X = s_AMX[d_a + d_m:]

    # mediator CME, output kernel fixed to g's k_M
    AX = jnp.concatenate((A, X), axis=1)
    K_M = gaussian_kernel(sigma_M).make_distance_matrix(M, M)

    if separate_cme_lengthscales:
        sigma0 = init_iso_lengthscales(A, X) if isotropic else init_lengthscales(AX)
    else:
        sigma0 = jnp.concatenate((sigma_A, sigma_X))
    lambda_m, s_AX, _ = fit_krr_cv(AX, K_M, sigma0, groups=groups_AX,
                                   nfolds=nfolds, rng_key=rng_key, grid=grid,
                                   maxiter=step_num,
                                   tune_sigma=separate_cme_lengthscales,
                                   verbose=verbose)
    sigma_A_m, sigma_X_m = s_AX[:d_a], s_AX[d_a:]

    return lambda_m, lambda_y, sigma_A, sigma_M, sigma_X, sigma_A_m, sigma_X_m