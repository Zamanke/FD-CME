import jax
import jax.numpy as jnp
import numpy as np
from propensities import estimate_propensity
from kernels import gaussian_kernel
from utils import Array,Scalar
from KRR_utils import ard_median_heuristic,iso_median_heuristic, learn_hyperparams
from jax import vmap
from functools import partial


@jax.jit
def gram(kernel, X, x, rows, cols):
    """Block (rows, cols) of the Gram matrix kernel(X, x)."""
    return kernel.make_distance_matrix(X[rows], x[cols])


def sample_landmarks(rng_key, n, n_landmarks):
    """Uniform draw of min(n_landmarks, n) sorted row indices, without replacement.
    n and n_landmarks must be static under jit."""
    return jnp.sort(jax.random.permutation(rng_key, n)[:min(n_landmarks, n)])


def _retained_whitening(W, jitter):
    """G = V D^{-1/2} on the eigenspace of W with eigenvalues > jitter * max; (m, m).
    Dropped directions are zero columns so the shape is static."""
    evals, evecs = jnp.linalg.eigh(W)
    keep = evals > jitter * jnp.maximum(evals[-1], 0.)
    return jnp.where(keep, evecs / jnp.sqrt(jnp.where(keep, evals, 1.)), 0.)


def _blocked_sum(f, n, block):
    """f(range(n)) for an f that sums over the indices it is given (array or pytree), computed `block` indices at a time."""
    n_full = n // block * block
    total = f(jnp.arange(n_full, n)) #first value is computed on the remainder of the indices
    step = lambda total, idx: (jax.tree.map(jnp.add, total, f(idx)), None)
    return jax.lax.scan(step, total, jnp.arange(n_full).reshape(-1, block))[0]


def _blocked_rows(f, n, block):
    """f(range(n)) for an f that returns one row per index, computed `block` rows at a time."""
    return jax.lax.map(lambda i: f(i[None])[0], jnp.arange(n), batch_size=block)


def n_fit(n, rate):
    """Number of points, out of n, that a regression with this rate is fitted on: the first n^rate, as for the propensities"""
    if not 0 < rate <= 1:
        raise ValueError("rates must be above 0 and at most 1")
    return round(n ** rate)


def _nystrom_nuisances(A, M, X, L, *, kA, kM, kX, kA_m, kX_m, lambda_m, a0, n_y, n_m, jitter, block):
    """Landmark quantities shared by the one-step and plug-in estimators. No (n, m) array is formed.

    returns phi : maps (b,) indices to the (b, m) whitened Nystrom features K_AMX[idx, L] @ G
            S   : (m, m) phi^T phi over the first n_y points, which the regression of phi(Y) is fitted on
            G   : (m, m) whitening of K_AMX[L, L]
            B   : (m, m) such that mu_m(a0, x)[L] = B @ k_X_m(X[L], x), where mu_m is
                  the projected Nystrom estimate of E[k_M(M[L], M) | A=a0, X=x], fitted on the first n_m points
    The landmarks L only set the span that the regressions are projected onto, so they can be any of the n points.
    The projected Nystrom regression weights for landmark right-hand side r are phi (S + lambda_y I)^{-1} G^T r.
    """
    def K_AMX(t):
        return gram(kA, A, A, t, L) * gram(kX, X, X, t, L) * gram(kM, M, M, t, L)
    def K_AX_m(t):
        return gram(kA_m, A, A, t, L) * gram(kX_m, X, X, t, L)

    G, G_m = _retained_whitening(K_AMX(L), jitter), _retained_whitening(K_AX_m(L), jitter)
    phi = lambda t: K_AMX(t) @ G

    def products(t):
        p = phi(t)
        return p.T @ p
    def products_m(t):
        p_m = K_AX_m(t) @ G_m
        return p_m.T @ p_m, gram(kM, M, M, t, L).T @ p_m
        
    #compute matrix multiplication without having to materialise (n x m) matrices
    S = _blocked_sum(products, n_y, block)
    S_m, K_M_phi = _blocked_sum(products_m, n_m, block)
    K_Aa0_m = kA_m.make_distance_matrix(A[L], a0 * jnp.ones((1, A.shape[1]))) # (m, 1)
    B = (K_M_phi @ jnp.linalg.solve(S_m + lambda_m * jnp.eye(L.size), G_m.T)) * K_Aa0_m.T
    return phi, S, G, B


def _pad_rows(w, n):
    """Regression weights on all n points: w on the points the regression was fitted on, which come first, and 0 on the rest."""
    return jnp.zeros((n, w.shape[1]), w.dtype).at[:w.shape[0]].set(w)


def _nystrom_weights(phi, S, G, rhs, ridge, n_y, block):
    """Regression weights (n_y, k) for the landmark right-hand side rhs (m, k)."""
    v = jnp.linalg.solve(S + ridge * jnp.eye(S.shape[0]), G.T @ rhs)
    return _blocked_rows(lambda t: phi(t) @ v, n_y, block)

def one_step_terms_KRR(A_tr, M_tr, X_tr, A_te, M_te, X_te, p_a_x_array, p_a_mx_array, *,
                       kA, kM, kX, kA_m, kX_m, lambda_m, lambda_y, a0, y_rate=1, m_rate=1):
    """One-step estimator terms for one crossfit direction: KRR and propensity models are fitted on tr
    and evaluated on te.
    y_rate, m_rate : the regression of phi(Y) is fitted on the first n_y = n_tr^y_rate points of tr, and the regression of
              phi(M) on the first n_tr^m_rate (static under jit)
    p_a_x_array : (n_te, 2) P(A=0|x), P(A=1|x) at X_te (already clipped)
    p_a_mx_array : (n_te, 2) P(A=0|m,x), P(A=1|m,x) at (X_te, M_te) (already clipped)
    returns : dr (n_te,), the three summands of rhs, each (n_y, n_te), K_reg (n_y, n_y). The summands are kept
              apart so that one_step_weights_KRR can average each one without holding their n x n sum in memory.
    """
    n_tr, d_a = A_tr.shape 
    n_y, n_m = n_fit(n_tr, y_rate), n_fit(n_tr, m_rate)
    A_m, M_m, X_m = A_tr[:n_m], M_tr[:n_m], X_tr[:n_m]      #points that the regression of phi(M) is fitted on
    A_tr, M_tr, X_tr = A_tr[:n_y], M_tr[:n_y], X_tr[:n_y]   #points that the regression of phi(Y) is fitted on

    K_AA = kA.make_distance_matrix(A_tr, A_tr)
    K_MM = kM.make_distance_matrix(M_tr, M_tr)
    K_MM_m = kM.make_distance_matrix(M_tr, M_m)
    K_XX = kX.make_distance_matrix(X_tr, X_tr)
    K_Aa = kA.make_distance_matrix(A_tr, A_te)
    K_Mm = kM.make_distance_matrix(M_tr, M_te)
    K_Xx = kX.make_distance_matrix(X_tr, X_te)

    K_AA_m = kA_m.make_distance_matrix(A_m, A_m)
    K_XX_m = kX_m.make_distance_matrix(X_m, X_m)
    K_Xx_m = kX_m.make_distance_matrix(X_m, X_te)

    #all arrays are (n_y,1)
    K_A1 = kA.make_distance_matrix(A_tr, jnp.ones((1, d_a)))
    K_A0 = kA.make_distance_matrix(A_tr, jnp.zeros((1, d_a)))
    K_Aa0 = kA.make_distance_matrix(A_tr, a0 * jnp.ones((1, d_a)))

    #(n_m,1)
    K_Aa0_m = kA_m.make_distance_matrix(A_m, a0 * jnp.ones((1, d_a)))

    # density ratios and inverse propensities (one_step_ratios)
    #all arrays are (n_te,)
    a = A_te.ravel()
    p_a0_x = a0 * p_a_x_array[:, 1] + (1 - a0) * p_a_x_array[:, 0]
    p_a_x = a * p_a_x_array[:, 1] + (1 - a) * p_a_x_array[:, 0]
    p_a0_mx = a0 * p_a_mx_array[:, 1] + (1 - a0) * p_a_mx_array[:, 0]
    p_a_mx = a * p_a_mx_array[:, 1] + (1 - a) * p_a_mx_array[:, 0]
    dr_array = (p_a0_mx / p_a_mx) * (p_a_x / p_a0_x)
    reciprocal = (a == a0) / p_a0_x
    
    # (n_y,n_te)
    K_Api = jnp.outer(K_A1, p_a_x_array[:, 1]) + jnp.outer(K_A0, p_a_x_array[:, 0])


    K_AA_XX = K_AA * K_XX
    K_AA_XX_m = K_AA_m * K_XX_m
    K_AA_MM_XX = K_AA_XX * K_MM
    mu_m_a0x = K_MM_m @ jnp.linalg.solve(K_AA_XX_m + lambda_m * jnp.eye(n_m), K_Aa0_m * K_Xx_m)
    K_Mm_Xx = K_Xx * K_Mm

    #weights for p(m|a0,x)/p(m|a,x) * E[phi(Y)|M=m,A=a,X=x]
    first = dr_array[None, :] * K_Aa * K_Mm_Xx

    #weights for I[a=a0]/p(a0|x) * ( \int E[phi(Y)|M=m,A=a,X=x] p(da|x) - \iint E[phi(Y)|M=m,A=a,X=x] p(dm|a0,x) p(da|x) )
    second = reciprocal[None, :] * (K_Api * K_Mm_Xx - K_Api * mu_m_a0x * K_Xx)

    #weights for \int E[phi(Y)|M=m,A=a,X=x] p(dm|a0,x)
    third = K_Aa * mu_m_a0x * K_Xx

    return dr_array, (second, third, -first), K_AA_MM_XX + lambda_y * jnp.eye(n_y)

def one_step_weights_KRR(A_tr, M_tr, X_tr, A_te, M_te, X_te, p_a_x_array, p_a_mx_array, **kw):
    """One-step (DR) weights for one crossfit direction: one_step_terms_KRR averaged over te (same arguments).

    returns : density ratio weights on te (n_te, 1), regression weights on tr (n_tr, 1)
    """
    dr_array, rhs_terms, K_reg = one_step_terms_KRR(A_tr, M_tr, X_tr, A_te, M_te, X_te, p_a_x_array, p_a_mx_array, **kw)
    rhs = sum(term.mean(axis=1) for term in rhs_terms)[:, None]
    regression = _pad_rows(jnp.linalg.solve(K_reg, rhs), A_tr.shape[0])
    return (dr_array / A_te.shape[0])[:, None], regression

def plugin_weights_KRR(A, M, X, p_a_x_array, *, kA, kM, kX, kA_m, kX_m, lambda_m, lambda_y, a0, y_rate=1, m_rate=1):
    """Plug-in weights on all points (plugin_KRR).

    p_a_x_array : (n, 2) P(A=0|x), P(A=1|x) at X (already clipped)
    y_rate, m_rate : as in one_step_terms_KRR, with all n points in place of tr
    returns     : (n, 1)
    """
    n, d_a = A.shape
    n_y, n_m = n_fit(n, y_rate), n_fit(n, m_rate)
    X_all = X                                       #the weights average over all n points, whatever the rates are
    A_m, M_m, X_m = A[:n_m], M[:n_m], X[:n_m]       #points that the regression of phi(M) is fitted on
    A, M, X = A[:n_y], M[:n_y], X[:n_y]             #points that the regression of phi(Y) is fitted on

    K_AA = kA.make_distance_matrix(A, A)
    K_MM = kM.make_distance_matrix(M, M)
    K_XX = kX.make_distance_matrix(X, X)
    K_MM_m = kM.make_distance_matrix(M, M_m)
    K_Xx = kX.make_distance_matrix(X, X_all)

    K_AA_m = kA_m.make_distance_matrix(A_m, A_m)
    K_XX_m = kX_m.make_distance_matrix(X_m, X_m)
    K_Xx_m = kX_m.make_distance_matrix(X_m, X_all)
    
    K_A1 = kA.make_distance_matrix(A, jnp.ones((1, d_a)))
    K_A0 = kA.make_distance_matrix(A, jnp.zeros((1, d_a)))
    K_Aa0 = kA.make_distance_matrix(A, a0 * jnp.ones((1, d_a)))
    K_Api = jnp.outer(K_A1, p_a_x_array[:, 1]) + jnp.outer(K_A0, p_a_x_array[:, 0])

    K_Aa0_m = kA_m.make_distance_matrix(A_m, a0 * jnp.ones((1, d_a)))

    K_AA_XX_m = K_AA_m * K_XX_m
    K_AA_MM_XX = K_AA * K_XX * K_MM
    mu_m_a0x = K_MM_m @ jnp.linalg.solve(K_AA_XX_m + lambda_m * jnp.eye(n_m), K_Aa0_m * K_Xx_m)

    #weights for \iiint E[phi(Y)|M=m,A=a,X=x] p(dm|a0,x) p(da|x) p(dx)
    rhs = (K_Api * mu_m_a0x * K_Xx).mean(axis=1)[:, None]
    return _pad_rows(jnp.linalg.solve(K_AA_MM_XX + lambda_y * jnp.eye(n_y), rhs), n)

def one_step_terms_nystrom(A_tr, M_tr, X_tr, A_te, M_te, X_te, p_a_x_array, p_a_mx_array, *,
                           kA, kM, kX, kA_m, kX_m, lambda_m, a0, landmarks, y_rate=1, m_rate=1, block=2048, jitter=1e-8):
    """Projected Nystrom version of one_step_terms_KRR.

    p_a_x_array  : (n_te, 2) P(A=0|x), P(A=1|x) at X_te (already clipped)
    p_a_mx_array : (n_te, 2) P(A=0|m,x), P(A=1|m,x) at (X_te, M_te) (already clipped)
    landmarks    : (m,) indices of sample_landmarks
    y_rate, m_rate : as in one_step_terms_KRR
    returns      : dr (n_te,), rhs_block which maps (b,) te indices to (m, b), and phi, S, G of _nystrom_nuisances.
                   rhs_block is a function.
    """
    L = landmarks
    n_tr, d_a = A_tr.shape
    phi, S, G, B = _nystrom_nuisances(A_tr, M_tr, X_tr, L, kA=kA, kM=kM, kX=kX, kA_m=kA_m,
                                 kX_m=kX_m, lambda_m=lambda_m, a0=a0, n_y=n_fit(n_tr, y_rate), n_m=n_fit(n_tr, m_rate), jitter=jitter, block=block)

    # density ratios and inverse propensities, all (n_te,)
    a = A_te.ravel()
    p_a0_x = a0 * p_a_x_array[:, 1] + (1 - a0) * p_a_x_array[:, 0]
    p_a_x = a * p_a_x_array[:, 1] + (1 - a) * p_a_x_array[:, 0]
    p_a0_mx = a0 * p_a_mx_array[:, 1] + (1 - a0) * p_a_mx_array[:, 0]
    p_a_mx = a * p_a_mx_array[:, 1] + (1 - a) * p_a_mx_array[:, 0]
    dr_array = (p_a0_mx / p_a_mx) * (p_a_x / p_a0_x)
    reciprocal = (a == a0) / p_a0_x

    K_A1 = kA.make_distance_matrix(A_tr[L], jnp.ones((1, d_a)))
    K_A0 = kA.make_distance_matrix(A_tr[L], jnp.zeros((1, d_a)))

    def rhs_block(j):
        K_Aa = gram(kA, A_tr, A_te, L, j)
        K_Mm = gram(kM, M_tr, M_te, L, j)
        K_Xx = gram(kX, X_tr, X_te, L, j)
        K_Api = K_A1 * p_a_x_array[j, 1] + K_A0 * p_a_x_array[j, 0]
        mu_m_a0x = B @ gram(kX_m, X_tr, X_te, L, j)

        #p(m|a0,x)/p(m|a,x) * E[phi(Y)|M=m,A=a,X=x]
        first = dr_array[j] * K_Aa * K_Mm
        #I[a=a0]/p(a0|x) * ( \int E[phi(Y)|m,a,x] p(da|x) - \iint E[phi(Y)|m,a,x] p(dm|a0,x) p(da|x) )
        second = reciprocal[j] * K_Api * (K_Mm - mu_m_a0x)
        #\int E[phi(Y)|M=m,A=a,X=x] p(dm|a0,x)
        third = K_Aa * mu_m_a0x
        return K_Xx * (second + third - first)

    return dr_array, rhs_block, phi, S, G

@partial(jax.jit, static_argnames=("y_rate", "m_rate", "block"))
def one_step_weights_nystrom(A_tr, M_tr, X_tr, A_te, M_te, X_te, p_a_x_array, p_a_mx_array, *,
                             kA, kM, kX, kA_m, kX_m, lambda_m, lambda_y, a0,
                             landmarks, y_rate=1, m_rate=1, block=2048, jitter=1e-8):
    """Projected Nystrom version of one_step_weights_KRR: one_step_terms_nystrom averaged over te.

    p_a_x_array, p_a_mx_array, landmarks, y_rate, m_rate : as in one_step_terms_nystrom
    block        : number of test columns held in memory at once (static)
    returns      : density ratio weights on te (n_te, 1), regression weights on tr (n_tr, 1)
    """
    n_te = A_te.shape[0]
    dr_array, rhs_block, phi, S, G = one_step_terms_nystrom(A_tr, M_tr, X_tr, A_te, M_te, X_te, p_a_x_array, p_a_mx_array,
                                                       kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m, lambda_m=lambda_m,
                                                       a0=a0, landmarks=landmarks, y_rate=y_rate, m_rate=m_rate, block=block, jitter=jitter)
    rhs = _blocked_sum(lambda j: rhs_block(j).sum(axis=1), n_te, block)[:, None] / n_te
    n_tr = A_tr.shape[0]
    regression = _pad_rows(_nystrom_weights(phi, S, G, rhs, lambda_y, n_fit(n_tr, y_rate), block), n_tr)
    return (dr_array / n_te)[:, None], regression

@partial(jax.jit, static_argnames=("y_rate", "m_rate", "block"))
def plugin_weights_nystrom(A, M, X, p_a_x_array, *, kA, kM, kX, kA_m, kX_m, lambda_m, lambda_y, a0,
                           landmarks, y_rate=1, m_rate=1, block=2048, jitter=1e-8):
    """Projected Nystrom version of plugin_weights_KRR.

    p_a_x_array : (n, 2) P(A=0|x), P(A=1|x) at X (already clipped)
    landmarks   : (m,) distinct row indices into the sample (sample_landmarks)
    y_rate, m_rate : as in plugin_weights_KRR
    block       : number of columns held in memory at once (static)
    returns     : (n, 1)
    """
    L = landmarks
    n, d_a = A.shape
    n_y, n_m = n_fit(n, y_rate), n_fit(n, m_rate)
    phi, S, G, B = _nystrom_nuisances(A, M, X, L, kA=kA, kM=kM, kX=kX, kA_m=kA_m,
                                 kX_m=kX_m, lambda_m=lambda_m, a0=a0, n_y=n_y, n_m=n_m, jitter=jitter, block=block)

    K_A1 = kA.make_distance_matrix(A[L], jnp.ones((1, d_a)))
    K_A0 = kA.make_distance_matrix(A[L], jnp.zeros((1, d_a)))

    def rhs_block(j):
        #\iiint E[phi(Y)|M=m,A=a,X=x] p(dm|a0,x) p(da|x) p(dx)
        K_Api = K_A1 * p_a_x_array[j, 1] + K_A0 * p_a_x_array[j, 0]
        mu_m_a0x = B @ gram(kX_m, X, X, L, j)
        return K_Api * mu_m_a0x * gram(kX, X, X, L, j)

    rhs = _blocked_sum(lambda j: rhs_block(j).sum(axis=1), n, block)[:, None] / n
    return _pad_rows(_nystrom_weights(phi, S, G, rhs, lambda_y, n_y, block), n)


@partial(jax.jit, static_argnames=("block",))
def _quadratic_form(kernel, Y, w, block):
    """w^T K(Y, Y) w for weights w (n, 1), holding `block` rows of K in memory at a time (static).
    Used for efficient computation of MMDs without materialising large kernel matrices."""
    w = w.ravel()
    return _blocked_sum(lambda i: w[i] @ (kernel.make_distance_matrix(Y[i], Y) @ w), Y.shape[0], block)

def _uniform_weights(Y):
    return jnp.full((Y.shape[0], 1), 1 / Y.shape[0], Y.dtype)

def MMD(X:Array,
        Y:Array,
        block:int=1024):
    
    #MMD based on samples X and Y from distributions P and Q
    kernel=gaussian_kernel(ard_median_heuristic(Y))
    return _quadratic_form(kernel, jnp.concatenate((X, Y)),
                           jnp.concatenate((_uniform_weights(X), -_uniform_weights(Y))), block)
    
def MMD_pi(Y_tr:Array,
               Y_truth:Array,
               plugin_estimate:Array,
               block:int=1024):
    
    #MMD based on plugin mean embedding for distribution P and sample from distribution Q
    kernel=gaussian_kernel(ard_median_heuristic(Y_tr))
    return _quadratic_form(kernel, jnp.concatenate((Y_tr, Y_truth)),
                           jnp.concatenate((plugin_estimate, -_uniform_weights(Y_truth))), block)
    
def MMD_os(Y_te:Array,
           Y_tr:Array,
           Y_truth:Array,
           EIF_estimate:Array,
           dr:Array,
           block:int=1024):
    
    #MMD based on doubly robust mean embedding for distribution P and sample from distribution Q
    kernel=gaussian_kernel(ard_median_heuristic(Y_tr))
    return _quadratic_form(kernel, jnp.concatenate((Y_tr, Y_te, Y_truth)),
                           jnp.concatenate((EIF_estimate, dr, -_uniform_weights(Y_truth))), block)

def K_P(x,mu,sigma,bandwidth):
    return (1+sigma/bandwidth)**(-1/2)*jnp.exp(-1/2*(x[:,None]-mu)**2/(sigma+bandwidth))

def expression(mu,sigma,xi,phi,bandwidth):
    return ((1+sigma/bandwidth)*(1+phi/(bandwidth+sigma)))**(-1/2)*jnp.exp(-1/2*(mu-xi)**2/(bandwidth+sigma+phi))

def third_term(mu_list,sigma_list,probs,bandwidth):
    arr=vmap(vmap(expression, 
                             (0,0,None,None,None)), 
                        (None,None,0,0,None))(mu_list,sigma_list,mu_list,sigma_list,bandwidth)
    return probs.T@arr@probs

def MoG_MMD(X,means,variances,probs,bandwidth=1,block=1024):
    #MMD based on a sample X and a mixture of Gaussians
    return MoG_MMD_pi(X,_uniform_weights(X),means,variances,probs,bandwidth,block)

def MoG_MMD_pi(Y,plugin_estimate,means,variances,probs,bandwidth=1,block=1024):
    #MMD based on plugin mean embedding for distribution P and a mixture of Gaussians

    if bandwidth is None:
        bandwidth=ard_median_heuristic(Y)

    first_term = _quadratic_form(gaussian_kernel(bandwidth), Y, plugin_estimate, block)
    second_term = 2*(plugin_estimate.T @ (K_P(Y,means,variances,bandwidth**2) @ probs)).mean()
    third = third_term(means,variances,probs,bandwidth**2)
    return first_term - second_term + third

def MoG_MMD_os(Y_tr,Y_te,dr,EIF_estimate,means,variances,probs,bandwidth=1,block=1024):
    #MMD based on doubly robust mean embedding for distribution P and a mixture of Gaussians
    return MoG_MMD_pi(jnp.concatenate((Y_tr,Y_te)),jnp.concatenate((EIF_estimate,dr)),means,variances,probs,bandwidth,block)

def _crossfit_splits(A, M, X, p_a_x, p_a_mx, folds, within_halves, clip):
    """[(tr, te, split)] for each fold: te = the fold, tr = everything else (in the same half if within_halves), split = positional arguments of the
    one_step_* functions, with clipped propensities. 
    
    folds is an array where each element labels which fold that element of A/M/X is in."""
    N = A.shape[0]
    if folds is None:
        if within_halves:
            raise ValueError("within_halves needs folds")
        if N % 2 or not p_a_x.shape == p_a_mx.shape == (2, N // 2, 2):
            raise ValueError("folds=None expects 2n data points and propensities of shape (2, n, 2)")
        folds = np.repeat([0, 1], N // 2)
        # the cache stores [0] = predictions on the second half, [1] = predictions on the first half
        p_a_x, p_a_mx = p_a_x[::-1].reshape(N, 2), p_a_mx[::-1].reshape(N, 2)
    folds = np.asarray(folds)
    labels = np.unique(folds)
    if N % 2 or folds.shape != (N,) or labels.size < 2 or not p_a_x.shape == p_a_mx.shape == (N, 2):
        raise ValueError("expected 2n data points, fold labels (2n,) with at least 2 folds and propensities (2n, 2)")
    p_a_x, p_a_mx = jnp.clip(p_a_x, clip, 1 - clip), jnp.clip(p_a_mx, clip, 1 - clip)
    if within_halves:
        half = np.arange(N) // (N // 2)
        half_of = {k: np.unique(half[folds == k]) for k in labels}
        if any(h.size > 1 for h in half_of.values()) or any(sum(h[0] == j for h in half_of.values()) < 2 for j in (0, 1)):
            raise ValueError("within_halves needs at least 2 folds in each half, and no fold in both")
        splits = [(np.flatnonzero((folds != k) & (half == half_of[k][0])), np.flatnonzero(folds == k)) for k in labels]
    else:
        splits = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in labels]
    return [(tr, te, (A[tr], M[tr], X[tr], A[te], M[te], X[te], p_a_x[te], p_a_mx[te])) for tr, te in splits]

@partial(jax.jit, static_argnames=("y_rate", "m_rate"))
def _one_step_difference_KRR(split, kw, y_rate, m_rate):
    """Uncentred EIF(a0=1) - EIF(a0=0) at each te point: weights on its own phi(Y_te) (n_te,) and on phi(Y_tr) (n_y, n_te),
    for the first n_y points of tr."""
    dr_1, rhs_1, K_reg = one_step_terms_KRR(*split, a0=1, y_rate=y_rate, m_rate=m_rate, **kw)
    dr_0, rhs_0, _ = one_step_terms_KRR(*split, a0=0, y_rate=y_rate, m_rate=m_rate, **kw)     # K_reg does not depend on a0
    return dr_1 - dr_0, jnp.linalg.solve(K_reg, sum(rhs_1) - sum(rhs_0))

def _kw_per_fold(fold_kw, n_splits, **shared):
    """The kernels and ridge penalties of each of the n_splits folds: fold_kw if given, and otherwise shared for all of them"""
    given = [k for k, v in shared.items() if v is not None]
    if fold_kw is None:
        if len(given) < len(shared):
            raise TypeError(f"missing {sorted(set(shared) - set(given))}: give these or fold_kw")
        return [shared] * n_splits
    if given or len(fold_kw) != n_splits or any(set(kw) != set(shared) for kw in fold_kw):
        raise TypeError(f"fold_kw should have {sorted(shared)} for each of the {n_splits} folds, and then these cannot be given as well")
    return list(fold_kw)

def KTE_KRR(A, M, X, Y, p_a_x, p_a_mx, *, kA=None, kM=None, kX=None, kA_m=None, kX_m=None, lambda_m=None, lambda_y=None, fold_kw=None,
            kY=None, clip=1e-5, folds=None, within_halves=False, y_rate=1, m_rate=1):
    """Doubly robust kernel treatment effect statistic with K-fold crossfitting, from precomputed (cached) propensities.

    Cross U-statistic for H0: the counterfactual mean embeddings under a0=1 and a0=0 are equal. 
    psi(Z_i), the uncentred EIF(a0=1) - EIF(a0=0), uses nuisances fitted on all points outside i's fold, or only on those
    in the same half as i if within_halves. 
    Whatever the folds are, the first n points are then compared with the last n points:
        h   = mean_{j>n} psi(Z_j)
        f_i = <psi(Z_i), h>,  i<=n
        T   = sqrt(n) * mean(f) / std(f).
    T -> N(0,1) under H0, provided the nuisance product errors are o_P(n^{-1/2}) and psi is not identically 0.
    <psi, h> estimates a squared norm, so reject for large T: p-value = 1 - Phi(T).

    A, M, X, Y : (2n, d), i.i.d. rows in the order that the propensities were fitted on
    p_a_x, p_a_mx : if folds is None, one seed of load_propensities(...)['a_x'] and ['a_mx'], (2, n, 2). Otherwise (2n, 2)
                 out-of-fold P(A=0|.), P(A=1|.): row i comes from a model fitted on the points outside i's fold
    folds      : (2n,) fold labels (concrete, not traced), or None for the two halves. With more than two folds, spread
                 each fold over both halves, e.g. np.arange(2n) % K
    within_halves : crossfit inside each half separately, so that the two halves share no nuisances. Otherwise their errors
                 are dependent, which shifts T when the propensities are poor. Needs folds with every fold inside one half,
                 e.g. fold_labels(n, K, within_halves=True), and propensities fitted in the same way
    y_rate, m_rate : misspecification: fit the regressions of phi(Y) and phi(M) on only the first N^rate of the N points that
                 they would otherwise be fitted on. 1 is no misspecification
    fold_kw    : instead of kA, ..., lambda_y: a list with a dictionary of these for each fold, in the order of the sorted fold labels. For
                 hyperparameters learnt on the training points of each fold. If folds is None, the first is for the fold of the first n points
    kY         : kernel on Y; median heuristic on the last n points if None
    returns    : scalar T
    """
    n = A.shape[0] // 2
    if kY is None:
        kY = gaussian_kernel(ard_median_heuristic(Y[n:]))

    #psi(Z_i) = sum_l psi[i,l] phi(Y_l)
    psi = jnp.zeros((2 * n, 2 * n), p_a_x.dtype)
    splits = _crossfit_splits(A, M, X, p_a_x, p_a_mx, folds, within_halves, clip)
    fold_kw = _kw_per_fold(fold_kw, len(splits), kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m, lambda_m=lambda_m, lambda_y=lambda_y)
    for kw, (tr, te, split) in zip(fold_kw, splits):
        dr, reg = _one_step_difference_KRR(split, kw, y_rate, m_rate)
        psi = psi.at[te, te].set(dr).at[np.ix_(te, tr[:reg.shape[0]])].set(reg.T)

    h = kY.make_distance_matrix(Y, Y) @ psi[n:].mean(axis=0) #h evaluated at every Y
    f = psi[:n] @ h
    return jnp.sqrt(n) * f.mean() / f.std()

@partial(jax.jit, static_argnames=("y_rate", "m_rate", "block"))
def one_step_coordinates_nystrom(A_tr, M_tr, X_tr, Y_tr, A_te, M_te, X_te, Y_te, p_a_x_array, p_a_mx_array, *,
                                 kA, kM, kX, kA_m, kX_m, kY, lambda_m, lambda_y, landmarks, Y_land,
                                 y_rate=1, m_rate=1, block=2048, jitter=1e-8):
    """Uncentred EIF(a0=1) - EIF(a0=0) from one_step_terms_nystrom at each te point, projected onto the span of phi(Y_land).

    returns : (n_te, mY) coordinates in an orthonormal basis of that span
    """
    terms = partial(one_step_terms_nystrom, A_tr, M_tr, X_tr, A_te, M_te, X_te, p_a_x_array, p_a_mx_array,
                    kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m, 
                    lambda_m=lambda_m, landmarks=landmarks, y_rate=y_rate, m_rate=m_rate, block=block, jitter=jitter)
    dr_1, rhs_1, phi, S, G = terms(a0=1)
    dr_0, rhs_0, _, _, _ = terms(a0=0) #phi, S and G do not depend on a0

    G_Y = _retained_whitening(kY.make_distance_matrix(Y_land, Y_land), jitter)
    phi_Y = lambda Y: kY.make_distance_matrix(Y, Y_land) @ G_Y #coordinates of phi(Y)

    cross = _blocked_sum(lambda t: phi(t).T @ phi_Y(Y_tr[t]), n_fit(A_tr.shape[0], y_rate), block)
    coef = G @ jnp.linalg.solve(S + lambda_y * jnp.eye(S.shape[0]), cross)
    return _blocked_rows(lambda i: (dr_1 - dr_0)[i, None] * phi_Y(Y_te[i]) + (rhs_1(i) - rhs_0(i)).T @ coef,
                         A_te.shape[0], block)

def KTE_nystrom(A, M, X, Y, p_a_x, p_a_mx, *, kA=None, kM=None, kX=None, kA_m=None, kX_m=None, lambda_m=None, lambda_y=None,
                fold_kw=None, kY=None, clip=1e-5, folds=None, within_halves=False, y_rate=1, m_rate=1, n_landmarks=200, n_landmarks_Y=200, block=2048,
                jitter=1e-8, rng_key=None):
    """KTE_KRR for large n: the same K-fold crossfitted statistic, with Nystrom ridge regressions and a projected
    outcome embedding.

    Projecting phi(Y) costs power and too few regression landmarks can break calibration: increase
    n_landmarks until T is stable.

    A, M, X, Y, p_a_x, p_a_mx, folds, within_halves, y_rate, m_rate, fold_kw : as in KTE_KRR
    n_landmarks : landmarks for both regressions, drawn uniformly from each fold's training points
    n_landmarks_Y : landmarks for phi(Y), drawn uniformly from the last n points
    kY          : kernel on Y; median heuristic on the last n points if None
    block       : number of evaluation points held in memory at once
    jitter      : relative eigenvalue cutoff for the landmark Gram matrices
    returns     : scalar T
    """
    n = A.shape[0] // 2
    splits = _crossfit_splits(A, M, X, p_a_x, p_a_mx, folds, within_halves, clip)
    keys = jax.random.split(jax.random.key(0) if rng_key is None else rng_key, len(splits) + 1)

    # chosen from the second half, which f does not run over
    if kY is None:
        kY = gaussian_kernel(ard_median_heuristic(Y[n:]))
    Y_land = Y[n:][sample_landmarks(keys[0], n, n_landmarks_Y)]

    #psi at every point, as coordinates in the span of phi(Y_land)
    psi = jnp.zeros((2 * n, Y_land.shape[0]), p_a_x.dtype)
    fold_kw = _kw_per_fold(fold_kw, len(splits), kA=kA, kM=kM, kX=kX, kA_m=kA_m, kX_m=kX_m, lambda_m=lambda_m, lambda_y=lambda_y)
    for key, kw, (tr, te, (A_tr, M_tr, X_tr, A_te, M_te, X_te, p_x, p_mx)) in zip(keys[1:], fold_kw, splits):
        psi = psi.at[te].set(one_step_coordinates_nystrom(
            A_tr, M_tr, X_tr, Y[tr], A_te, M_te, X_te, Y[te], p_x, p_mx,
            **kw, kY=kY, landmarks=sample_landmarks(key, tr.size, n_landmarks), Y_land=Y_land, y_rate=y_rate, m_rate=m_rate, block=block, jitter=jitter))

    f = psi[:n] @ psi[n:].mean(axis=0)
    return jnp.sqrt(n) * f.mean() / f.std()
