import jax
import jax.numpy as jnp
import numpy as np
from propensities import estimate_propensity
from kernels import gaussian_kernel
from utils import Array,Scalar
from KRR_utils import KRR,ard_median_heuristic,iso_median_heuristic,optimise,optimise_lambda, learn_hyperparams
from jax import vmap
from functools import partial
import jax
import jax.numpy as jnp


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


def _projected_nystrom_coefficients(C, W, rhs_landmarks, ridge, jitter):
    """b = C (C^T C + ridge W)^+ rhs_landmarks, evaluated in whitened coordinates.

    C : (n, m) K[T, L]  
    W : (m, m) K[L, L]
    rhs_landmarks : (m, k)  
    returns (n, k)
    """
    G = _retained_whitening(W, jitter)
    phi = C @ G
    inner = phi.T @ phi + ridge * jnp.eye(phi.shape[1])
    return phi @ jnp.linalg.solve(inner, G.T @ rhs_landmarks)


def _blocked_rhs(rhs_block, n, block):
    """(1/n) sum_j rhs_block(cols)[:, j] over all n columns, `block` columns at a time.

    rhs_block : maps (b,) column indices to an (m, b) matrix
    
    The last block is padded with repeats of column n-1 which get weight zero so
    every scan step has the same shape. Returns (m, 1).
    """
    block = min(block, n)
    n_blocks = -(-n // block)
    idx = jnp.arange(n_blocks * block).reshape(n_blocks, block)

    def step(total, j):
        return total + rhs_block(jnp.minimum(j, n - 1)) @ (j < n).astype(total.dtype), None

    shape = jax.eval_shape(rhs_block, idx[0])
    total, _ = jax.lax.scan(step, jnp.zeros(shape.shape[0], shape.dtype), idx)
    return (total / n)[:, None]


def _nystrom_nuisances(A, M, X, L, *, kA, kM, kX, kA_m, kX_m, lambda_m, a0, jitter):
    """Landmark Gram blocks shared by the one-step and plug-in estimators.

    returns C : (n, m) K_AMX[T, L]
            W : (m, m) K_AMX[L, L]
            B : (m, m) such that mu_m(a0, x)[L] = B @ k_X_m(X[L], x), where mu_m is
                the projected Nystrom estimate of E[k_M(M[L], M) | A=a0, X=x]
    """
    T = jnp.arange(A.shape[0])
    a0_row = a0 * jnp.ones((1, A.shape[1]))

    K_MM = gram(kM, M, M, T, L)
    C = gram(kA, A, A, T, L) * gram(kX, X, X, T, L) * K_MM
    C_m = gram(kA_m, A, A, T, L) * gram(kX_m, X, X, T, L)

    coef = _projected_nystrom_coefficients(C_m, C_m[L], jnp.eye(L.size), lambda_m, jitter)
    K_Aa0_m = kA_m.make_distance_matrix(A[L], a0_row)# (m, 1)
    B = (K_MM.T @ coef) * K_Aa0_m.T
    return C, C[L], B

def one_step_weights_KRR(A_tr, M_tr, X_tr, A_te, M_te, X_te, p_a_x_array, p_a_mx_array, *,
                     kA, kM, kX, kA_m, kX_m, lambda_m, lambda_y, a0):
    """One-step (DR) weights for one crossfit direction: KRR and propensity models are fitted on tr and evaluated on te.

    p_a_x_array : (n_te, 2) P(A=0|x), P(A=1|x) at X_te (already clipped)
    p_a_mx_array : (n_te, 2) P(A=0|m,x), P(A=1|m,x) at (X_te, M_te) (already clipped)
    returns : density ratio weights on te (n_te, 1), regression weights on tr (n_tr, 1)
    """
    n_tr, d_a = A_tr.shape 
    n_te = A_te.shape[0]

    K_AA = kA.make_distance_matrix(A_tr, A_tr)
    K_MM = kM.make_distance_matrix(M_tr, M_tr)
    K_XX = kX.make_distance_matrix(X_tr, X_tr)
    K_Aa = kA.make_distance_matrix(A_tr, A_te)
    K_Mm = kM.make_distance_matrix(M_tr, M_te)
    K_Xx = kX.make_distance_matrix(X_tr, X_te)

    K_AA_m = kA_m.make_distance_matrix(A_tr, A_tr)
    K_XX_m = kX_m.make_distance_matrix(X_tr, X_tr)
    K_Xx_m = kX_m.make_distance_matrix(X_tr, X_te)

    #all arrays are (n_tr,1)
    K_A1 = kA.make_distance_matrix(A_tr, jnp.ones((1, d_a)))
    K_A0 = kA.make_distance_matrix(A_tr, jnp.zeros((1, d_a)))
    K_Aa0 = kA.make_distance_matrix(A_tr, a0 * jnp.ones((1, d_a)))

    K_Aa0_m = kA_m.make_distance_matrix(A_tr, a0 * jnp.ones((1, d_a)))

    # density ratios and inverse propensities (one_step_ratios)
    #all arrays are (n_te,)
    a = A_te.ravel()
    p_a0_x = a0 * p_a_x_array[:, 1] + (1 - a0) * p_a_x_array[:, 0]
    p_a_x = a * p_a_x_array[:, 1] + (1 - a) * p_a_x_array[:, 0]
    p_a0_mx = a0 * p_a_mx_array[:, 1] + (1 - a0) * p_a_mx_array[:, 0]
    p_a_mx = a * p_a_mx_array[:, 1] + (1 - a) * p_a_mx_array[:, 0]
    dr_array = (p_a0_mx / p_a_mx) * (p_a_x / p_a0_x)
    reciprocal = (a == a0) / p_a0_x
    
    # (n_tr,n_te)
    K_Api = jnp.outer(K_A1, p_a_x_array[:, 1]) + jnp.outer(K_A0, p_a_x_array[:, 0])


    K_AA_XX = K_AA * K_XX
    K_AA_XX_m = K_AA_m * K_XX_m
    K_AA_MM_XX = K_AA_XX * K_MM
    mu_m_a0x = K_MM @ jnp.linalg.solve(K_AA_XX_m + lambda_m * jnp.eye(n_tr), K_Aa0_m * K_Xx_m)
    K_Mm_Xx = K_Xx * K_Mm

    #weights for p(m|a0,x)/p(m|a,x) * E[phi(Y)|M=m,A=a,X=x]
    first = (dr_array[None, :] * K_Aa * K_Mm_Xx).mean(axis=1)

    #weights for I[a=a0]/p(a0|x) * ( \int E[phi(Y)|M=m,A=a,X=x] p(da|x) - \iint E[phi(Y)|M=m,A=a,X=x] p(dm|a0,x) p(da|x) )
    second = (reciprocal[None, :] * (K_Api * K_Mm_Xx - K_Api * mu_m_a0x * K_Xx)).mean(axis=1)

    #weights for \int E[phi(Y)|M=m,A=a,X=x] p(dm|a0,x)
    third = (K_Aa * mu_m_a0x * K_Xx).mean(axis=1)

    rhs=(second + third - first)[:, None]
    regression = jnp.linalg.solve(K_AA_MM_XX + lambda_y * jnp.eye(n_tr), rhs)
    return (dr_array / n_te)[:, None], regression

def plugin_weights_KRR(A, M, X, p_a_x_array, *, kA, kM, kX, kA_m, kX_m, lambda_m, lambda_y, a0):
    """Plug-in weights on all points (plugin_KRR).

    p_a_x_array : (n, 2) P(A=0|x), P(A=1|x) at X (already clipped)
    returns     : (n, 1)
    """
    n, d_a = A.shape
    
    K_AA = kA.make_distance_matrix(A, A)
    K_MM = kM.make_distance_matrix(M, M)
    K_XX = kX.make_distance_matrix(X, X)

    K_AA_m = kA_m.make_distance_matrix(A, A)
    K_XX_m = kX_m.make_distance_matrix(X, X)
    
    K_A1 = kA.make_distance_matrix(A, jnp.ones((1, d_a)))
    K_A0 = kA.make_distance_matrix(A, jnp.zeros((1, d_a)))
    K_Aa0 = kA.make_distance_matrix(A, a0 * jnp.ones((1, d_a)))
    K_Api = jnp.outer(K_A1, p_a_x_array[:, 1]) + jnp.outer(K_A0, p_a_x_array[:, 0])

    K_Aa0_m = kA_m.make_distance_matrix(A, a0 * jnp.ones((1, d_a)))

    K_AA_XX_m = K_AA_m * K_XX_m
    K_AA_MM_XX = K_AA * K_XX * K_MM
    mu_m_a0x = K_MM @ jnp.linalg.solve(K_AA_XX_m + lambda_m * jnp.eye(n), K_Aa0_m * K_XX_m)

    #weights for \iiint E[phi(Y)|M=m,A=a,X=x] p(dm|a0,x) p(da|x) p(dx)
    rhs = (K_Api * mu_m_a0x * K_XX).mean(axis=1)[:, None]
    return jnp.linalg.solve(K_AA_MM_XX + lambda_y * jnp.eye(n), rhs)

@partial(jax.jit, static_argnames=("block",))
def one_step_weights_nystrom(A_tr, M_tr, X_tr, A_te, M_te, X_te, p_a_x_array, p_a_mx_array, *,
                             kA, kM, kX, kA_m, kX_m, lambda_m, lambda_y, a0,
                             landmarks, block=2048, jitter=1e-8):
    """Projected Nystrom version of one_step_weights_KRR (one crossfit direction).

    p_a_x_array  : (n_te, 2) P(A=0|x), P(A=1|x) at X_te (already clipped)
    p_a_mx_array : (n_te, 2) P(A=0|m,x), P(A=1|m,x) at (X_te, M_te) (already clipped)
    landmarks    : (m,) indices of sample_landmarks
    block        : number of test columns held in memory at once (static)
    returns      : density ratio weights on te (n_te, 1), regression weights on tr (n_tr, 1)
    """
    L = landmarks
    n_te, d_a = A_te.shape
    C, W, B = _nystrom_nuisances(A_tr, M_tr, X_tr, L, kA=kA, kM=kM, kX=kX, kA_m=kA_m,
                                 kX_m=kX_m, lambda_m=lambda_m, a0=a0, jitter=jitter)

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

    rhs = _blocked_rhs(rhs_block, n_te, block)
    regression = _projected_nystrom_coefficients(C, W, rhs, lambda_y, jitter)
    return (dr_array / n_te)[:, None], regression

@partial(jax.jit, static_argnames=("block",))
def plugin_weights_nystrom(A, M, X, p_a_x_array, *, kA, kM, kX, kA_m, kX_m, lambda_m, lambda_y, a0,
                           landmarks, block=2048, jitter=1e-8):
    """Projected Nystrom version of plugin_weights_KRR.

    p_a_x_array : (n, 2) P(A=0|x), P(A=1|x) at X (already clipped)
    landmarks   : (m,) distinct row indices into the sample (sample_landmarks)
    block       : number of columns held in memory at once (static)
    returns     : (n, 1)
    """
    L = landmarks
    n, d_a = A.shape
    C, W, B = _nystrom_nuisances(A, M, X, L, kA=kA, kM=kM, kX=kX, kA_m=kA_m,
                                 kX_m=kX_m, lambda_m=lambda_m, a0=a0, jitter=jitter)

    K_A1 = kA.make_distance_matrix(A[L], jnp.ones((1, d_a)))
    K_A0 = kA.make_distance_matrix(A[L], jnp.zeros((1, d_a)))

    def rhs_block(j):
        #\iiint E[phi(Y)|M=m,A=a,X=x] p(dm|a0,x) p(da|x) p(dx)
        K_Api = K_A1 * p_a_x_array[j, 1] + K_A0 * p_a_x_array[j, 0]
        mu_m_a0x = B @ gram(kX_m, X, X, L, j)
        return K_Api * mu_m_a0x * gram(kX, X, X, L, j)

    rhs = _blocked_rhs(rhs_block, n, block)
    return _projected_nystrom_coefficients(C, W, rhs, lambda_y, jitter)


def MMD(X:Array,
        Y:Array):
    
    #MMD based on samples X and Y from distributions P and Q
    sigma=ard_median_heuristic(Y)
    kernel=gaussian_kernel(sigma)
    K_tr_tr = kernel.make_distance_matrix(X,X)
    K_tr_te = kernel.make_distance_matrix(X,Y)
    K_te_te = kernel.make_distance_matrix(Y,Y)
    first_term = K_tr_tr.mean()
    second_term = K_tr_te.mean() + K_tr_te.mean()
    third_term = K_te_te.mean()
    return first_term - second_term + third_term
    
def MMD_pi(Y_tr:Array,
               Y_truth:Array,
               plugin_estimate:Array):
    
    #MMD based on plugin mean embedding for distribution P and sample from distribution Q
    sigma=ard_median_heuristic(Y_tr)
    kernel=gaussian_kernel(sigma)
    K_tr_tr = kernel.make_distance_matrix(Y_tr, Y_tr)
    K_tr_te = kernel.make_distance_matrix(Y_tr,Y_truth)
    K_te_te = kernel.make_distance_matrix(Y_truth, Y_truth)
    first_term = (plugin_estimate.T @ K_tr_tr @ plugin_estimate).mean()
    second_term = (plugin_estimate.T @ K_tr_te).mean() + (K_tr_te.T @ plugin_estimate).mean()
    third_term = (K_te_te).mean()
    return first_term - second_term + third_term
    
def MMD_os(Y_te:Array,
           Y_tr:Array,
           Y_truth:Array,
           EIF_estimate:Array,
           dr:Array):
    
    #MMD based on doubly robust mean embedding for distribution P and sample from distribution Q
    sigma=ard_median_heuristic(Y_tr)
    kernel=gaussian_kernel(sigma)
    
    K_tr_tr = kernel.make_distance_matrix(Y_tr, Y_tr)
    K_tr_te = kernel.make_distance_matrix(Y_tr,Y_te)
    K_te_te = kernel.make_distance_matrix(Y_te,Y_te)
    K_truth_truth = kernel.make_distance_matrix(Y_truth,Y_truth)
    K_tr_truth=kernel.make_distance_matrix(Y_tr,Y_truth)
    K_te_truth=kernel.make_distance_matrix(Y_te,Y_truth)
    first_term = (EIF_estimate.T @ K_tr_tr @ EIF_estimate).mean() + (dr.T @ K_te_te @ dr).mean() + (EIF_estimate.T @ K_tr_te @ dr).mean() + (dr.T @ K_tr_te.T @ EIF_estimate).mean()
    second_term = (dr.T @ K_te_truth).mean() + (K_te_truth.T @ dr).mean() + (EIF_estimate.T @ K_tr_truth).mean() + (K_tr_truth.T @ EIF_estimate).mean()
    third_term = K_truth_truth.mean()
    return first_term - second_term + third_term

def K_P(x,mu,sigma,bandwidth):
    return (1+sigma/bandwidth)**(-1/2)*jnp.exp(-1/2*(x[:,None]-mu)**2/(sigma+bandwidth))

def expression(mu,sigma,xi,phi,bandwidth):
    return ((1+sigma/bandwidth)*(1+phi/(bandwidth+sigma)))**(-1/2)*jnp.exp(-1/2*(mu-xi)**2/(bandwidth+sigma+phi))

def third_term(mu_list,sigma_list,probs,bandwidth):
    arr=vmap(vmap(expression, 
                             (0,0,None,None,None)), 
                        (None,None,0,0,None))(mu_list,sigma_list,mu_list,sigma_list,bandwidth)
    return probs.T@arr@probs

def MoG_MMD(X,means,variances,probs,bandwidth=1):

    if bandwidth is None:
        bandwidth=ard_median_heuristic(X)
    
    kernel=gaussian_kernel(bandwidth)
    K_tr_tr = kernel.make_distance_matrix(X,X)

    first_term = K_tr_tr.mean()
    
    K_P_vec=K_P(X,means,variances,bandwidth**2) @ probs
    second_term = 2*K_P_vec.mean()

    third = third_term(means,variances,probs,bandwidth**2)
    return first_term - second_term + third

def MoG_MMD_pi(Y,plugin_estimate,means,variances,probs,bandwidth=1):
    #MMD based on plugin mean embedding for distribution P and sample from distribution Q

    if bandwidth is None:
        bandwidth=ard_median_heuristic(Y)
    
    kernel=gaussian_kernel(bandwidth)
    K_tr_tr = kernel.make_distance_matrix(Y, Y)

    first_term = (plugin_estimate.T @ K_tr_tr @ plugin_estimate).mean()

    K_P_vec=K_P(Y,means,variances,bandwidth**2) @ probs
    
    second_term = 2*(plugin_estimate.T @ K_P_vec).mean()
    third = third_term(means,variances,probs,bandwidth**2)
    
    return first_term - second_term + third

def MoG_MMD_os(Y_tr,Y_te,dr,EIF_estimate,means,variances,probs,bandwidth=1):

    if bandwidth is None:
        bandwidth=ard_median_heuristic(jnp.concatenate((Y_tr,Y_te)))

    kernel=gaussian_kernel(bandwidth)
    
    K_tr_tr = kernel.make_distance_matrix(Y_tr, Y_tr)
    K_tr_te = kernel.make_distance_matrix(Y_tr,Y_te)
    K_te_te = kernel.make_distance_matrix(Y_te,Y_te)
    
    K_P_tr=K_P(Y_tr,means,variances,bandwidth**2) @ probs
    K_P_te=K_P(Y_te,means,variances,bandwidth**2) @ probs
    
    first_term = (EIF_estimate.T @ K_tr_tr @ EIF_estimate).mean() + (dr.T @ K_te_te @ dr).mean() + (EIF_estimate.T @ K_tr_te @ dr).mean() + (dr.T @ K_tr_te.T @ EIF_estimate).mean()
    second_term = 2*(dr.T @ K_P_te).mean() + 2*(EIF_estimate.T @ K_P_tr).mean()
    third = third_term(means,variances,probs,bandwidth**2)
    return first_term - second_term + third

