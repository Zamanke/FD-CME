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

def KTE(A_1,M_1,X_1,Y_1,A_2,M_2,X_2,Y_2,x_method='logistic',mx_method='logistic',subsample=True,params=None):
    """computes the test statistic from the doubly robust kernel treatment effects test"""
    
    n_1=Y_1.shape[0]
    n_2=Y_2.shape[0]
    assert n_1==n_2
    
    #compute inner product
    kernel=gaussian_kernel(ard_median_heuristic(Y_1))
    K_11=kernel.make_distance_matrix(Y_1,Y_1)
    K_22=kernel.make_distance_matrix(Y_2,Y_2)
    K_12=kernel.make_distance_matrix(Y_1,Y_2)
    K_21=K_12.T

    def compute_EIF(A_tr,M_tr,X_tr,Y_tr,A_te,M_te,X_te,Y_te,subsample=True,x_method='logistic',mx_method='logistic',params=None):
        n_tr=Y_tr.shape[0]
        n_te=Y_te.shape[0]
        d_m=M_tr.shape[1]
        d_x=X_tr.shape[1]
    
        #compute kernel bandwidths (median heuristic) and resulting kernels
        AX=jnp.concatenate((A_tr,X_tr),axis=1)
        AMX=jnp.concatenate((A_tr,M_tr,X_tr),axis=1)
        
        if params is None:
            lambda_m,lambda_y,sigma_A,sigma_M,sigma_X=learn_hyperparams(A_tr,M_tr,X_tr,Y_tr,subsample=subsample)
        elif params is not None:
            lambda_m,lambda_y,sigma_A,sigma_M,sigma_X=params

        A_kernel = gaussian_kernel(sigma_A)
        K_AA=A_kernel.make_distance_matrix(A_tr,A_tr)
        M_kernel = gaussian_kernel(sigma_M)
        K_MM=M_kernel.make_distance_matrix(M_tr,M_tr)
        X_kernel = gaussian_kernel(sigma_X)
        K_XX=X_kernel.make_distance_matrix(X_tr,X_tr)

        #learn propensity and density ratio functions
        a_x =estimate_propensity(np.array(A_tr),np.array(X_tr),method=x_method)
        a_mx = estimate_propensity(np.array(A_tr),np.concatenate((np.array(X_tr),np.array(M_tr)),axis=1),method=mx_method)
    
        K_A1=A_kernel.make_distance_matrix(A_tr,jnp.array([[1.]]))
        K_A0=A_kernel.make_distance_matrix(A_tr,jnp.array([[0.]]))

        #array of probabilities of each treatment a for each data point of shape (N,2)
        p_a_x_array=jnp.array(a_x.predict_proba(np.array(X_te)))
        p_a_mx_array=jnp.array(a_mx.predict_proba(np.concatenate((np.array(X_te),np.array(M_te)),axis=1)))

        #array of the probability of treatment a0|x for each data point of shape (N,1)
        p_0_x = p_a_x_array[:,0]
        p_1_x = p_a_x_array[:,1]

        #array of the probability of observed treatment a|x for each data point of shape (N,1)
        p_a_x = jnp.multiply(A_te.ravel(),p_a_x_array[:,1]) + jnp.multiply((jnp.ones(A_te.ravel().shape)-A_te.ravel()),p_a_x_array[:,0])

        #array of the probability of treatment a0|m,x for each data point of shape (N,1)
        p_0_mx = p_a_mx_array[:,0]
        p_1_mx = p_a_mx_array[:,1]

        #array of the probability of observed treatment a|m,x for each data point of shape (N,1)
        p_a_mx = jnp.multiply(A_te.ravel(),p_a_mx_array[:,1]) + jnp.multiply((jnp.ones(A_te.ravel().shape)-A_te.ravel()),p_a_mx_array[:,0])

        #array of density ratios p(m|a0,x)/p(m|a,x) for each data point of shape (N,1)
        dr_0_array = jnp.multiply(jnp.divide(p_0_mx,p_a_mx),jnp.divide(p_a_x,p_0_x))
        dr_1_array = jnp.multiply(jnp.divide(p_1_mx,p_a_mx),jnp.divide(p_a_x,p_1_x))

        #tile this density ratio n times to form an NxN matrix where each row is the dr_array vector above
        dr_0_mat=jnp.tile(dr_0_array,(n_tr,1))
        dr_1_mat=jnp.tile(dr_1_array,(n_tr,1))

        #array for indicator term 1[a=a0]
        indicator_0_array = A_te.ravel() == jnp.zeros(A_te.ravel().shape)
        indicator_1_array = A_te.ravel() == jnp.ones(A_te.ravel().shape)

        #matrix where each row is the array 1[a=a0]/p(a0|x)
        p_0_x_reciprocal_mat=jnp.tile(jnp.divide(indicator_0_array,p_0_x),(n_tr,1))
        p_1_x_reciprocal_mat=jnp.tile(jnp.divide(indicator_1_array,p_1_x),(n_tr,1))

        #compute K_Xx matrix
        K_Xx=X_kernel.make_distance_matrix(X_tr,X_te)
        #compute K_Mm matrix
        K_Mm=M_kernel.make_distance_matrix(M_tr,M_te)
        #compute K_Aa matrix
        K_Aa=A_kernel.make_distance_matrix(A_tr,A_te)
    

        #compute average K_Aa matrix given x
        K_Api=jnp.outer(K_A1,p_a_x_array[:,1])+jnp.outer(K_A0,p_a_x_array[:,0])

        K_AA_XX=jnp.multiply(K_AA,K_XX)
        K_AA_MM_XX=jnp.multiply(K_AA_XX,K_MM)
        R1=jnp.linalg.inv(K_AA_MM_XX+lambda_y*jnp.eye(n_tr))
        mu_m_0x=K_MM@jnp.linalg.inv(K_AA_XX+lambda_m*jnp.eye(n_tr))@jnp.multiply(K_A0,K_Xx)
        mu_m_1x=K_MM@jnp.linalg.inv(K_AA_XX+lambda_m*jnp.eye(n_tr))@jnp.multiply(K_A1,K_Xx)
        
        K_Mm_Xx=jnp.multiply(K_Xx,K_Mm)
    
        first_term_0_mat=R1@jnp.multiply(dr_0_mat,jnp.multiply(K_Aa,K_Mm_Xx))
        first_term_1_mat=R1@jnp.multiply(dr_1_mat,jnp.multiply(K_Aa,K_Mm_Xx))

        second_term_0_mat = R1@(jnp.multiply(p_0_x_reciprocal_mat,(jnp.multiply(K_Api,K_Mm_Xx)-jnp.multiply(jnp.multiply(K_Api,mu_m_0x),K_Xx))))
        second_term_1_mat = R1@(jnp.multiply(p_1_x_reciprocal_mat,(jnp.multiply(K_Api,K_Mm_Xx)-jnp.multiply(jnp.multiply(K_Api,mu_m_1x),K_Xx))))

        third_term_0_mat=R1@jnp.multiply(jnp.multiply(K_Aa,mu_m_0x),K_Xx)
        third_term_1_mat=R1@jnp.multiply(jnp.multiply(K_Aa,mu_m_1x),K_Xx)

        EIF_0_mat=second_term_0_mat+third_term_0_mat-first_term_0_mat
        EIF_1_mat=second_term_1_mat+third_term_1_mat-first_term_1_mat

        EIF_diff_mat=EIF_1_mat-EIF_0_mat
        dr_diff_array=dr_1_array-dr_0_array
        
        return dr_diff_array,EIF_diff_mat

    #train a doubly robust estimator using 1 as 'tr' and 2 as 'te' for both a0=1 and a0=0
    dr_1_diff,eif_1_diff=compute_EIF(A_1,M_1,X_1,Y_1,A_2,M_2,X_2,Y_2,x_method=x_method,mx_method=mx_method,params=params)
    dr_1_mat=jnp.tile(dr_1_diff,(n_2,1)).T

    #train a doubly robust estimator using 2 as 'tr' and 1 as 'te' for both a0=1 and a0=0
    dr_2_diff,eif_2_diff=compute_EIF(A_2,M_2,X_2,Y_2,A_1,M_1,X_1,Y_1,x_method=x_method,mx_method=mx_method,params=params)
    dr_2_mat=jnp.tile(dr_2_diff,(n_1,1)).T

    term_1=jnp.multiply(dr_1_mat,jnp.multiply(K_21,dr_2_mat.T)) 
    term_2=eif_1_diff.T@K_12@eif_2_diff
    term_3=jnp.multiply(eif_1_diff.T@K_11,dr_2_mat.T)
    term_4=jnp.multiply(dr_1_mat,K_22@eif_2_diff)

    f_mat=term_1+term_2+term_3+term_4
    f_vec=f_mat.mean(axis=1)
    s=f_vec.std()
    f=f_vec.mean()
    T=jnp.sqrt(n_1)*f/s
    
    return T

class mu_y_amx:

    def __init__(self):
        self.opts = jnp.array([[0,0,0],
                          [0,1,0],
                          [1,0,0],
                          [1,1,0],
                          [0,0,1],
                          [0,1,1],
                          [1,0,1],
                          [1,1,1]])
        

    def train(self,X:Array):
        #learn the alpha vectors from data
        n=X.shape[0]
        self.alphas=jnp.zeros((n,8))
        for i in range(8):
            x_val=self.opts[i,:]
            indices=jnp.where(jnp.all(X==x_val,axis=1))[0]
            num=indices.size
            if num != 0:
                self.alphas=self.alphas.at[indices,i].set(1./num)
        return self.alphas
    
    def predict(self,X:Array):
        @jax.jit
        def one_step(X:Array,i:Scalar):
            alph = inner(self.opts,self.alphas,X[i,:]).ravel()
            return X, alph

        _,res=jax.lax.scan(one_step,X,jnp.arange(X.shape[0]))
        return res.T

@jax.jit
def inner(opts,alphas:Array,X:Array):
    #output the correct alpha vector given input X
    index = jnp.where(jnp.all(opts==X,axis=1),size=1)
    alpha = alphas[:,index]
    return alpha
