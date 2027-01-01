import jax
import jax.numpy as jnp
from utils import Array, Scalar

"""DGPs for testing the calibration and power of the KTE
-----------------------------------------------------------------------------------------------------------------
All of them share the structure
    X ~ N(0,1),  U ~ u_scale*N(0,1),  A ~ Bernoulli(sigmoid(0.5*X + U)),
    M = 0.5*X + W_A,
    Y = m_to_y*M + 0.5*X + 0.5*(U + e)/sqrt(1 + u_scale^2),  e ~ N(0,1),
and differ only in how A affects M and in whether M affects Y.

- U affects A and Y but not M, so the front door criterion holds for every u_scale; u_scale=0 is no unobserved confounding.
- (U + e)/sqrt(1 + u_scale^2) is N(0,1) for every u_scale, so the law of Y(a0), and hence the true effect, does not depend
  on u_scale. Changes in power along u_scale are therefore due to confounding, not to a noisier outcome.
- W_a has full support with E[(p(m|a0,x)/p(m|a,x))^2] finite, as required by the density ratios in the one-step estimator.
- W_a is independent of (X,U,e), so Y(1) and Y(0) differ in exactly the cumulants in which W_1 and W_0 differ.
"""

def _front_door_DGP(n, seed, gt, a0, u_scale, mediator_noise, m_to_y=1.):
    """mediator_noise(key, A) returns W_A with shape (n,1)"""
    key_x,key_u,key_a,key_m,key_y=jax.random.split(jax.random.key(seed),5)

    X=jax.random.normal(key_x,shape=(n,1))
    U=u_scale*jax.random.normal(key_u,shape=(n,1))

    if gt:
        A=a0*jnp.ones((n,1))
    else:
        A=jax.random.binomial(key_a,1,jax.nn.sigmoid(0.5*X+U))

    M=0.5*X+mediator_noise(key_m,A)
    residual=(U+jax.random.normal(key_y,shape=(n,1)))/jnp.sqrt(1.+u_scale**2)
    Y=m_to_y*M+0.5*X+0.5*residual
    return A,M,X,Y

def _shift_scale_noise(shift=0., var_increase=0.):
    """W_a = shift*a + sqrt(1 + var_increase*a) * N(0,1)"""
    if not 0 <= var_increase < 1:
        raise ValueError("var_increase must be in [0,1)")
    return lambda key,A: shift*A+jnp.sqrt(1.+var_increase*A)*jax.random.normal(key,shape=A.shape)

def _mixture_noise(locations, base, tilt, effect):
    """W_a = Gaussian mixture on fixed locations with weights base + effect*tilt (a=1) or base - effect*tilt (a=0)."""
    if not 0 <= effect < 1:
        raise ValueError("effect must be in [0,1) for overlap in M")
    locations,base,tilt=jnp.array(locations),jnp.array(base),jnp.array(tilt)
    def noise(key,A):
        key_k,key_e=jax.random.split(key)
        weights=base+effect*(2*A-1)*tilt #(n,number of components)
        k=(jax.random.uniform(key_k,shape=A.shape)>jnp.cumsum(weights,axis=1)[:,:-1]).sum(axis=1)
        return locations[k][:,None]+0.5*jax.random.normal(key_e,shape=A.shape)
    return noise

def DGP_null_AM(n: int, seed: int =0, dim:int =1, gt:bool =False, a0:int=1, u_scale:float=1, effect:float=1.) -> Array:
    """null: A affects M (mean shift of size effect) but M does not affect Y. dim is a dummy variable"""
    return _front_door_DGP(n,seed,gt,a0,u_scale,_shift_scale_noise(shift=effect),m_to_y=0.)

def DGP_null_MY(n: int, seed: int =0, dim:int =1, gt:bool =False, a0:int=1, u_scale:float=1) -> Array:
    """null: A does not affect M but M affects Y. dim is a dummy variable"""
    return _front_door_DGP(n,seed,gt,a0,u_scale,_shift_scale_noise())

def DGP_null_none(n: int, seed: int =0, dim:int =1, gt:bool =False, a0:int=1, u_scale:float=1) -> Array:
    """null: A does not affect M and M does not affect Y. dim is a dummy variable."""
    return _front_door_DGP(n,seed,gt,a0,u_scale,_shift_scale_noise(),m_to_y=0.)

def DGP_mean(n: int, seed: int =0, dim:int =1, gt:bool =False, a0:int=1, u_scale:float=1, effect:float=0.25) -> Array:
    """Y(1) has the same law as Y(0)+effect. dim is a dummy variable"""
    return _front_door_DGP(n,seed,gt,a0,u_scale,_shift_scale_noise(shift=effect))

def DGP_variance(n: int, seed: int =0, dim:int =1, gt:bool =False, a0:int=1, u_scale:float=1, effect:float=0.8) -> Array:
    """Y(1) and Y(0) are Gaussian with equal means and Var Y(1) - Var Y(0) = effect, in [0,1). dim is a dummy variable"""
    return _front_door_DGP(n,seed,gt,a0,u_scale,_shift_scale_noise(var_increase=effect))

def DGP_skewness(n: int, seed: int =0, dim:int =1, gt:bool =False, a0:int=1, u_scale:float=1, effect:float=0.3) -> Array:
    """Y(1) and -Y(0) have the same law. Mean, variance, kurtosis, and all even moments are equal. Third central
    moment is +6*effect for a0=1 and -6*effect for a0=0, with effect in [0,1). dim is a dummy variable"""
    noise=_mixture_noise([-3.,-1.,1.,3.],[1/8,3/8,3/8,1/8],[-1/8,3/8,-3/8,1/8],effect)
    return _front_door_DGP(n,seed,gt,a0,u_scale,noise)

def DGP_kurtosis(n: int, seed: int =0, dim:int =1, gt:bool =False, a0:int=1, u_scale:float=1, effect:float=0.4) -> Array:
    """Y(1) and Y(0) are symmetric with equal means and variances, and E[Y(1)^4]-E[Y(0)^4] = 48*effect, with effect in
    [0,1): a0=1 is peaked and heavy-tailed, a0=0 is flat. dim is a dummy variable"""
    noise=_mixture_noise([-4.,-2.,0.,2.,4.],[1/16,4/16,6/16,4/16,1/16],[1/16,-4/16,6/16,-4/16,1/16],effect)
    return _front_door_DGP(n,seed,gt,a0,u_scale,noise)

def DGP_variant(DGP, **kwargs):
    """DGP with some arguments fixed, e.g. DGP_variant(DGP_mean, effect=0.2), and a __name__ specific to that configuration.
    The propensity cache is keyed by __name__, so each variant gets its own cache entry."""
    def variant(n, **kw):
        return DGP(n, **{**kwargs, **kw})
    variant.__name__=DGP.__name__+"".join(f"_{k}{v}" if isinstance(v,str) else f"_{k}{v:g}" for k,v in sorted(kwargs.items()))
    variant.DGP,variant.fixed=DGP,kwargs
    return variant


def DGP_binary(n: int,
               seed: int =0,
               dim:int =1,
               gt:bool =False,
               a0:int=1,
               u_scale:float=0, 
               null:bool=False) -> Array:
    """univariate distribution with a mean shift;
    A, M and X are binary; Y is continuous;
    dim is a dummy variable and has no effect"""
    # Give each structural noise its own key, including under intervention.
    key_x,key_u,key_a,key_m,key_y=jax.random.split(jax.random.key(seed),5)

    if null:
        k=0
    else:
        k=2
    X=jax.random.binomial(key_x,1,0.5,shape=(n,1))

    U=u_scale*jax.random.normal(key_u,shape=(n,1))
    
    if gt:
        A=a0*jnp.ones((n,1))
    else:
        logit_matrix=2*X-1+U
        prob_matrix=jnp.pow(jnp.ones((n,1))+jnp.exp(logit_matrix),-1)
        A=jax.random.binomial(key_a,1,prob_matrix)

    logit_matrix=k*A+2*X-2
    prob_matrix=jnp.pow(jnp.ones((n,1))+jnp.exp(logit_matrix),-1)
    M=jax.random.binomial(key_m,1,prob_matrix)

    Y=M+X+U+jax.random.normal(key_y,shape=(n,1))
    return A,M,X,Y

def DGP_univariate(n: int,
               seed: int =0,
               dim:int =1,
               gt:bool =False,
               a0:int=1,
               u_scale:float=1, 
               null:bool=False) -> Array:
    """univariate distribution with a mean shift; dim is a dummy variable and has no effect"""
    if null:
        k=0
    else:
        k=1
        
    key_x,key_u,key_a,key_m,key_y=jax.random.split(jax.random.key(seed),5)

    X=jax.random.normal(key_x,shape=(n,1))

    U=u_scale*jax.random.normal(key_u,shape=(n,1))
    
    if gt:
        A=a0*jnp.ones((n,1))
    else:
        logit_matrix=0.3*X+U
        prob_matrix=jnp.pow(jnp.ones((n,1))+jnp.exp(logit_matrix),-1)
        A=jax.random.binomial(key_a,1,prob_matrix)

    M=(3*jnp.ones((n,1))-2*k*A)*jax.random.normal(key_m,shape=(n,1))+X+3*k*A

    Y=M+X+U+jax.random.normal(key_y,shape=(n,1))
    return A,M,X,Y


def DGP_multimodal(n: int,
               seed: int =0,
               dim:int =1,
               gt:bool =False,
               a0:int=1,
               u_scale:float=1, 
               null:bool=False) -> Array:
    """unimodal distribution for a0=0 and bimodal distribution for a0=1, with approximately the same mean. 
    Always univariate; dim is a dummy variable"""
    key_x,key_u,key_a,key_m,key_y=jax.random.split(jax.random.key(seed),5)
    
    if null:
        k=0
    else:
        k=1

    X=jax.random.normal(key_x,shape=(n,1))

    U=u_scale*jax.random.normal(key_u,shape=(n,1))

    
    if gt:
        A=a0*jnp.ones((n,1))
    else:
        logit_matrix=3*X+U
        prob_matrix=jnp.pow(jnp.ones((n,1))+jnp.exp(logit_matrix),-1)
        A=jax.random.binomial(key_a,1,prob_matrix)

    M=jnp.sign(X[:,0]).reshape(-1,1)*((3*jnp.ones((n,1))-2.5*k*A)*jax.random.normal(key_m,shape=(n,1))+X+3*k*A)

    Y=M+X+U+jax.random.normal(key_y,shape=(n,1))
    return A,M,X,Y

def DGP_high_dim_X(n: int,
               seed: int =0,
               dim:int =1,
               gt:bool =False,
               a0:int=1,
               u_scale:float=1, 
               null:bool=False) -> Array:
    """arbitrarily high-dimensional covariates X; all other variables are 1D.
    Treatment causes changes in mean, variance, skewness, etc"""
    D=jnp.hstack((jnp.zeros((dim,1)),jnp.vstack((jnp.eye(dim-1),jnp.zeros((dim-1,))))))
    cov = jnp.eye(dim)+0.5*D+0.5*D.T
    beta = jnp.pow(jnp.arange(1.,dim+1),-2).reshape(-1,1)

    if null:
        k=0
    else:
        k=1
        
    key_x,key_u,key_a,key_m,key_y=jax.random.split(jax.random.key(seed),5)

    X=jax.random.multivariate_normal(key_x,jnp.zeros((dim,)),cov,shape=(n,))

    U=u_scale*jax.random.normal(key_u,shape=(n,1))
    
    if gt:
        A=a0*jnp.ones((n,1))
    else:
        logit_matrix=3*X@beta+U
        prob_matrix=jnp.pow(jnp.ones((n,1))+jnp.exp(logit_matrix),-1)
        A=jax.random.binomial(key_a,1,prob_matrix)

    
    M=jnp.sign(X[:,0]).reshape(-1,1)*((3*jnp.ones((n,1))-2.5*k*A)*jax.random.normal(key_m,shape=(n,1))+X@beta+3*k*A)

    Y=M+X@beta+U+jax.random.normal(key_y,shape=(n,1))
    return A,M,X,Y

def DGP_high_dim_M(n: int,
               seed: int =0,
               dim:int =1,
               gt:bool =False,
               a0:int=1,
               u_scale:float=1, 
               null:bool=False) -> Array:
    """3 dimensional mediator M and all other variables are univariate. dim is a dummy variable"""
    dim=3
    key_x,key_u,key_a,key_m,key_y=jax.random.split(jax.random.key(seed),5)
    D=jnp.hstack((jnp.zeros((dim,1)),jnp.vstack((jnp.eye(dim-1),jnp.zeros((dim-1,))))))
    cov = jnp.eye(dim)+0.5*D+0.5*D.T
    beta = jnp.pow(jnp.arange(1.,dim+1),-2).reshape(-1,1)
    if null:
        k=0
    else:
        k=1
    
    X=jax.random.normal(key_x,shape=(n,1))

    U=u_scale*jax.random.normal(key_u,shape=(n,1))

    
    if gt:
        A=a0*jnp.ones((n,1))
    else:
        logit_matrix=3*X+U
        prob_matrix=jnp.pow(jnp.ones((n,1))+jnp.exp(logit_matrix),-1)
        A=jax.random.binomial(key_a,1,prob_matrix)


    mean=jnp.concatenate((5*k*A*jnp.pow(X,2)+3*k*A,3*X,2*k*A*X),axis=1)

    M=jax.random.multivariate_normal(key_m,mean,cov,shape=n)

        
    Y=3*X+5*M@beta+2*U+jax.random.normal(key_y,shape=(n,1))
    return A,M,X,Y


def DGP_high_dim_MX(n: int,
               seed: int =0,
               dim:int =1,
               gt:bool =False,
               a0:int=1,
               u_scale:float=1, 
               null:bool=False) -> Array:
    if null:
        k=0
    else:
        k=1
    """can set the dimension of M and X (they will always have the same dimension)"""
    D=jnp.hstack((jnp.zeros((dim,1)),jnp.vstack((jnp.eye(dim-1),jnp.zeros((dim-1,))))))
    cov = jnp.eye(dim)+0.5*D+0.5*D.T
    beta = jnp.pow(jnp.arange(1.,dim+1),-2).reshape(-1,1)
    key_x,key_u,key_a,key_m,key_y=jax.random.split(jax.random.key(seed),5)
    
    X=jax.random.multivariate_normal(key_x,jnp.zeros((dim,)),cov,shape=(n,))

    U=u_scale*jax.random.normal(key_u,shape=(n,1))
    
    if gt:
        A=a0*jnp.ones((n,1))
    else:
        logit_matrix=3*X@beta+U
        prob_matrix=jnp.pow(jnp.ones((n,1))+jnp.exp(logit_matrix),-1)
        A=jax.random.binomial(key_a,1,prob_matrix)

    mean=5*k*A*jnp.pow(X,2)+3*k*A+3*X+2*k*A*X

    M=jax.random.multivariate_normal(key_m,mean,cov,shape=n)

        
    Y=3*X@beta+5*M@beta+2*U+jax.random.normal(key_y,shape=(n,1))
    return A,M,X,Y

def DGP_high_dim_Y(n: int,
               seed: int =0,
               dim:int =1,
               gt:bool =False,
               a0:int=1,
               u_scale:float=1, 
               null:bool=False) -> Array:
    """can set the dimension of M and X; Y will be 2-dimensional"""

    if null:
        k=0
    else:
        k=1
    D=jnp.hstack((jnp.zeros((dim,1)),jnp.vstack((jnp.eye(dim-1),jnp.zeros((dim-1,))))))
    cov = jnp.eye(dim)+0.5*D+0.5*D.T
    beta = jnp.pow(jnp.arange(1.,dim+1),-2).reshape(-1,1)

    D_2=jnp.hstack((jnp.zeros((2,1)),jnp.vstack((jnp.eye(2-1),jnp.zeros((2-1,))))))
    cov_2 = jnp.eye(2)+0.5*D_2+0.5*D_2.T
    
    key_x,key_u,key_a,key_m,key_y=jax.random.split(jax.random.key(seed),5)

    
    X=jax.random.multivariate_normal(key_x,jnp.zeros((dim,)),cov,shape=(n,))

    U=u_scale*jax.random.normal(key_u,shape=(n,1))
    
    if gt:
        A=a0*jnp.ones((n,1))
    else:
        logit_matrix=3*X@beta+U
        prob_matrix=jnp.pow(jnp.ones((n,1))+jnp.exp(logit_matrix),-1)
        A=jax.random.binomial(key_a,1,prob_matrix)

    mean=5*k*A*jnp.pow(X,2)+3*k*A+3*X+2*k*A*X

    M=jnp.sign(X[:,0]).reshape(-1,1)*jax.random.multivariate_normal(key_m,mean,cov,shape=n)

        
    m_2=jnp.concatenate((3*X@beta,5*M@beta+2*U),axis=1)+10*jnp.ones((n,2))
    
    Y=jnp.sign(M[:,0]).reshape(-1,1)*jax.random.multivariate_normal(key_y,m_2,cov_2,shape=n)
    return A,M,X,Y
