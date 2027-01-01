from typing import Any, Callable, Type, Optional
from typing_extensions import TypeAlias, Self
import jax
import jax.numpy as jnp
from jax import vmap,grad
import numpy as np
import abc
from functools import partial
from jax.tree_util import tree_map
from utils import base_kernel, Array



def _l2_norm_squared(x: Array) -> Array:
    #helper function for use in kernels
    return jnp.sum(jnp.square(x))

#Inputs with at least this many columns use matrix products. Below it, differences are fast enough and more accurate
MATMUL_MIN_DIM = 32

def squared_distances(X: Array, Y: Array) -> Array:
    """|x-y|^2 for every row x of X and y of Y, (n, m), from |x|^2 + |y|^2 - 2<x,y>. The matrix product
    makes this faster than taking differences when d is large, e.g. for images. Use float64: rounding errors are relative
    to |x|^2 + |y|^2"""
    XX, YY = jnp.sum(jnp.square(X), axis=1), jnp.sum(jnp.square(Y), axis=1)
    return jnp.maximum(XX[:, None] + YY[None, :] - 2. * X @ Y.T, 0.)

class gaussian_kernel(base_kernel):
    sigma: Array

    def make_distance_matrix(self, X: Array, Y: Array) -> Array:
        if X.shape[1] < MATMUL_MIN_DIM:
            return super().make_distance_matrix(X, Y)
        return jnp.exp(-0.5 * squared_distances(X / self.sigma, Y / self.sigma))

    def __call__(self, x: Array, y: Array) -> Array:
        return jnp.exp(-0.5 * _l2_norm_squared(jnp.divide((x - y),self.sigma)))

    def gradient_factor(self, K: Array) -> Array:
        #c in ∇_x k(x,y) = c * (y-x)/sigma^2, from the kernel values K = k(x,y). Kernels need this for the MMD flow
        return K

class IMQ_kernel(base_kernel):
    sigma: Array

    def __call__(self, x: Array, y:Array) -> Array:
        #k(x,y) = (1 + 0.1^(−2)|x−y|^2)^(-1/2)
        l2=_l2_norm_squared(x-y)
        return jnp.power((1.+0.1**(-2)*l2),-0.5)

class scaled_IMQ_kernel(base_kernel):
    """k(x,y) = (1 + |(x-y)/sigma|^2/2)^(-1/2). Unlike IMQ_kernel it uses sigma, so it adapts to the scale of Y.
    For the median heuristic use iso_median_heuristic, as for gaussian_kernel: with c = sqrt(2)*sigma this kernel is
    (1 + |x-y|^2/c^2)^(-1/2), and iso_median_heuristic makes c the median pairwise distance."""
    sigma: Array

    def __call__(self, x: Array, y: Array) -> Array:
        return (1. + 0.5 * _l2_norm_squared((x - y) / self.sigma)) ** -0.5

    def make_distance_matrix(self, X: Array, Y: Array) -> Array:
        return (1. + 0.5 * squared_distances(X / self.sigma, Y / self.sigma)) ** -0.5

    def gradient_factor(self, K: Array) -> Array:
        return 0.5 * K**3

class riesz_kernel(base_kernel):
    """k(x,y) = -|x-y|, whose MMD is the energy distance. Only valid between embeddings of equal total mass."""
    sigma: Array = 1.

    def __call__(self, x: Array, y: Array) -> Array:
        return -jnp.sqrt(_l2_norm_squared(x - y))

    def make_distance_matrix(self, X: Array, Y: Array) -> Array:
        return -jnp.sqrt(squared_distances(X, Y))

    def gradient_factor(self, K: Array) -> Array:
        #1/|x-y|, but 0 for points at the same place, where the kernel has no gradient
        return jnp.where(K < -1e-6, -1. / jnp.minimum(K, -1e-6), 0.)
