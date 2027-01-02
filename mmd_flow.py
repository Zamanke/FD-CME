import warnings
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from embeddings import (MMD_pi, _crossfit_splits, one_step_weights_nystrom, plugin_weights_nystrom,
                        sample_landmarks)
from kernels import gaussian_kernel, riesz_kernel
from KRR_utils import ard_median_heuristic, iso_median_heuristic, learn_hyperparams
from metrics import evaluate_samples
from run_convergence_experiment import _clip, _one_step_weights, _plugin_weights, landmark_sizes
from utils import Array


"""Target embeddings
-----------------------------------------------------------------------------------------------------------------"""

class Target(NamedTuple):
    """The estimated embedding sum_j weights[j] phi(points[j])."""
    points: Array # (N, d)
    weights: Array # (N,)

def _estimator_kw(params, a0):
    #arguments shared by all of the estimators in embeddings.py, from the output of learn_hyperparams
    lambda_m, lambda_y, *sigmas = params
    kernels = {k: gaussian_kernel(s) for k, s in zip(("kA", "kM", "kX", "kA_m", "kX_m"), sigmas)}
    return dict(**kernels, lambda_m=lambda_m, lambda_y=lambda_y, a0=a0)

def _landmark_kw(estimator, key, n_tr, n_landmarks):
    #{} for exact KRR, or the landmarks for nystrom
    if estimator == "KRR":
        return {}
    if estimator != "nystrom":
        raise ValueError(f"estimator must be 'KRR' or 'nystrom', not {estimator!r}")
    return {"landmarks": sample_landmarks(key, n_tr, n_landmarks or landmark_sizes([n_tr])[n_tr])}

def _hyperparams(A, M, X, Y, lambda_grid):
    if not jax.config.jax_enable_x64:
        warnings.warn("learning hyperparameters in float32, which is unreliable: enable jax_enable_x64")
    if lambda_grid is None:
        return learn_hyperparams(A, M, X, Y)     #its default grid
    return learn_hyperparams(A, M, X, Y, grid=lambda_grid)

def front_door_target(A, M, X, Y, a0, *, propensities, estimator="KRR", n_landmarks=None, params=None,
                      lambda_grid=None, clip=1e-5, seed=0):
    """One-step (doubly robust) estimate of the embedding of Y(a0), as weights on all 2n outcomes.

    The ridge regressions use the folds of the propensities, so everything is crossfitted unless these were fitted with
    n_folds=1. 
    If n_folds=1, every nuisance is fitted and evaluated on all the data, so only do this with propensity models that do not overfit.

    A, M, X, Y   : (2n, d)
    propensities : {'a_x', 'a_mx', 'folds'} for this dataset, from cache_propensities.get_propensities
    estimator    : "KRR" for one_step_weights_KRR or "nystrom" for one_step_weights_nystrom
    n_landmarks  : for nystrom; None for the default of landmark_sizes at the size of the training folds
    params       : output of learn_hyperparams, used in every fold. None to learn them on each training fold, with one
                   lengthscale per column. Images have too many columns for that and would run out of memory, so for them
                   params must be given, from learn_hyperparams(..., isotropic=True). A list has the output for each fold, in the
                   order of the sorted fold labels
    lambda_grid  : for learn_hyperparams if params is None; None for its default
    seed         : for drawing the landmarks
    """
    p_a_x, p_a_mx, folds = propensities["a_x"], propensities["a_mx"], propensities["folds"]
    if folds is not None and np.unique(folds).size == 1:
        everything = np.arange(A.shape[0])
        splits = [(everything, everything, (A, M, X, A, M, X, _clip(p_a_x, clip), _clip(p_a_mx, clip)))]
    else:
        splits = _crossfit_splits(A, M, X, p_a_x, p_a_mx, folds, False, clip)
    keys = jax.random.split(jax.random.key(seed), len(splits))
    one_step_weights = _one_step_weights if estimator == "KRR" else one_step_weights_nystrom

    if isinstance(params, list):
        if len(params) != len(splits):
            raise ValueError(f"expected params for each of the {len(splits)} folds, not {len(params)}")
        params_per_fold = params
    else:
        params_per_fold = [params] * len(splits)

    N = A.shape[0]
    w = jnp.zeros((N, 1), Y.dtype)
    for key, fold_params, (tr, te, split) in zip(keys, params_per_fold, splits):
        landmarks = _landmark_kw(estimator, key, tr.size, n_landmarks)
        if fold_params is None:
            fold_params = _hyperparams(A[tr], M[tr], X[tr], Y[tr], lambda_grid)
        dr, regression = one_step_weights(*split, **_estimator_kw(fold_params, a0), **landmarks)
        #each direction is an average over its own fold, so combine them in proportion to the fold sizes
        w = w.at[te].add(te.size / N * dr).at[tr].add(te.size / N * regression)
    return Target(Y, w.ravel())

def plugin_target(A, M, X, Y, a0, *, propensities, estimator="KRR", n_landmarks=None, params=None,
                  lambda_grid=None, clip=1e-5, seed=0):
    """Plug-in estimate of the embedding of Y(a0). Arguments as in front_door_target, with propensities['a_x_full']."""
    folds = propensities["folds"]
    if "a_x_full" in propensities:
        p_a_x = propensities["a_x_full"]
    elif folds is not None and np.unique(folds).size == 1:
        p_a_x = propensities["a_x"] #with n_folds=1, a_x is already fitted on all the data
    else:
        raise ValueError("the plug-in estimator needs propensities['a_x_full']")
    landmarks = _landmark_kw(estimator, jax.random.key(seed), A.shape[0], n_landmarks)
    if params is None:
        params = _hyperparams(A, M, X, Y, lambda_grid)
    plugin_weights = _plugin_weights if estimator == "KRR" else plugin_weights_nystrom
    return Target(Y, plugin_weights(A, M, X, _clip(p_a_x, clip), **_estimator_kw(params, a0), **landmarks).ravel())

def weight_diagnostics(target):
    """Look at this before every flow: target should have a sum near 1 and a large effective sample size."""
    w = np.asarray(target.weights)
    d = {"sum": w.sum(), "abs_sum": np.abs(w).sum(), "ess": w.sum()**2 / (w**2).sum(), "max_abs": np.abs(w).max()}
    if not np.isfinite(w).all() or abs(d["sum"] - 1) > 0.1 or d["abs_sum"] > 3:
        warnings.warn("unreliable target weights: " + ", ".join(f"{k}={v:.3g}" for k, v in d.items()))
    return d

def normalise(target):
    """Rescale the weights to sum to 1. This does not repair a badly estimated target."""
    total = float(target.weights.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"the target weights sum to {total}: fix the target before running a flow")
    return target._replace(weights=target.weights / total)


"""Flows
-----------------------------------------------------------------------------------------------------------------"""

def witness_gradient(kernel, Z, Y, target):
    """Closed-form gradient, at each row of Z, of the witness function mean_i k(., Y_i) - sum_j w_j k(., points_j).
    The kernel needs a gradient_factor, see kernels.py."""
    def pull(P, w):
        #row i is sum_j w_j grad_z k(z,P_j) at z=Z_i
        W = kernel.gradient_factor(kernel.make_distance_matrix(Z, P)) * w
        return (W @ P - W.sum(axis=1, keepdims=True) * Z) / kernel.sigma**2
    return pull(Y, 1. / Y.shape[0]) - pull(*target)

class FlowResult(NamedTuple):
    particles: Array # (m, d), final positions
    snapshots: Array # (k, m, d), equally spaced in time; the last one is particles
    snapshot_steps: Array # (k,)

def initial_particles(Y, A, a0, m, seed=0):
    """Up to m distinct outcomes from the observed arm A=a0 without duplicates"""
    arm = np.flatnonzero(np.asarray(A).ravel() == a0)
    return Y[np.random.default_rng(seed).permutation(arm)[:m]]

def _run(step, state, n_steps, n_snapshots):
    """Scan step, keeping only n_snapshots states. n_steps is rounded up to a multiple of n_snapshots."""
    every = -(-n_steps // n_snapshots)
    def block(state, start):
        state, _ = jax.lax.scan(lambda s, i: (step(s, i), None), state, start + jnp.arange(every))
        return state, state[0]
    return jax.lax.scan(block, state, every * jnp.arange(n_snapshots))[1]

def _result(snapshots, n_steps, n_snapshots):
    if not bool(jnp.isfinite(snapshots[-1]).all()):
        raise FloatingPointError("the flow diverged: reduce the step size")
    every = -(-n_steps // n_snapshots)
    return FlowResult(snapshots[-1], snapshots, every * np.arange(1, n_snapshots + 1))

@partial(jax.jit, static_argnames=("n_steps", "n_snapshots"))
def _euler(kernel, target, Y0, step_size, noise, key, n_steps, n_snapshots):
    def step(state, i):
        Y, key = state
        key, sub = jax.random.split(key)
        beta = (noise * jnp.maximum(0., 1. - 2. * i / n_steps)).astype(Y.dtype)     #zero for the second half
        Z = Y + beta * jax.random.normal(sub, Y.shape, Y.dtype)
        return (Y - step_size * witness_gradient(kernel, Z, Y, target)).astype(Y.dtype), key
    return _run(step, (Y0, key), n_steps, n_snapshots)

def gradient_flow(target, Y0, kernel=None, *, step_factor=0.05, n_steps=3000, noise_factor=0.,
                  normalise_weights=True, n_snapshots=10, seed=0):
    """MMD gradient flow with forward Euler steps, from the particles Y0 to a target from any of the estimators.

    kernel: gaussian_kernel or scaled_IMQ_kernel; None for a gaussian_kernel with the median heuristic
    step_factor: the step size is step_factor * mean(kernel.sigma)^2. If the flow has not converged, try 0.5 with
                   n_steps=10000, but check the sliced Wasserstein distance as well as the MMD
    noise_factor: injected noise decays from noise_factor * mean(kernel.sigma) to 0 half way through
    """
    if isinstance(kernel, riesz_kernel):
        raise ValueError("use riesz_flow for the Riesz kernel")
    weight_diagnostics(target)
    if normalise_weights:
        target = normalise(target)
    if kernel is None:
        kernel = gaussian_kernel(ard_median_heuristic(target.points))
    scale = jnp.mean(kernel.sigma)
    snapshots = _euler(kernel, target, Y0, step_factor * scale**2, noise_factor * scale, jax.random.key(seed),
                       n_steps, n_snapshots)
    return _result(snapshots, n_steps, n_snapshots)

@partial(jax.jit, static_argnames=("learning_rate", "n_steps", "warmup", "n_snapshots", "b2"))
def _adamw(target, Y0, learning_rate, n_steps, warmup, n_snapshots, b2=0.95):
    schedule = optax.warmup_cosine_decay_schedule(1e-3 * learning_rate, learning_rate, warmup, n_steps)
    optimizer = optax.adamw(schedule, b1=0.9, b2=b2, weight_decay=0.)
    def step(state, _):
        Y, opt_state = state
        updates, opt_state = optimizer.update(witness_gradient(riesz_kernel(), Y, Y, target), opt_state, Y)
        return optax.apply_updates(Y, updates), opt_state
    return _run(step, (Y0, optimizer.init(Y0)), n_steps, n_snapshots)

def riesz_flow(target, Y0, *, method="adamw", lr_factor=0.005, warmup=100, step_factor=0.5, n_steps=4000,
               n_snapshots=10):
    """Energy distance flow. The weights are always normalised: if they sum to less than 1, particles drift to infinity.

    method="adamw": AdamW with cosine decay. The learning rate, lr_factor * std(target.points), is roughly a distance 
    per step in each coordinate. For CMNIST use about 0.02: with 0.005, 1000 steps leave a haze around the digits
    method="euler": forward Euler with steps of size step_factor * (median distance between target points). 
    About 1000 steps are enough for images
    """
    weight_diagnostics(target)
    target = normalise(target)
    if method == "adamw":
        if n_steps <= warmup:
            raise ValueError(f"n_steps must be larger than warmup, got n_steps={n_steps} and warmup={warmup}")
        snapshots = _adamw(target, Y0, lr_factor * float(target.points.std()), n_steps, warmup, n_snapshots)
    elif method == "euler":
        step_size = step_factor * jnp.sqrt(2.) * iso_median_heuristic(target.points, max_points=2000)
        snapshots = _euler(riesz_kernel(), target, Y0, step_size, 0., jax.random.key(0), n_steps, n_snapshots)
    else:
        raise ValueError(f"method must be 'adamw' or 'euler', not {method!r}")
    return _result(snapshots, n_steps, n_snapshots)


"""Evaluation
-----------------------------------------------------------------------------------------------------------------"""

def evaluate(particles, Y_truth, target=None):
    """Sliced Wasserstein-1 and -2 distances and unbiased MMD^2 to Y_truth, see metrics.py, and the MMD to the target
    embedding if it is given"""
    out = evaluate_samples(particles, Y_truth[:particles.shape[0]])
    if target is not None:
        out["MMD_target"] = float(jnp.sqrt(jnp.maximum(MMD_pi(target.points, particles, target.weights[:, None]), 0.)))
    return out
