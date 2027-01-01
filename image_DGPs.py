"""Front door DGPs with coloured MNIST outcomes.

    X ~ U[0,1],  V ~ N(0,1) unobserved,  A ~ Bernoulli(sigmoid(3*(2X-1) + u_scale*V)),
    C ~ Bernoulli(0.5 + 0.35*effect*(2A-1) + 0.05*(2X-1)),     M = M(C),
    Y = an image whose digit comes from M, whose colour comes from V and whose background comes from X.

    DGP_cmnist_scalar : X and M are scalars; M = (2C-1) + 0.4*N(0,1), and the digit in Y is a 6 if M>0 and a 1 otherwise
    DGP_cmnist_image  : X is an image of a white 0 on a grey background 0.7*X, M is a greyscale image of a 6 (C=1) or a 1 (C=0),
                        and Y shows the same digit as M but in a different image of it

Digit is effect of A via M. Y(do 1) is 6 85% of the time and 1 15% of the time, and vice versa for Y(do 0).
V (unobserved confounder) is related to image colour, so that Phi(V)~U(0,1) is the image hue in Y(do 1) and Y(do 0). Conditional distributions P(Y|A) have nonuniform colours: mostly red for A=1 and mostly blue for A=0.
Background (black to grey) is the observed confounder, 0.35*X. It is U[0,0.35] in Y(1) and Y(0), and lighter for A=1.

So samples of Y(1) should be mostly 6s in every colour. Mostly red 6s means that they still follow P(Y|A=1), and as many
1s as 6s means that they follow P(Y). Adjusting for X alone corrects the background but not the colour.

The front door criterion holds: V affects A and Y but not M, and A affects Y only through M. The density ratio
p(m|1,x)/p(m|0,x) is at most 8, and the law of Y(a0) does not depend on u_scale.

Null hypotheses, as for the other DGPs (null=...):
    "MY" (or True) : A does not affect M, but M affects Y. The same as effect=0
    "AM"           : A affects M, but M does not affect Y: the digit in Y is a new one of either class
    "none"         : A does not affect M and M does not affect Y
Y(1) and Y(0) have the same law under each of them, with 1s and 6s equally likely. Otherwise the probabilities of a 6
differ by about 0.7*effect.

The images are flattened, with values in [0,1]: (n, 784) for X and M, and (n, 2352) for Y (see to_images).
MNIST is downloaded to data/ on first use.
"""
import hashlib
import os
import urllib.request
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import norm

from utils import Array

DATA_DIR = Path(__file__).resolve().parent / "data"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"

DIGITS = (1, 6) #digit in Y for C=0 and C=1
X_DIGIT = 0 #digit in the covariate image
EFFECT_ON_C = 0.35 #P(C=1 | do(A=a)) = 0.5 +- EFFECT_ON_C*effect
MAX_BACKGROUND = 0.35
NULLS = (False, True, "MY", "AM", "none")

@lru_cache(maxsize=None)
def load_mnist():
    """MNIST training images (60000, 28, 28) and labels, as uint8 numpy arrays"""
    path = DATA_DIR / "mnist.npz"
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        urllib.request.urlretrieve(MNIST_URL, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != MNIST_SHA256:
            tmp.unlink()
            raise RuntimeError(f"the download from {MNIST_URL} is corrupted")
        os.replace(tmp, path)
    with np.load(path) as f:
        return f["x_train"], f["y_train"]

@lru_cache(maxsize=None)
def digit_pool(digit):
    """All training images of a digit, (number of images, 28, 28), as uint8"""
    images, labels = load_mnist()
    return images[labels == digit]

def _draw_digits(key, digit, n):
    """n images of a digit drawn with replacement, (n, 28, 28) in [0,1]"""
    pool = digit_pool(digit)
    return jnp.asarray(pool[np.asarray(jax.random.randint(key, (n,), 0, len(pool)))], float) / 255.

def _draw_class(key, C):
    """an image of DIGITS[C_i] for each i, (n, 28, 28)"""
    key_0, key_1 = jax.random.split(key)
    n = C.shape[0]
    return jnp.where(C.reshape(n, 1, 1), _draw_digits(key_1, DIGITS[1], n), _draw_digits(key_0, DIGITS[0], n))

def colour_images(S, hue, background):
    """Draw greyscale digits S (n, 28, 28) in colour, from blue (hue 0) through magenta to red (hue 1), on a grey background.
    returns : (n, 28*28*3)"""
    n = S.shape[0]
    hue, background = hue.reshape(n, 1), background.reshape(n, 1, 1, 1)
    colour = jnp.concatenate((hue, jnp.zeros((n, 1)), 1. - hue), axis=1) / jnp.maximum(hue, 1. - hue)
    Y = S[..., None] * colour[:, None, None, :] + (1. - S[..., None]) * background
    return Y.reshape(n, -1)

def _cmnist(n, seed, gt, a0, u_scale, effect, null, image):
    if null not in NULLS:
        raise ValueError(f"null must be one of {NULLS}")
    if not 0 <= effect <= 1:
        raise ValueError("effect must be in [0,1]")
    A_affects_M = null in (False, "AM")
    M_affects_Y = null in (False, True, "MY")
    keys = jax.random.split(jax.random.key(seed), 9)

    X = jax.random.uniform(keys[0], (n, 1))
    V = jax.random.normal(keys[1], (n, 1))
    if gt:
        A = jnp.full((n, 1), a0)
    else:
        A = jax.random.bernoulli(keys[2], jax.nn.sigmoid(3. * (2. * X - 1.) + u_scale * V))
    A = A.astype(int)
    C = jax.random.bernoulli(keys[3], 0.5 + EFFECT_ON_C * effect * A_affects_M * (2 * A - 1) + 0.05 * (2. * X - 1.))
    if image:
        S = _draw_class(keys[4], C)
        M = S.reshape(n, -1)
        S = _draw_class(keys[5], C) #Y shows a new image of the digit in M so that only the class is passed on
    else:
        M = 2. * C - 1. + 0.4 * jax.random.normal(keys[5], (n, 1))
        S = _draw_class(keys[4], M > 0)
    if not M_affects_Y:
        S = _draw_class(keys[6], jax.random.bernoulli(keys[7], 0.5, (n, 1)))

    Y = colour_images(S, norm.cdf(V), MAX_BACKGROUND * X)
    if image:
        #X is the background, not the brightness of the digit
        digit, background = _draw_digits(keys[8], X_DIGIT, n), 0.7 * X[..., None]
        X = (digit + (1. - digit) * background).reshape(n, -1)
    return A, M, X, Y

def DGP_cmnist_scalar(n: int, seed: int =0, dim:int =1, gt:bool =False, a0:int=1, u_scale:float=3, effect:float=1.,
                      null=False) -> Array:
    """Scalar covariate and mediator, coloured MNIST outcome. effect is in [0,1].
    dim is a dummy variable"""
    return _cmnist(n, seed, gt, a0, u_scale, effect, null, image=False)

def DGP_cmnist_image(n: int, seed: int =0, dim:int =1, gt:bool =False, a0:int=1, u_scale:float=3, effect:float=1.,
                     null=False) -> Array:
    """Covariate, mediator and outcome are all MNIST images. Arguments as in DGP_cmnist_scalar"""
    return _cmnist(n, seed, gt, a0, u_scale, effect, null, image=True)


"""Reading the digit, colour and background back from an image
-----------------------------------------------------------------------------------------------------------------"""

def to_images(Y):
    """(n, 784) or (n, 2352) to arrays that plt.imshow accepts"""
    Y = np.clip(np.asarray(Y), 0., 1.)
    return Y.reshape(-1, 28, 28) if Y.shape[1] == 784 else Y.reshape(-1, 28, 28, 3)

@lru_cache(maxsize=None)
def _digit_classifier():
    from sklearn.linear_model import LogisticRegression
    pools = [digit_pool(d)[:3000].reshape(-1, 784) / 255. for d in DIGITS]
    labels = np.repeat([0, 1], [len(p) for p in pools])
    return LogisticRegression(C=0.01, max_iter=1000).fit(np.concatenate(pools), labels)

def read_images(Y, n_stroke=30):
    """The visible attributes of coloured images: {'digit': P(the digit is DIGITS[1]), 'hue', 'background', 'stroke_hue', 'haze'}, each (n,).

    hue calculates R/(R+B) summed over all pixels after removing the background
    stroke_hue uses only the n_stroke pixels that differ most from the background
    Both invert colour_images exactly. They differ for generated images, which can have a faint haze
    of another colour around the digit: stroke_hue is the colour that you see.
    haze is the proportion of pixels that are faintly different from the background, about 0.05 for real images
    """
    Y = to_images(Y)
    n = len(Y)
    border = np.concatenate((Y[:, 0], Y[:, -1], Y[:, :, 0], Y[:, :, -1]), axis=1)
    background = np.median(border, axis=(1, 2))
    excess = (Y - background[:, None, None, None]).reshape(n, 784, 3)
    strength = np.abs(excess).max(axis=2)
    stroke = np.argsort(-strength, axis=1)[:, :n_stroke]

    def colour(E):
        red, blue = E[..., 0].sum(axis=1), E[..., 2].sum(axis=1)
        #the larger of red and blue is 1 inside the digit, which gives the amount of ink
        ink = np.maximum(np.maximum(red, blue) / (1. - background), 1e-6)
        return tuple(np.clip(c / ink + background, 0., 1.) for c in (red, blue))
    hue = lambda red, blue: red / np.maximum(red + blue, 1e-6)
    red, blue = colour(np.take_along_axis(excess, stroke[..., None], axis=1))
    dominant = np.where((red >= blue)[:, None], excess[..., 0], excess[..., 2])
    S = np.clip(dominant / (1. - background[:, None]), 0., 1.)
    return {"digit": _digit_classifier().predict_proba(S)[:, 1], "hue": hue(*colour(excess)),
            "stroke_hue": hue(red, blue), "background": background, "haze": ((strength > 0.08) & (strength < 0.45)).mean(axis=1)}

if __name__ == "__main__":
    images, _ = load_mnist()
    print(f"MNIST is in {DATA_DIR}: {images.shape}")
