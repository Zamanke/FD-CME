"""Metrics for samples from a counterfactual distribution, by comparison with draws from the truth.

Also compute them for a second, independent set of draws from the truth, as the best achievable values. All of the metrics
except the unbiased MMD are biased by the sample size, so only compare them at equal sample sizes.
"""
import jax
import jax.numpy as jnp
import numpy as np

from image_DGPs import read_images
from kernels import gaussian_kernel
from KRR_utils import iso_median_heuristic
from utils import Array, Scalar


def _sorted_distance(x: Array, y: Array, p: int) -> Scalar:
    #Wasserstein-p distance between the columns of x and y, averaged jointly over rows and columns
    n = min(x.shape[0], y.shape[0])
    difference = jnp.sort(x[:n], axis=0) - jnp.sort(y[:n], axis=0)
    if p == 1:
        return jnp.abs(difference).mean()
    if p == 2:
        return jnp.sqrt(jnp.square(difference).mean())
    raise ValueError("p must be 1 or 2")

def sliced_wasserstein(X: Array, Y: Array, p: int = 2, n_projections: int = 1000, seed: int = 0) -> Scalar:
    """Sliced Wasserstein-p distance, averaged over random projections, from the first min(n, m) rows of each sample"""
    theta = jax.random.normal(jax.random.key(seed), (n_projections, X.shape[1]), X.dtype)
    theta = theta / jnp.linalg.norm(theta, axis=1, keepdims=True)
    return _sorted_distance(X @ theta.T, Y @ theta.T, p)

def squared_MMD(X: Array, Y: Array, kernel=None) -> Scalar:
    """Unbiased estimate of MMD^2, which can be negative.
    kernel: None for a Gaussian kernel with the isotropic median heuristic of Y, which should be the draws from the truth"""
    if kernel is None:
        kernel = gaussian_kernel(iso_median_heuristic(Y))
    def off_diagonal_mean(Z):
        K, n = kernel.make_distance_matrix(Z, Z), Z.shape[0]
        return (K.sum() - jnp.trace(K)) / (n * (n - 1))
    return off_diagonal_mean(X) + off_diagonal_mean(Y) - 2. * kernel.make_distance_matrix(X, Y).mean()

def evaluate_samples(X: Array, Y: Array) -> dict:
    """SW1, SW2 and MMD^2 between samples X and draws from the truth Y"""
    return {"SW1": float(sliced_wasserstein(X, Y, 1)), "SW2": float(sliced_wasserstein(X, Y, 2)),
            "MMD2": float(squared_MMD(X, Y))}

def evaluate_images(X: Array, Y: Array) -> dict:
    """Metrics for the CMNIST images of image_DGPs.py. 
    X: samples, Y: draws from the truth, both flattened.

    colour_mean, colour_std: mean and standard deviation of the red share R/(R+B), after removing the background
    colour_W2: Wasserstein-2 distance between the laws of R/(R+B)
    sixes, sixes_blue, sixes_red: proportion of 6s, overall and among digits with a blue or a red stroke
    haze: see read_images; about 0.05 for real images
    """
    X, Y = jnp.clip(X, 0., 1.), jnp.clip(Y, 0., 1.)
    x, y = read_images(X), read_images(Y)
    six, blue = x["digit"] > 0.5, x["stroke_hue"] < 0.5
    share = lambda mask: float(six[mask].mean()) if mask.any() else float("nan")
    return {**evaluate_samples(X, Y),
            "colour_mean": float(x["hue"].mean()), "colour_std": float(x["hue"].std(ddof=1)),
            "colour_W2": float(_sorted_distance(jnp.asarray(x["hue"])[:, None], jnp.asarray(y["hue"])[:, None], 2)),
            "sixes": float(six.mean()), "sixes_blue": share(blue), "sixes_red": share(~blue),
            "blue": float(blue.mean()), "haze": float(x["haze"].mean())}


class FID:
    """Frechet Inception distance with torchvision's Inception v3.
    Needs torch and torchvision, and downloads the Inception weights on first use.

        fid = FID(Y_truth)
        fid(samples)
    """
    def __init__(self, reference: Array, batch: int = 32, device: str = None):
        import torch
        from torchvision.models import Inception_V3_Weights, inception_v3
        self.torch, self.batch = torch, batch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        model.fc, model.dropout = torch.nn.Identity(), torch.nn.Identity()
        self.model = model.to(self.device).eval()
        self.reference = self.features(reference)

    def features(self, images: Array):
        """(n, 2048) Inception features of flattened images (n, 28*28*3)"""
        torch = self.torch
        images = torch.tensor(np.clip(np.asarray(images, np.float32), 0., 1.).reshape(-1, 28, 28, 3)).permute(0, 3, 1, 2)
        mean, std = (torch.tensor(v, device=self.device).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), self.batch):
                x = torch.nn.functional.interpolate(images[i:i + self.batch].to(self.device), size=(299, 299), mode="bilinear",
                                                    align_corners=False, antialias=True)
                out.append(self.model((x - mean) / std).flatten(1).cpu())
        return torch.cat(out).double()

    def __call__(self, images: Array) -> float:
        return frechet_distance(self.features(images).numpy(), self.reference.numpy())

def frechet_distance(F: Array, G: Array) -> float:
    """Exact Frechet distance between Gaussians fitted to the rows of F and G, without a matrix square root:
    tr((S_F S_G)^(1/2)) is the nuclear norm of F G^T for centred and scaled F and G"""
    mean_term = np.sum((F.mean(axis=0) - G.mean(axis=0))**2)
    F, G = ((Z - Z.mean(axis=0)) / np.sqrt(len(Z) - 1) for Z in (F, G))
    nuclear = np.linalg.svd(F @ G.T, compute_uv=False).sum()
    return float(max(mean_term + np.sum(F**2) + np.sum(G**2) - 2. * nuclear, 0.))
