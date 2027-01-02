"""Compare the JPG and DICOM versions of about 1,000 MIMIC-CXR images at low resolution, before downloading the full dataset.

    1. select  : choose the images and write the lists of files to download
    2. encode  : shrink both versions of every image and encode them with MedVAE. Needs torch, medvae, pydicom
    3. compare : compare the versions. Needs jax and scikit-learn, as the rest of this repository

    python mimic_pilot.py select --cxr_dir data/mimic/cxr --mimiciv_dir data/mimic/iv --reports data/mimic/cxr/mimic-cxr-reports.zip
    (download the files in jpg_urls.txt and dicom_urls.txt: select prints the commands)
    python mimic_pilot.py encode
    python mimic_pilot.py compare

encode is best run in its own environment. MedVAE 0.1.7 does not work with the newest torch, and this combination was tested:
    pip install "torch==2.8.*" "torchvision==0.23.*" medvae==0.1.7 pydicom joblib

PRIVATE: everything in --dir (data/mimic/pilot) is patient data, including the lists of files and examples_PRIVATE.png.
results/MIMIC/pilot.txt contains only averages over many images, so it is safe to share.

The images are chosen at random from the groups used in the DGP (see mimic_counts.py), with the same number for every combination of effusion (E),
cardiomegaly (H), age band and sex as far as possible, and at most one per patient. So E and H are not related to age, sex or each other.

Versions of each image, all with size x size pixels in [0,1]:
    jpg        : the JPG, which has 8 bits and was histogram equalised by the authors of MIMIC-CXR-JPG
    dicom_equal: the DICOM, processed in the same way but never compressed. Differences from jpg come from the compression
    dicom      : the DICOM without equalisation, scaled linearly between two percentiles of its pixels
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

VERSIONS = ("jpg", "dicom_equal", "dicom")
URLS = {"jpg": "https://physionet.org/files/mimic-cxr-jpg/2.1.0/", "dicom": "https://physionet.org/files/mimic-cxr/2.1.0/"}
SUFFIX = {"jpg": ".jpg", "dicom": ".dcm"}


"""1. Choosing the images
-----------------------------------------------------------------------------------------------------------------"""

def image_path(row, kind):
    """Path of an image within the dataset, which starts with files/"""
    return f"files/p{str(row.subject_id)[:2]}/p{row.subject_id}/s{row.study_id}/{row.dicom_id}{SUFFIX[kind]}"

def choose(studies, n_per_group, seed=0):
    """At most n_per_group studies from each (E, H) group, spread evenly over age bands and sexes, with at most one per patient"""
    cells = ["E", "H", "age_band", "sex"]
    shuffled = studies.sample(frac=1, random_state=seed)
    n_cells = studies.groupby(["age_band", "sex"]).ngroups
    #the scarcest groups choose their patients first
    used, chosen = set(), []
    for cell in studies.groupby(cells).subject_id.nunique().sort_values(kind="stable").index:
        rows = shuffled[(shuffled[cells] == list(cell)).all(axis=1) & ~shuffled.subject_id.isin(used)]
        rows = rows.drop_duplicates("subject_id").head(-(-n_per_group // n_cells))
        used.update(rows.subject_id)
        chosen.append(rows)
    return pd.concat(chosen).sort_values("study_id").reset_index(drop=True)

def select(args):
    from mimic_counts import assign_labels, load_studies, read_sizes
    studies, _ = load_studies(args.cxr_dir, args.mimiciv_dir, args.age_bands, args.view)
    studies = assign_labels(studies, "unmentioned H").dropna(subset=["E", "H"])
    sizes, _ = read_sizes(args.reports, studies.study_id[studies.E == 1])
    studies["size"] = studies.study_id.map(sizes)
    studies = studies[(studies.E == 0) | studies["size"].isin(["moderate", "large"])]
    chosen = choose(studies.astype({"E": int, "H": int, "age_band": int}), args.n_per_group)

    args.dir.mkdir(parents=True, exist_ok=True)
    chosen[["subject_id", "study_id", "dicom_id", "E", "H", "age_band", "sex"]].to_csv(args.dir / "images.csv", index=False)
    for kind, url in URLS.items():
        (args.dir / f"{kind}_urls.txt").write_text("".join(f"{url}{image_path(row, kind)}\n" for row in chosen.itertuples()))
    print(f"{len(chosen)} images, each from a different patient:\n{chosen.groupby(['E', 'H']).size().unstack().to_string()}")
    print("\nDownload them with the commands below (your PhysioNet username in place of YOUR_USERNAME)."
          "\nIf a download stops, run the same command again and it continues.\n")
    for kind in URLS:
        print(f"wget -N -c -x -nH --cut-dirs=3 -nv --user YOUR_USERNAME --ask-password -P {args.dir / kind} -i {args.dir / kind}_urls.txt\n")


"""2. Shrinking and encoding
-----------------------------------------------------------------------------------------------------------------"""

def equalise(x):
    """Histogram equalisation of an array of 8-bit integers, as in OpenCV's equalizeHist"""
    counts = np.bincount(x.ravel(), minlength=256)
    below = counts.cumsum()
    first = below[np.flatnonzero(counts)[0]]
    if first == x.size:
        return x
    return np.clip(np.rint((below - first) * (255. / (x.size - first))), 0, 255).astype(np.uint8)[x]

def shrink(x, size, fit):
    """Resize a 2D array with values in [0,1] to (size, size) without changing its proportions.
    fit: "pad" adds black bars to the shorter side, "crop" cuts the ends off the longer side"""
    from PIL import Image
    h, w = x.shape
    scale = size / (max(h, w) if fit == "pad" else min(h, w))
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    #PIL averages over all the pixels that it merges, so this does not alias
    x = np.asarray(Image.fromarray(x.astype(np.float32)).resize((new_w, new_h), Image.Resampling.BICUBIC))
    if fit == "pad":
        out = np.zeros((size, size), np.float32)
        top, left = (size - new_h) // 2, (size - new_w) // 2
        out[top:top + new_h, left:left + new_w] = x
    else:
        top, left = (new_h - size) // 2, (new_w - size) // 2
        out = x[top:top + size, left:left + size]
    return np.clip(out, 0., 1.)

def read_jpg(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("L"), np.float32) / 255.

def read_dicom(path, percentiles=(0.5, 99.5)):
    """The DICOM processed like the JPGs of MIMIC-CXR-JPG but without the compression, and scaled linearly between two percentiles. Both are in [0,1]"""
    import pydicom
    file = pydicom.dcmread(path)
    x = file.pixel_array.astype(np.float32)
    if x.ndim != 2:
        raise ValueError(f"expected a single greyscale image, not an array of shape {x.shape}")
    x = x - x.min()
    if x.max() == 0:
        raise ValueError("the image is blank")
    x = x / x.max()
    if file.PhotometricInterpretation == "MONOCHROME1":     #stored with its colours inverted
        x = 1. - x
    low, high = np.percentile(x, percentiles)
    return equalise((255. * x).astype(np.uint8)) / 255., np.clip((x - low) / max(high - low, 1e-6), 0., 1.)

def read_versions(row, directory, size, fit):
    """(3, size, size), in the order of VERSIONS"""
    jpg = read_jpg(directory / "jpg" / image_path(row, "jpg"))
    return np.stack([shrink(x, size, fit) for x in (jpg, *read_dicom(directory / "dicom" / image_path(row, "dicom")))])

class MedVAE:
    """Encoder and decoder of a 2D MedVAE model, for images (n, size, size) in [0,1]. Downloads the public weights from Hugging Face on first use"""
    def __init__(self, name):
        import torch
        from medvae import MVAE
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = MVAE(model_name=name, modality="xray").model.to(self.device).eval()
        self.channels = self.model.encoder.conv_in.in_channels

    def __call__(self, images, batch=32):
        """returns: latents (the means, so that they are not random) and reconstructions in [0,1]"""
        latents, decoded = [], []
        with self.torch.no_grad():
            for i in range(0, len(images), batch):
                x = self.torch.as_tensor(images[i:i + batch], dtype=self.torch.float32, device=self.device)
                z = self.model.encode(2. * x[:, None].repeat(1, self.channels, 1, 1) - 1.).mean
                y = self.model.decode(z).mean(dim=1)
                latents.append(z.cpu().numpy())
                decoded.append(((y + 1.) / 2.).clamp(0., 1.).cpu().numpy())
        return np.concatenate(latents), np.concatenate(decoded)

def encode(args):
    from joblib import Parallel, delayed
    table = pd.read_csv(args.dir / "images.csv")
    def read(row):
        try:
            return read_versions(row, args.dir, args.size, args.fit)
        except Exception as error:
            return f"{type(error).__name__}: {str(error).splitlines()[0] if not isinstance(error, FileNotFoundError) else 'not downloaded'}"
    images = Parallel(n_jobs=args.n_jobs)(delayed(read)(row) for row in table.itertuples())
    ok = np.array([not isinstance(x, str) for x in images])
    print(f"read {ok.sum()} of {len(ok)} images")
    for error, count in pd.Series([x for x in images if isinstance(x, str)], dtype=object).value_counts().items():
        print(f"    {count} failed with {error}")
    if not ok.any():
        raise SystemExit("no image could be read in both versions: check the downloads")
    images = np.stack([x for x in images if not isinstance(x, str)], axis=1)
    vae = MedVAE(args.model)
    print(f"encoding with {args.model} on {vae.device}")
    latents, decoded = zip(*(vae(x) for x in images))
    np.savez(args.dir / "arrays.npz", images=images, latents=np.stack(latents), decoded=np.stack(decoded), kept=ok, model=args.model, fit=args.fit)
    print(f"saved {args.dir / 'arrays.npz'}, with latents of shape {latents[0].shape[1:]}. PRIVATE, do not share")


"""3. Comparing
-----------------------------------------------------------------------------------------------------------------"""

def psnr(x, y):
    """Peak signal to noise ratio of each image, for values in [0,1]"""
    return -10. * np.log10(np.maximum(np.square(x - y).mean(axis=(1, 2)), 1e-10))

def correlation(x, y):
    x, y = (a.reshape(len(a), -1) - a.reshape(len(a), -1).mean(axis=1, keepdims=True) for a in (x, y))
    return (x * y).sum(axis=1) / np.sqrt(np.square(x).sum(axis=1) * np.square(y).sum(axis=1))

def unexplained(x, y):
    """Squared error of y as a share of the variance of x. Unlike PSNR this can be compared between versions with different contrast"""
    return np.square(x - y).mean(axis=(1, 2)) / x.var(axis=(1, 2))

def principal_components(F, k=50):
    """The first k principal components of the rows of F (n, d), each with variance 1. Fast if d is much larger than n"""
    F = F - F.mean(axis=0)
    values, vectors = np.linalg.eigh((F @ F.T).astype(float))
    kept = values[::-1][:k] > 1e-8 * values[-1]
    return vectors[:, ::-1][:, :k][:, kept] * np.sqrt(len(F))

def classifier_scores(Z, label, strata, seed=0):
    """Out of fold scores of a logistic regression on the features Z, from 5-fold crossvalidation"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Z, strata))
    return cross_val_predict(LogisticRegression(max_iter=2000), Z, label, cv=folds, method="decision_function")

def auc(score, label):
    from scipy.stats import rankdata
    ranks, n1 = rankdata(score), label.sum()
    return (ranks[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(label) - n1))

def compare_auc(scores, baseline, label, n_boot=1000, seed=0):
    """AUC, and a 95% bootstrap interval for its difference from the AUC of the baseline scores on the same images"""
    rng, n = np.random.default_rng(seed), len(label)
    draws = [rng.integers(n, size=n) for _ in range(n_boot)]
    difference = [auc(scores[i], label[i]) - auc(baseline[i], label[i]) for i in draws]
    return auc(scores, label), np.percentile(difference, [2.5, 97.5])

def permutation_z(K, label, strata, n_permutations=500, seed=0):
    """How clearly MMD separates label=1 from label=0: (MMD^2 - mean)/sd, where the mean and sd are over permutations of the label within strata.
    K: gram matrix of all the images. It is the same test statistic for every version, so the values can be compared"""
    rng = np.random.default_rng(seed)
    K = K - np.diag(np.diag(K))
    def mmd2(L):    #unbiased, for every column of L
        n1, n0 = L[:, 0].sum(), (1 - L[:, 0]).sum()
        KL, K0 = K @ L, K @ (1 - L)
        return (L * KL).sum(0) / (n1 * (n1 - 1)) + ((1 - L) * K0).sum(0) / (n0 * (n0 - 1)) - 2 * (L * K0).sum(0) / (n1 * n0)
    permuted = np.tile(label.astype(float)[:, None], (1, n_permutations + 1))
    for stratum in np.unique(strata):
        rows = np.flatnonzero(strata == stratum)
        permuted[rows, 1:] = rng.permuted(permuted[rows, 1:], axis=0)
    values = mmd2(permuted)
    return (values[0] - values[1:].mean()) / values[1:].std(ddof=1)

def save_examples(path, table, images, decoded, n=8):
    """PRIVATE: two images of each group, in all versions and with the reconstruction of each"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = np.concatenate([np.flatnonzero((table.E == e) & (table.H == h))[:n // 4] for e, h in product((0, 1), (0, 1))])
    fig, axes = plt.subplots(len(rows), 6, figsize=(15, 2.6 * len(rows)), squeeze=False)
    for ax, i in zip(axes, rows):
        for k, version in enumerate(VERSIONS):
            ax[2 * k].imshow(images[k, i], cmap="gray", vmin=0, vmax=1)
            ax[2 * k + 1].imshow(decoded[k, i], cmap="gray", vmin=0, vmax=1)
        ax[0].set_ylabel(f"effusion {table.E[i]}\ncardiomegaly {table.H[i]}")
    for k, version in enumerate(VERSIONS):
        axes[0, 2 * k].set_title(version)
        axes[0, 2 * k + 1].set_title(f"{version}, after the VAE")
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

def compare(args):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from kernels import gaussian_kernel, scaled_IMQ_kernel
    from KRR_utils import iso_median_heuristic
    from mimic_counts import Report
    say = Report()
    data = np.load(args.dir / "arrays.npz")
    images, latents, decoded = data["images"], data["latents"], data["decoded"]
    table = pd.read_csv(args.dir / "images.csv")[data["kept"]].reset_index(drop=True)
    n = len(table)
    say(f"{n} images of {images.shape[-1]}x{images.shape[-1]} pixels ({data['fit']}), encoded with {data['model']} to {'x'.join(map(str, latents.shape[2:]))}"
        f"\n{', '.join(f'{k}: {int(table[k].sum())} positive' for k in 'EH')}")
    for k in "EH":
        if min(table[k].sum(), n - table[k].sum()) < 50:
            raise SystemExit("too few images of each kind to compare the versions: download more of them")

    middle = lambda v: {"median": f"{np.median(v):.3f}", "worst 5%": f"{np.percentile(v, 5):.3f}"}
    say.table("1. Pixels: JPG against the DICOM", pd.DataFrame({
        (version, name): middle(f(images[0], images[k])) for k, version in enumerate(VERSIONS) if k for name, f in (("PSNR", psnr), ("correlation", correlation))}).T)
    say("dicom_equal should be almost equal to jpg. If not, the processing differs from that of MIMIC-CXR-JPG")

    say.table("2. Reconstruction by the VAE", pd.DataFrame({
        version: {"PSNR": f"{np.median(psnr(images[k], decoded[k])):.1f}", "unexplained variance": f"{np.median(unexplained(images[k], decoded[k])):.2%}"}
        for k, version in enumerate(VERSIONS)}).T)
    say("medians. Compare the versions by the unexplained variance, because PSNR depends on the contrast")

    spaces = {"pixels": images, "latents": latents, "after the VAE": decoded}
    cell = table.age_band.astype(str) + table.sex
    both = (table.E.astype(str) + table.H.astype(str)).to_numpy()
    #the components do not use the labels, so they can be computed from all the images at once
    components = {space: [principal_components(f.reshape(n, -1)) for f in F] for space, F in spaces.items()}
    rows = {}
    for name, label in (("effusion", "E"), ("cardiomegaly", "H")):
        y = table[label].to_numpy()
        for space in spaces:
            scores = [classifier_scores(Z, y, both) for Z in components[space]]
            for k, version in enumerate(VERSIONS):
                value, (low, high) = compare_auc(scores[k], scores[0], y)
                rows[name, space, version] = {"AUC": f"{value:.3f}", "difference from jpg (95% interval)": "" if k == 0 else f"{low:+.3f} to {high:+.3f}"}
    say.table("3. Can a linear classifier see the labels?", pd.DataFrame(rows).T)
    say("0.5 is guessing and 1 is perfect. If an interval contains 0, the difference could be chance")

    rows = {}
    for space, F in spaces.items():
        for k, version in enumerate(VERSIONS):
            f = jnp.asarray(F[k].reshape(n, -1), float)
            sigma = iso_median_heuristic(f)
            for kernel_name, kernel in (("IMQ", scaled_IMQ_kernel(sigma)), ("Gaussian", gaussian_kernel(sigma))):
                K = np.asarray(kernel.make_distance_matrix(f, f))
                rows[space, kernel_name, version] = {
                    name: f"{permutation_z(K, table[label].to_numpy(), (cell + table[other].astype(str)).to_numpy()):.1f}"
                    for name, label, other in (("effusion", "E", "H"), ("cardiomegaly", "H", "E"))}
    say.table("4. Does MMD separate the groups?", pd.DataFrame(rows).T)
    say("z-scores of MMD^2 against random labels, with age, sex and the other condition held fixed. Above about 3 is a clear difference, and larger is better")

    save_examples(args.dir / "examples_PRIVATE.png", table, images, decoded)
    out = Path("results") / "MIMIC"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.kw}.txt").write_text("\n".join(say.lines) + "\n")
    print(f"\nSaved to {out / args.kw}.txt, which contains only averages, so you can share it"
          f"\nPRIVATE, do not share: examples of the images are in {args.dir / 'examples_PRIVATE.png'}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    parsers = {f.__name__: steps.add_parser(f.__name__) for f in (select, encode, compare)}
    for p in parsers.values():
        p.add_argument("--dir", type=Path, default=Path("data/mimic/pilot"), help="directory for the images. It must be private and ignored by git")
    p = parsers["select"]
    p.add_argument("--cxr_dir", required=True, help="directory with the metadata and label files of MIMIC-CXR-JPG")
    p.add_argument("--mimiciv_dir", required=True, help="directory with the MIMIC-IV table patients, or with hosp/ in it")
    p.add_argument("--reports", required=True, help="mimic-cxr-reports.zip or .tar.gz")
    p.add_argument("--n_per_group", type=int, default=250, help="images for each combination of E and H")
    p.add_argument("--age_bands", type=int, nargs="+", default=[50, 60, 70, 80], help="where each age band after the first starts")
    p.add_argument("--view", default="AP", choices=["any", "AP", "PA"])
    p = parsers["encode"]
    p.add_argument("--size", type=int, default=256, help="height and width in pixels")
    p.add_argument("--fit", default="pad", choices=["pad", "crop"], help="how to make the images square. crop can cut off the edges of the lungs")
    p.add_argument("--model", default="medvae_8_4_2d", help="name of a 2D MedVAE model")
    p.add_argument("--n_jobs", type=int, default=4, help="processes for reading the images")
    parsers["compare"].add_argument("--kw", default="pilot", help="filename keyword")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    {"select": select, "encode": encode, "compare": compare}[args.step](args)
