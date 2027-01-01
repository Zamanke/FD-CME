"""Count the MIMIC-CXR images available for each group of the front door DGP with chest X-ray outcomes. Needs no images.

In that DGP, each outcome is a real frontal X-ray drawn from the group that matches (E, H, X):
    E : pleural effusion, caused by the mediator
    H : cardiomegaly, caused by the unobserved confounder
    X : observed covariates, which are age band and sex, with or without BMI band or view (AP/PA)
This script joins the label files to MIMIC-IV, counts the studies and patients in every group and compares them with the
number that the DGP would need (see group_probabilities, whose coefficients are provisional).

Files needed, as .csv or .csv.gz:
    --cxr_dir     : mimic-cxr-2.0.0-metadata, mimic-cxr-2.0.0-chexpert and mimic-cxr-2.0.0-negbio, from MIMIC-CXR-JPG
    --mimiciv_dir : patients and omr, from the hosp module of MIMIC-IV (either in this directory or in its hosp/ subdirectory)
    --reports     : optional, mimic-cxr-reports.zip (or .tar.gz) from MIMIC-CXR, to find the sizes of the effusions

    python mimic_counts.py --cxr_dir /path/to/mimic-cxr-jpg --mimiciv_dir /path/to/mimiciv/3.1 --reports /path/to/mimic-cxr-reports.zip

Prints the counts and saves them to results/MIMIC/{kw}.txt, with every group in {kw}_groups.csv. These contain only totals, and counts
from 1 to 9 are shown as "<10", so they are safe to share. --check_severity is the exception: it saves sentences from the reports
to {kw}_severity_check_PRIVATE.csv, which must not leave the cluster.

Labels: E and H are 1 only if CheXpert and NegBio both say so. Uncertain labels and disagreements are dropped. For 0 there are three rules:
    "explicit"      : both labelers found that the report rules it out
    "unmentioned H" : as above for E, but H is also 0 if neither labeler found a mention of it
    "unmentioned"   : E and H are both 0 if neither labeler found a mention
"""
import argparse
import re
import tarfile
import zipfile
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import maximum_flow

LABELS = {"E": "Pleural Effusion", "H": "Cardiomegaly"}
RULES = ("explicit", "unmentioned H", "unmentioned")
COVARIATES = {"age+sex": ["age_band", "sex"], "age+sex+BMI": ["age_band", "sex", "bmi_band"],
              "age+sex+view": ["age_band", "sex", "view"]}
BMI_WINDOWS = (90, 365, 1095) #days between the X-ray and the BMI, for the coverage table
TAR_SHIFT = 0.625 #smoking moves the mean of the tar from -TAR_SHIFT to TAR_SHIFT, in SDs, before the limits are applied
TAR_LIMIT = 2. #the tar lies in [-TAR_LIMIT, TAR_LIMIT]
MIN_COUNT = 10 #smaller counts are not shown


"""Reading the files
-----------------------------------------------------------------------------------------------------------------"""

def find_file(directory, stem):
    """directory/stem.csv(.gz), or the same in directory/hosp. This does not search the image folders, which would take hours"""
    for folder in (Path(directory), Path(directory) / "hosp"):
        for suffix in (".csv.gz", ".csv"):
            if (folder / (stem + suffix)).exists():
                return folder / (stem + suffix)
    raise FileNotFoundError(f"{stem}.csv.gz is not in {directory} or {Path(directory) / 'hosp'}")

def read_studies(cxr_dir):
    """One row per study with a frontal image: subject_id, study_id, view, date. returns: studies, {step: (images, studies, patients)}"""
    images = pd.read_csv(find_file(cxr_dir, "mimic-cxr-2.0.0-metadata"),
                         usecols=["dicom_id", "subject_id", "study_id", "ViewPosition", "StudyDate"])
    size = lambda d: (len(d), d.study_id.nunique(), d.subject_id.nunique())
    flow = {"all images": size(images)}
    images = images[images.ViewPosition.isin(["AP", "PA"])]
    flow["frontal images"] = size(images)
    #use the PA image if a study has both, and always the same one if it has several
    studies = images.sort_values(["ViewPosition", "dicom_id"], ascending=[False, True]).drop_duplicates("study_id")
    studies = studies.rename(columns={"ViewPosition": "view"})
    studies["date"] = pd.to_datetime(studies.StudyDate.astype(str), format="%Y%m%d")
    return studies[["subject_id", "study_id", "view", "date"]], flow

def read_labels(cxr_dir):
    """{E,H}_{chexpert,negbio}, each 1, 0, -1 (uncertain) or nan (not mentioned), by study_id"""
    out = []
    for labeler in ("chexpert", "negbio"):
        df = pd.read_csv(find_file(cxr_dir, f"mimic-cxr-2.0.0-{labeler}"), usecols=["study_id", *LABELS.values()])
        out.append(df.set_index("study_id").rename(columns={v: f"{k}_{labeler}" for k, v in LABELS.items()}))
    return out[0].join(out[1], how="inner")

def add_demographics(studies, mimiciv_dir, age_bands):
    """Sex and age at the time of the X-ray. Studies of patients who are not in MIMIC-IV get nan"""
    patients = pd.read_csv(find_file(mimiciv_dir, "patients"), usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    studies = studies.merge(patients, on="subject_id", how="left", validate="many_to_one")
    #ages over 89 are recorded as 91, so the last band must start at 80 or below
    studies["age"] = studies.anchor_age + studies.date.dt.year - studies.anchor_year
    studies["age_band"] = band(studies.age, [18, *age_bands])
    return studies.rename(columns={"gender": "sex"}).drop(columns=["anchor_age", "anchor_year"])

def read_bmi(mimiciv_dir, subjects):
    """Every plausible BMI of these patients: subject_id, bmi_date, bmi"""
    chunks = pd.read_csv(find_file(mimiciv_dir, "omr"), usecols=["subject_id", "chartdate", "result_name", "result_value"],
                         dtype={"result_value": str}, chunksize=10**6)
    bmi = pd.concat([c[c.result_name.isin(["BMI (kg/m2)", "BMI"]) & c.subject_id.isin(subjects)] for c in chunks])
    bmi = pd.DataFrame({"subject_id": bmi.subject_id, "bmi_date": pd.to_datetime(bmi.chartdate),
                        "bmi": pd.to_numeric(bmi.result_value, errors="coerce")})
    return bmi[bmi.bmi.between(10, 80)]

def add_bmi(studies, bmi, bmi_bands, window):
    """The BMI measured closest to the X-ray. bmi_days is how far apart they are, and bmi_band is nan if it is over window"""
    studies = pd.merge_asof(studies.sort_values("date"), bmi.sort_values("bmi_date"), left_on="date", right_on="bmi_date",
                            by="subject_id", direction="nearest")
    studies["bmi_days"] = (studies.date - studies.bmi_date).abs().dt.days
    studies["bmi_band"] = band(studies.bmi, [0, *bmi_bands]).where(studies.bmi_days <= window)
    return studies.drop(columns="bmi_date")

def band(x, edges):
    """Index of the band [edges[k], edges[k+1]) that x is in. The last band has no upper limit. nan below the first edge"""
    k = np.searchsorted(edges, x.to_numpy(float), side="right") - 1.
    return pd.Series(np.where(x.isna() | (k < 0), np.nan, k), index=x.index)

def band_names(edges):
    return [f"<{edges[0]}", *(f"{a} to <{b}" for a, b in zip(edges, edges[1:])), f"{edges[-1]}+"]


"""Sizes of the effusions, from the reports
-----------------------------------------------------------------------------------------------------------------"""

SIZES = {"large": ("large", "massive", "substantial", "severe", "extensive"),
         "moderate": ("moderate", "moderately", "medium"),
         "small": ("small", "tiny", "trace", "minimal", "mild", "slight", "minor", "subtle")}
RANK = {"unsized": 0, "small": 1, "moderate": 2, "large": 3}
_SIZE_OF = {word: size for size, words in SIZES.items() for word in words}
_SIZE = "|".join(_SIZE_OF)
_EFFUSION = r"(?:effusions?|pleural fluid)"
#words allowed between the size and "effusion", so that the size in "moderate cardiomegaly and effusion" is not used
_BETWEEN = (r"(?:(?:a|an|the|left|right|bilateral|bibasilar|basilar|basal|sided|side|lateral|posterior|sized|size|in|pleural|new|stable|unchanged|"
            r"persistent|residual|chronic|loculated|partially|layering|subpulmonic|simple|and|to|or|greater|than|amount|of|volume|"
            rf"likely|probable|{_SIZE})\s+)")
_BEFORE = re.compile(rf"\b({_SIZE})\s+{_BETWEEN}{{0,8}}{_EFFUSION}\b")
_AFTER = re.compile(rf"\b{_EFFUSION}\s+(?:(?:is|are|was|now|remains?|appears?|which|again|still|currently|at\s+least|to\s+be)\s+){{1,3}}({_SIZE})\b")
#"effusions, large on the right", but not "effusion, moderate cardiomegaly"
_LISTED = re.compile(rf"\b{_EFFUSION}\s*,\s*({_SIZE})(?=\s+(?:on|in|at)\b|\s*$)")
_NEGATION = re.compile(r"\b(?:no|without|nor|not|neither)\b")

def _negated(before):
    """Whether the text before a size in the same sentence negates it, as in "no pneumothorax or large effusion" """
    nearby = " ".join(before.rsplit(",", 1)[-1].split()[-3:])
    in_list = re.search(r"\b(?:or|nor)\s*(?:a\s+)?$", before) is not None
    return _NEGATION.search(before if in_list else nearby) is not None

def effusion_sentences(report):
    """The sentences of the findings and impression that mention a pleural effusion, in lower case"""
    sections = re.split(r"(?i)\b(?=(?:findings|impression)\s*:)", report)
    text = " ".join(sections[1:] if len(sections) > 1 else sections).lower()
    sentences = re.split(r"(?<!\d)[.;:]|[.;:](?!\d)", re.sub(r"[\s\-/]+", " ", text))
    return [s.strip() for s in sentences if re.search(_EFFUSION, s) and "pericardial effusion" not in s]

def effusion_size(report):
    """Size of the largest effusion in a report, or "unsized". Only use this for reports that are labelled as positive"""
    found = "unsized"
    for sentence in effusion_sentences(report):
        if re.search(r"\bresol(?:ved|ution)\b", sentence):
            continue
        words = [m[1] for pattern in (_AFTER, _LISTED) for m in pattern.finditer(sentence)]
        for m in _BEFORE.finditer(sentence):
            if not _negated(sentence[:m.start()]):
                #"small to moderate" and "moderate right and small left": use every size in the phrase
                words += re.findall(rf"\b(?:{_SIZE})\b", m[0])
        found = max([found, *(_SIZE_OF[w] for w in words)], key=RANK.get)
    return found

def iterate_reports(path):
    """(study_id, text) for each report in the archive"""
    study = lambda name: re.search(r"(?:^|/)s(\d+)\.txt$", name)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if m := study(name):
                    yield int(m[1]), archive.read(name).decode("utf-8", "replace")
    else:
        with tarfile.open(path, "r|*") as archive:
            for member in archive:
                if member.isfile() and (m := study(member.name)):
                    yield int(m[1]), archive.extractfile(member).read().decode("utf-8", "replace")

def read_sizes(path, positive, n_check=0, seed=0):
    """Effusion sizes of the studies in positive, by study_id, and n_check examples of the sentences that they were read from"""
    positive = set(positive)
    check = set(np.random.default_rng(seed).permutation(sorted(positive))[:n_check].tolist())
    sizes, examples = {}, []
    for study_id, report in iterate_reports(path):
        if study_id in positive:
            sizes[study_id] = effusion_size(report)
            if study_id in check:
                examples.append({"study_id": study_id, "size": sizes[study_id], "sentences": " | ".join(effusion_sentences(report))})
    return pd.Series(sizes, name="size", dtype=object), pd.DataFrame(examples)


"""Groups
-----------------------------------------------------------------------------------------------------------------"""

def assign_labels(studies, rule):
    """E and H as 1, 0 or nan (not used)"""
    out = {}
    for k in LABELS:
        a, b = studies[f"{k}_chexpert"], studies[f"{k}_negbio"]
        negative = (a == 0) & (b == 0)
        if rule == "unmentioned" or (rule == "unmentioned H" and k == "H"):
            #a labeler that found no mention agrees with one that found a negative mention
            negative = ((a == 0) | a.isna()) & ((b == 0) | b.isna())
        out[k] = np.select([(a == 1) & (b == 1), negative], [1., 0.], np.nan)
    return studies.assign(**out)

def group_probabilities(X, policy, n_bands, u_scale=3.):
    """P(E=e, H=h | X) in the DGP, with A as observed (policy="observed") or fixed (policy=0 or 1).

        V ~ N(0,1),  A ~ Bernoulli(sigmoid(0.8 age + 0.4 sex + 0.3 z + u_scale V)),
        M ~ N(TAR_SHIFT (2A-1) + 0.1 age, 1) restricted to [-TAR_LIMIT, TAR_LIMIT],
        E ~ Bernoulli(sigmoid(-1.5 + 2.2M + age + 0.3 z + 0.8V)),
        H ~ Bernoulli(sigmoid(-1.5 + 2V + age + 0.3 z))
    where age is the band scaled to [-1,1], sex is -1 or 1 and z is the centred BMI band or view.
    M is the tar. Its limits keep the front door weights p(M|a',X) / p(M|a,X) bounded.

    X : one row per covariate group. returns: (len(X), 2, 2), computed by quadrature over V and M
    """
    sigmoid = lambda t: 1. / (1. + np.exp(-t))
    columns = list(X.columns)
    centred = lambda c: X[c].map({"AP": 1, "PA": 0} if c == "view" else float).to_numpy(float) - (n_bands[c] - 1) / 2
    age = (centred("age_band") / max((n_bands["age_band"] - 1) / 2, 0.5))[:, None]
    sex = np.where(X.sex == "M", 1., -1.)[:, None]
    z = sum((centred(c) for c in columns if c not in ("age_band", "sex")), np.zeros(len(X)))[:, None]

    nodes, w = np.polynomial.hermite_e.hermegauss(60)
    w = w / w.sum()
    V = nodes[None]
    p_a1 = sigmoid(0.8 * age + 0.4 * sex + 0.3 * z + u_scale * V) if policy == "observed" else np.full((len(X), V.size), float(policy))
    tar, w_tar = np.polynomial.legendre.leggauss(60)
    tar, w_tar = TAR_LIMIT * tar, TAR_LIMIT * w_tar
    e1_given_tar = sigmoid(-1.5 + 2.2 * tar + age[..., None] + 0.3 * z[..., None] + 0.8 * V[..., None])
    def p_e1(a):
        density = w_tar * np.exp(-0.5 * (tar - TAR_SHIFT * (2 * a - 1) - 0.1 * age) ** 2)
        return (e1_given_tar * (density / density.sum(axis=1, keepdims=True))[:, None]).sum(axis=-1)
    e1 = p_a1 * p_e1(1) + (1. - p_a1) * p_e1(0)
    h1 = sigmoid(-1.5 + 2. * V + age + 0.3 * z)
    return np.stack([np.stack([((e1 if e else 1. - e1) * (h1 if h else 1. - h1) * w).sum(axis=1) for h in (0, 1)], axis=1)
                     for e in (0, 1)], axis=1)

def count_groups(labelled, population, covariates, n_bands, u_scale):
    """Studies and patients in every (E, H, X) group, next to how often the DGP draws from it.

    labelled   : studies with E and H
    population : all studies with these covariates, whose distribution of X is the one used in the DGP
    returns    : one row per group, with the counts studies and patients (a patient can be in several groups), p_obs, the probability
                 of the group for an observed outcome, and p_ref, the sum of its probabilities for Y(0) and Y(1)
                 and the distinct pairs of a patient (numbered from 0) and a group that they have a study in, (n_pairs, 2)
    """
    levels = [["F", "M"] if c == "sex" else ["AP", "PA"] if c == "view" else list(range(n_bands[c])) for c in covariates]
    X = pd.DataFrame(list(product(*levels)), columns=covariates)
    p_x = population.groupby(covariates).size().reindex(pd.MultiIndex.from_frame(X), fill_value=0).to_numpy(float)
    p_x = (p_x / p_x.sum())[:, None, None]
    p_obs = p_x * group_probabilities(X, "observed", n_bands, u_scale)
    p_ref = p_x * (group_probabilities(X, 0, n_bands, u_scale) + group_probabilities(X, 1, n_bands, u_scale))

    groups = pd.concat([X.assign(E=e, H=h, p_obs=p_obs[:, e, h], p_ref=p_ref[:, e, h]) for e in (0, 1) for h in (0, 1)], ignore_index=True)
    keys = ["E", "H", *covariates]
    data = labelled.dropna(subset=keys).merge(groups.reset_index(names="group")[[*keys, "group"]], on=keys)
    pairs = data[["subject_id", "group"]].drop_duplicates()
    groups["studies"] = data.groupby("group").size().reindex(groups.index, fill_value=0)
    groups["patients"] = pairs.groupby("group").size().reindex(groups.index, fill_value=0)
    return groups, np.column_stack((pd.factorize(pairs.subject_id)[0], pairs.group)).astype(int)

def images_needed(groups, n_obs, n_ref):
    """Expected number of images that the DGP draws from each group, for n_obs observed outcomes and n_ref from each of Y(0) and Y(1)"""
    return np.rint(n_obs * groups.p_obs + n_ref * groups.p_ref).to_numpy(int)

def images_supplied(groups, pairs, need, once):
    """How many of the needed images each group can supply, without using an image twice.
    once: use each patient at most once. This is a maximum flow from the patients to the groups, which shares them out as well as possible"""
    if not once:
        return np.minimum(groups.studies.to_numpy(), need)
    n_patients, n_groups = pairs[:, 0].max(initial=-1) + 1, len(groups)
    source, sink = n_patients + n_groups, n_patients + n_groups + 1
    tail = np.concatenate([np.full(n_patients, source), pairs[:, 0], n_patients + np.arange(n_groups)])
    head = np.concatenate([np.arange(n_patients), n_patients + pairs[:, 1], np.full(n_groups, sink)])
    limit = np.concatenate([np.ones(n_patients + len(pairs), int), need]).astype(np.int32)
    graph = coo_array((limit, (tail, head)), shape=(sink + 1, sink + 1)).tocsr()
    flow = maximum_flow(graph, source, sink).flow.tocsr()
    return flow[[sink]].toarray().ravel()[n_patients:n_patients + n_groups] * -1

def largest_n_obs(groups, pairs, n_ref, once, step=100):
    """The largest multiple of step that n_obs can be without any group running out"""
    enough = lambda k: (images_supplied(groups, pairs, need := images_needed(groups, k * step, n_ref), once) == need).all()
    low, high = 0, int(groups.studies.sum()) // step + 1
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if enough(middle) else (low, middle)
    return low * step


"""Printing
-----------------------------------------------------------------------------------------------------------------"""

def hide(count):
    """Count as text, without showing the small ones"""
    return f"<{MIN_COUNT}" if 0 < count < MIN_COUNT else f"{int(count):,}"

class Report:
    """Prints, and keeps what was printed to save it"""
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text, flush=True)
        self.lines.append(str(text))

    def table(self, title, df, **kw):
        self(f"\n{title}\n{'-' * len(title)}\n{df.to_string(**kw)}")

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cxr_dir", required=True, help="directory with the metadata and label files of MIMIC-CXR-JPG")
    parser.add_argument("--mimiciv_dir", required=True, help="directory with the MIMIC-IV tables patients and omr, or with hosp/ in it")
    parser.add_argument("--reports", help="mimic-cxr-reports.zip or .tar.gz")
    parser.add_argument("--age_bands", type=int, nargs="+", default=[50, 60, 70, 80], help="where each age band after the first starts")
    parser.add_argument("--bmi_bands", type=float, nargs="+", default=[25, 30], help="where each BMI band after the first starts")
    parser.add_argument("--bmi_window", type=int, default=365, help="most days between the X-ray and the BMI")
    parser.add_argument("--n_obs", type=int, default=5000, help="observed outcomes in the DGP (2n)")
    parser.add_argument("--n_ref", type=int, default=2000, help="draws from the truth, for each of Y(0) and Y(1)")
    parser.add_argument("--u_scale", type=float, default=3., help="level of unobserved confounding")
    parser.add_argument("--check_severity", type=int, default=0, metavar="N",
                        help="save the effusion sentences of N reports, to check the sizes by hand. PRIVATE: do not share this file")
    parser.add_argument("--kw", default="counts", help="filename keyword")
    args = parser.parse_args()
    for name in ("age_bands", "bmi_bands"):
        if sorted(set(getattr(args, name))) != getattr(args, name):
            parser.error(f"--{name} must be increasing")
    if args.age_bands[0] <= 18 or args.age_bands[-1] > 80:
        parser.error("--age_bands must be above 18, and at most 80 because MIMIC-IV does not give ages over 89")
    if args.check_severity and not args.reports:
        parser.error("--check_severity needs --reports")
    return args

def main():
    args = parse_args()
    say = Report()
    out = Path("results") / "MIMIC"
    out.mkdir(parents=True, exist_ok=True)

    #join the tables
    studies, flow = read_studies(args.cxr_dir)
    studies = add_demographics(studies, args.mimiciv_dir, args.age_bands)
    step = lambda d: (None, len(d), d.subject_id.nunique())
    flow["one frontal image per study"] = (len(studies), *step(studies)[1:])
    studies = studies[studies.sex.notna()]
    flow["patient is in MIMIC-IV"] = (len(studies), *step(studies)[1:])
    studies = studies[studies.age_band.notna()]
    flow["aged 18 or over"] = (len(studies), *step(studies)[1:])
    studies = studies.merge(read_labels(args.cxr_dir), on="study_id", how="inner", validate="one_to_one")
    flow["has labels"] = (len(studies), *step(studies)[1:])
    studies = add_bmi(studies, read_bmi(args.mimiciv_dir, studies.subject_id.unique()), args.bmi_bands, args.bmi_window)
    if studies.empty:
        raise SystemExit("no studies are left after joining the tables: check that the files are from the right datasets\n"
                         + pd.DataFrame(flow, index=["images", "studies", "patients"]).T.to_string())
    say.table("Studies left after each step", pd.DataFrame(flow, index=["images", "studies", "patients"]).T.map(hide))

    #covariates
    rows = {"age " + name: studies.age_band == k for k, name in enumerate(band_names(args.age_bands))}
    rows.update({f"sex {s}": studies.sex == s for s in ("F", "M")})
    rows.update({f"view {v}": studies["view"] == v for v in ("AP", "PA")})
    rows.update({f"BMI {name} (within {args.bmi_window} days)": studies.bmi_band == k for k, name in enumerate(band_names(args.bmi_bands))})
    share = lambda mask: {"studies": hide(mask.sum()), "%": f"{100 * mask.mean():.1f}", "patients": hide(studies.subject_id[mask].nunique())}
    say.table("Covariates", pd.DataFrame({k: share(v) for k, v in rows.items()}).T)
    windows = {f"within {d} days": studies.bmi_days <= d for d in BMI_WINDOWS} | {"at any time": studies.bmi_days.notna()}
    say.table("Studies with a BMI", pd.DataFrame({k: share(v) for k, v in windows.items()}).T)

    #labels
    names = {1.: "positive", 0.: "negative", -1.: "uncertain"}
    for k, label in LABELS.items():
        a, b = (studies[f"{k}_{labeler}"].map(names).fillna("not mentioned") for labeler in ("chexpert", "negbio"))
        say.table(f"{label}: CheXpert (rows) and NegBio (columns)", pd.crosstab(a, b, rownames=[None], colnames=[None]).map(hide))

    #sizes of the effusions
    severities = {"any size": None}
    if args.reports:
        positive = studies.study_id[(studies.E_chexpert == 1) & (studies.E_negbio == 1)]
        sizes, examples = read_sizes(args.reports, positive, args.check_severity)
        studies["size"] = studies.study_id.map(sizes)
        found = studies["size"][studies.study_id.isin(positive)].fillna("report not found")
        say.table("Sizes of the effusions that both labelers found",
                  pd.DataFrame({k: {"studies": hide(n), "%": f"{100 * n / max(len(found), 1):.1f}"} for k, n in found.value_counts().items()}).T)
        severities["moderate or large"] = ("moderate", "large")
        if args.check_severity:
            path = out / f"{args.kw}_severity_check_PRIVATE.csv"
            examples.to_csv(path, index=False)
            print(f"\nPRIVATE, do not share: sentences from {len(examples)} reports are in {path}")

    #groups, for every definition of the labels and every set of covariates
    n_bands = {"age_band": len(args.age_bands) + 1, "bmi_band": len(args.bmi_bands) + 1, "view": 2}
    summary, tables, label_counts = [], [], {}
    for rule, (severity, keep) in product(RULES, severities.items()):
        labelled = assign_labels(studies, rule).dropna(subset=["E", "H"])
        if keep:
            labelled = labelled[(labelled.E == 0) | labelled["size"].isin(keep)]
        label_counts[rule, severity] = {f"E={e}, H={h}": hide(((labelled.E == e) & (labelled.H == h)).sum()) for e in (0, 1) for h in (0, 1)}
        for name, covariates in COVARIATES.items():
            population = studies.dropna(subset=covariates)
            if population.empty:
                continue
            groups, pairs = count_groups(labelled, population, covariates, n_bands, args.u_scale)
            groups["need"] = images_needed(groups, args.n_obs, args.n_ref)
            row = {"negatives": rule, "effusions": severity, "covariates": name, "groups": len(groups), "smallest": hide(groups.studies.min())}
            for once, title in ((False, "all studies"), (True, "one per patient")):
                supplied = images_supplied(groups, pairs, groups.need.to_numpy(), once)
                missing = groups.need - supplied
                #need - missing would give away the counts that are not shown
                groups["missing_once" if once else "missing"] = missing.astype(str).mask((supplied > 0) & (supplied < MIN_COUNT) & (missing > 0),
                                                                                         f"over need-{MIN_COUNT}")
                row.update({f"{title}: short": int((missing > 0).sum()), "% missing" + " " * once: f"{100 * missing.sum() / groups.need.sum():.1f}",
                            "largest n_obs" + " " * once: f"{largest_n_obs(groups, pairs, args.n_ref, once):,}"})
            summary.append(row)
            for column, edges in (("age_band", args.age_bands), ("bmi_band", args.bmi_bands)):
                if column in groups:
                    groups[column] = groups[column].map(dict(enumerate(band_names(edges))))
            tables.append(groups.drop(columns=["p_obs", "p_ref"]).assign(
                studies=groups.studies.map(hide), patients=groups.patients.map(hide),
                negatives=rule, effusions=severity, covariates=name))
    say.table("Studies with each effusion (E) and cardiomegaly (H) label",
              pd.DataFrame(label_counts).T.rename_axis(["negatives", "effusions"]))
    say.table(f"Can every group supply {args.n_obs:,} observed outcomes and {args.n_ref:,} draws from each of Y(0) and Y(1)?",
              pd.DataFrame(summary), index=False)
    say("all studies: a patient can be used more than once.  one per patient: each patient is used at most once"
        "\nshort: groups with too few images.  % missing: share of the needed images that those groups lack"
        "\nlargest n_obs: the most observed outcomes that every group can supply, so the scarcest group sets it. These are expected numbers:"
        "\nthe draws vary by about the square root of the need, so leave some room")

    (out / f"{args.kw}.txt").write_text("\n".join(say.lines) + "\n")
    tables = pd.concat(tables)
    first = ["negatives", "effusions", "covariates", "E", "H"]
    tables[first + [c for c in tables if c not in first]].to_csv(out / f"{args.kw}_groups.csv", index=False)
    print(f"\nSaved to {out / args.kw}.txt and {out / args.kw}_groups.csv. They contain only totals, so you can share them")

if __name__ == "__main__":
    main()
