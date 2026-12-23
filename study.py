"""Study data as arrays, and the agreement statistics used in the paper.

Every annotator placed eight sites on each of the 675 DONs, so site data are arrays of shape
(annotator, DON, site). Lengths are in nm.
"""
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

DESIGNS = ["Triangle", "Rectangle", "Z-shape"]
GROUPS = ["All"] + DESIGNS
DISC = np.stack(np.meshgrid(*[np.linspace(-1, 1, 61)] * 2), axis=-1).reshape(-1, 2)
DISC = DISC[(DISC ** 2).sum(axis=1) <= 1]        # points that fill a circle of radius 1


class Study:
    def __init__(self, tables):
        self.images = pd.read_csv(tables / "images.csv").sort_values("image", ignore_index=True)
        self.dons = pd.read_csv(tables / "dons.csv").sort_values(["image", "don"], ignore_index=True)
        self.dons = self.dons.merge(self.images[["image", "design", "pixels", "nm_per_px"]], on="image")
        self.dons["outline"] = self.dons["outline"].map(lambda s: np.array(json.loads(s), float))
        self.image = self.dons["image"].map({name: i for i, name in enumerate(self.images["image"])}).to_numpy()
        nm = self.dons["nm_per_px"].to_numpy()[:, None]

        sites = pd.read_csv(tables / "sites.csv").sort_values(["annotator", "image", "don", "site"])
        self.annotators = sorted(sites["annotator"].unique())
        grid = lambda column: sites[column].to_numpy(float).reshape(len(self.annotators), len(self.dons), -1)
        self.centre = np.stack([grid("x_px") * nm, grid("y_px") * nm], axis=-1)
        self.radius = grid("radius_px") * nm
        self.occupied = grid("occupied").astype(int)
        self.area_fraction = grid("area_fraction")

        poses = pd.read_csv(tables / "poses.csv").sort_values(["annotator", "image", "don"])
        self.angle = poses["angle_deg"].to_numpy().reshape(len(self.annotators), -1)
        self.reflected = poses["reflected"].to_numpy().reshape(len(self.annotators), -1)

        detections = pd.read_csv(tables / "detections.csv")
        detections["outline"] = detections["outline"].map(lambda s: np.array(json.loads(s), float))
        by_don = dict(list(detections.groupby(["image", "don"])))
        none = detections.iloc[:0]
        self.detections = [by_don.get(key, none) for key in zip(self.dons["image"], self.dons["don"])]

        # Five cross-validation folds over images, stratified by design
        rng, self.fold = np.random.default_rng(1), np.empty(len(self.dons), int)
        for _, names in self.images.groupby("design")["image"]:
            for i, name in enumerate(rng.permutation(names)):
                self.fold[self.dons["image"] == name] = i % 5

    def coverage(self, don):
        """Fraction of each ROI covered by each detected protein of a DON, shape (annotator, site, protein)."""
        nm, outlines = self.dons["nm_per_px"][don], self.detections[don]["outline"]
        points = np.rint((self.centre[:, don, :, None] + self.radius[:, don, :, None, None] * DISC) / nm).astype(int)
        corner = points.min(axis=(0, 1, 2))
        points -= corner
        covered = np.zeros((*points.shape[:2], len(outlines)))
        for i, outline in enumerate(outlines):
            mask = Image.new("1", tuple(int(v) + 1 for v in points.max(axis=(0, 1, 2))))
            ImageDraw.Draw(mask).polygon([tuple(map(int, p)) for p in outline - corner], fill=1, outline=1)
            covered[..., i] = np.asarray(mask)[points[..., 1], points[..., 0]].mean(axis=-1)
        return covered

    def assigned(self, don):
        """Which protein is assigned to which site, same shape as coverage: each protein to the site it covers most,
        and to every other site of which it covers more than half. Proteins that touch no site are not assigned."""
        c = self.coverage(don)
        return (c > 0) & ((c == c.max(axis=1, keepdims=True)) | (c > 0.5))

    def match(self, a, b):
        """For each site of annotator a, the matching site of b on the same DON (-1: none). Sites are matched
        one-to-one by minimising centre distances; the two ROIs must overlap."""
        partner = np.full(self.radius.shape[1:], -1)
        for don in range(len(partner)):
            d = np.linalg.norm(self.centre[a, don][:, None] - self.centre[b, don][None], axis=2)
            i, j = linear_sum_assignment(d)
            near = d[i, j] <= self.radius[a, don][i] + self.radius[b, don][j]
            partner[don, i[near]] = j[near]
        return partner


# Both kappas depend only on sums over sites. Summing once per image makes the bootstrap over images cheap.
def cohen(n, x, y, both):
    """Cohen's kappa from the number of sites, positive calls of each rater and jointly positive calls."""
    observed = (n - x - y + 2 * both) / n
    chance = (x * y + (n - x) * (n - y)) / n ** 2
    return (observed - chance) / (1 - chance)


def fleiss(n, ones, squares, raters=4):
    """Fleiss' kappa from the number of sites and the sums of k and k^2 (k: positive calls on a site)."""
    observed = 1 - 2 * (raters * ones - squares) / (n * raters * (raters - 1))
    p = ones / (n * raters)
    chance = p ** 2 + (1 - p) ** 2
    return (observed - chance) / (1 - chance)


def kappa(x, y):
    """Cohen's kappa of two arrays of binary classifications."""
    return float(cohen(x.size, x.sum(), y.sum(), (x * y).sum()))


def agreement(study, calls, image):
    """Kappa, 95% confidence interval and percentage agreement for all images and per design.
    calls: (site, rater) array of 0/1, Cohen's kappa for two raters and Fleiss' kappa for more."""
    k = calls.sum(axis=1)
    if calls.shape[1] == 2:
        stat, terms = cohen, [np.ones(len(k)), calls[:, 0], calls[:, 1], calls.prod(axis=1)]
    else:
        stat, terms = fleiss, [np.ones(len(k)), k, k ** 2]
    per_image = lambda v: np.bincount(image, v, minlength=len(study.images))
    sums = np.stack([per_image(v) for v in terms])
    agree = per_image((k == 0) | (k == calls.shape[1]))
    result = {}
    for group in GROUPS:
        members = [g.index.to_numpy() for name, g in study.images.groupby("design") if group in ("All", name)]
        rng, every = np.random.default_rng(0), np.concatenate(members)
        draws = np.array([np.concatenate([rng.choice(m, len(m)) for m in members]) for _ in range(1000)])
        low, high = np.percentile(stat(*sums[:, draws].sum(axis=2)), [2.5, 97.5])
        n = sums[0, every].sum()
        result[group] = {"kappa": float(stat(*sums[:, every].sum(axis=1))), "ci": [float(low), float(high)],
                         "agreement": float(agree[every].sum() / n), "n": int(n)}
    return result
