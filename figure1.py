"""Fig. 1: the four steps of the analysis, drawn from the study tables for one image.

Usage: python figure1.py <tables_dir> <images_dir> <out.png>
"""
import sys
from pathlib import Path as File

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle
from matplotlib.path import Path
from scipy.ndimage import map_coordinates

from study import Study

IMAGE, DON = "Triangle_1024px_1", 2
CYAN, ORANGE, GREEN = "#2bd3ff", "#ff8a3d", "#39d98a"
WIDTH, HEIGHT, MARGIN, GAP, TOP = 5.2, 5.28, 0.012, 0.02, 0.958
X, Y = np.meshgrid(np.linspace(-76, 82, 327), np.linspace(-104, 22, 260))    # nm around the binding sites
EXTENT = (X.min(), X.max(), Y.max(), Y.min())


def main(tables, images_dir, out):
    study = Study(tables)
    image = study.images.set_index("image").loc[IMAGE]
    picture = plt.imread(images_dir / f"{IMAGE}.png")[..., :3]
    nm = image["nm_per_px"]
    dons = study.dons.index[study.dons["image"] == IMAGE].to_numpy()
    dons = dons[np.argsort(study.dons["number"][dons])]
    shown = next(i for i in dons if study.dons["number"][i] == DON)

    # Common frame: binding sites 4-8 point to the right, 1-3 lie above. The sites of every DON give its transformation.
    p = study.centre[0, shown]
    right = p[7] - p[3]
    right /= np.linalg.norm(right)
    down = np.array([-right[1], right[0]])
    down *= np.sign(down @ (p[3:].mean(axis=0) - p[:3].mean(axis=0)))
    sites = (p - p.mean(axis=0)) @ np.column_stack([right, down])

    def transformation(don):
        q = study.centre[0, don]
        u, _, v = np.linalg.svd(sites.T @ (q - q.mean(axis=0)))
        return u @ v, q.mean(axis=0)

    def aligned_picture(don):
        turn, centre = transformation(don)
        x, y = ((np.column_stack([X.ravel(), Y.ravel()]) @ turn + centre) / nm).T
        return np.stack([map_coordinates(picture[..., k], [y, x], order=1).reshape(X.shape) for k in range(3)], axis=-1)

    def aligned(points, don):
        turn, centre = transformation(don)
        return (points * nm - centre) @ turn.T

    fig = plt.figure(figsize=(WIDTH, HEIGHT))

    def panel(letter, title, x, top, width, height):
        ax = fig.add_axes([x, top - height, width, height], xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        if letter:
            fig.text(x, top + 0.008, letter, fontsize=10, fontweight="bold", va="bottom")
            fig.text(x + 0.032, top + 0.01, title, fontsize=7.5, va="bottom")
        return ax

    closed = lambda polygon: np.vstack([polygon, polygon[:1]]).T
    ratio = WIDTH / HEIGHT
    bar = dict(color="white", lw=1.8, solid_capstyle="butt")

    # (a) the box drawn by the operator and the DONs found with it
    side = 0.505
    ax = panel("a", "Segmentation from one box", MARGIN, TOP, side, side * ratio)
    left, top = image["roi_x"], image["roi_y"]
    ax.imshow(picture)
    ax.set(xlim=(left, left + image["roi_width"]), ylim=(top + image["roi_height"], top))
    for don in dons:
        ax.plot(*closed(study.dons["outline"][don]), color=CYAN, lw=0.8)
    ax.add_patch(Rectangle((image["box_x0"], image["box_y0"]), image["box_x1"] - image["box_x0"],
                           image["box_y1"] - image["box_y0"], fill=False, ec=ORANGE, lw=1.8))
    ax.plot([left + 30, left + 30 + 200 / nm], [top + image["roi_height"] - 30] * 2, **bar)

    # (b) twelve DONs in the common frame (those far enough from the scan border)
    low, high = np.array([left, top]) + 22, np.array([left + image["roi_width"], top + image["roi_height"]]) - 22
    inside = [i for i in dons if (study.dons["outline"][i].min(axis=0) >= low).all()
              and (study.dons["outline"][i].max(axis=0) < high).all()][:12]
    x0 = MARGIN + side + GAP
    width = (1 - MARGIN - x0 - 2 * 0.006) / 3
    height = width * ratio * np.ptp(Y) / np.ptp(X)
    for k, don in enumerate(inside):
        ax = panel("" if k else "b", "Alignment", x0 + k % 3 * (width + 0.006), TOP - k // 3 * (height + 0.006), width, height)
        ax.imshow(aligned_picture(don), extent=EXTENT, interpolation="bicubic")

    # (c) average of all aligned DONs, outline of the average shape (inside at least half of the DONs) and sites
    width = (1 - 2 * MARGIN - GAP) / 2
    height = width * ratio * np.ptp(Y) / np.ptp(X)
    grid = np.column_stack([X.ravel(), Y.ravel()])
    share = np.mean([Path(aligned(study.dons["outline"][i], i)).contains_points(grid).reshape(X.shape) for i in dons], axis=0)
    ax = panel("c", "Average shape and binding sites", MARGIN, 0.012 + height, width, height)
    ax.imshow(np.mean([aligned_picture(i) for i in dons], axis=0), extent=EXTENT, interpolation="bicubic")
    ax.contour(X, Y, share, [0.5], colors="white", linewidths=1)
    radius = study.radius[0, shown]
    for number, (centre, r) in enumerate(zip(sites, radius), 1):
        ax.add_patch(Circle(centre, r, fill=False, ec="white", lw=0.8))
        ax.text(*centre, str(number), color="white", ha="center", va="center", fontsize=6.5)
    ax.plot([-70, -50], [-97, -97], **bar)

    # (d) detected proteins and occupied sites of one DON
    ax = panel("d", "Detected proteins and occupied sites", MARGIN + width + GAP, 0.012 + height, width, height)
    ax.imshow(aligned_picture(shown), extent=EXTENT, interpolation="bicubic")
    ax.plot(*closed(aligned(study.dons["outline"][shown], shown)), color="white", lw=0.7)
    occupied = study.assigned(shown)[0].any(axis=1)
    for centre, r, full in zip(sites, radius, occupied):
        ax.add_patch(Circle(centre, r, fill=False, ec=GREEN if full else "#d8d8d8", lw=1.5 if full else 0.7, zorder=3 if full else 2))
    for polygon in study.detections[shown]["outline"]:
        ax.plot(*closed(aligned(polygon, shown)), color=CYAN, lw=1)
    ax.plot([-70, -50], [-97, -97], **bar)
    fig.savefig(out, dpi=600, facecolor="white")


if __name__ == "__main__":
    main(*(File(p) for p in sys.argv[1:4]))
