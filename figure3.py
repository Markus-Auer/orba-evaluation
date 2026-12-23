"""Fig. 3: the evaluation explained on one DON: (a) sites matched between two annotators, (b) detected proteins
assigned to sites, (c) the classifications that are compared.

Usage: python figure3.py <tables_dir> <images_dir> <out.png>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from figure4 import BLUE, CYAN, GREEN, ORANGE        # also sets the fonts of Fig. 4
from study import Study

IMAGE, NUMBER = "Triangle_1024px_1", 13               # example DON
FIRST, SECOND = "A3", "A2"                            # annotators shown
ORDER = [3, 2, 1, 8, 7, 6, 5, 4]                      # sites of FIRST as numbered in the figure: upper row, lower row
WIDTH, HEIGHT, YELLOW, DARK = 5.2, 4.15, "#ffe14d", "#333333"


def closed(polygon):
    return np.vstack([polygon, polygon[:1]]).T


def main(tables, images_dir, path):
    study = Study(tables)
    don = np.flatnonzero((study.dons["image"] == IMAGE) & (study.dons["number"] == NUMBER))[0]
    a, b = study.annotators.index(FIRST), study.annotators.index(SECOND)
    nm, order = study.dons["nm_per_px"][don], np.array(ORDER) - 1
    partner = study.match(a, b)[don][order]
    sites = {FIRST: (study.centre[a, don][order] / nm, study.radius[a, don][order] / nm),
             SECOND: (study.centre[b, don][partner] / nm, study.radius[b, don][partner] / nm)}
    assigned = study.assigned(don)[a][order]          # (site, protein)
    outline, proteins = study.dons["outline"][don], study.detections[don]["outline"]
    picture = plt.imread(images_dir / f"{IMAGE}.png")[..., :3]

    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    side, gap, left = 0.478, 0.02, 0.012
    middle, half = sites[FIRST][0].mean(axis=0) + np.array([-1, -5]), 47 / nm

    def crop(x, title):
        ax = fig.add_axes([x, 1 - side * WIDTH / HEIGHT - 0.055, side, side * WIDTH / HEIGHT])
        ax.imshow(picture, interpolation="bicubic")
        ax.plot(*closed(outline), color="white", lw=0.6)
        ax.set(xlim=(middle[0] - half, middle[0] + half), ylim=(middle[1] + half, middle[1] - half))
        ax.axis("off")
        fig.text(x + 0.032, 0.962, title, fontsize=7.5, va="bottom")
        return ax

    # (a) the sites of both annotators, matched pairs joined by a line
    ax = crop(left, "Match the sites of two annotators")
    for name, colour in ((FIRST, "white"), (SECOND, YELLOW)):
        for centre, r in zip(*sites[name]):
            ax.add_patch(Circle(centre, r, fill=False, ec=colour, lw=1.1))
    for p, q in zip(sites[FIRST][0], sites[SECOND][0]):
        ax.plot(*np.stack([p, q]).T, color="black", lw=1.3, solid_capstyle="round", marker="o", ms=1.8)
    for i, (name, colour) in enumerate(((FIRST, "white"), (SECOND, YELLOW))):
        ax.text(0.97, 0.14 - 0.075 * i, f"Annotator {name}", color=colour, transform=ax.transAxes, ha="right", va="top")
    ax.plot([middle[0] - 0.92 * half, middle[0] - 0.92 * half + 20 / nm], [middle[1] + 0.91 * half] * 2, color="white", lw=1.6,
            solid_capstyle="butt")

    # (b) the detected proteins on the sites of the first annotator
    ax = crop(left + side + gap, "Assign the detected proteins to sites")
    for polygon, hit in zip(proteins, assigned.any(axis=0)):
        ax.plot(*closed(polygon), color=CYAN if hit else "white", lw=1.2 if hit else 0.8, ls="-" if hit else (0, (2, 1)))
    for i, (centre, r, full) in enumerate(zip(*sites[FIRST], assigned.any(axis=1)), 1):
        ax.add_patch(Circle(centre, r, fill=False, ec=GREEN if full else "#d8d8d8", lw=1.5 if full else 0.8))
        outwards = np.array([0.36, 0.93]) * (-1 if i <= 3 else 1)        # at right angles to the rows
        ax.text(*(centre + outwards * (r + 2.6)), str(i), color="white", ha="center", va="center", fontsize=6.5)

    # (c) the three classifications and what is compared
    ax = fig.add_axes([left, 0.0, 1 - 2 * left, 0.265])
    ax.set(xlim=(0, 100), ylim=(2.6, -1.1))
    ax.axis("off")
    rows = [(f"Annotator {SECOND}", "own sites", study.occupied[b, don][partner], BLUE),
            (f"Annotator {FIRST}", "own sites", study.occupied[a, don][order], BLUE),
            ("Protein detection", f"sites of {FIRST}", assigned.any(axis=1).astype(int), ORANGE)]
    x = 33 + 4.2 * np.arange(8)
    calls = np.array([r[2] for r in rows])
    for i in np.flatnonzero(calls.min(axis=0) != calls.max(axis=0)):
        ax.add_patch(Rectangle((x[i] - 2.1, -0.45), 4.2, 2.9, color="#ececea", lw=0))
    for i in range(8):
        ax.text(x[i], -0.72, str(i + 1), ha="center", va="center", fontsize=6.5, color=DARK)
    ax.text(x[0] - 3.4, -0.72, "Site", ha="right", va="center", fontsize=6.5, color=DARK)
    for y, (name, where, values, colour) in enumerate(rows):
        ax.text(0.5, y, name, va="center", fontsize=7)
        ax.text(x[0] - 3.4, y, where, va="center", ha="right", fontsize=6, color="#666666")
        ax.scatter(x, [y] * 8, s=34, facecolor=[colour if v else "white" for v in values], edgecolor=colour, linewidth=0.9, zorder=3)
    # Brackets join the rows that are compared; same names as in Fig. 4a
    for x0, i, j, name in ((66, 0, 1, "Between annotators"), (66, 1, 2, "Detection, same sites"), (87.5, 0, 2, "Detection,\nother sites")):
        top, bottom, colour = i + 0.06, j - 0.06, BLUE if j == 1 else ORANGE
        ax.plot([x0, x0 + 1.3, x0 + 1.3, x0], [top, top, bottom, bottom], color=colour, lw=1)
        ax.text(x0 + 2.1, (i + j) / 2 - 0.02, name, color=colour, va="bottom", fontsize=6)
        ax.text(x0 + 2.1, (i + j) / 2 + 0.06, f"{(calls[i] == calls[j]).sum()} of 8 equal", color="#666666", va="top", fontsize=6)
    ax.text(66, -0.72, "What is compared", va="center", fontsize=6.5, color=DARK)

    for label, lx, ly in (("a", left, 0.955), ("b", left + side + gap, 0.955), ("c", left, 0.277)):
        fig.text(lx, ly, label, fontsize=10, fontweight="bold", va="bottom")
    fig.text(left + 0.032, 0.284, "Compare the classifications", fontsize=7.5, va="bottom")
    fig.savefig(path, dpi=600, facecolor="white")


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:4]))
