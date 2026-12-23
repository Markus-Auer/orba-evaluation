"""Fig. 4: (a) agreement, (b) share of occupied sites per image, (c) example detections."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from study import DESIGNS

BLUE, ORANGE, GREY, CYAN, GREEN = "#2a78d6", "#d9541e", "#8a8984", "#2bd3ff", "#39d98a"
WIDTH, HEIGHT, LEFT, RIGHT = 5.2, 4.25, 0.245, 0.99     # inches; left and right edges shared by all panels
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6, "axes.edgecolor": "#8a8984",
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def draw(study, R, images_dir, path):
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    human = [e["All"]["kappa"] for name, e in R["annotators"].items() if "-" in name]

    # (a) every agreement value as a dot, the mean as a line
    ax = fig.add_axes([LEFT, 0.60, 0.33, 0.33])
    rows = [("Between annotators", human, BLUE),
            ("Detection, same sites", [e["All"]["kappa"] for e in R["detection"].values()], ORANGE),
            ("Detection, other sites", R["other_annotators_sites"]["values"], ORANGE),
            ("Baseline (area fraction)", [e["All"]["kappa"] for e in R["area_fraction"].values()], GREY)]
    for y, (_, values, colour) in enumerate(rows):
        ax.plot([np.mean(values)] * 2, [y - 0.28, y + 0.28], color=colour, lw=1.2, zorder=2)
        offset = np.linspace(-0.14, 0.14, len(values))          # spread overlapping dots vertically
        ax.scatter(sorted(values), y + offset, s=20, color=colour, alpha=0.75, edgecolor="white", linewidth=0.5, zorder=3)
        ax.text(np.mean(values), y - 0.34, f"{np.mean(values):.2f}", ha="center", va="bottom", color=colour)
    ax.set(xlim=(0, 1), ylim=(3.5, -0.75), yticks=range(4), xlabel="Agreement (Cohen's $\\kappa$)")
    ax.set_yticklabels([name for name, *_ in rows], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)

    # (b) share of occupied sites in each image
    ax = fig.add_axes([0.69, 0.60, 0.285, 0.33])
    ax.plot([0, 100], [0, 100], color="#8a8984", lw=0.7, zorder=1)
    manual, automatic = (100 * np.array(R["occupancy"][k]) for k in ("manual_per_image", "automatic_per_image"))
    for design, marker in zip(DESIGNS, ("^", "s", "o")):
        i = study.images["design"] == design
        ax.scatter(manual[i], automatic[i], s=16, marker=marker, color=ORANGE, alpha=0.75, edgecolor="white", linewidth=0.5,
                   label=design, zorder=2)
    ax.set(xlim=(20, 60), ylim=(20, 60), xticks=range(20, 61, 10), yticks=range(20, 61, 10),
           xlabel="Occupied, annotators (%)", ylabel="Occupied, detection (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.04), frameon=False, fontsize=6, handletextpad=0.1, labelspacing=0.2)

    # (c) one DON per design: 1024-pixel image with the median detection ratio, DON with the median number of proteins
    gap = 0.015
    side = (RIGHT - 0.012 - 2 * gap) / 3
    chosen = [example(study, design) for design in DESIGNS]
    half = max(np.ptp(study.dons["outline"][don], axis=0).max() for don in chosen) / 2 + 7
    for i, (design, don) in enumerate(zip(DESIGNS, chosen)):
        ax = fig.add_axes([0.012 + i * (side + gap), 0.015, side, side * WIDTH / HEIGHT])
        outline, nm = study.dons["outline"][don], study.dons["nm_per_px"][don]
        x, y = (outline.min(axis=0) + outline.max(axis=0)) / 2
        ax.imshow(plt.imread(images_dir / f"{study.dons['image'][don]}.png")[..., :3], interpolation="bicubic")
        ax.plot(*np.vstack([outline, outline[:1]]).T, color="white", lw=0.6)
        assigned = study.assigned(don)[0]                   # (site, protein), sites of annotator A1
        for polygon, c in zip(study.detections[don]["outline"], assigned.any(axis=0)):
            ax.plot(*np.vstack([polygon, polygon[:1]]).T, color=CYAN if c else "white", lw=1.0 if c else 0.6,
                    ls="-" if c else (0, (2, 1)))
        for centre, r, full in zip(study.centre[0, don] / nm, study.radius[0, don] / nm, assigned.any(axis=1)):
            ax.add_patch(Circle(centre, r, fill=False, ec=GREEN if full else "#d8d8d8", lw=1.2 if full else 0.5,
                                zorder=4 if full else 3))
        bar = 50 / nm
        ax.plot([x - 0.9 * half, x - 0.9 * half + bar], [y + 0.9 * half] * 2, color="white", lw=1.6, solid_capstyle="butt")
        ax.text(x - 0.92 * half, y - 0.92 * half, design, color="white", fontsize=7, va="top")
        ax.set(xlim=(x - half, x + half), ylim=(y + half, y - half))
        ax.axis("off")

    for label, x, y in (("a", 0.012, 0.945), ("b", 0.60, 0.945), ("c", 0.012, 0.015 + side * WIDTH / HEIGHT + 0.012)):
        fig.text(x, y, label, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(path, dpi=600, facecolor="white")


def example(study, design):
    images = study.images[(study.images["design"] == design) & (study.images["pixels"] == 1024)]
    image = images.sort_values("detection_ratio").iloc[len(images) // 2]
    low = np.array([image["roi_x"], image["roi_y"]])
    high = low + [image["roi_width"], image["roi_height"]]
    dons = [i for i in np.flatnonzero(study.dons["image"] == image["image"])
            if (study.dons["outline"][i].min(axis=0) - 12 >= low).all() and (study.dons["outline"][i].max(axis=0) + 12 < high).all()]
    median = np.median([len(study.detections[i]) for i in dons])
    return min(dons, key=lambda i: (abs(len(study.detections[i]) - median), study.dons["number"][i]))
