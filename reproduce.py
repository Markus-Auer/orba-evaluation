"""Reproduce the numbers, Table 1 and Figs. 1, 3 and 4 of the paper from the exported study tables.

Usage: python reproduce.py <tables_dir> <images_dir> <out_dir>
Writes results.json (all numbers, full precision), table1.csv, fig1_workflow.png, fig3_evaluation.png and
fig4_agreement.png. Bootstrap and cross-validation use fixed seeds, so repeated runs give identical output.
"""
import itertools
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

import figure1
import figure3
from figure4 import draw
from study import DESIGNS, GROUPS, Study, agreement, fleiss, kappa


def effort(study):
    """Segmentation and alignment time, flagged and corrected alignments, per design."""
    d = study.images.set_index("image").join(study.dons.groupby("image").agg(
        dons=("don", "size"), corrected=("corrected", "sum"),
        flagged=("alignment_quality", lambda q: q.isin(["ambiguous", "needs_review"]).sum())))
    d["total_s"] = d["segmentation_s"] + d["alignment_s"]
    d["per_don_s"] = d["total_s"] / d["dons"]
    result = {}
    for group in GROUPS:
        g = d if group == "All" else d[d["design"] == group]
        medians = {c: float(g[c].median()) for c in ("segmentation_s", "alignment_s", "total_s", "per_don_s")}
        result[group] = {"dons": int(g["dons"].sum()), "median": medians, "total_min": float(g["total_s"].sum() / 60),
                         "range_s": [int(g["total_s"].min()), int(g["total_s"].max())],
                         "flagged": int(g["flagged"].sum()), "corrected": int(g["corrected"].sum())}
    return result


def between_annotators(study, keep=slice(None), automatic=None):
    """Binary calls of each annotator pair on matched sites, and of all four on the sites of A1 that every
    other annotator matched. Returns {comparison: (calls, image of each site)}, the share of matched sites, and
    the kappas of the automatic calls on the sites of one annotator with the manual calls of another."""
    result, share, crossed = {}, {}, []
    image = np.repeat(study.image[:, None], study.radius.shape[2], axis=1)[keep]
    names = study.annotators
    partner = {(a, b): study.match(a, b) for a, b in itertools.combinations(range(len(names)), 2)}
    look_up = lambda b, p: np.take_along_axis(study.occupied[b], np.maximum(p, 0), axis=1)
    for (a, b), p in partner.items():
        ok = (p >= 0)[keep]
        result[f"{names[a]}-{names[b]}"] = (np.stack([study.occupied[a][keep][ok], look_up(b, p)[keep][ok]], 1), image[ok])
        share[f"{names[a]}-{names[b]}"] = float(ok.mean())
        if automatic is not None:
            crossed.append(kappa(automatic[a][keep][ok].astype(int), look_up(b, p)[keep][ok]))
            detected = np.take_along_axis(automatic[b], np.maximum(p, 0), axis=1).astype(int)
            crossed.append(kappa(detected[keep][ok], study.occupied[a][keep][ok]))
    others = [partner[0, b] for b in range(1, len(names))]
    ok = np.all([p >= 0 for p in others], axis=0)[keep]
    calls = [study.occupied[0]] + [look_up(b, p) for b, p in enumerate(others, 1)]
    result["All annotators"] = (np.stack([c[keep][ok] for c in calls], 1), image[ok])
    return result, share, crossed


def held_out(study, score, thresholds):
    """For each DON, the threshold that maximises score(threshold, training DONs) on the other four folds."""
    best = [max(thresholds(study.fold != f), key=lambda t: score(t, study.fold != f)) for f in range(5)]
    return np.array(best)[study.fold][:, None], [float(b) for b in best]


def reoriented(study):
    """DONs whose orientation an annotator changed by more than a rotation common to the whole image
    (over 5 degrees, or a different reflection)."""
    gap = lambda x, y: np.minimum((x - y) % 360, (y - x) % 360)
    changed = np.zeros(len(study.dons), bool)
    for a in range(1, len(study.annotators)):
        turn = (study.angle[a] - study.angle[0]) % 360
        for image in range(len(study.images)):
            i = np.flatnonzero(study.image == image)
            common = min(turn[i], key=lambda c: gap(c, turn[i]).sum())
            changed[i] |= (gap(turn[i], common) > 5) | (study.reflected[a, i] != study.reflected[0, i])
    return changed


def main(tables, images_dir, out):
    study = Study(tables)
    names, n = study.annotators, range(len(study.annotators))
    image = np.repeat(study.image, study.radius.shape[2])
    versus = lambda a, calls: agreement(study, np.stack([calls.ravel().astype(int), study.occupied[a].ravel()], 1), image)

    # Protein detection: a site is occupied if a protein is assigned to it
    automatic = np.stack([study.assigned(don).any(axis=-1) for don in range(len(study.dons))], axis=1)
    human, share, crossed = between_annotators(study, automatic=automatic)
    R = {"effort": effort(study), "site_matching": share,
         "annotators": {name: agreement(study, *calls) for name, calls in human.items()}}
    R["other_annotators_sites"] = {"mean": float(np.mean(crossed)), "range": [min(crossed), max(crossed)], "values": crossed}
    R["detection"] = {names[a]: versus(a, automatic[a]) for a in n}

    # Baseline: the area fraction, thresholded per annotator
    R["area_fraction"] = {}
    for a in n:
        area, valid = study.area_fraction[a], ~np.isnan(study.area_fraction[a])
        cut, _ = held_out(study, lambda t, dons: kappa(area[dons][valid[dons]] >= t, study.occupied[a][dons][valid[dons]]),
                          lambda dons: np.unique(area[dons][valid[dons]]))
        calls = np.stack([(area >= cut)[valid].astype(int), study.occupied[a][valid]], 1)
        R["area_fraction"][names[a]] = agreement(study, calls, image[valid.ravel()])

    # Occupancy: share of occupied sites per group and per image, manual and automatic (means over annotators)
    share_of = lambda calls, dons: float(calls[:, dons].mean())
    of_design = lambda g: np.ones(len(study.dons), bool) if g == "All" else (study.dons["design"] == g).to_numpy()
    by_image = lambda calls: np.array([calls[:, study.image == i].mean(axis=(1, 2)) for i in range(len(study.images))])
    manual_image, automatic_image = by_image(study.occupied), by_image(automatic)
    R["occupancy"] = {
        "manual": {g: share_of(study.occupied, of_design(g)) for g in GROUPS},
        "automatic": {g: share_of(automatic, of_design(g)) for g in GROUPS},
        "manual_per_image": manual_image.mean(axis=1).tolist(), "automatic_per_image": automatic_image.mean(axis=1).tolist(),
        "difference_automatic": float(np.abs(automatic_image - manual_image).mean()),
        "difference_annotators": float(np.mean([np.abs(manual_image[:, a] - manual_image[:, b]).mean()
                                                for a, b in itertools.combinations(n, 2)]))}
    R["roi"] = {names[a]: {"median_radius_nm": float(np.median(study.radius[a])), "occupied": share_of(study.occupied[[a]], of_design("All")),
                           "detected": share_of(automatic[[a]], of_design("All"))} for a in n}

    # Detected proteins per image relative to the mean number of occupied sites
    detected = np.bincount(study.image, [len(d) for d in study.detections])
    occupied = np.mean([np.bincount(study.image, study.occupied[a].sum(axis=1)) for a in n], axis=0)
    study.images["detection_ratio"] = detected / occupied
    R["detection_ratio"] = {d: [float(g.min()), float(g.max())] for d, g in study.images.groupby("design")["detection_ratio"]}

    # Robustness: largest change of any agreement value without the DONs that an annotator re-oriented
    changed = reoriented(study)
    subset, *_ = between_annotators(study, keep=~changed)
    change = [kappa(*c.T) - kappa(*human[name][0].T) for name, (c, _) in subset.items() if c.shape[1] == 2]
    rows = lambda c: (len(c), c.sum(), (c.sum(axis=1) ** 2).sum())
    change.append(fleiss(*rows(subset["All annotators"][0])) - fleiss(*rows(human["All annotators"][0])))
    change += [kappa(automatic[a][~changed], study.occupied[a][~changed]) - kappa(automatic[a], study.occupied[a]) for a in n]
    R["reoriented"] = {"dons": int(changed.sum()), "largest_change": float(np.abs(change).max())}

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(R, indent=1))
    (out / "table1.csv").write_text(table1(R))
    draw(study, R, images_dir, out / "fig4_agreement.png")
    figure1.main(tables, images_dir, out / "fig1_workflow.png")
    figure3.main(tables, images_dir, out / "fig3_evaluation.png")


def fmt(x, digits):
    """Round half up (the only rounding step)."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def table1(R):
    lines = ["design,dons,segmentation_s_median,alignment_s_median,total_s_median,per_don_s_median,total_time_min"]
    for g in DESIGNS + ["All"]:
        e = R["effort"][g]
        times = [fmt(e["median"][c], 0) for c in ("segmentation_s", "alignment_s", "total_s")]
        lines.append(",".join([g, str(e["dons"]), *times, fmt(e["median"]["per_don_s"], 1), fmt(e["total_min"], 1)]))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:4]))
