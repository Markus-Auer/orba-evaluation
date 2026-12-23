"""Export the study data from the four TopoLens project databases into five plain tables.

Usage: python export_data.py <study_data_dir> <out_dir>

Reads (read-only):
  databases/A1.sqlite3 ... A4.sqlite3   each annotator's TopoLens project (v0.5.0, schema 0008)
  detections/<job>.json                 protein detection, run once on the shared segmentations
  timing.csv                            segmentation and alignment time per image (operator)
Writes:
  images.csv      image, design, pixels, nm_per_px, scan region, segmentation and alignment time (s),
                  box drawn by the operator (source pixels)
  dons.csv        image, don, number, outline, alignment flag and manual correction by the operator
  sites.csv       annotator, image, don, site, centre and radius (source pixels), area fraction, occupied
  poses.csv       annotator, image, don, orientation (deg) and reflection after alignment
  detections.csv  image, don, protein centre (source pixels) and outline
Annotators are anonymised as A1-A4 as in the paper; A1 is the operator who segmented and aligned all images.
For each image, the newest site-scoring run that contains manual classifications is used.
"""
import csv
import json
import sqlite3
import sys
from pathlib import Path

ANNOTATORS = ["A1", "A2", "A3", "A4"]
SCAN_NM = 1500.0   # all scans are 1.5 x 1.5 um

study, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with open(out / name, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(sorted(rows))
    print(f"{name}: {len(rows)} rows")


def db(name):
    path = (study / "databases" / f"{name}.sqlite3").resolve()
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


def runs(c):
    """{image: (analysis_id, job_id, manifest)} for the newest run per image that contains manual marks."""
    chosen = {}
    for image_id, name in c.execute("select image_id, display_name from registered_images"):
        rs = c.execute("select analysis_id, job_id, manifest_json from protein_analysis_runs "
                       "where image_id=? order by created_at", (image_id,)).fetchall()
        marked = [r for r in rs if c.execute("select count(*) from protein_manual_particle_presence "
                                             "where analysis_id=?", (r[0],)).fetchone()[0]]
        chosen[name.rsplit(".", 1)[0]] = (marked or rs)[-1]
    return chosen


sites, poses = [], []
for label in ANNOTATORS:
    c = db(label)
    for image, (aid, job, manifest) in runs(c).items():
        number = {s["site_id"]: s["number"] for s in json.loads(manifest)["sites"]}
        occupied = set(c.execute("select candidate_id, site_id from protein_manual_particle_presence "
                                 "where analysis_id=?", (aid,)))
        for don, site_id, score, result in c.execute("select candidate_id, site_id, score, result_json "
                                                     "from protein_site_measurements where analysis_id=?", (aid,)):
            r = json.loads(result)
            sites.append((label, image, don, number[site_id], r["source_x"], r["source_y"], r["radius"],
                          "" if score is None else score, int((don, site_id) in occupied)))
        for don, angle, correction, reflected, override in c.execute(
                "select candidate_id, automatic_angle, manual_correction, automatic_reflected, "
                "manual_reflection_override from candidate_alignments where job_id=?", (job,)):
            poses.append((label, image, don, (angle or 0) + (correction or 0),
                          int(bool(override) if override is not None else bool(reflected))))
write("sites.csv", ["annotator", "image", "don", "site", "x_px", "y_px", "radius_px", "area_fraction", "occupied"], sites)
write("poses.csv", ["annotator", "image", "don", "angle_deg", "reflected"], poses)

# Images, DONs and detections, from the operator's project (A1) and the central protein detection
c = db("A1")
timing = {}
for r in csv.DictReader(open(study / "timing.csv")):
    seconds = lambda t: sum(int(p) * 60 ** i for i, p in enumerate(reversed(t.strip().strip(":").split(":"))))
    timing[r["image_name"]] = (seconds(r["segmentation_time"]), seconds(r["alignment_time"]))
images, dons, detections = [], [], []
# Corrected: the operator left the DON in an orientation other than the automatic one
quality = {(job, don): (q, abs(turn or 0) > 1e-6 or (flip is not None and bool(flip) != bool(automatic)))
           for don, job, q, turn, flip, automatic in c.execute(
               "select candidate_id, job_id, quality, manual_correction, manual_reflection_override, automatic_reflected "
               "from candidate_alignments")}
for image, (aid, job, manifest) in runs(c).items():
    settings = json.loads(c.execute("select settings_json from segmentation_jobs where job_id=?", (job,)).fetchone()[0])
    roi, box = settings["preprocessing_result"]["roi"], settings["sam_exemplar"]["refinement"]["original_box_xyxy"]
    images.append((image, image.split("_")[0], int(image.split("_")[1].removesuffix("px")),
                   SCAN_NM / roi["width"], roi["x"], roi["y"], roi["width"], roi["height"], *timing[image],
                   *(round(v, 1) for v in box)))
    det = json.load(open(study / "detections" / f"{job}.json"))
    for d in det["dnaos"]:
        q, o = quality[(job, d["candidate_id"])]
        dons.append((image, d["candidate_id"], d["number"], json.dumps(d["contour"]), q, int(o)))
        for p in d["proteins"]:
            detections.append((image, d["candidate_id"], p["center"][0], p["center"][1], json.dumps(p["contour"])))
write("images.csv", ["image", "design", "pixels", "nm_per_px", "roi_x", "roi_y", "roi_width", "roi_height",
                     "segmentation_s", "alignment_s", "box_x0", "box_y0", "box_x1", "box_y1"], images)
write("dons.csv", ["image", "don", "number", "outline", "alignment_quality", "corrected"], dons)
write("detections.csv", ["image", "don", "x_px", "y_px", "outline"], detections)
