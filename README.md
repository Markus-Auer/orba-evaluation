# ORBA evaluation

Evaluation code and research data accompanying the manuscript *Analysis of binding-site occupancy on DNA origami in atomic force microscopy images*. The analysis software, [ORBA (Origami Binding Site Analysis)](https://github.com/Markus-Auer/orba), is maintained separately.

## Dataset

The study comprises 30 rendered AFM images of three DNA origami (DON) designs (Triangle, Rectangle and Z-shape), with five images per design at each nominal resolution (512 and 1024 pixels). All scans cover 1.5 × 1.5 µm. Operator A1 segmented and aligned 675 DONs. Four annotators (A1–A4) independently placed eight binding sites on each DON and classified their occupancy, yielding 21,600 site assessments.

| Path | Contents |
|---|---|
| `study_data/images/` | 30 AFM PNG inputs used in the study, including the rendered scan scales |
| `study_data/databases/` | Four historical project databases with segmentation, alignment, binding sites and manual assessments (schema `0008_manual_particle_presence`) |
| `study_data/timing.csv` | Operator-recorded segmentation and alignment times per image |
| `study_data/detections/` | 30 saved automatic protein detection JSON files, one per segmentation job |
| `study_data/tables/` | Five exported CSV tables used for the numerical evaluation |
| `results/` | Reference numerical results and Table 1 |
| `export_data.py` | Read-only extraction of study data into CSV tables |
| `study.py`, `reproduce.py` | Binding-site matching, protein assignment, agreement statistics, baseline evaluation and other study analyses |
| `figure1.py`, `figure3.py`, `figure4.py` | Publication figure generation |

## Reproduce the evaluation

Use Python 3.10 or later (validated with Python 3.12.3). Run the following from the repository root in a shell with Python installed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py study_data/tables study_data/images reproduced/results
```

On Windows PowerShell, activate the environment using `.venv\Scripts\Activate.ps1`.

The validated package versions are NumPy 2.4.4, SciPy 1.17.1, pandas 3.0.2, Matplotlib 3.10.8 and Pillow 12.2.0. To install these exact versions with Python 3.12, substitute the following installation command.

```bash
python -m pip install numpy==2.4.4 scipy==1.17.1 pandas==3.0.2 matplotlib==3.10.8 pillow==12.2.0
```

Results are written to `reproduced/results/`.

| Output | Manuscript |
|---|---|
| `results.json` | Numerical results, including per-design values and confidence intervals |
| `table1.csv` | Table 1 (segmentation and alignment effort) |
| `fig1_workflow.png` | Fig. 1 (analysis workflow) |
| `fig3_evaluation.png` | Fig. 3 (site matching and protein assignment) |
| `fig4_agreement.png` | Fig. 4 (agreement, occupancy and example detections) |

Fig. 2 is an application screenshot. The reference `results/results.json` and `results/table1.csv` can be compared with the regenerated files. Both matched byte-for-byte in the validated environment. Figure appearance may vary with the plotting environment. Bootstrap and cross-validation use fixed seeds.

### Rebuild the exported tables

To reproduce the table export from the original study records and then run the evaluation on those tables:

```bash
python export_data.py study_data reproduced/tables
python reproduce.py reproduced/tables study_data/images reproduced/results
```

The export reads the four databases in read-only mode. For each image, it selects the newest site-scoring run containing manual marks, falling back to the newest run if none contains marks. Sites without an occupied mark are counted as unoccupied. Positions and outlines use source-image pixels.

| CSV | Rows | Contents |
|---|---:|---|
| `images.csv` | 30 | Scan region, calibration, recorded times and operator-drawn exemplar box |
| `dons.csv` | 675 | DON outlines, alignment quality and operator corrections |
| `sites.csv` | 21,600 | Annotator-specific site centres, radii, area fractions and occupancy marks |
| `poses.csv` | 2,700 | Annotator-specific DON orientations and reflections |
| `detections.csv` | 3,902 | Protein centres and contours |

### Evaluation methods

- Site matching minimises centre distances between each annotator pair using the Hungarian algorithm and retains overlapping regions of interest (ROIs). Cohen's κ is calculated for each pair and Fleiss' κ for A1 sites matched by all four annotators.
- Detected proteins are assigned to the site whose ROI they cover most and to every additional ROI they cover by more than half. A site with an assigned protein is classified as occupied.
- The brightness baseline thresholds each annotator's ROI area fractions, selecting the threshold that maximises κ on the training images in five-fold cross-validation stratified by design.
- Occupancy is computed overall, per design and per image. Agreement confidence intervals use a 95% percentile bootstrap over images (1,000 resamples stratified by design).
- The robustness analysis excludes DONs with an annotator orientation change exceeding 5° after accounting for a common image-level rotation, or with a different reflection, and recomputes agreement.

## Software provenance and reproducibility scope

Both evaluation commands run independently of ORBA, using the saved study inputs and intermediate results. They require no GPU, model runtime or checkpoints. The evaluation directory was exported from the historical development repository at revision `4d73b7da74c4e79244c44b94e5ed751850101efa`. The study used version 0.5.0 of the historical application, as recorded in the original evaluation documentation. The exact application revision used during the study has not been established.

The segmentation records identify Meta's SAM 3.1 Multiplex model (`sam3.1_multiplex.pt`, checkpoint SHA-256 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`), and the protein detection files identify algorithm `otsu3-split-v1`. These segmentation and detection outputs are already recorded in the dataset. Repeating the original image analysis from scratch would require the corresponding application and independently obtained SAM3 runtime and checkpoint, as well as manual operator and annotator work. The PNG inputs are rendered AFM images. Original instrument files and auxiliary project artifacts referenced by the databases (shape references and segmentation overlays) are absent from this export. The included evaluation uses the recorded measurements, poses and contours to reproduce the downstream results.

## Citation and licensing

When using this repository, cite the accompanying manuscript, *Analysis of binding-site occupancy on DNA origami in atomic force microscopy images*, and [ORBA](https://github.com/Markus-Auer/orba). Final bibliographic details will be added when available.

The evaluation code and research materials in this repository for which the authors hold the necessary licensing rights are published under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](LICENSE). This permits sharing and adaptation for non-commercial purposes under the license terms, including attribution. The separately maintained source-available ORBA software is also licensed under CC BY-NC 4.0 for its authors’ own licensed material.

Third-party materials and any separately licensed content retain their applicable license terms and attribution requirements. Any additional permissions required for reuse must be obtained from the relevant rights holders.

We acknowledge Meta's SAM 3.1 model used to generate the saved segmentation results. SAM3 software and checkpoints are distributed separately under the [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE).
