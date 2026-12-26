<div align="center">

# Negative Stratum and Score Shift, Not Threshold Choice, Dominate Reported Operating Characteristics of a Chest-Radiograph Pneumonia Classifier

*Code, configuration, and verification tooling for the NIH ChestX-ray14 benchmark audit.*

[![Live Zero-Upload Browser Auditor](https://img.shields.io/badge/Live%20Auditor-Zero%20Upload%20Browser%20Tool-1b5e57?style=flat-square)](https://shambasha.netlify.app/auditor.html)
[![Preprint v2 (Not Peer-Reviewed)](https://img.shields.io/badge/Preprint%20v2-10.20944%2Fpreprints202611.1186.v2-9b2c2c?style=flat-square)](https://doi.org/10.20944/preprints202611.1186.v2)
[![Zenodo Archive](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24031447-2b547e?style=flat-square)](https://doi.org/10.5281/zenodo.24031447)
[![Code Archive (Zenodo)](https://img.shields.io/badge/Code%20DOI-10.5281%2Fzenodo.24031448-2b547e?style=flat-square)](https://doi.org/10.5281/zenodo.24031448)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0000--7176--9114-52524e?style=flat-square)](https://orcid.org/0009-0000-7176-9114)
[![License: MIT](https://img.shields.io/badge/License-MIT-8a6220?style=flat-square)](LICENSE.txt)

[Live Browser Auditor](https://shambasha.netlify.app/auditor.html) · [Preprint v2 (DOI)](https://doi.org/10.20944/preprints202611.1186.v2) · [Zenodo Data Archive](https://doi.org/10.5281/zenodo.24031447) · [Zenodo Code DOI](https://doi.org/10.5281/zenodo.24031448) · [Portfolio](https://shambasha.netlify.app/) · [ORCID](https://orcid.org/0009-0000-7176-9114)

</div>

> [!TIP]
> **Try the Live Zero-Upload Browser Auditor:** Inspect every metric below interactively—or drop your own local prediction CSV—entirely inside your browser (zero server upload): **[https://shambasha.netlify.app/auditor.html](https://shambasha.netlify.app/auditor.html)**

| Metric | Verified Result |
|---|---|
| **Cohort** | NIH ChestX-ray14 (555 pneumonia positives held fixed; 9,861 healthy controls vs 7,078 co-prevalent disease: effusion, oedema, or atelectasis) |
| **Discrimination drop** | AUROC 0.759 (95% CI 0.740–0.777) → 0.589 (95% CI 0.563–0.615) |
| **Specificity collapse** | Matched-90% sensitivity 0.459 → 0.129; frozen validation threshold 0.262 → 0.039 |
| **Calibration vs ranking** | Closed-form prior shift (`-ln(57.678) = -4.055`) cut validation ECE 0.195 → 0.008 with zero operating-point shift |

<p align="center">
  <img src="assets/fig1_negative_stratum_contrast.svg" alt="Fig. 1 — Negative-stratum contrast showing AUROC drop (0.759 to 0.589), specificity collapse (0.459 to 0.129 oracle; 0.262 to 0.039 frozen), and mean prior-corrected probability shift across strata" width="100%">
</p>

> [!IMPORTANT]
> **Limitations & Status:** Single-seed, single-split, single-author methodological audit released as a **preprint (not peer-reviewed)** — [doi:10.20944/preprints202611.1186.v2](https://doi.org/10.20944/preprints202611.1186.v2) (v2 posted 4 December 2026).
> No clinical-readiness claim; co-prevalent negatives were withheld from training, the validation threshold was located on 88 positives, and label-noise bounds were not tested.

---

Code, configuration and per-image predictions for the audit described in the preprint.

**Status: Preprint v2** (`doi:10.20944/preprints202611.1186.v2`, posted 4 December 2026, **not peer-reviewed**) — archived per-image predictions live on [Zenodo](https://doi.org/10.5281/zenodo.24031447); see §5 for remaining methodological caveats.

This repository shows, using a single fixed model, that two properties of a benchmark — which patients supply the negatives, and how the score distribution aligns across settings — determine the reported operating characteristics more than any threshold or calibration choice. It is an evaluation audit, not a new architecture.

---

## 1. Headline results

One EfficientNet-B0, trained on 46,238 ChestX-ray14 images (788 positive), threshold fixed at 90% sensitivity on a patient-disjoint validation slice, then frozen.

| arm | positives | negatives | specificity @ transferred threshold | specificity @ matched 90% sens *(oracle)* | AUROC (95% CI) | mean p pos / neg |
|---|---:|---:|---|---|---|---|
| A: healthy controls | 555 | 9,861 | **0.262** (0.253–0.271) | 0.459 | 0.759 (0.740–0.777) | 0.0443 / 0.0206 |
| B: co-prevalent disease | 555 | 7,078 | **0.039** (0.035–0.044) | 0.129 | 0.589 (0.563–0.615) | 0.0443 / 0.0362 |
| C1: external normals | — | 10,192 | 0.476 (0.466–0.486) | n/a | n/a | — / 0.0068 |
| C3: external lung opacity | 6,012 | 10,192 | 0.476 | 0.802 | 0.923 (0.919–0.928) | 0.0430 / 0.0068 |
| C4: external viral pneumonia | 1,345 | 10,192 | 0.476 | 0.847 | 0.927 (0.922–0.932) | 0.0323 / 0.0068 |

Three numbers carry the argument:

- **The positives are identical in A and B** (the same 555 patients). The AUROC gap 0.759 → 0.589 is therefore generated entirely by the negatives, whose mean predicted probability is **1.76×** that of healthy controls.
- **The model separates pneumonia from other abnormality by only 1.22×** (0.0443 vs 0.0362), while separating it from health by 2.15×. It behaves primarily as an abnormality detector.
- **Calibration error fell 25-fold** (ECE 0.195 → 0.008) with **no change in the operating point**, because a prior shift does not reorder scores.

Validation: AUROC 0.813, sensitivity 0.909, specificity 0.482, threshold 0.00136.

<p align="center">
  <img src="assets/fig2_bayes_prevalence_ppv.svg" alt="Fig. 2 — Bayes Theorem PPV curves across 0.5% to 30% disease prevalence, closed-form prior shift ECE reduction (0.195 to 0.008), and Table 6 view-position AUROC gaps" width="100%">
</p>

## 2. What this does not show

Read this before citing the repository.

- **Not** a claim that label noise bounds achievable AUROC, or that any ceiling is a property of ChestX-ray14. One model was measured; a better ranking moves both numbers.
- **Not** external validation. Arms C1/C3/C4 conflate institution, acquisition, resolution (299 px) and, for two classes, patient age.
- **Not** a clinical claim. No reader study, no prospective evaluation, no reference standard beyond the dataset labels.
- **Not** an uncertainty result. The MC-dropout disagreement AUROC (0.990–0.998) is a monotone re-expression of the score itself; it is reported only to document why no uncertainty claim is made.
- **Not** comparable to published AUROCs on other tasks. The C3/C4 task (gross opacity vs normal, same collection) is easier than the in-domain task (pneumonia vs everything else).

## 3. Reproduce

<p align="center">
  <img src="assets/fig3_audit_pipeline.svg" alt="Fig. 3 — Four-stage reproducible negative-stratum audit pipeline from patient-disjoint NIH ChestX-ray14 split to verify_results.py and the live browser auditor" width="100%">
</p>

Data are public and not redistributable here — see `DATA.md`.

```bash
pip install -r requirements.txt

# edit the CONFIG block at the top of src/audit.py:
#   NIH_ROOT, COVID_ROOT, RESULTS_DIR
python src/audit.py

# then check that this README still matches the run
python verify_results.py results/metrics.json
```

The pipeline is one script with no CLI flags; every design constant — `SEED`, `PATIENCE`, `VAL_FRACTION`, `SENSITIVITY_TARGET`, `MC_PASSES`, `MC_MAX_PER_ARM` — sits in a single CONFIG block at the top. That is deliberate: every number in the paper depends on those constants, and they belong next to the loss, not in a YAML file three directories away. Change one and re-run `verify_results.py`; it will tell you which claim broke.

`verify_results.py` recomputes the Wilson intervals, the binormal predictions and the deployment arithmetic from `results/metrics.json`, and exits non-zero if a number in this README has drifted from the code. If you change the pipeline, that script is what tells you the paper is now wrong.

Runtime as reported: 5,201 s on one A100-SXM4-80GB (≈298 s/epoch, 8 epochs, early stop at patience 4). Environment: Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1, seed 0, deterministic configuration — bitwise reproducibility across CUDA or PyTorch versions is not claimed.

## 4. What is in here

```text
src/audit.py                the whole pipeline: index, train, evaluate, controls, export
verify_results.py           claim-versus-code consistency check (run in CI if you fork this)
results/README.md           expected metrics.json, predictions.csv (40,181 rows), controls.json
assets/                     vector SVG figures embedded above (light & dark mode safe)
DATA.md                     dataset provenance, and what must not be redistributed
REPRODUCE.md                step-by-step, including the two bugs worth avoiding
CITATION.cff                machine-readable citation metadata (Preprint v2)
PROFILE_README_Kyoto0-0.md  standalone GitHub profile README text
.gitignore                  excludes caches, secrets, checkpoints, and raw image datasets
```

## 5. Known issues and methodological caveats

- **Primary estimand.** The transferred threshold achieved 96.2% sensitivity on held-out positives, so 0.262 is specificity *at 96.2% sensitivity*, while 0.459 is oracle (threshold placed on the evaluation positives). Neither number should be quoted without its sensitivity.
- **Replication.** Single split, single seed, 88 validation positives (same slice used for early stopping).
- **View position.** Portable AP films are more prevalent in co-prevalent disease (63.3% vs 51.3%). In v2 Table 6 (E8), the Arm A − Arm B AUROC gap persists inside both upright PA (`+0.224`, 162 pos) and portable AP (`+0.119`, 393 pos) films independently — confirming view composition modulates magnitude without manufacturing the drop.
- **Confounder stratum withheld from training**, so Test B measures transfer to a *novel* negative stratum (upper bound on degradation) rather than deployment composition.
- **Untrained-network control is weak**: a randomly initialised network returns near-constant output, so AUROC 0.500 is what a degenerate predictor gives by ties. The site probe (0.555) is the informative control.

## 6. Cite

See [`CITATION.cff`](CITATION.cff) or use the GitHub **Cite this repository** button in the sidebar. Software archive DOI: [`10.5281/zenodo.24031448`](https://doi.org/10.5281/zenodo.24031448).

<details>
<summary>BibTeX (Preprint v2, not peer-reviewed)</summary>

```bibtex
@misc{shaik2026negative_stratum,
  author       = {Shaik, Amanath Basha},
  title        = {Negative Stratum and Score Shift, Not Threshold Choice, Dominate Reported Operating Characteristics of a Chest-Radiograph Pneumonia Classifier},
  year         = {2026},
  month        = dec,
  howpublished = {Preprints.org (preprint, not peer-reviewed)},
  doi          = {10.20944/preprints202611.1186.v2},
  url          = {https://doi.org/10.20944/preprints202611.1186.v2}
}
```

</details>
