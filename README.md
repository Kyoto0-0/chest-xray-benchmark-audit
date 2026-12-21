# Negative stratum and score shift, not threshold choice, dominate reported operating characteristics of a chest-radiograph pneumonia classifier

[![Live Zero-Upload Browser Auditor](https://img.shields.io/badge/Live%20Auditor-Zero%20Upload%20Browser%20Tool-1b5e57?style=flat-square)](https://shambasha.netlify.app/auditor.html)
[![Preprint v2 (Not Peer-Reviewed)](https://img.shields.io/badge/Preprint%20v2-10.20944%2Fpreprints202611.1186.v2-9b2c2c?style=flat-square)](https://doi.org/10.20944/preprints202611.1186.v2)
[![Zenodo Archive](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24031447-2b547e?style=flat-square)](https://doi.org/10.5281/zenodo.24031447)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0000--7176--9114-52524e?style=flat-square)](https://orcid.org/0009-0000-7176-9114)

- **Live Zero-Upload Browser Auditor:** https://shambasha.netlify.app/auditor.html
- **Preprint v2 (not peer-reviewed):** https://doi.org/10.20944/preprints202611.1186.v2
- **Zenodo Archive:** https://doi.org/10.5281/zenodo.24031447
- **ORCID:** https://orcid.org/0009-0000-7176-9114

| Metric | Verified Result |
|---|---|
| **Cohort** | NIH ChestX-ray14 (555 pneumonia positives held fixed; 9,861 healthy controls vs 7,078 co-prevalent disease: effusion, oedema, or atelectasis) |
| **Discrimination drop** | AUROC 0.759 (95% CI 0.740–0.777) -> 0.589 (95% CI 0.563–0.615) |
| **Specificity collapse** | Matched-90% sensitivity 0.459 -> 0.129; frozen validation threshold 0.262 -> 0.039 |
| **Calibration vs ranking** | Closed-form prior shift (`-ln(57.678) = -4.055`) cut validation ECE 0.195 -> 0.008 with zero operating-point shift |

**Limitations & Status:** Single-seed, single-split, single-author methodological audit released as a preprint (not peer-reviewed; v2 DOI above).
No clinical-readiness claim; co-prevalent negatives were withheld from training, the validation threshold was located on 88 positives, and label-noise bounds were not tested.

---

Code, configuration and per-image predictions for the audit described in the preprint.

**Status: draft v0.1** — the results in `results/` are from the run reported below; the paper is under revision (see §5).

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

## 2. What this does not show

Read this before citing the repository.

- **Not** a claim that label noise bounds achievable AUROC, or that any ceiling is a property of ChestX-ray14. One model was measured; a better ranking moves both numbers.
- **Not** external validation. Arms C1/C3/C4 conflate institution, acquisition, resolution (299 px) and, for two classes, patient age.
- **Not** a clinical claim. No reader study, no prospective evaluation, no reference standard beyond the dataset labels.
- **Not** an uncertainty result. The MC-dropout disagreement AUROC (0.990–0.998) is a monotone re-expression of the score itself; it is reported only to document why no uncertainty claim is made.
- **Not** comparable to published AUROCs on other tasks. The C3/C4 task (gross opacity vs normal, same collection) is easier than the in-domain task (pneumonia vs everything else).

## 3. Reproduce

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

```
src/audit.py        the whole pipeline: index, train, evaluate, controls, export
results/            metrics.json, predictions.csv (per-image, 40,181 rows), controls.json
verify_results.py   claim-versus-code consistency check, run in CI if you fork this
DATA.md             dataset provenance, and what must not be redistributed
REPRODUCE.md        step-by-step, including the two bugs worth avoiding
```

## 5. Known issues, and the revision in progress

- **Primary estimand.** The transferred threshold achieved 96.2% sensitivity on held-out positives, so 0.262 is specificity *at 96.2% sensitivity*, while 0.459 is oracle (threshold placed on the evaluation positives). A patient-split local-recalibration number is being added; until it exists, quote neither number alone.
- **Replication.** Single split, single seed, 88 validation positives. Repeated 5-fold cross-validation over the 1,664 train-split positives is in progress.
- **View position.** AP/PA distribution per stratum is not yet reported. Portable AP films track illness severity and are a competing explanation for the Test B drop. This is a known gap, not a controlled-for factor.
- **Confounder stratum withheld from training**, so Test B measures a *novel* negative stratum rather than deployment composition.
- **Untrained-network control is weak**: a randomly initialised network returns near-constant output, so AUROC 0.500 is what a degenerate predictor gives by ties. The site probe (0.555) is the informative control.

## 6. Cite

See `CITATION.cff`.
