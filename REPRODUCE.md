# Reproducing the reported run

Colab A100 High-RAM, wall clock 5,201 s. The whole study is one script.

## 1. Environment
```bash
pip install -r requirements.txt
```
Reported: Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1+cu130, 12 vCPU, 79 GiB VRAM, 193 GiB free disk.

Determinism: `SEED=0`, `PYTHONHASHSEED=0`, `cudnn.deterministic=True`, `cudnn.benchmark=False`. This makes the *configuration* reproducible; it does not guarantee bitwise-identical weights across CUDA or PyTorch versions, and no such claim is made in the paper.

## 2. Data and configuration
Set `NIH_ROOT`, `COVID_ROOT` and `RESULTS_DIR` in the CONFIG block at the top of `src/audit.py`; the script takes no CLI flags. See `DATA.md`. **Check the index before training** — a silent mis-parse is the most common way to lose four hours:

| stratum | train | val | test |
|---|---:|---:|---:|
| positive | 788 | 88 | 555 |
| negative-healthy | 45,450 | 5,050 | 9,861 |
| negative-confounder | 0 | 0 | 7,078 |

Patient overlap between (train ∪ val) and test must be zero; the script asserts this. If it fails, stop and fix the split rather than lowering the assertion.

## 3. Train
Early stopping on validation AUROC, patience 4, best epoch 4. Training loss keeps falling to epoch 8 (1.26 → 0.56) while validation AUROC declines after epoch 4 — the model overfits within four epochs on 788 positives. **If your run does not show that divergence, your split or your labels differ from the reported one.**

## 4. Two bugs worth avoiding
1. **MC-dropout variance versus arm length.** Dropout passes are capped per arm for speed, so the variance vector covers a subsample while the metrics are computed on the full arm. Joined positionally it raises `inconsistent numbers of samples` if you are lucky — and silently scores each image's flag against a different image's variance if you are not. Join on path.
2. **Oracle versus transferable operating point.** Computing "specificity at 90% sensitivity" using the evaluation positives places the threshold on the test data. That is an oracle upper bound and must be labelled as such. The deployable number is the transferred threshold, at whatever sensitivity it actually achieves — here 96.2%, not 90%.

## 5. Expected output
- `results/metrics.json` — per-arm `{n_pos, n_neg, threshold, main_rate, specificity, specificity_at_matched_90, auroc, auroc_ci95, ece, mean_p_pos, mean_p_neg, disagreement_auroc}`
- `results/predictions.csv` — 40,181 rows
- `results/controls.json` — untrained AUROCs, border-mass summary, site-probe AUROC

Then:
```bash
python verify_results.py results/metrics.json
```

## 6. Common failure modes
- **Qatar-style folder mis-parse** (irrelevant here but the same class of bug): label taken from the folder name rather than the filename digit. Always print stratum counts first.
- **Val slice with a single class** after a fold split on the tiny strata: the script skips such runs rather than writing a threshold computed from nothing.
- **Class-imbalance "fix" that silently changes the prior.** `pos_weight` only, no sampler — the closed-form prior correction in the paper depends on it.
