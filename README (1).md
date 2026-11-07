# results/

Drop in from the reported run:

- `metrics.json` — written by the export step of `src/audit.py` (one record per arm)
- `predictions.csv` — 40,181 rows: `path, y, stratum, site, p, group, ...`
- `controls.json` — untrained-network AUROCs, border-mass summary, site-probe AUROC

Then:

```bash
python verify_results.py results/metrics.json
```

That script recomputes every derived number in the top-level README (Wilson intervals,
binormal predictions, A-vs-B integrity, deployment arithmetic) and exits non-zero if the
code no longer produces the numbers the paper claims. Keep it in CI if you fork this.
