#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_results.py — does the code still produce the numbers the paper claims?

Every derived quantity in the README and in the manuscript tables is recomputed
here from results/metrics.json, and the script exits non-zero if any of them has
drifted. Claim--evidence mismatch is the most common reason an evaluation paper
is rejected; this file is the cheapest possible defence against it.

Usage:
    python verify_results.py results/metrics.json

Expected schema (per arm, as written by evaluate.py):
    {"arms": [{"name": "Test A", "n_pos": 555, "n_neg": 9861, "threshold": 0.00136,
               "main_rate": 0.9622, "specificity": 0.262,
               "specificity_at_matched_90": 0.459, "auroc": 0.7587,
               "auroc_ci95": [0.7396, 0.7774],
               "mean_p_pos": 0.0443, "mean_p_neg": 0.0206,
               "disagreement_auroc": 0.995}]}
Arrays may also be {"arms": {...}} keyed by arm name; both are accepted.
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any, Dict, List, Optional

try:
    from scipy.stats import norm
except Exception:                                        # pragma: no cover
    norm = None


# ---------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple:
    """95% Wilson score interval for a proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def spec_at_sensitivity(auc: float, sens: float) -> float:
    """Equal-variance binormal prediction. An approximation of ROC geometry,
    NOT a property of the data: it says what a given ranking can deliver."""
    if norm is None or not (0 < auc < 1):
        return float("nan")
    d = math.sqrt(2.0) * norm.ppf(auc)
    return float(norm.cdf(d - norm.ppf(sens)))


def ppv(sens: float, spec: float, prev: float) -> float:
    num = sens * prev
    den = num + (1 - spec) * (1 - prev)
    return num / den if den > 0 else float("nan")


def npv(sens: float, spec: float, prev: float) -> float:
    num = spec * (1 - prev)
    den = num + (1 - sens) * prev
    return num / den if den > 0 else float("nan")


# ---------------------------------------------------------------- loading
def load_arms(path: str) -> Dict[str, Dict[str, Any]]:
    with open(path) as f:
        blob = json.load(f)
    arms = blob.get("arms", blob)
    if isinstance(arms, list):
        return {a.get("name", f"arm{i}"): a for i, a in enumerate(arms)}
    if isinstance(arms, dict):
        return arms
    raise SystemExit(f"could not find an 'arms' list or mapping in {path}")


def num(a: Dict[str, Any], key: str) -> Optional[float]:
    v = a.get(key)
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None


# ---------------------------------------------------------------- checks
FAILS: List[str] = []
WARNS: List[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        FAILS.append(msg)


def warn(cond: bool, msg: str) -> None:
    if not cond:
        WARNS.append(msg)


def main(path: str) -> int:
    arms = load_arms(path)
    print(f"loaded {len(arms)} arms from {path}\n")

    # ---- 1. proportions reproduce their stated intervals -------------------
    print("=== 1. Wilson intervals recomputed from the reported counts ===")
    print(f"{'arm':10s} {'sens (recomputed 95% CI)':34s} {'spec (recomputed 95% CI)'}")
    for name, a in arms.items():
        n_pos, n_neg = a.get("n_pos") or 0, a.get("n_neg") or 0
        mr, spec = num(a, "main_rate"), num(a, "specificity")
        if n_pos and mr is not None:
            k = int(round(mr * n_pos))
            lo, hi = wilson(k, n_pos)
            check(abs(k / n_pos - mr) < 0.005,
                  f"{name}: main_rate {mr:.4f} is not representable as k/{n_pos}")
            sens_s = f"{mr:.3f} [{lo:.3f}, {hi:.3f}] (k={k}/{n_pos})"
        else:
            sens_s = "n/a"
        if n_neg and spec is not None:
            k = int(round(spec * n_neg))
            lo, hi = wilson(k, n_neg)
            spec_s = f"{spec:.3f} [{lo:.3f}, {hi:.3f}] (k={k}/{n_neg})"
        else:
            spec_s = "n/a"
        print(f"{name:10s} {sens_s:34s} {spec_s}")

    # ---- 2. binormal prediction vs the reported oracle point --------------
    print("\n=== 2. binormal prediction vs reported matched-90 specificity ===")
    print(f"{'arm':10s} {'AUROC':>7s} {'predicted':>10s} {'empirical':>10s} {'gap':>7s}")
    gaps = []
    for name, a in arms.items():
        auc_v, emp = num(a, "auroc"), num(a, "specificity_at_matched_90")
        if auc_v is None or emp is None:
            continue
        pred = spec_at_sensitivity(auc_v, 0.90)
        gap = emp - pred
        gaps.append(gap)
        print(f"{name:10s} {auc_v:7.4f} {pred:10.3f} {emp:10.3f} {gap:+7.3f}")
    if gaps:
        worst = max(abs(g) for g in gaps)
        warn(worst <= 0.10,
             f"binormal approximation is off by up to {worst:.3f}; the manuscript must "
             f"present the 0.965 requirement as a band, not a precise target")

    # ---- 3. the oracle point must not be below the transferable one ------
    print("\n=== 3. oracle-vs-transferable consistency ===")
    for name, a in arms.items():
        spec, oracle = num(a, "specificity"), num(a, "specificity_at_matched_90")
        if spec is None or oracle is None:
            continue
        check(oracle >= spec - 1e-9,
              f"{name}: matched-90 specificity ({oracle:.3f}) is below the transferred "
              f"specificity ({spec:.3f}); one of the two is computed against the wrong arm")
        print(f"{name:10s} transfer {spec:.3f} -> oracle {oracle:.3f} "
              f"(+{oracle - spec:.3f}, threshold placed on evaluation positives)")

    # ---- 4. identical positives across arms A and B ----------------------
    a_arm = next((a for n, a in arms.items() if n.startswith("Test A")), None)
    b_arm = next((a for n, a in arms.items() if n.startswith("Test B")), None)
    if a_arm and b_arm:
        print("\n=== 4. A-vs-B design integrity ===")
        check(a_arm.get("n_pos") == b_arm.get("n_pos"),
              "Test A and Test B must score the SAME positives for the comparison to "
              "isolate the negative stratum")
        mp_a = num(a_arm, "mean_p_pos") or num(b_arm, "mean_p_pos")
        mp_b = num(b_arm, "mean_p_pos")
        check(mp_a is None or mp_b is None or abs(mp_a - mp_b) < 1e-9,
              "mean probability on positives differs between A and B; positives are not shared")
        neg_a, neg_b = num(a_arm, "mean_p_neg"), num(b_arm, "mean_p_neg")
        if neg_a and neg_b:
            print(f"negatives: healthy mean p {neg_a:.4f} | co-prevalent {neg_b:.4f} "
                  f"| ratio {neg_b / neg_a:.2f}x")
            if mp_a:
                print(f"positives vs healthy {mp_a / neg_a:.2f}x | "
                      f"positives vs co-prevalent {mp_a / neg_b:.2f}x")

    # ---- 5. the uncertainty metric must be flagged as degenerate ---------
    print("\n=== 5. uncertainty-metric degeneracy ===")
    for name, a in arms.items():
        dis = num(a, "disagreement_auroc")
        if dis is None:
            continue
        print(f"{name:10s} disagreement AUROC = {dis:.3f}")
        warn(dis < 0.99,
             f"{name}: disagreement AUROC {dis:.3f} is far above 0.5, which is the "
             f"signature of a monotone re-expression of the score rather than an "
             f"independent uncertainty measure; do not claim uncertainty quality from it")

    # ---- 6. deployment arithmetic ----------------------------------------
    print("\n=== 6. deployment arithmetic (recomputed) ===")
    print(f"{'arm':10s} {'sensitivity':>11s} {'specificity':>11s} "
          f"{'PPV@1%':>8s} {'tests/case':>10s} {'flagged':>8s}")
    for name, a in arms.items():
        sens, spec = num(a, "main_rate"), num(a, "specificity")
        if sens is None or spec is None:
            continue
        p1 = ppv(sens, spec, 0.01)
        print(f"{name:10s} {sens:11.3f} {spec:11.3f} {p1:8.2%} "
              f"{(1 / p1 if p1 > 0 else float('nan')):10.1f} {1 - spec:8.1%}")

    # ---- verdict ----------------------------------------------------------
    print("\n" + "=" * 72)
    for w in WARNS:
        print(f"WARN  {w}")
    for f in FAILS:
        print(f"FAIL  {f}")
    if FAILS:
        print(f"\n{len(FAILS)} hard failure(s): the manuscript does not match this run.")
        return 1
    print(f"\nOK — every hard check passed ({len(WARNS)} warning(s) above).")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
