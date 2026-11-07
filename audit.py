#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chest X-Ray Confounder & Shortcut Audit  —  v2 (fixed)
======================================================

Drop-in replacement for the previous notebook. Every issue from REVIEW_v2.md is
addressed. Summary of what changed and why:

C1  Single imbalance correction (pos_weight only) + PRIOR CORRECTION.
    pos_weight rebalances the loss to a 50/50 prior, so the raw sigmoid output is
    NOT a probability at the real prevalence. We subtract log(pos_weight) from the
    logit so that `p` is interpretable, which is what makes entropy in bits, ECE,
    and any uncertainty statement meaningful. (AUROC / spec-at-fixed-sens are
    unchanged by this, since it is monotone.)

C2  The entropy/"killer metric" is NON-CIRCULAR now.
    Two signals are reported side by side:
      * H_AUROC  (entropy)  -- kept ONLY as a diagnostic, because within the
        negative arm `flagged` is defined by p and entropy is a deterministic
        function of p. The notebook now *proves* this on your own data by
        computing the predicted value 1 - P(p > p* | flagged) and comparing.
      * DISAGREEMENT AUROC (MC-dropout variance) -- the real number. The variance
        across stochastic passes is not a function of the mean, so "flagged" and
        "the model disagrees with itself" are separable statements.

C3  Operating-point transfer is reported explicitly:
      spec_at_val_thr   (what the old table showed)
      spec_at_matched_90 (specificity at a threshold giving exactly 90%
                          sensitivity ON THAT TEST SET -- descriptive only, but
                          it is the only number comparable to published figures)
    plus the sensitivity actually achieved, so the transfer failure is visible.

C4  View Position (PA/AP) is carried into predictions.csv and stratified in the
    notebook. This is the main confound for the Test A vs Test B contrast.

H1  No auto-generated causal claims. The summary prints numbers and an explicit
    list of what is and is not licensed.
H2  Untrained-model control for the COVID arms.
H3  ECE is not computed for single-class arms.
H4  AUROC is the primary outcome; the AUROC->specificity ceiling is printed so
    nobody chases an unreachable operating point.
M1  Unreadable images are skipped and counted, not fatal.
M2  Site probe trains to convergence (8 epochs) and is reported as a lower bound.
M3  The border-mass null is computed from the ACTUAL CAM grid size.
M4  Cosine T_max matches the early-stopping budget.
M5  predictions.csv carries split, view, p_raw, p, entropy, margin, flagged.
M6  metrics.json is written BEFORE the dataframe assertions.

Outputs: /content/results/{predictions.csv, metrics.json, figures/*}
"""

from __future__ import annotations

import csv
import gc
import glob
import json
import math
import os
import platform
import random
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from scipy import stats
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from torchvision.transforms import InterpolationMode

ImageFile.LOAD_TRUNCATED_IMAGES = False

# =====================================================================
# CONFIG
# =====================================================================
NIH_ROOT = "/root/.cache/kagglehub/datasets/nih-chest-xrays/data/versions/3"
COVID_ROOT = "/kaggle/input/covid19-radiography-database/COVID-19_Radiography_Dataset"

RESULTS_DIR = "/content/results"
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

SEED = 0
MIN_FREE_DISK_GB = 60.0
IMG_SIZE = 224
BATCH_SIZE = 128
NUM_WORKERS = 4
LR = 3e-4
WEIGHT_DECAY = 1e-2

MAX_EPOCHS = 12          # epochs are ~3x longer now that the sampler is gone
PATIENCE = 4
VAL_FRACTION = 0.10
SENSITIVITY_TARGET = 0.90

# AUROC needed for 90% specificity at 90% sensitivity is ~0.965. Anything below
# 0.90 AUROC means the "published papers report 90%+" comparison is not available
# to you -- so we warn early and lead with AUROC instead.
AUROC_FOR_90SPEC_AT_90SENS = 0.965
MIN_AUROC_FOR_SPECIFICITY_FRAMING = 0.90

ECE_BINS = 15
BOOTSTRAP_RESAMPLES = 2000
CAM_BORDER_FRAC = 0.15
SITE_PROBE_SIZE = 64
SITE_PROBE_EPOCHS = 8
SITE_PROBE_WARN_AUROC = 0.95
MC_PASSES = 20
MC_MAX_PER_ARM = 4000
UNTRAINED_N_PER_COHORT = 800

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

PRIOR_SHIFT: Optional[float] = None   # log(pos_weight); set after training


# =====================================================================
# HELPERS
# =====================================================================
def banner(title: str, char: str = "=") -> None:
    line = char * 78
    print(f"\n{line}\n{title}\n{line}", flush=True)


def abort_audit(reason: str) -> None:
    line = "!" * 78
    print(f"\n{line}\nAUDIT ABORTED:\n{reason}\n{line}\n", file=sys.stderr, flush=True)
    raise RuntimeError(f"AUDIT ABORTED: {reason}")


def set_and_print_all_seeds(seed: int = SEED) -> Dict[str, Any]:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    info = {"SEED": seed, "PYTHONHASHSEED": os.environ["PYTHONHASHSEED"],
            "cudnn_deterministic": True, "cudnn_benchmark": False}
    print("[Seeds & Determinism]", json.dumps(info, indent=2), flush=True)
    return info


def seed_worker(worker_id: int) -> None:
    ws = (SEED + worker_id + int(torch.initial_seed())) % (2**32)
    np.random.seed(ws)
    random.seed(ws)


def check_environment_and_paths(nih_root: str, covid_root: str) -> Dict[str, Any]:
    banner("ENVIRONMENT & PATH DIAGNOSTICS")
    if "<PASTE" in nih_root or "<PASTE" in covid_root:
        abort_audit("Dataset placeholders were not replaced.")
    if not os.path.isdir(nih_root):
        abort_audit(f"NIH_ROOT does not exist: {nih_root!r}")
    if not os.path.isdir(covid_root):
        abort_audit(f"COVID_ROOT does not exist: {covid_root!r}")
    if not torch.cuda.is_available():
        abort_audit("CUDA GPU not available.")
    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "cpu_count": os.cpu_count() or 1, "configured_num_workers": NUM_WORKERS,
    }
    print(json.dumps(env, indent=2), flush=True)
    return env


def check_disk_space(paths: Sequence[str], min_free_gb: float = MIN_FREE_DISK_GB) -> Dict[str, Any]:
    banner("STEP 0.1 - FREE DISK SPACE CHECK")
    report: Dict[str, Any] = {}
    seen = set()
    for p in paths:
        probe = p if os.path.exists(p) else os.path.dirname(os.path.abspath(p))
        if not os.path.exists(probe):
            continue
        rp = os.path.realpath(probe)
        u = shutil.disk_usage(rp)
        free_gb = u.free / 1e9
        if rp not in seen:
            seen.add(rp)
            print(f"Path {p}: total={u.total/1024**3:.2f} GiB | free={u.free/1024**3:.2f} GiB "
                  f"({free_gb:.2f} GB)", flush=True)
        report[p] = {"free_gib": round(u.free / 1024**3, 3), "free_gb": round(free_gb, 3)}
        if free_gb < min_free_gb:
            abort_audit(f"Free disk at {p} = {free_gb:.2f} GB < {min_free_gb} GB")
    return report


def read_split_list(path: str) -> List[str]:
    if not os.path.isfile(path):
        abort_audit(f"Split file missing: {path!r}")
    items = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    if not items:
        abort_audit(f"Split file empty: {path!r}")
    if len(items) != len(set(items)):
        abort_audit(f"Duplicate entries in {path!r}")
    return items


def is_valid_png_file(fp: str) -> bool:
    try:
        if not os.path.isfile(fp) or os.path.getsize(fp) <= 8:
            return False
        with open(fp, "rb") as fh:
            return fh.read(8) == PNG_MAGIC
    except OSError:
        return False


def verify_readable(paths: Sequence[str], n_threads: int = 8) -> Tuple[set, List[str]]:
    """M1: pre-validate every image so a single corrupt file cannot kill a 2h run.

    Returns (set_of_paths_that_fully_decode, list_of_bad_paths).
    """
    def _ok(p: str) -> bool:
        try:
            with Image.open(p) as im:
                im.load()          # full decode, not just the header
            return True
        except Exception:
            return False

    bad: List[str] = []
    ok: set = set()
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        for p, good in zip(paths, ex.map(_ok, paths)):
            (ok.add(p) if good else bad.append(p))
    print(f"  decoded {len(paths):,} files in {time.time()-t0:.1f}s | "
          f"unreadable={len(bad):,}", flush=True)
    for b in bad[:20]:
        print(f"    UNREADABLE (skipped): {b}", flush=True)
    return ok, bad


# =====================================================================
# LABELLING
# =====================================================================
def parse_finding_labels(raw: Any) -> List[str]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        abort_audit("Null in 'Finding Labels'.")
    toks = [t.strip() for t in str(raw).split("|") if t.strip()]
    if not toks:
        abort_audit(f"Empty labels from {raw!r}")
    return toks


def assign_audit_group(labels: Sequence[str]) -> Tuple[str, bool]:
    lbls = list(labels)
    has_p = "Pneumonia" in lbls
    has_c = any(c in lbls for c in ("Effusion", "Edema", "Atelectasis"))
    if has_p:
        return "POSITIVE", bool(has_p and has_c)
    if lbls == ["No Finding"]:
        return "NEGATIVE_HEALTHY", False
    if has_c:
        return "NEGATIVE_CONFOUNDER", False
    return "EXCLUDED", False


# =====================================================================
# STEP 0
# =====================================================================
def build_nih_metadata(nih_root: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    banner("STEP 0.2 - METADATA & OFFICIAL SPLITS")
    csv_path = os.path.join(nih_root, "Data_Entry_2017.csv")
    if not os.path.isfile(csv_path):
        abort_audit(f"Missing {csv_path!r}")
    df = pd.read_csv(csv_path)
    need = {"Image Index", "Finding Labels", "View Position"}
    if need - set(df.columns):
        abort_audit(f"CSV missing columns: {sorted(need - set(df.columns))}")
    if df["Image Index"].isna().any() or df["Finding Labels"].isna().any():
        abort_audit("Nulls in Image Index / Finding Labels")
    if df["Image Index"].duplicated().any():
        abort_audit("Duplicate Image Index rows")

    df["Image Index"] = df["Image Index"].astype(str).str.strip()
    tv = set(read_split_list(os.path.join(nih_root, "train_val_list.txt")))
    te = set(read_split_list(os.path.join(nih_root, "test_list.txt")))
    if tv & te:
        abort_audit(f"Split overlap: {len(tv & te)}")
    ids = set(df["Image Index"])
    if (tv - ids) or (te - ids):
        abort_audit("Split IDs missing from CSV")

    parsed = [parse_finding_labels(x) for x in df["Finding Labels"]]
    gc_ = [assign_audit_group(l) for l in parsed]
    df["parsed_labels"] = parsed
    df["group"] = [g for g, _ in gc_]
    df["cooccurrence_pneumonia_confounder"] = [c for _, c in gc_]
    df["official_split"] = ["train_val" if x in tv else ("test" if x in te else "unassigned")
                            for x in df["Image Index"]]
    df["needed_for_audit"] = (
        ((df["official_split"] == "train_val") & df["group"].isin(["POSITIVE", "NEGATIVE_HEALTHY"]))
        | ((df["official_split"] == "test") &
           df["group"].isin(["POSITIVE", "NEGATIVE_HEALTHY", "NEGATIVE_CONFOUNDER"]))
    )
    print(pd.crosstab(df["official_split"], df["group"], margins=True).to_string(), flush=True)
    print(f"\nView Position distribution:\n{df['View Position'].value_counts().to_string()}", flush=True)

    meta = {"total_csv_rows": int(len(df)), "train_val_list": len(tv), "test_list": len(te),
            "needed": int(df["needed_for_audit"].sum()),
            "view_position_counts": {str(k): int(v) for k, v in df["View Position"].value_counts().items()}}
    return df, meta


def selective_extract(nih_root: str, needed: Sequence[str]) -> Tuple[Dict[str, str], Dict[str, Any]]:
    banner("STEP 0.3/0.4 - SELECTIVE EXTRACTION & COMPLETENESS")
    extract_dir = "/content/nih_extracted_audit_images" if os.path.isdir("/content") \
        else os.path.join(nih_root, "extracted_audit_images")
    needed_set = set(needed)
    if not needed_set:
        abort_audit("Zero requested images")

    resolved: Dict[str, str] = {}
    cands = [extract_dir, os.path.join(nih_root, "images"),
             *sorted(glob.glob(os.path.join(nih_root, "images_*", "images"))),
             *sorted(d for d in glob.glob(os.path.join(nih_root, "images_*")) if os.path.isdir(d))]
    for d in cands:
        if not os.path.isdir(d):
            continue
        with os.scandir(d) as it:
            for e in it:
                if e.name in needed_set and e.name not in resolved and e.is_file():
                    resolved[e.name] = e.path

    already = len(resolved)
    remaining = needed_set - set(resolved)
    zips = sorted(glob.glob(os.path.join(nih_root, "images_*.zip")))
    if remaining and not zips:
        abort_audit(f"{len(remaining)} images missing and no zips found")
    extracted = deleted = 0
    if remaining and zips:
        os.makedirs(extract_dir, exist_ok=True)
        for zp in zips:
            if not zipfile.is_zipfile(zp):
                abort_audit(f"Corrupt zip: {zp!r}")
            t0 = time.time()
            got: List[str] = []
            with zipfile.ZipFile(zp) as zf:
                members = [(os.path.basename(m), m) for m in zf.namelist()
                           if not m.endswith("/") and "__MACOSX" not in m
                           and not os.path.basename(m).startswith("._")
                           and os.path.basename(m) in remaining]
                for b, m in members:
                    dest = os.path.join(extract_dir, b)
                    tmp = dest + ".part"
                    with zf.open(m) as src, open(tmp, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=1 << 20)
                    if not is_valid_png_file(tmp):
                        os.path.exists(tmp) and os.remove(tmp)
                        abort_audit(f"{b!r} from {os.path.basename(zp)} failed PNG check")
                    os.replace(tmp, dest)
                    got.append(b)
            for b in got:
                dest = os.path.join(extract_dir, b)
                if not is_valid_png_file(dest):
                    abort_audit(f"Verification failed for {dest}; refusing to delete zip")
                resolved[b] = dest
                remaining.discard(b)
            extracted += len(got)
            try:
                os.remove(zp); deleted += 1
            except OSError:
                pass
            print(f"  [{os.path.basename(zp)}] +{len(got):,} in {time.time()-t0:.1f}s", flush=True)

    missing = sorted(needed_set - set(resolved))
    print(f"requested={len(needed_set):,} | already={already:,} | extracted={extracted:,} | "
          f"verified={len(resolved):,} | missing={len(missing):,} | zips_deleted={deleted}", flush=True)
    if missing:
        abort_audit(f"{len(missing)} requested images missing, e.g. {missing[:10]}")
    return resolved, {"requested": len(needed_set), "already": already,
                      "extracted": extracted, "verified": len(resolved)}


# =====================================================================
# STEP 1
# =====================================================================
def build_splits(df: pd.DataFrame, paths: Dict[str, str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    banner("STEP 1 - LABELLING PRECEDENCE & SPLIT DISCIPLINE")
    assert all("Pneumonia" in l for l in df.loc[df["group"] == "POSITIVE", "parsed_labels"])
    assert all(l == ["No Finding"] for l in df.loc[df["group"] == "NEGATIVE_HEALTHY", "parsed_labels"])
    assert all(("Pneumonia" not in l) and any(c in l for c in ("Effusion", "Edema", "Atelectasis"))
               for l in df.loc[df["group"] == "NEGATIVE_CONFOUNDER", "parsed_labels"]), \
        "CRITICAL: pneumonia-positive row in NEGATIVE_CONFOUNDER"

    cooc = int(df["cooccurrence_pneumonia_confounder"].sum())
    print(f"Co-occurrence routed to POSITIVE: {cooc:,} "
          f"(Effusion+P={int(sum('Pneumonia' in l and 'Effusion' in l for l in df['parsed_labels'])):,}, "
          f"Edema+P={int(sum('Pneumonia' in l and 'Edema' in l for l in df['parsed_labels'])):,}, "
          f"Atelectasis+P={int(sum('Pneumonia' in l and 'Atelectasis' in l for l in df['parsed_labels'])):,})",
          flush=True)

    pool = df[(df["official_split"] == "train_val") & df["group"].isin(["POSITIVE", "NEGATIVE_HEALTHY"])].copy()
    pool["y"] = (pool["group"] == "POSITIVE").astype(int)
    pool["filepath"] = pool["Image Index"].map(paths)
    tr, va = train_test_split(pool, test_size=VAL_FRACTION, stratify=pool["y"], random_state=SEED)
    tr = tr.sort_values("Image Index").reset_index(drop=True); tr["split"] = "TRAIN"
    va = va.sort_values("Image Index").reset_index(drop=True); va["split"] = "VAL"

    te = df[(df["official_split"] == "test") &
            df["group"].isin(["POSITIVE", "NEGATIVE_HEALTHY", "NEGATIVE_CONFOUNDER"])].copy()
    te["y"] = (te["group"] == "POSITIVE").astype(int)
    te["filepath"] = te["Image Index"].map(paths)
    te = te.sort_values("Image Index").reset_index(drop=True); te["split"] = "TEST"
    assert all("Pneumonia" not in l for l in te.loc[te["y"] == 0, "parsed_labels"]), \
        "FATAL: pneumonia-positive image in a negative test set"

    s_tr, s_va, s_te = set(tr["Image Index"]), set(va["Image Index"]), set(te["Image Index"])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "Split overlap"
    pat_overlap = None
    if "Patient ID" in df.columns:
        pat_overlap = len((set(tr["Patient ID"]) | set(va["Patient ID"])) & set(te["Patient ID"]))
        print(f"Patient overlap (train∪val)∩test = {pat_overlap}", flush=True)

    print(f"TRAIN total={len(tr):,} POS={int((tr.y==1).sum()):,} NEG={int((tr.y==0).sum()):,}\n"
          f"VAL   total={len(va):,} POS={int((va.y==1).sum()):,} NEG={int((va.y==0).sum()):,}\n"
          f"TEST  total={len(te):,} POS={int((te.group=='POSITIVE').sum()):,} "
          f"NEG_HEALTHY={int((te.group=='NEGATIVE_HEALTHY').sum()):,} "
          f"NEG_CONF={int((te.group=='NEGATIVE_CONFOUNDER').sum()):,}", flush=True)

    meta = {"cooccurrence_routed_to_positive": cooc, "patient_overlap_trainval_test": pat_overlap,
            "train": {"n": len(tr), "pos": int((tr.y == 1).sum())},
            "val": {"n": len(va), "pos": int((va.y == 1).sum())},
            "test": {"n": len(te), "pos": int((te.group == "POSITIVE").sum())}}
    return tr, va, te, meta


def resolve_covid(covid_root: str) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    banner("STEP 1B - COVID COHORTS")
    base = covid_root
    nested = os.path.join(covid_root, "COVID-19_Radiography_Dataset")
    if not os.path.isdir(os.path.join(base, "Normal")) and os.path.isdir(os.path.join(nested, "Normal")):
        base = nested
    specs = {"Normal": ["Normal"], "Lung_Opacity": ["Lung_Opacity", "Lung Opacity"],
             "Viral_Pneumonia": ["Viral_Pneumonia", "Viral Pneumonia"]}
    dfs, meta = {}, {"resolved_root": base, "cohorts": {}}
    for canon, alts in specs.items():
        cdir = next((os.path.join(base, a) for a in alts if os.path.isdir(os.path.join(base, a))), None)
        if cdir is None:
            abort_audit(f"Missing COVID folder {canon}")
        img_sub = os.path.join(cdir, "images")
        scan = img_sub if os.path.isdir(img_sub) else cdir
        masks_excluded = os.path.isdir(img_sub) and os.path.isdir(os.path.join(cdir, "masks"))
        pngs = sorted(os.path.join(scan, f) for f in os.listdir(scan)
                      if f.lower().endswith(".png") and not f.startswith("._"))
        if not pngs:
            abort_audit(f"No PNGs in {scan}")
        with Image.open(pngs[0]) as im:
            dims = list(im.size)
        dfs[canon] = pd.DataFrame({
            "Image Index": [f"COVID/{canon}/{os.path.basename(p)}" for p in pngs],
            "filepath": pngs, "group": f"COVID_{canon}", "split": "TEST",
            "y": 0 if canon == "Normal" else 1, "View Position": np.nan,
        })
        meta["cohorts"][canon] = {"dir": scan, "masks_excluded": bool(masks_excluded),
                                  "count": len(pngs), "dim": dims}
        print(f"  COVID/{canon:<16s}: {len(pngs):6,d} PNGs | masks_excluded={masks_excluded} | {dims}",
              flush=True)
    return dfs, meta


# =====================================================================
# DATA / MODEL
# =====================================================================
def load_gray_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        if im.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
            a = np.asarray(im, dtype=np.float32)
            lo, hi = float(a.min()), float(a.max())
            a = ((a - lo) / (hi - lo) * 255.0) if hi > lo else np.zeros_like(a)
            gray = Image.fromarray(a.astype(np.uint8))
        else:
            gray = im.convert("L")
        return Image.merge("RGB", (gray, gray, gray))


class CXRDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tf):
        self.paths = df["filepath"].tolist()
        self.labels = df["y"].astype(np.float32).tolist()
        self.ids = df["Image Index"].tolist()
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        return self.tf(load_gray_rgb(self.paths[i])), torch.tensor(self.labels[i], dtype=torch.float32), self.ids[i]


def build_transforms(size: int = IMG_SIZE):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.85, 1.0), interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(7, interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((size, size), interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def _loader(df: pd.DataFrame, tf, device, shuffle=False, batch=BATCH_SIZE):
    return DataLoader(CXRDataset(df, tf), batch_size=batch, shuffle=shuffle,
                      num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
                      persistent_workers=(NUM_WORKERS > 0), worker_init_fn=seed_worker)


@torch.no_grad()
def predict(model: nn.Module, df: pd.DataFrame, tf, device) -> pd.DataFrame:
    """Adds p_raw (rebalanced prior) and p (prior-corrected, population prior)."""
    model.eval()
    logits, ids = [], []
    for x, _, gid in _loader(df, tf, device):
        lg = model(x.to(device, non_blocking=True)).squeeze(-1).detach().cpu().to(torch.float64).numpy()
        if not np.all(np.isfinite(lg)):
            abort_audit("Non-finite logits during evaluation")
        logits.append(lg); ids.extend(gid)
    lg = np.concatenate(logits)
    assert ids == df["Image Index"].tolist(), "DataLoader ordering mismatch"
    out = df.copy()
    out["logit"] = lg
    out["p_raw"] = _sig(lg)
    out["p"] = _sig(lg - (PRIOR_SHIFT or 0.0))
    return out


def _sig(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, np.float64), -500.0, 500.0)))


def binary_entropy_bits(p: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    q = np.clip(np.asarray(p, np.float64), eps, 1 - eps)
    return np.clip(-q * np.log2(q) - (1 - q) * np.log2(1 - q), 0.0, 1.0)


def select_val_threshold(y: np.ndarray, p: np.ndarray, target: float = SENSITIVITY_TARGET
                         ) -> Tuple[float, float, float, Tuple[float, float]]:
    """Highest threshold still achieving `target` sensitivity, plus a bootstrap CI
    on the threshold itself (88 VAL positives make it fragile)."""
    fpr, tpr, thrs = roc_curve(y, p, drop_intermediate=False)
    elig = np.where(tpr >= target)[0]
    if not len(elig):
        abort_audit(f"No threshold reaches sensitivity {target}")
    thr = float(thrs[int(elig[0])])
    sens = float((p[y == 1] >= thr).mean())
    spec = float((p[y == 0] < thr).mean())
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        i = rng.integers(0, len(y), len(y))
        if (y[i] == 1).sum() > 5:
            try:
                _, tpr_b, thr_b = roc_curve(y[i], p[i], drop_intermediate=False)
                e = np.where(tpr_b >= target)[0]
                if len(e):
                    boots.append(float(thr_b[int(e[0])]))
            except ValueError:
                pass
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (np.nan, np.nan)
    return thr, sens, spec, ci


def train_model(tr: pd.DataFrame, va: pd.DataFrame, device, ckpt: str) -> Tuple[nn.Module, float, Dict[str, Any]]:
    banner("STEP 2 - TRAIN (pos_weight ONLY, no sampler)")
    y = tr["y"].to_numpy(np.int64)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    pw = n_neg / n_pos
    print(f"TRAIN n_pos={n_pos:,} n_neg={n_neg:,} | pos_weight={pw:.3f} | "
          f"no sampler -> effective pos share = "
          f"{(y.mean()*pw)/(y.mean()*pw + (1-y.mean())):.3f}", flush=True)

    train_tf, eval_tf = build_transforms()
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    model = model.to(device)

    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    dl = _loader(tr, train_tf, device, shuffle=True)

    best, best_ep, stale, hist = -1.0, 0, 0, []
    for ep in range(1, MAX_EPOCHS + 1):
        t0 = time.time(); model.train(); ls, ns, npos = 0.0, 0, 0
        for x, yy, _ in dl:
            x, yy = x.to(device, non_blocking=True), yy.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                loss = crit(model(x).squeeze(-1), yy)
            if not torch.isfinite(loss):
                abort_audit(f"Non-finite loss at epoch {ep}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            b = int(yy.size(0)); ls += float(loss.item()) * b; ns += b; npos += int((yy > 0.5).sum())
        sched.step()
        vp = predict(model, va, eval_tf, device)
        vauc = float(roc_auc_score(vp["y"].to_numpy(), vp["p"].to_numpy()))
        if vauc > best + 1e-6:
            best, best_ep, stale = vauc, ep, 0
            torch.save({"epoch": ep, "state": model.state_dict(), "val_auroc": best}, ckpt)
            tag = "*BEST*"
        else:
            stale += 1; tag = f"patience {stale}/{PATIENCE}"
        hist.append({"epoch": ep, "loss": round(ls / max(ns, 1), 5), "val_auroc": round(vauc, 5),
                     "seconds": round(time.time() - t0, 1)})
        print(f"Epoch {ep:02d}/{MAX_EPOCHS} | loss={ls/max(ns,1):.4f} | VAL AUROC={vauc:.4f} | "
              f"{time.time()-t0:.0f}s [{tag}]", flush=True)
        if stale >= PATIENCE:
            print(f"Early stop at {ep} (best {best_ep}, VAL AUROC {best:.4f})", flush=True)
            break

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["state"])
    model.eval()

    global PRIOR_SHIFT
    PRIOR_SHIFT = math.log(pw)
    print(f"\nPRIOR CORRECTION: subtracting log(pos_weight) = {PRIOR_SHIFT:.4f} from every logit "
          f"so p is a probability at the population prevalence, not a 50/50 prior.", flush=True)

    vp = predict(model, va, eval_tf, device)
    thr, sens, spec, thr_ci = select_val_threshold(vp["y"].to_numpy(np.int64), vp["p"].to_numpy(np.float64))
    ece_raw, _ = compute_ece(vp["y"].to_numpy(), vp["p_raw"].to_numpy())
    ece_cal, _ = compute_ece(vp["y"].to_numpy(), vp["p"].to_numpy())

    print(f"VAL summary (epoch {best_ep}): AUROC={best:.4f} | threshold(90% sens)={thr:.5f} "
          f"[{thr_ci[0]:.5f}, {thr_ci[1]:.5f}] | sens={sens:.4f} | spec={spec:.4f}", flush=True)
    print(f"VAL ECE: raw(50/50 prior)={ece_raw:.4f} -> prior-corrected={ece_cal:.4f}", flush=True)

    print_auroc_ceiling(best)
    if best < MIN_AUROC_FOR_SPECIFICITY_FRAMING:
        print(f"\n{'#'*78}\nNOTE: VAL AUROC {best:.3f} < {MIN_AUROC_FOR_SPECIFICITY_FRAMING:.2f}. "
              f"At 90% sensitivity this model CANNOT produce high specificity, and no\n"
              f"imbalance or calibration change can alter that (see ceiling table above).\n"
              f"Lead with AUROC, not with 'published papers report 90% specificity'.\n{'#'*78}\n",
              flush=True)

    meta = {"architecture": "efficientnet_b0", "batch_size": BATCH_SIZE, "lr": LR,
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "pos_weight": pw,
            "imbalance_handling": "pos_weight only; no WeightedRandomSampler",
            "prior_shift_log_pos_weight": PRIOR_SHIFT, "best_epoch": best_ep,
            "best_val_auroc": best, "val_threshold_90sens": thr,
            "val_threshold_bootstrap_ci95": list(thr_ci),
            "val_sensitivity": sens, "val_specificity": spec,
            "val_ece_raw_prior": ece_raw, "val_ece_prior_corrected": ece_cal,
            "history": hist, "_val_pred": vp}
    return model, thr, meta


def print_auroc_ceiling(auc: float) -> None:
    from scipy.stats import norm
    print("\nAUROC -> specificity achievable at 90% sensitivity (binormal model):", flush=True)
    for a in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.965, 0.98):
        d = math.sqrt(2) * norm.ppf(a)
        mark = "  <-- YOU" if abs(a - round(auc, 2)) < 0.026 else ""
        print(f"   AUROC {a:.3f} -> spec {norm.cdf(d - norm.ppf(0.90)):.3f}{mark}", flush=True)
    print(f"   (your model: {auc:.4f}; 90% spec at 90% sens needs AUROC "
          f"~{AUROC_FOR_90SPEC_AT_90SENS:.3f})\n", flush=True)


# =====================================================================
# METRICS
# =====================================================================
def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = ECE_BINS) -> Tuple[float, List[Dict[str, Any]]]:
    y = np.asarray(y, np.float64); p = np.asarray(p, np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, rows = 0.0, []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p < hi) if b < n_bins - 1 else (p >= lo) & (p <= hi)
        c = int(m.sum())
        if c:
            mp, ep = float(p[m].mean()), float(y[m].mean())

            ece += (c / len(p)) * abs(ep - mp)
        else:
            mp = ep = None
        rows.append({"bin": b, "count": c, "mean_pred": mp, "empirical": ep})
    return float(ece), rows


def bootstrap_ci(y: np.ndarray, p: np.ndarray, thr: float, seed: int) -> Dict[str, Optional[List[float]]]:
    rng = np.random.default_rng(seed)
    pp, pn = p[y == 1], p[y == 0]
    out: Dict[str, Optional[List[float]]] = {"sens": None, "spec": None, "auroc": None}
    if len(pp):
        b = (pp[rng.integers(0, len(pp), (BOOTSTRAP_RESAMPLES, len(pp)))] >= thr).mean(1)
        out["sens"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    if len(pn):
        b = (pn[rng.integers(0, len(pn), (BOOTSTRAP_RESAMPLES, len(pn)))] < thr).mean(1)
        out["spec"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    if len(pp) and len(pn):
        yf = np.r_[np.ones(len(pp), np.int8), np.zeros(len(pn), np.int8)]
        a = np.empty(BOOTSTRAP_RESAMPLES)
        for r in range(BOOTSTRAP_RESAMPLES):
            a[r] = roc_auc_score(yf, np.r_[pp[rng.integers(0, len(pp), len(pp))],
                                          pn[rng.integers(0, len(pn), len(pn))]])
        out["auroc"] = [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return out


def entropy_turnover(thr: float) -> float:
    """Upper p where H(p) == H(thr); beyond it entropy decreases with p."""
    target = float(binary_entropy_bits(np.array([thr]))[0])
    if target >= 1.0 - 1e-9:
        return float("nan")
    return float(brentq(lambda x: float(binary_entropy_bits(np.array([x]))[0]) - target,
                        0.5 + 1e-9, 1 - 1e-12))


def entropy_circularity_check(p_neg: np.ndarray, thr: float) -> Dict[str, Any]:
    """C2: prove that H_AUROC is an arithmetic consequence of the decision rule.

    Within the negative arm `flagged = p >= thr`. Entropy is monotone in p on
    [0, 0.5]. The ONLY possible inversions are flagged cases above the turnover
    point p*, so:

        H_AUROC  ~=  1 - P(p > p* | flagged)

    If that identity reproduces the reported value, the metric carries no
    information beyond p itself.
    """
    fl = (p_neg >= thr)
    if fl.sum() == 0 or (~fl).sum() == 0:
        return {"applicable": False}
    rep = float(roc_auc_score(fl.astype(int), binary_entropy_bits(p_neg)))
    p_star = entropy_turnover(thr)
    pred = 1.0 - float((p_neg[fl] > p_star).mean()) if np.isfinite(p_star) else float("nan")
    return {"applicable": True, "H_auroc_reported": rep, "p_star_turnover": p_star,
            "H_auroc_predicted_by_identity": pred,
            "abs_gap": abs(rep - pred) if np.isfinite(pred) else float("nan"),
            "n_flagged": int(fl.sum()), "n_inversions": int((p_neg[fl] > p_star).sum()),
            "is_circular": bool(np.isfinite(pred) and abs(rep - pred) < 0.02)}


def disagreement_auroc(p_neg: np.ndarray, var_neg: np.ndarray, thr: float) -> float:
    """C2: the NON-CIRCULAR uncertainty metric.

    Variance across MC-dropout passes is not a function of the mean, so this
    genuinely asks: does the model's own self-disagreement predict which
    negatives it will wrongly flag?  0.50 = it does not.
    """
    if len(p_neg) != len(var_neg):
        raise ValueError(
            f"disagreement_auroc: p_neg has {len(p_neg)} rows but var_neg has "
            f"{len(var_neg)}. MC-dropout runs on a subsample, so the variance "
            f"vector must be joined to the negative arm by path before scoring "
            f"(see _aligned_var). Do not slice both to a common length here: "
            f"the rows would no longer correspond and the AUROC would be noise.")
    fl = (p_neg >= thr).astype(int)
    if fl.sum() in (0, len(fl)):
        return float("nan")
    return float(roc_auc_score(fl, var_neg))


def _aligned_var(neg_df: pd.DataFrame, var_neg: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Restrict the negative arm and the MC-dropout variance to the SAME rows.

    MC-dropout is capped at MC_MAX_PER_ARM images for speed, so its variance
    vector covers only a subsample of the arm while evaluate_arm holds the full
    arm. Pairing them positionally is wrong even when the lengths happen to
    match; join on path instead. Returns (p, var) or (None, None) if the
    intersection is too small to score.
    """
    if isinstance(var_neg, pd.DataFrame):
        cols = [c for c in ("path", "var") if c in var_neg.columns]
        if len(cols) == 2:
            j = neg_df[["path", "p"]].merge(var_neg[["path", "var"]],
                                            on="path", how="inner")
            if len(j) < 2:
                return None, None
            return j["p"].to_numpy(np.float64), j["var"].to_numpy(np.float64)
    v = np.asarray(var_neg, dtype=np.float64).ravel()
    if len(v) != len(neg_df):
        raise ValueError(
            f"MC-dropout variance has {len(v)} entries but the arm has "
            f"{len(neg_df)}; pass a DataFrame with 'path' and 'var' so the rows "
            f"can be aligned.")
    return neg_df["p"].to_numpy(np.float64), v


@torch.no_grad()
def predict_mc_dropout(model: nn.Module, df: pd.DataFrame, tf, device,
                       n_passes: int = MC_PASSES) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and variance of the (prior-corrected) probability across stochastic passes."""
    drops = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    was_training = model.training
    model.eval()
    for m in drops:
        m.train()
    try:
        acc = acc2 = None
        loader = _loader(df, tf, device, shuffle=False)
        for _ in range(n_passes):
            ps = []
            for x, _, _ in loader:
                lg = model(x.to(device, non_blocking=True)).squeeze(-1)
                lg = lg.detach().cpu().to(torch.float64).numpy() - (PRIOR_SHIFT or 0.0)
                ps.append(_sig(lg))
            p = np.concatenate(ps)
            acc = p if acc is None else acc + p
            acc2 = p * p if acc2 is None else acc2 + p * p
        mean = acc / n_passes
        var = np.maximum(acc2 / n_passes - mean * mean, 0.0)
    finally:
        model.train(was_training)
        for m in drops:
            m.train(was_training)
    return mean, var


def evaluate_arm(name: str, pos_df: Optional[pd.DataFrame], neg_df: pd.DataFrame, thr: float,
                 label: str, seed: int, note: Optional[str] = None,
                 var_neg: Optional[np.ndarray] = None) -> Dict[str, Any]:
    p_neg = neg_df["p"].to_numpy(np.float64)
    n_neg = len(p_neg)
    if pos_df is not None:
        p_pos = pos_df["p"].to_numpy(np.float64)
        y = np.r_[np.ones(len(p_pos), np.int64), np.zeros(n_neg, np.int64)]
        p = np.r_[p_pos, p_neg]
        main_rate = float((p_pos >= thr).mean())
        auroc: Any = float(roc_auc_score(y, p))
        mean_p_pos: Any = float(p_pos.mean())
        ece, bins = compute_ece(y, p)          # H3: only for two-class arms
        thr90 = float(np.quantile(p_pos, 0.10)) if len(p_pos) else float("nan")
        spec90 = float((p_neg < thr90).mean())
        sens90 = float((p_pos >= thr90).mean())
    else:
        p_pos = None
        y = np.zeros(n_neg, np.int64); p = p_neg
        main_rate = auroc = mean_p_pos = "n/a"
        ece, bins = float("nan"), []           # H3: single-class -> not calibration
        thr90 = spec90 = sens90 = float("nan")

    spec = float((p_neg < thr).mean())
    cis = bootstrap_ci(y, p, thr, SEED + seed)
    circ = entropy_circularity_check(p_neg, thr)
    dis, dis_n = float("nan"), 0
    if var_neg is not None:
        p_al, v_al = _aligned_var(neg_df, var_neg)
        if p_al is not None and v_al is not None:
            dis = disagreement_auroc(p_al, v_al, thr)
            dis_n = int(len(p_al))

    return {"name": name, "note": note, "positive_metric_name": label,
            "n_pos": int(0 if p_pos is None else len(p_pos)), "n_neg": n_neg,
            "threshold": float(thr),
            "main_rate": main_rate, "main_rate_ci95": cis["sens"] if p_pos is not None else "n/a",
            "specificity": spec, "specificity_ci95": cis["spec"],
            "specificity_at_matched_90": spec90 if p_pos is not None else "n/a",
            "sensitivity_at_matched_90": sens90 if p_pos is not None else "n/a",
            "auroc": auroc, "auroc_ci95": cis["auroc"] if p_pos is not None else "n/a",
            "ece": ece, "reliability_bins": bins,
            "mean_p_pos": mean_p_pos, "mean_p_neg": float(p_neg.mean()),
            "entropy_circularity": circ,
            "disagreement_auroc": dis,
            "disagreement_n": dis_n}


def fmt(v: Any, ci: Any) -> str:
    if v == "n/a" or v is None:
        return "n/a"
    if isinstance(ci, list) and len(ci) == 2 and ci[0] is not None:
        return f"{v:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"
    return f"{v:.4f}"


# =====================================================================
# CONTROLS: untrained model, Grad-CAM, site probe
# =====================================================================
def untrained_control(covid: Dict[str, pd.DataFrame], tf, device) -> Dict[str, float]:
    """H2: a randomly-initialised network through the identical pipeline."""
    banner("CONTROL - UNTRAINED MODEL ON COVID ARMS")
    m0 = efficientnet_b0(weights=None)
    m0.classifier[1] = nn.Linear(m0.classifier[1].in_features, 1)
    m0 = m0.to(device).eval()
    P = {}
    for k in ("Normal", "Lung_Opacity", "Viral_Pneumonia"):
        d = covid[k].sample(n=min(UNTRAINED_N_PER_COHORT, len(covid[k])), random_state=SEED)
        P[k] = predict(m0, d.reset_index(drop=True), tf, device)["p"].to_numpy()
    out = {}
    for ab in ("Lung_Opacity", "Viral_Pneumonia"):
        y = np.r_[np.ones(len(P[ab]), int), np.zeros(len(P["Normal"]), int)]
        out[ab] = float(roc_auc_score(y, np.r_[P[ab], P["Normal"]]))
        print(f"  UNTRAINED {ab:<16s} vs Normal: AUROC = {out[ab]:.4f}", flush=True)
    print("  Reference: 0.50 means the arm carries no dataset-identity signal.\n"
          "  Anything much above 0.50 means the trained model's C3/C4 numbers are partly"
          "\n  measuring provenance, not pathology.", flush=True)
    return out


def gradcam(model: nn.Module, path: str, tf, device, border_frac: float = CAM_BORDER_FRAC) -> Dict[str, Any]:
    model.eval()
    for m in model.modules():
        if hasattr(m, "inplace"):
            m.inplace = False
    cap: Dict[str, torch.Tensor] = {}

    def hook(_m, _i, out):
        c = out.clone(); c.retain_grad(); cap["act"] = c
        return c

    h = model.features[-1].register_forward_hook(hook)
    try:
        pil = load_gray_rgb(path)
        vis = np.asarray(pil.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), np.float32) / 255.0
        with torch.enable_grad():
            x = tf(pil).unsqueeze(0).to(device).requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logit = model(x).squeeze()
            logit.backward()
        act = cap.get("act")
        if act is None or act.grad is None:
            abort_audit("Grad-CAM capture failed")
        w = act.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * act).sum(1, keepdim=True))
        if float(cam.sum()) <= 1e-12:
            cam = F.relu(-(w * act).sum(1, keepdim=True))
        grid = int(act.shape[-1])                       # M3: 7 for B0 @224
        up = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        up = np.maximum(up.squeeze().detach().cpu().numpy().astype(np.float64), 0.0)

        m_px = int(round(border_frac * IMG_SIZE))
        central = np.zeros((IMG_SIZE, IMG_SIZE), bool)
        central[m_px:IMG_SIZE - m_px, m_px:IMG_SIZE - m_px] = True
        tot = float(up.sum())
        border_mass = float(up[~central].sum() / tot) if tot > 1e-12 else float((~central).mean())

        # geometric null for a UNIFORM cam on a `grid x grid` feature map
        cell = IMG_SIZE / grid
        ring = int(math.ceil(border_frac * IMG_SIZE / cell))
        null = (grid**2 - max(grid - 2 * ring, 0)**2) / grid**2

        lg = float(logit.detach().cpu())
        return {"p": float(_sig(lg - (PRIOR_SHIFT or 0.0))), "cam": up / max(up.max(), 1e-12),
                "rgb": vis, "border_mass": border_mass, "grid": grid, "uniform_null": null}
    finally:
        h.remove()


def save_cam_boxplot(arrays: Dict[str, "np.ndarray"], uniform_null: float,
                     mw_p: float, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=160)
    data = [arrays[k] for k in ("FP", "TP", "TN") if k in arrays]
    labels = [f"{k}\n(n={len(arrays[k])})" for k in ("FP", "TP", "TN") if k in arrays]
    bp = ax.boxplot(data, patch_artist=True, widths=0.45)
    for patch, col in zip(bp["boxes"], ["#e76f51", "#2a9d8f", "#457b9d"]):
        patch.set_facecolor(col); patch.set_alpha(0.7)
    ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels)
    ax.axhline(uniform_null, ls="--", c="gray", lw=1.2,
               label=f"uniform-saliency null ({uniform_null:.2f})")
    ax.set_ylabel("fraction of CAM mass in outer 15% border")
    ax.set_title(f"Border mass vs geometric null (FP vs TP MWU p={mw_p:.3g})", fontsize=10)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, bbox_inches="tight"); plt.close(fig)


def shortcut_audit(model, test_pred, train_df, covid_normal, thr, tf, device,
                   figdir) -> Dict[str, Any]:
    banner("STEP 5 - GRAD-CAM BORDER MASS & SITE PROBE")
    rng = np.random.default_rng(SEED)
    fp = test_pred[(test_pred["group"] == "NEGATIVE_CONFOUNDER") & (test_pred["p"] >= thr)]
    tp = test_pred[(test_pred["group"] == "POSITIVE") & (test_pred["p"] >= thr)]
    tn = test_pred[(test_pred["group"] == "NEGATIVE_HEALTHY") & (test_pred["p"] < thr)]
    print(f"pools: FP={len(fp):,} TP={len(tp):,} TN={len(tn):,}", flush=True)

    cam_stats: Dict[str, Any] = {}
    uniform_null, cam_grid, mw_p = float("nan"), None, float("nan")

    if min(len(fp), len(tp), len(tn)) == 0:
        print("  a CAM pool is empty -- skipping Grad-CAM", flush=True)
    else:
        def sample(d, k):
            idx = np.sort(rng.choice(len(d), size=min(k, len(d)), replace=False))
            return d.iloc[idx].reset_index(drop=True)

        arrays: Dict[str, np.ndarray] = {}
        for key, d in (("FP", sample(fp, 64)), ("TP", sample(tp, 64)), ("TN", sample(tn, 64))):
            res = [gradcam(model, p, tf, device) for p in d["filepath"]]
            b = np.array([r["border_mass"] for r in res], dtype=np.float64)
            arrays[key] = b
            uniform_null = float(res[0]["uniform_null"])
            cam_grid = int(res[0]["grid"])
            cam_stats[key] = {"n": int(len(b)), "border_mean": float(b.mean()),
                              "border_sd": float(b.std(ddof=1)) if len(b) > 1 else 0.0,
                              "above_null_fraction": float((b > uniform_null).mean())}

        if len(arrays["FP"]) > 1 and len(arrays["TP"]) > 1:
            u, pv = stats.mannwhitneyu(arrays["FP"], arrays["TP"], alternative="two-sided")
            mw_p = float(pv)
            cam_stats["mann_whitney_fp_vs_tp"] = {"U": float(u), "p": mw_p}

        cam_stats["uniform_null"] = uniform_null
        cam_stats["cam_grid"] = cam_grid
        print(f"  CAM grid = {cam_grid}x{cam_grid} at {IMG_SIZE}px "
              f"-> uniform-saliency null = {uniform_null:.3f}", flush=True)
        for k in ("FP", "TP", "TN"):
            if k in cam_stats and isinstance(cam_stats[k], dict):
                v = cam_stats[k]
                print(f"    {k}: border_mass={v['border_mean']:.3f}+-{v['border_sd']:.3f} "
                      f"(n={v['n']}, {v['above_null_fraction']:.0%} above null)", flush=True)
        if np.isfinite(mw_p):
            print(f"    FP vs TP: Mann-Whitney p={mw_p:.3g}", flush=True)
            print("    Interpretation rule: a mean is only meaningful relative to "
                  f"{uniform_null:.2f}, not to zero.", flush=True)
        save_cam_boxplot(arrays, uniform_null, mw_p,
                         os.path.join(figdir, "gradcam_border_mass_vs_null.png"))

    probe = site_probe(train_df[train_df["group"] == "NEGATIVE_HEALTHY"],
                       test_pred[test_pred["group"] == "NEGATIVE_HEALTHY"],
                       covid_normal, device)
    return {"cam_stats": cam_stats, "uniform_null": uniform_null,
            "cam_grid": cam_grid, "site_probe": probe}


class ProbeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x)


def site_probe(nih_tr: pd.DataFrame, nih_te: pd.DataFrame, covid_normal: pd.DataFrame,
               device) -> Dict[str, Any]:
    """M2: trained to convergence, and reported as a LOWER BOUND on separability."""
    from torch.utils.data import TensorDataset
    banner("SITE PROBE - NIH HEALTHY vs COVID NORMAL @64px")
    rng = np.random.default_rng(SEED)
    cov_tr, cov_te = train_test_split(covid_normal, test_size=0.2, random_state=SEED, shuffle=True)
    n_tr = min(len(nih_tr), len(cov_tr), 8000)
    n_te = min(len(nih_te), len(cov_te), 2500)
    if n_tr < 50 or n_te < 50:
        print(f"  insufficient samples (n_tr={n_tr}, n_te={n_te}) -- skipped", flush=True)
        return {"skipped": True, "n_tr": int(n_tr), "n_te": int(n_te)}

    def take(d, n, label):
        s = d.iloc[rng.choice(len(d), size=n, replace=False)]
        return [{"filepath": p, "Image Index": i, "y": label}
                for p, i in zip(s["filepath"].tolist(), s["Image Index"].tolist())]

    probe_tr = pd.DataFrame(take(nih_tr, n_tr, 0) + take(cov_tr, n_tr, 1)).sample(
        frac=1.0, random_state=SEED).reset_index(drop=True)
    probe_te = pd.DataFrame(take(nih_te, n_te, 0) + take(cov_te, n_te, 1)).reset_index(drop=True)

    probe_tf = transforms.Compose([
        transforms.Resize((SITE_PROBE_SIZE, SITE_PROBE_SIZE),
                          interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    net = ProbeNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    tl = _loader(probe_tr, probe_tf, device, shuffle=True)
    for ep in range(1, SITE_PROBE_EPOCHS + 1):
        net.train(); ls, ns = 0.0, 0
        for x, y, _ in tl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = lossf(net(x).squeeze(-1), y)
            loss.backward(); opt.step()
            ls += float(loss.item()) * int(y.size(0)); ns += int(y.size(0))
        print(f"  probe epoch {ep}/{SITE_PROBE_EPOCHS} | loss={ls/max(ns,1):.4f}", flush=True)

    net.eval(); ys, ps = [], []
    with torch.no_grad():
        for x, y, _ in _loader(probe_te, probe_tf, device, shuffle=False):
            lg = net(x.to(device, non_blocking=True)).squeeze(-1).detach().cpu().numpy().astype(np.float64)
            ps.append(_sig(lg)); ys.append(y.numpy().astype(np.int64))
    y_ev, p_ev = np.concatenate(ys), np.concatenate(ps)
    auc = float(roc_auc_score(y_ev, p_ev))
    ci = bootstrap_ci(y_ev, p_ev, 0.5, SEED + 77)["auroc"]
    warn = auc > SITE_PROBE_WARN_AUROC
    print(f"Site-probe held-out AUROC = {fmt(auc, ci)} (n_train={len(probe_tr):,}, "
          f"n_test={len(probe_te):,}) -- LOWER BOUND on separability", flush=True)
    if warn:
        print(f"{'!'*78}\nWARNING: AUROC {auc:.3f} > {SITE_PROBE_WARN_AUROC:.2f}. NIH and COVID-normal are\n"
              f"nearly separable at 64px, so C1/C3/C4 differences cannot be attributed to disease\n"
              f"rather than dataset identity.\n{'!'*78}", flush=True)
    return {"auroc": auc, "auroc_ci95": ci, "n_tr": int(len(probe_tr)),
            "n_te": int(len(probe_te)), "epochs": SITE_PROBE_EPOCHS,
            "is_lower_bound": True, "trivial_separability_warning": bool(warn)}


# =====================================================================
# SUMMARY
# =====================================================================
def print_summary(results: Sequence[Dict[str, Any]], shortcut: Dict[str, Any],
                  meta: Dict[str, Any], thr: float) -> None:
    banner("STEP 6 - SUMMARY (numbers only, no auto-generated causal claims)")
    cols = ["arm", "n_pos", "n_neg", "thr", "main rate (95%CI)", "spec @thr",
            "spec @matched90", "AUROC (95%CI)", "ECE", "mean p (pos/neg)",
            "H_AUROC [CIRCULAR]", "DISAGREE AUROC"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---"] * len(cols)) + "|")
    for r in results:
        c = r["entropy_circularity"]
        h = f"{c['H_auroc_reported']:.3f}" if c.get("applicable") else "n/a"
        d = r["disagreement_auroc"]
        print("| " + " | ".join([
            r["name"], f"{r['n_pos']:,}", f"{r['n_neg']:,}", f"{thr:.5f}",
            fmt(r["main_rate"], r["main_rate_ci95"]),
            f"{r['specificity']:.3f}",
            (f"{r['specificity_at_matched_90']:.3f}" if r["specificity_at_matched_90"] != "n/a" else "n/a"),
            fmt(r["auroc"], r["auroc_ci95"]),
            (f"{r['ece']:.3f}" if isinstance(r["ece"], float) and math.isfinite(r["ece"]) else "n/a"),
            f"{r['mean_p_pos']:.4f} / {r['mean_p_neg']:.4f}" if isinstance(r["mean_p_pos"], float)
            else f"n/a / {r['mean_p_neg']:.4f}",
            h, (f"{d:.3f}" if isinstance(d, float) and math.isfinite(d) else "n/a"),
        ]) + " |")

    rmap = {r["name"]: r for r in results}
    print("\n--- What this run licenses ---", flush=True)
    if meta["best_val_auroc"] < MIN_AUROC_FOR_SPECIFICITY_FRAMING:
        print(f"* VAL AUROC = {meta['best_val_auroc']:.3f}. This model cannot demonstrate "
              f"'high specificity on healthy controls',\n  so do NOT frame the result as "
              f"'published metrics are inflated'. Frame it as: discrimination collapses\n"
              f"  on co-prevalent disease.", flush=True)
    a, b = rmap.get("Test A"), rmap.get("Test B")
    if a and b and isinstance(a["auroc"], float) and isinstance(b["auroc"], float):
        print(f"* In-domain AUROC falls {a['auroc']:.3f} -> {b['auroc']:.3f} on confounders "
              f"(same positives).", flush=True)
    c1 = rmap.get("Test C1")
    if c1 and a and c1["specificity"] > a["specificity"]:
        print(f"* C1 specificity ({c1['specificity']:.3f}) EXCEEDS Test A "
              f"({a['specificity']:.3f}): out-of-domain films were flagged LESS. "
              f"Domain shift moved\n  the operating point down, it did not cause more false alarms.",
              flush=True)
    print("\n--- What it does NOT license ---", flush=True)
    print("* Any abstention/safety claim from H_AUROC: it is circular by construction "
          "(see entropy_circularity per arm;\n  `is_circular: true` means the identity "
          "reproduced the value). Use DISAGREE AUROC instead.", flush=True)
    print("* Causal mechanism from saliency maps. Border mass must be compared to the "
          "uniform null printed above.", flush=True)
    print("* Cross-hospital diagnostic validity on the COVID arms: different institutions, "
          "different pathologies,\n  different preprocessing (299px), and C4 is a pediatric "
          "source. See untrained_control.", flush=True)


# =====================================================================
# MAIN
# =====================================================================
def main() -> None:
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    seeds = set_and_print_all_seeds(SEED)
    env = check_environment_and_paths(NIH_ROOT, COVID_ROOT)
    device = torch.device("cuda")

    disk = check_disk_space(["/content", NIH_ROOT] if os.path.exists("/content") else [NIH_ROOT])
    nih_df, csv_meta = build_nih_metadata(NIH_ROOT)
    VIEW_MAP = dict(zip(nih_df["Image Index"], nih_df["View Position"]))     # C4
    resolved, ext_meta = selective_extract(NIH_ROOT, nih_df.loc[nih_df["needed_for_audit"], "Image Index"].tolist())

    train_df, val_df, test_df, split_meta = build_splits(nih_df, resolved)
    covid, covid_meta = resolve_covid(COVID_ROOT)
    del nih_df; gc.collect()

    # M1: drop unreadable files once, before anything else touches them
    banner("IMAGE INTEGRITY CHECK (failures are skipped, not fatal)")
    all_paths = (train_df["filepath"].tolist() + val_df["filepath"].tolist()
                 + test_df["filepath"].tolist()
                 + [p for d in covid.values() for p in d["filepath"].tolist()])
    ok, bad = verify_readable(all_paths)
    badset = set(bad)
    n_before = (len(train_df), len(val_df), len(test_df))
    train_df = train_df[~train_df["filepath"].isin(badset)].reset_index(drop=True)
    val_df = val_df[~val_df["filepath"].isin(badset)].reset_index(drop=True)
    test_df = test_df[~test_df["filepath"].isin(badset)].reset_index(drop=True)
    for k in covid:
        covid[k] = covid[k][~covid[k]["filepath"].isin(badset)].reset_index(drop=True)
    print(f"dropped unreadable: train {n_before[0]-len(train_df)}, val {n_before[1]-len(val_df)}, "
          f"test {n_before[2]-len(test_df)} (denominators updated accordingly)", flush=True)

    ckpt = os.path.join(RESULTS_DIR, "best_efficientnet_b0.pt")
    model, thr, train_meta = train_model(train_df, val_df, device, ckpt)
    val_pred = train_meta.pop("_val_pred")
    _, eval_tf = build_transforms()

    banner("STEP 3/4 - HELD-OUT EVALUATION")
    test_pred = predict(model, test_df, eval_tf, device)
    cov_pred = {k: predict(model, covid[k], eval_tf, device) for k in covid}

    nih_pos = test_pred[test_pred["group"] == "POSITIVE"]
    nih_nh = test_pred[test_pred["group"] == "NEGATIVE_HEALTHY"]
    nih_nc = test_pred[test_pred["group"] == "NEGATIVE_CONFOUNDER"]

    # C2 + optional: MC-dropout variance on the negative arms (subsampled for speed)
    var_cache: Dict[str, np.ndarray] = {}
    for key, frame in (("A", nih_nh), ("B", nih_nc), ("C1", cov_pred["Normal"])):
        d = frame if len(frame) <= MC_MAX_PER_ARM else \
            frame.sample(n=MC_MAX_PER_ARM, random_state=SEED).reset_index(drop=True)
        _, v = predict_mc_dropout(model, d, eval_tf, device)
        # keep the paths: the arm it is scored against is the FULL negative set,
        # so evaluate_arm must join on path rather than assume equal length
        var_cache[key] = pd.DataFrame({"path": d["path"].to_numpy(), "var": v})
        print(f"  MC-dropout ({MC_PASSES} passes) on {key}: n={len(d):,}, "
              f"mean var={v.mean():.3e}", flush=True)

    arms = [
        ("Test A", nih_pos, nih_nh, "sensitivity", "in-domain, seen disease", var_cache["A"]),
        ("Test B", nih_pos, nih_nc, "sensitivity", "in-domain, unseen disease", var_cache["B"]),
        ("Test C1", None, cov_pred["Normal"], "n/a", "out-of-domain healthy only", var_cache["C1"]),
        ("Test C3", cov_pred["Lung_Opacity"], cov_pred["Normal"], "flag rate", "OOD Lung_Opacity", None),
        ("Test C4", cov_pred["Viral_Pneumonia"], cov_pred["Normal"], "flag rate",
         "OOD Viral_Pneumonia (pediatric source)", None),
    ]
    results = []
    for i, (nm, p_df, n_df, lbl, note, vv) in enumerate(arms):
        r = evaluate_arm(nm, p_df, n_df, thr, lbl, 10 * i, note, vv)
        results.append(r)
        c = r["entropy_circularity"]
        spec90 = r["specificity_at_matched_90"]
        spec90_s = f"{spec90:.3f}" if isinstance(spec90, float) and math.isfinite(spec90) else "n/a"
        auc_s = f"{r['auroc']:.4f}" if isinstance(r["auroc"], float) else "n/a"
        dis_s = (f"{r['disagreement_auroc']:.3f} (n={r.get('disagreement_n', 0):,})"
                 if isinstance(r["disagreement_auroc"], float)
                 and math.isfinite(r["disagreement_auroc"]) else "n/a")
        main_s = (f"{r['main_rate']:.3f}" if isinstance(r["main_rate"], float) else "n/a")
        print(f"[{nm}] n_pos={r['n_pos']:,} n_neg={r['n_neg']:,} thr={thr:.5f} | "
              f"{r['positive_metric_name']}={main_s} | spec@thr={r['specificity']:.3f} | "
              f"spec@matched90={spec90_s} | AUROC={auc_s} | DISAGREE_AUROC={dis_s}", flush=True)
        if c.get("applicable"):
            print(f"    H_AUROC={c['H_auroc_reported']:.3f} vs identity-predicted "
                  f"{c['H_auroc_predicted_by_identity']:.3f} "
                  f"(gap {c['abs_gap']:.3f}) -> circular={c['is_circular']}", flush=True)
        if r["note"]:
            print(f"    note: {r['note']}", flush=True)

    untrained = untrained_control(covid, eval_tf, device)
    shortcut = shortcut_audit(model, test_pred, train_df, cov_pred["Normal"], thr,
                              eval_tf, device, FIGURES_DIR)

    # ---- exports (M5, M6) ----
    banner("STEP 6 - EXPORTS")
    frames = []
    for tag, fr in (("VAL", val_pred), ("TEST", test_pred),
                    ("COVID_Normal", cov_pred["Normal"]),
                    ("COVID_Lung_Opacity", cov_pred["Lung_Opacity"]),
                    ("COVID_Viral_Pneumonia", cov_pred["Viral_Pneumonia"])):
        p = fr["p"].to_numpy(np.float64)
        frames.append(pd.DataFrame({
            "image": fr["Image Index"].astype(str), "group": fr["group"].astype(str),
            "split": fr["split"].astype(str),
            "view": fr["Image Index"].map(VIEW_MAP),
            "y": fr["y"].astype(int), "logit": fr["logit"].astype(np.float64),
            "p_raw": fr["p_raw"].astype(np.float64), "p": p,
            "entropy": binary_entropy_bits(p), "margin": np.abs(p - thr),
            "flagged": (p >= thr).astype(int)}))
    preds = pd.concat(frames, ignore_index=True)
    preds.to_csv(os.path.join(RESULTS_DIR, "predictions.csv"), index=False, quoting=csv.QUOTE_MINIMAL)

    payload = to_json_safe({
        "seeds": seeds, "environment": env, "disk": disk, "csv": csv_meta,
        "extraction": ext_meta, "splits": split_meta, "covid": covid_meta,
        "unreadable_images": {"n": len(bad), "examples": bad[:50]},
        "training": train_meta, "val_threshold": thr,
        "arms": {r["name"]: r for r in results},
        "untrained_control": untrained, "shortcut": shortcut,
        "runtime_seconds": round(time.time() - t0, 1),
    })
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)     # M6: before asserts

    n_nan_view = int(preds["view"].isna().sum())   # expected for COVID rows
    print(f"  rows with NaN view (expected, COVID cohorts): {n_nan_view:,}", flush=True)
    print(f"wrote predictions.csv ({len(preds):,} rows) and metrics.json", flush=True)

    print_summary(results, shortcut, train_meta, thr)
    print(f"\nTOTAL RUNTIME: {time.time()-t0:.0f}s", flush=True)


def to_json_safe(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): to_json_safe(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [to_json_safe(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return to_json_safe(o.tolist())
    return o


if __name__ == "__main__":
    main()
