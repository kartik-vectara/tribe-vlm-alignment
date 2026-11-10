"""Shared loaders for the analyses."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import rois  # noqa: E402
from src.stimuli import read_manifest  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
TRIBE_DIR = ROOT / "results" / "tribe"
VLM_RUNS = ROOT / "results" / "vlm" / "runs"
FEAT_DIR = ROOT / "results" / "features"
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
DURATION = int(CFG["clips"]["duration_s"])
T0 = int(CFG["analysis"].get("start_s", 0))        # first second used in the analyses (TRIBE onset transient excluded)
VALID = np.arange(DURATION) >= T0
RNG = np.random.default_rng(CFG["seed"])

_MASKS = None


def masks():
    global _MASKS
    if _MASKS is None:
        _MASKS = rois.roi_vertex_masks()
    return _MASKS


def clip_ids(which: str = "main") -> list[str]:
    import os
    if which == "main" and os.environ.get("ANALYSIS_DRYRUN_PILOT"):   # debug the pipeline on the 3 pilot clips
        which = "pilot"
    return [r["clip_id"] for r in read_manifest(which)]


def manifest_by_id() -> dict[str, dict]:
    return {r["clip_id"]: r for r in read_manifest()}


def tribe_vertices(clip_id: str, condition: str = "noaudio", zscore: bool = True) -> np.ndarray:
    """(T, 20484) float64, rows aligned to integer seconds 0..T-1 (TR = 1 s, segments start at 0)."""
    z = np.load(TRIBE_DIR / f"{clip_id}.npz")
    p = z[f"preds_{condition}"].astype(np.float64)
    seg = z["segments"]
    starts = np.round(seg[:, 0]).astype(int)
    full = np.full((DURATION, p.shape[1]), np.nan)
    ok = (starts >= 0) & (starts < DURATION)
    full[starts[ok]] = p[ok]
    if np.isnan(full).any():  # TRIBE drops empty segments; interpolate the rare gap, never extrapolate silently
        for j in np.where(np.isnan(full[:, 0]))[0]:
            lo = max(j - 1, 0); hi = min(j + 1, DURATION - 1)
            full[j] = np.nanmean(full[[lo, hi]], axis=0)
    if zscore:
        v = full[VALID]
        return (full - v.mean(0)) / (v.std(0) + 1e-8)
    return full


def tribe_rois(clip_id: str, condition: str = "noaudio", zscore: bool = True) -> np.ndarray:
    """(T, 21) ROI time courses (z-scored within clip over the analysed seconds by default)."""
    x = rois.aggregate(tribe_vertices(clip_id, condition, zscore=False), masks(), zscore=False)
    if zscore:
        v = x[VALID]
        x = (x - v.mean(0)) / (v.std(0) + 1e-8)
    return x


def tribe_available(clip_id: str) -> bool:
    return (TRIBE_DIR / f"{clip_id}.npz").exists()


def vlm_run(clip_id: str, variant: str, suffix: str = "") -> dict | None:
    p = VLM_RUNS / f"{clip_id}__{variant}{suffix}.json"
    return json.loads(p.read_text()) if p.exists() else None


def vlm_roi(clip_id: str, variant: str | None = None, suffix: str = "") -> np.ndarray | None:
    r = vlm_run(clip_id, variant or CFG["vlm"]["prompt_variant"], suffix)
    if r is None:
        return None
    a = np.array(r["roi"], float)
    assert a.shape == (DURATION, len(rois.ROI_IDS)), a.shape
    return a


def vlm_roi_rated(clip_id: str, variant: str | None = None, suffix: str = "") -> np.ndarray | None:
    """Ratings at the rated (0.5 Hz) times only, before interpolation."""
    r = vlm_run(clip_id, variant or CFG["vlm"]["prompt_variant"], suffix)
    return None if r is None else np.array(r["roi_rated"], float)


def vlm_ann(clip_id: str, variant: str | None = None, suffix: str = "") -> np.ndarray | None:
    r = vlm_run(clip_id, variant or CFG["vlm"]["prompt_variant"], suffix)
    return None if r is None else np.array(r["ann"], float)


def features(clip_id: str) -> dict[str, np.ndarray]:
    z = np.load(FEAT_DIR / f"{clip_id}.npz")
    return {k: z[k] for k in z.files}


def zscore_cols(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    return (x - x.mean(0)) / (x.std(0) + 1e-8)


def save_table(name: str, rows: list[dict]):
    import csv
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def save_json(name: str, obj):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))


def global_zscore(arrays: list[np.ndarray]) -> list[np.ndarray]:
    """z-score each column using the mean/sd pooled over all clips (keeps between-clip differences)."""
    cat = np.vstack([a[VALID] for a in arrays])
    mu, sd = cat.mean(0), cat.std(0) + 1e-8
    return [(a - mu) / sd for a in arrays]
