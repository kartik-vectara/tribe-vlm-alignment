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
T1 = int(CFG["analysis"].get("end_s", DURATION))   # exclusive end (TRIBE end transient excluded)
VALID = (np.arange(DURATION) >= T0) & (np.arange(DURATION) < T1)
RNG = np.random.default_rng(CFG["seed"])

# Display names used in prose, tables and figures (code identifiers stay in the result files).
ROI_DISPLAY = {
    "V1": "V1", "V2V3": "V2/V3", "V4_VO": "V4/VO", "MT_plus": "MT+", "FFA": "fusiform (FFC)", "PPA": "PPA",
    "LOC": "LOC", "VWFA": "VWFA", "A1": "A1", "AudBelt": "auditory belt", "AudAssoc": "auditory association",
    "pSTS": "posterior STS", "aSTS": "anterior STS", "IFG_lang": "IFG", "ATL_lang": "anterior temporal",
    "TPJ": "TPJ", "PCC_Prec": "PCC/precuneus", "mPFC": "mPFC", "DAN_IPS": "IPS/FEF", "Motor": "sensorimotor",
    "DorsalVis": "dorsal visual",
}
ROI_SHORT = {  # for tick labels
    "V1": "V1", "V2V3": "V2/V3", "V4_VO": "V4/VO", "MT_plus": "MT+", "FFA": "FFC", "PPA": "PPA", "LOC": "LOC",
    "VWFA": "VWFA", "A1": "A1", "AudBelt": "A belt", "AudAssoc": "A assoc", "pSTS": "pSTS", "aSTS": "aSTS",
    "IFG_lang": "IFG", "ATL_lang": "ATL", "TPJ": "TPJ", "PCC_Prec": "PCC/Prec", "mPFC": "mPFC", "DAN_IPS": "IPS/FEF",
    "Motor": "motor", "DorsalVis": "dorsal vis",
}
GROUP_DISPLAY = {"category_selective": "category-selective", "early_visual": "early visual", "auditory": "auditory",
                 "language_sts": "language/STS", "dmn": "default-mode", "other": "other"}
FEATURE_DISPLAY = {"vlm_ann": "VLM annotations", "vlm_desc": "VLM descriptions", "vlm_roi": "VLM region ratings",
                   "low_level": "low-level", "clip_emb": "CLIP", "clip_emb_pca": "CLIP (PCA)",
                   "vlm_ann+desc": "annotations + descriptions", "vlm_all": "all VLM outputs",
                   "vlm_ann+low_level": "annotations + low-level", "clip_emb+vlm_ann": "CLIP + annotations"}
CLIP_DISPLAY = {"alinejad": "Alinejad speech", "hickel": "Hickel lecture", "elephants_dream": "Elephants Dream",
                "sintel": "Sintel", "molly_dance": "Molly dancers", "sattriya_dance": "Sattriya dance",
                "boxing_1947": "boxing 1947", "football_u17": "football U17", "nature_norway": "Norway nature",
                "antarctica": "Antarctica", "france_1895": "France 1895", "pancakes": "pancakes", "mayonnaise": "mayonnaise",
                "bbb_credits": "Big Buck Bunny credits", "offside": "offside rule", "kittens": "kittens",
                "capercaillie": "capercaillie", "big_buck_bunny": "Big Buck Bunny", "schumann": "Schumann",
                "beethoven": "Beethoven trio", "green_spaces": "green spaces", "dutch_cities": "Dutch cities",
                "monorail": "monorail", "earth_timelapse": "Earth timelapse", "tears_of_steel": "Tears of Steel",
                "high_falls": "High Falls", "pasta": "pasta"}


def roi_display(roi: str) -> str:
    return ROI_DISPLAY.get(roi, roi)


def has_speech(clips: list[str]) -> np.ndarray:
    """Binary has-speech indicator from the manifest (local transcript has speech)."""
    m = manifest_by_id()
    return np.array([int(m[c]["has_speech"]) for c in clips], float)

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
    fields = list(rows[0].keys())
    for r in rows[1:]:
        fields += [k for k in r if k not in fields]
    with (TABLES / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader(); w.writerows(rows)


def csv_rows(name: str) -> list[dict]:
    import csv
    p = TABLES / f"{name}.csv"
    return list(csv.DictReader(p.open())) if p.exists() else []


def save_json(name: str, obj):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))


def global_zscore(arrays: list[np.ndarray]) -> list[np.ndarray]:
    """z-score each column using the mean/sd pooled over all clips (keeps between-clip differences)."""
    cat = np.vstack([a[VALID] for a in arrays])
    mu, sd = cat.mean(0), cat.std(0) + 1e-8
    return [(a - mu) / sd for a in arrays]


def remove_template(series: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Subtract from each clip's (T, K) series the mean time course over the *other* clips (leave-one-clip-out
    template). Removes any clip-independent temporal template (onset / end transients, window boundaries) that both
    models could share without the stimulus. Each series is first z-scored over the analysed seconds."""
    keys = list(series)
    z = {}
    for c in keys:
        x = np.asarray(series[c], float)
        v = x[VALID]
        z[c] = (x - v.mean(0)) / (v.std(0) + 1e-8)
    out = {}
    for c in keys:
        others = np.array([z[o] for o in keys if o != c])
        out[c] = z[c] - np.nanmean(others, axis=0)
    return out


def remove_global_signal(series: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Regress the across-ROI mean time course (global signal) out of every ROI column, within clip, over the
    analysed seconds (the removal is fitted on VALID and applied to the whole series)."""
    out = {}
    for c, x in series.items():
        x = np.asarray(x, float)
        g = np.nanmean(x, axis=1)
        gv = g[VALID]
        gv = (gv - gv.mean()) / (gv.std() + 1e-8)
        gz = (g - g[VALID].mean()) / (g[VALID].std() + 1e-8)
        res = np.empty_like(x)
        for k in range(x.shape[1]):
            xv = x[VALID, k]
            if np.isnan(xv).any() or xv.std() == 0:
                res[:, k] = x[:, k]; continue
            beta = np.dot(gv, xv - xv.mean()) / np.dot(gv, gv)
            res[:, k] = x[:, k] - beta * gz
        out[c] = res
    return out
