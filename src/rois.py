"""Vertex -> ROI aggregation on fsaverage5 using HCP-MMP1 (Glasser et al. 2016).

Atlas file: ENIGMA Toolbox `glasser_360_fsa5.csv` (20484 ints; 0 = medial wall, 1-180 = left
hemisphere parcels in the standard MMP1 order, 181-360 = right). TRIBE v2 outputs the same vertex
order (left hemisphere first). Parcel names come from the official MMP1.0 label table
(hcp_utils `mmp_1.0.npz`); the ordering was verified against ENIGMA's fs_LR version of the same
parcellation and by a left/right mirror-symmetry check (median centroid distance 2.8 mm).

Functional ROIs are unions of MMP1 parcels. They are approximations of classic functional
localizer regions (there is no FFA in an anatomical atlas); the parcel lists are the definition.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ATLAS_DIR = ROOT / "data" / "atlas"
LABEL_FILE = ATLAS_DIR / "glasser_360_fsa5.csv"
NAMES_FILE = ATLAS_DIR / "glasser_360_names.txt"   # 360 names, index i -> parcel id i+1

# (roi_id, hemisphere restriction, parcels, one-line functional description for the VLM)
ROI_DEFS: list[tuple[str, str, list[str], str]] = [
    ("V1", "both", ["V1"],
     "primary visual cortex: responds to any visual contrast, edges, luminance change; strongest for high-contrast, flickering or rapidly changing images"),
    ("V2V3", "both", ["V2", "V3"],
     "early visual cortex (V2/V3): contours, textures, colour and simple motion across the whole visual field"),
    ("V4_VO", "both", ["V4", "V8", "VMV1", "VMV2", "VMV3", "VVC"],
     "ventral mid-level visual cortex (V4/VO/VVC): colour, texture, shape and object detail"),
    ("MT_plus", "both", ["MT", "MST", "V4t", "FST"],
     "motion complex (MT+/V5): visual motion, moving objects, camera pans, optic flow"),
    ("FFA", "both", ["FFC"],
     "fusiform face complex (FFA-like): human faces, especially close-up frontal faces"),
    ("PPA", "both", ["PHA1", "PHA2", "PHA3"],
     "parahippocampal place area (PPA-like): scenes, landscapes, rooms, buildings, spatial layout"),
    ("LOC", "both", ["LO1", "LO2", "LO3"],
     "lateral occipital complex (LOC/EBA-like): visible objects and shapes, human bodies and body parts"),
    ("VWFA", "left", ["TE2p", "PH"],
     "visual word form area (VWFA-like, left occipitotemporal): written text, letters, words on screen"),
    ("A1", "both", ["A1"],
     "primary auditory cortex: any sound; loud, onset-rich or spectrally rich sound"),
    ("AudBelt", "both", ["LBelt", "MBelt", "PBelt", "RI"],
     "auditory belt: complex sounds, music, speech sounds, pitch and rhythm"),
    ("AudAssoc", "both", ["A4", "A5", "TA2"],
     "auditory association cortex (STG): speech, voices, music structure"),
    ("pSTS", "both", ["STSdp", "STSvp", "TPOJ1"],
     "posterior superior temporal sulcus: biological motion, faces that move or speak, social interaction, voice"),
    ("aSTS", "both", ["STSda", "STSva", "STGa"],
     "anterior superior temporal sulcus/gyrus: voices, speech meaning, emotional tone of voice"),
    ("IFG_lang", "left", ["44", "45", "IFJa", "IFSp"],
     "left inferior frontal gyrus (Broca-like language area): sentence structure, understanding or producing speech"),
    ("ATL_lang", "left", ["TGd", "TE1a", "TE1m"],
     "left anterior temporal lobe: word and sentence meaning, semantic combination, narrative"),
    ("TPJ", "both", ["PFm", "PGi", "PGs", "TPOJ2", "TPOJ3"],
     "temporoparietal junction: other people's intentions and mental states, social scenes, narrative events"),
    ("PCC_Prec", "both", ["7m", "POS1", "31pv", "31pd", "31a", "23d", "v23ab", "d23ab", "RSC", "PCV"],
     "posterior cingulate / precuneus (default-mode): self-referential or narrative processing, scene memory, low during demanding external stimulation"),
    ("mPFC", "both", ["9m", "10r", "10v", "p32", "a24", "d32"],
     "medial prefrontal cortex (default-mode): social and emotional evaluation, mentalising, rest"),
    ("DAN_IPS", "both", ["IP0", "IP1", "IP2", "LIPv", "LIPd", "VIP", "MIP", "AIP", "FEF", "7PC"],
     "dorsal attention network (intraparietal sulcus, frontal eye fields): visual search, tracking objects, eye movements, spatial attention, hands manipulating tools"),
    ("Motor", "both", ["4", "3a", "3b", "1", "2", "6d", "6v", "6a", "6mp", "6ma", "6r"],
     "sensorimotor / premotor cortex: observed hand and body actions, tool use, rhythm, speech articulation"),
    ("DorsalVis", "both", ["V3A", "V3B", "V6", "V6A", "V7", "IPS1"],
     "dorsal visual stream (V3A/V6/V7): optic flow, self-motion, camera movement through space, spatial layout"),
]

ROI_IDS = [r[0] for r in ROI_DEFS]


def load_parcel_labels() -> np.ndarray:
    """Parcel id per vertex. The ENIGMA file has 17 right-hemisphere vertices carrying the left id 180
    (L_p24, at the medial-wall boundary); those are set to 0 (medial wall) here."""
    lab = np.loadtxt(LABEL_FILE, dtype=int)
    lab[10242:][(lab[10242:] > 0) & (lab[10242:] <= 180)] = 0
    lab[:10242][lab[:10242] > 180] = 0
    return lab


def load_parcel_names() -> list[str]:
    return NAMES_FILE.read_text().split("\n")[:360]


def roi_vertex_masks(labels: np.ndarray | None = None, names: list[str] | None = None) -> dict[str, np.ndarray]:
    """Boolean mask (20484,) per ROI."""
    labels = load_parcel_labels() if labels is None else labels
    names = load_parcel_names() if names is None else names
    name_to_id = {n: i + 1 for i, n in enumerate(names)}          # 'L_V1' -> 1, 'R_V1' -> 181
    masks = {}
    for roi, hemi, parcels, _ in ROI_DEFS:
        ids = []
        for p in parcels:
            if hemi in ("both", "left"):
                ids.append(name_to_id[f"L_{p}"])
            if hemi in ("both", "right"):
                ids.append(name_to_id[f"R_{p}"])
        masks[roi] = np.isin(labels, ids)
        assert masks[roi].sum() > 0, roi
    return masks


def aggregate(preds: np.ndarray, masks: dict[str, np.ndarray] | None = None, zscore: bool = True) -> np.ndarray:
    """(T, 20484) -> (T, n_roi): mean over vertices, then optional z-score over time within clip."""
    masks = masks or roi_vertex_masks()
    out = np.stack([preds[:, m].mean(axis=1) for m in masks.values()], axis=1).astype(np.float64)
    if zscore:
        out = (out - out.mean(0)) / (out.std(0) + 1e-8)
    return out


def zscore_vertices(preds: np.ndarray) -> np.ndarray:
    p = preds.astype(np.float64)
    return (p - p.mean(0)) / (p.std(0) + 1e-8)


def roi_table() -> list[dict]:
    masks = roi_vertex_masks()
    return [{"roi": r, "hemi": h, "parcels": " ".join(p), "n_vertices": int(masks[r].sum()), "description": d}
            for r, h, p, d in ROI_DEFS]


if __name__ == "__main__":
    for row in roi_table():
        print(f"{row['roi']:<10} {row['hemi']:<5} {row['n_vertices']:>5}  {row['parcels']}")
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    with (ROOT / "results" / "tables" / "roi_definitions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["roi", "hemi", "parcels", "n_vertices", "description"])
        w.writeheader(); w.writerows(roi_table())
    json.dump({r: int(m.sum()) for r, m in roi_vertex_masks().items()}, open(ROOT / "results" / "tables" / "roi_sizes.json", "w"), indent=1)
