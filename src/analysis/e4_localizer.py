"""E4: in-silico localizer. Contrast TRIBE ROI responses between timesteps with high vs low
VLM annotation for faces / scenes / bodies / text (top vs bottom quartile across all main-clip
timesteps). Expectation: FFA for faces, PPA for scenes (natural_scene + urban + scene_depth), LOC for
bodies, VWFA for text. Then the same contrasts on the VLM's own ROI ratings.
Outputs: results/tables/e4_localizer.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import prompts  # noqa: E402
from src import stats as st  # noqa: E402
from src.analysis import common as C  # noqa: E402
from src.rois import ROI_IDS  # noqa: E402

CONTRASTS = {
    "faces": (["faces", "face_frontal"], "FFA"),
    "scenes": (["natural_scene", "urban", "scene_depth"], "PPA"),
    "bodies": (["bodies", "body_motion"], "LOC"),
    "text": (["text_on_screen"], "VWFA"),
}


def run():
    clips = [c for c in C.clip_ids("main") if C.tribe_available(c) and C.vlm_ann(c) is not None]
    rng = np.random.default_rng(C.CFG["seed"])
    V = C.VALID
    ann = np.vstack([C.vlm_ann(c)[V] for c in clips])
    # TRIBE and VLM ratings are z-scored GLOBALLY (pooled over clips), so that clips that are wholly
    # face-rich or face-poor keep their level; within-clip z-scoring removed most of the contrast.
    tribe = np.vstack([x[V] for x in C.global_zscore([C.tribe_rois(c, "noaudio", zscore=False) for c in clips])])
    vlm = np.vstack([x[V] for x in C.global_zscore([C.vlm_roi(c) for c in clips])])
    clip_idx = np.concatenate([[i] * int(V.sum()) for i in range(len(clips))])
    rows = []
    for name, (keys, target) in CONTRASTS.items():
        score = ann[:, [prompts.ANN_IDS.index(k) for k in keys]].mean(1)
        hi, lo = score >= np.quantile(score, 0.75), score <= np.quantile(score, 0.25)
        for src_name, M in (("tribe", tribe), ("vlm", vlm)):
            d = M[hi].mean(0) - M[lo].mean(0)                       # (21,)
            # bootstrap over clips
            boots = []
            for _ in range(C.CFG["analysis"]["n_bootstrap"]):
                cs = rng.integers(0, len(clips), len(clips))
                sel = np.concatenate([np.where(clip_idx == c)[0] for c in cs])
                s, m = score[sel], M[sel]
                h, l = s >= np.quantile(s, 0.75), s <= np.quantile(s, 0.25)
                boots.append(m[h].mean(0) - m[l].mean(0))
            boots = np.array(boots)
            rank = int((np.argsort(-d) == ROI_IDS.index(target)).nonzero()[0][0]) + 1
            for k, roi in enumerate(ROI_IDS):
                rows.append({"contrast": name, "source": src_name, "roi": roi, "diff_z": float(d[k]),
                             "ci_lo": float(np.quantile(boots[:, k], 0.025)), "ci_hi": float(np.quantile(boots[:, k], 0.975)),
                             "is_target": int(roi == target), "target_rank": rank if roi == target else ""})
            print(f"{name:<7} {src_name:<6} target {target} diff {d[ROI_IDS.index(target)]:+.2f} rank {rank}/21; top: "
                  + ", ".join(f"{ROI_IDS[j]} {d[j]:+.2f}" for j in np.argsort(-d)[:3]))
    C.save_table("e4_localizer", rows)


if __name__ == "__main__":
    run()
