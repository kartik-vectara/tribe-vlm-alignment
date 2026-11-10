"""E4: in-silico localizer. Contrast TRIBE ROI responses between timesteps with high vs low VLM annotation
for faces / scenes / bodies / text. The high set is the top quartile of the pooled annotation score; the low set
is the bottom quartile, which for integer-valued scores whose 25th percentile is 0 is every timestep where the
annotation is absent (present-vs-absent); the occupancy of both sets and their clip composition are reported.

Three versions of the contrast:
  global   : ROI responses z-scored pooled over clips (between-clip differences kept; mostly a between-clip contrast)
  within   : ROI responses z-scored within clip (the preregistered ROI definition; only within-clip changes count)
  unique   : regression of each (globally z-scored) ROI on all 30 annotations (globally z-scored) over all analysed
             timesteps; the coefficient of the contrast's annotation(s) net of speech, music, cartoon, ... (the
             scene/body/text scores are the mean of their annotation columns, used as one regressor)
Rank of the target ROI among the 21 ROIs with a clip-resampling bootstrap CI of the rank. Also: parcel-level
ventral-stream contrasts (FFC, PIT, TE2p, PH, VVC, V8, VMV1-3, PHA1-3), and the bodies contrast in FFC. The same
contrasts on the VLM's own ROI ratings are circular (the same model produced annotations and ratings) and are
saved with source "vlm" for completeness only.
Outputs: results/tables/e4_localizer.csv, e4_occupancy.csv, e4_parcels.csv, e4_unique.csv
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import prompts, rois  # noqa: E402
from src import stats as st  # noqa: E402
from src.analysis import common as C  # noqa: E402
from src.rois import ROI_IDS  # noqa: E402

CONTRASTS = {
    "faces": (["faces", "face_frontal"], "FFA"),
    "scenes": (["natural_scene", "urban", "scene_depth"], "PPA"),
    "bodies": (["bodies", "body_motion"], "LOC"),
    "text": (["text_on_screen"], "VWFA"),
}
VENTRAL = ["FFC", "PIT", "TE2p", "PH", "VVC", "V8", "VMV1", "VMV2", "VMV3", "PHA1", "PHA2", "PHA3", "V4", "LO1", "LO2", "LO3", "MT", "STSvp", "STSdp", "TPOJ1"]


def sets(score):
    q75, q25 = np.quantile(score, 0.75), np.quantile(score, 0.25)
    return score >= q75, score <= q25, q75, q25


def rank_of(d, k):
    return int((np.argsort(-d) == k).nonzero()[0][0]) + 1


def run():
    clips = [c for c in C.clip_ids("main") if C.tribe_available(c) and C.vlm_ann(c) is not None]
    rng = np.random.default_rng(C.CFG["seed"])
    V = C.VALID
    nV = int(V.sum())
    ann = np.vstack([C.vlm_ann(c)[V] for c in clips])
    man = C.manifest_by_id()
    tribe_raw = [C.tribe_rois(c, "noaudio", zscore=False) for c in clips]
    M = {"global": {"tribe": np.vstack([x[V] for x in C.global_zscore(tribe_raw)]),
                    "vlm": np.vstack([x[V] for x in C.global_zscore([C.vlm_roi(c) for c in clips])])},
         "within": {"tribe": np.vstack([C.tribe_rois(c, "noaudio", zscore=True)[V] for c in clips]),
                    "vlm": np.vstack([C.zscore_cols(C.vlm_roi(c)[V]) for c in clips])}}
    clip_idx = np.concatenate([[i] * nV for i in range(len(clips))])
    rows, occ = [], []
    for name, (keys, target) in CONTRASTS.items():
        score = ann[:, [prompts.ANN_IDS.index(k) for k in keys]].mean(1)
        hi, lo, q75, q25 = sets(score)
        ch, cl = Counter(clip_idx[hi]), Counter(clip_idx[lo])
        occ.append({"contrast": name, "n_high": int(hi.sum()), "n_low": int(lo.sum()), "n_timesteps": len(score), "q75": float(q75), "q25": float(q25),
                    "low_is_absent": int(q25 == 0), "n_clips_high": len(ch), "n_clips_low": len(cl),
                    "top3_clip_share_high": float(sum(c for _, c in ch.most_common(3)) / hi.sum()),
                    "speech_frac_high": float(np.mean([int(man[clips[i]]["has_speech"]) for i in clip_idx[hi]])),
                    "speech_frac_low": float(np.mean([int(man[clips[i]]["has_speech"]) for i in clip_idx[lo]])),
                    "high_clips": "; ".join(f"{clips[i]} {c}" for i, c in ch.most_common()),
                    "low_clips": "; ".join(f"{clips[i]} {c}" for i, c in cl.most_common())})
        for version in ("global", "within"):
            for src_name in ("tribe", "vlm"):
                X = M[version][src_name]
                d = X[hi].mean(0) - X[lo].mean(0)                       # (21,)
                kt = ROI_IDS.index(target)
                boots, ranks = [], []
                for _ in range(C.CFG["analysis"]["n_bootstrap"]):
                    cs = rng.integers(0, len(clips), len(clips))
                    sel = np.concatenate([np.where(clip_idx == c)[0] for c in cs])
                    s, m = score[sel], X[sel]
                    h, l = s >= np.quantile(s, 0.75), s <= np.quantile(s, 0.25)
                    if h.sum() == 0 or l.sum() == 0:
                        continue
                    db = m[h].mean(0) - m[l].mean(0)
                    boots.append(db); ranks.append(rank_of(db, kt))
                boots = np.array(boots); ranks = np.array(ranks)
                rank = rank_of(d, kt)
                for k, roi in enumerate(ROI_IDS):
                    rows.append({"contrast": name, "version": version, "source": src_name, "roi": roi, "diff_z": float(d[k]),
                                 "ci_lo": float(np.quantile(boots[:, k], 0.025)), "ci_hi": float(np.quantile(boots[:, k], 0.975)),
                                 "is_target": int(roi == target), "target_rank": rank if roi == target else "",
                                 "rank_ci_lo": int(np.quantile(ranks, 0.025)) if roi == target else "",
                                 "rank_ci_hi": int(np.quantile(ranks, 0.975)) if roi == target else "",
                                 "rank_median": int(np.median(ranks)) if roi == target else ""})
                print(f"{name:<7} {version:<7} {src_name:<6} target {target} diff {d[kt]:+.2f} rank {rank}/21 [{np.quantile(ranks, .025):.0f}, {np.quantile(ranks, .975):.0f}]; top: "
                      + ", ".join(f"{ROI_IDS[j]} {d[j]:+.2f}" for j in np.argsort(-d)[:3]))
    C.save_table("e4_localizer", rows)
    C.save_table("e4_occupancy", occ)

    # unique contribution: each ROI (global z) regressed on all annotations (global z) with the contrast score as one regressor
    Az = C.zscore_cols(ann)
    urows = []
    for name, (keys, target) in CONTRASTS.items():
        idx = [prompts.ANN_IDS.index(k) for k in keys]
        other = [j for j in range(len(prompts.ANN_IDS)) if j not in idx]
        s = C.zscore_cols(ann[:, idx].mean(1, keepdims=True))
        Xd = np.column_stack([np.ones(len(s)), s, Az[:, other]])
        Y = M["global"]["tribe"]
        beta = np.linalg.lstsq(Xd, Y, rcond=None)[0]
        b_unique = beta[1]
        # simple (bivariate) slope for comparison, and clip-bootstrap CI of the unique coefficient
        Xs = np.column_stack([np.ones(len(s)), s]); b_simple = np.linalg.lstsq(Xs, Y, rcond=None)[0][1]
        boots = []
        for _ in range(C.CFG["analysis"]["n_bootstrap"]):
            cs = rng.integers(0, len(clips), len(clips))
            sel = np.concatenate([np.where(clip_idx == c)[0] for c in cs])
            boots.append(np.linalg.lstsq(Xd[sel], Y[sel], rcond=None)[0][1])
        boots = np.array(boots)
        kt = ROI_IDS.index(target)
        rank = rank_of(b_unique, kt)
        for k, roi in enumerate(ROI_IDS):
            urows.append({"contrast": name, "roi": roi, "beta_unique": float(b_unique[k]), "ci_lo": float(np.quantile(boots[:, k], 0.025)),
                          "ci_hi": float(np.quantile(boots[:, k], 0.975)), "beta_simple": float(b_simple[k]), "is_target": int(roi == target),
                          "target_rank": rank if roi == target else ""})
        print(f"unique {name}: {target} beta {b_unique[kt]:+.2f} rank {rank}; top: " + ", ".join(f"{ROI_IDS[j]} {b_unique[j]:+.2f}" for j in np.argsort(-b_unique)[:3]))
    C.save_table("e4_unique", urows)

    # parcel-level ventral-stream contrasts (global z over vertices, mean over the parcel), both hemispheres
    labels = rois.load_parcel_labels(); names = rois.load_parcel_names()
    verts = [C.tribe_vertices(c, "noaudio", zscore=False) for c in clips]
    cat = np.vstack([v[V] for v in verts]); catz = (cat - cat.mean(0)) / (cat.std(0) + 1e-8)
    prows = []
    for name, (keys, target) in CONTRASTS.items():
        score = ann[:, [prompts.ANN_IDS.index(k) for k in keys]].mean(1)
        hi, lo, _, _ = sets(score)
        dv = catz[hi].mean(0) - catz[lo].mean(0)
        for p in VENTRAL:
            for hemi in ("L", "R"):
                i = names.index(f"{hemi}_{p}") + 1
                prows.append({"contrast": name, "parcel": f"{hemi}_{p}", "diff_z": float(dv[labels == i].mean()), "n_vertices": int((labels == i).sum())})
    C.save_table("e4_parcels", prows)


if __name__ == "__main__":
    run()
