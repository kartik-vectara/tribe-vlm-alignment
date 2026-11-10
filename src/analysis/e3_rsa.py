"""E3: representational similarity analysis on 5 s windows.

All RDMs are built from un-z-scored data (within-clip z-scoring forces the windows of a clip apart and
inverted the block structure in a first version). RDM_tribe: 1 - Pearson r between window-mean vertex
patterns; RDM_vlm_desc: 1 - cosine; RDM_vlm_ann / low-level / CLIP: correlation / euclidean / cosine.
Statistic: Spearman r between upper triangles, over all window pairs and over between-clip pairs only.
Null: permute clip labels (windows move as clip blocks), 1000x. Windows start at analysis.start_s.
Outputs: results/tables/e3_rsa.csv, e3_roi_rsa.csv, e3_rdms.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import json

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.analysis import common as C  # noqa: E402
from src.rois import ROI_IDS  # noqa: E402

A = C.CFG["analysis"]
W = int(A["rsa_window_s"])


def window_means(x: np.ndarray) -> np.ndarray:
    x = x[C.T0:]
    n = x.shape[0] // W
    return x[: n * W].reshape(n, W, -1).mean(1)


def between_only(d: np.ndarray, cw: np.ndarray) -> np.ndarray:
    from scipy.spatial.distance import squareform
    M = squareform(d); iu = np.triu_indices(len(cw), 1)
    mask = cw[iu[0]] != cw[iu[1]]
    return M[iu][mask]


def rdm(X: np.ndarray, metric: str) -> np.ndarray:
    d = pdist(X, metric=metric)
    return np.nan_to_num(d, nan=1.0)      # correlation/cosine distance is undefined for constant rows -> maximal


def rsa_stat(a: np.ndarray, b: np.ndarray) -> float:
    return float(spearmanr(a, b).statistic)


def clip_block_null(Xa: np.ndarray, Xb: np.ndarray, clip_of_window: np.ndarray, metric_a: str, metric_b: str,
                    n_perm: int, rng) -> np.ndarray:
    """Permute clip identities: window i of clip c is paired with window i of clip pi(c)."""
    clips = np.unique(clip_of_window)
    nw = len(clip_of_window) // len(clips)
    base = rdm(Xa, metric_a)
    null = np.empty(n_perm)
    for p in range(n_perm):
        perm = rng.permutation(clips)
        order = np.concatenate([np.where(clip_of_window == perm[j])[0] for j in range(len(clips))])
        null[p] = rsa_stat(base, rdm(Xb[order], metric_b))
    return null


def run():
    clips = [c for c in C.clip_ids("main") if C.tribe_available(c) and "vlm_desc" in C.features(c)]
    rng = np.random.default_rng(C.CFG["seed"])
    T, D, Ann, cw = [], [], [], []
    for c in clips:
        f = C.features(c)
        t = window_means(C.tribe_vertices(c, "noaudio", zscore=False))
        T.append(t); D.append(window_means(f["vlm_desc"])); Ann.append(window_means(f["vlm_ann"])); cw += [c] * t.shape[0]
    T, D, Ann, cw = np.vstack(T), np.vstack(D), np.vstack(Ann), np.array(cw)
    rdm_t = rdm(T, "correlation"); rdm_d = rdm(D, "cosine"); rdm_a = rdm(Ann, "correlation")
    rows = []
    for name, Xb, mb, r_b in (("vlm_desc", D, "cosine", rdm_d), ("vlm_ann", Ann, "correlation", rdm_a)):
        obs = rsa_stat(rdm_t, r_b)
        null = clip_block_null(T, Xb, cw, "correlation", mb, A["n_permutations"], rng)
        p = float((1 + (null >= obs).sum()) / (1 + len(null)))
        rows.append({"model_rdm": name, "spearman_rho": obs, "rho_between_clips": rsa_stat(between_only(rdm_t, cw), between_only(r_b, cw)),
                     "null_mean": float(null.mean()), "null_95": float(np.quantile(null, 0.95)),
                     "p_perm": p, "n_windows": int(T.shape[0]), "n_clips": len(clips)})
        print(name, rows[-1])
    # low-level & CLIP controls
    for name, key, metric in (("low_level", "low_level", "euclidean"), ("clip_emb", "clip_emb", "cosine")):
        Xb = np.vstack([window_means(C.features(c)[key]) for c in clips])
        if key == "low_level":
            Xb = (Xb - Xb.mean(0)) / (Xb.std(0) + 1e-8)      # global (not within-clip) standardisation for euclidean distance
        r_b = rdm(Xb, metric); obs = rsa_stat(rdm_t, r_b)
        null = clip_block_null(T, Xb, cw, "correlation", metric, A["n_permutations"], rng)
        rows.append({"model_rdm": name, "spearman_rho": obs, "rho_between_clips": rsa_stat(between_only(rdm_t, cw), between_only(r_b, cw)),
                     "null_mean": float(null.mean()), "null_95": float(np.quantile(null, 0.95)),
                     "p_perm": float((1 + (null >= obs).sum()) / (1 + len(null))), "n_windows": int(T.shape[0]), "n_clips": len(clips)})
    C.save_table("e3_rsa", rows)

    # --- what drives the annotation match: single annotations, a binary has-speech RDM, partial rho, LOO
    from src.prompts import ANN_IDS
    from scipy.stats import rankdata
    def partial_spearman(a, b, *controls):
        ra, rb = rankdata(a), rankdata(b)
        Xc = np.column_stack([np.ones(len(ra))] + [rankdata(c) for c in controls])
        res_a = ra - Xc @ np.linalg.lstsq(Xc, ra, rcond=None)[0]
        res_b = rb - Xc @ np.linalg.lstsq(Xc, rb, rcond=None)[0]
        return float(np.corrcoef(res_a, res_b)[0, 1])
    single = []
    for j, key in enumerate(ANN_IDS):
        col = Ann[:, j:j + 1]
        if col.std() == 0:
            continue
        single.append({"annotation": key, "spearman_rho": rsa_stat(rdm_t, rdm(col, "euclidean"))})
    single.sort(key=lambda r: -r["spearman_rho"])
    C.save_table("e3_single_annotation_rsa", single)
    speech_keys = ["speech", "speaker_visible", "word_rate", "language_complexity"]
    sp_idx = [ANN_IDS.index(k) for k in speech_keys]
    has_speech = (Ann[:, ANN_IDS.index("speech")] > 2).astype(float)[:, None]
    rdm_speech = rdm(Ann[:, sp_idx], "correlation"); rdm_has = rdm(has_speech, "euclidean")
    low = np.vstack([window_means(C.features(c)["low_level"]) for c in clips]); low = (low - low.mean(0)) / (low.std(0) + 1e-8)
    rdm_low = rdm(low, "euclidean")
    nonspeech_idx = [i for i in range(len(ANN_IDS)) if i not in sp_idx]
    loo = []
    for c in np.unique(cw):
        keep = cw != c
        from scipy.spatial.distance import squareform
        Mt = squareform(rdm_t)[np.ix_(keep, keep)]; Ma = squareform(rdm_a)[np.ix_(keep, keep)]
        iu = np.triu_indices(keep.sum(), 1); loo.append(rsa_stat(Mt[iu], Ma[iu]))
    C.save_json("e3_annotation_drivers", {
        "rho_has_speech_indicator": rsa_stat(rdm_t, rdm_has),
        "rho_speech_annotations_only": rsa_stat(rdm_t, rdm_speech),
        "rho_nonspeech_annotations_only": rsa_stat(rdm_t, rdm(Ann[:, nonspeech_idx], "correlation")),
        "partial_rho_given_speech_annotations": partial_spearman(rdm_t, rdm_a, rdm_speech),
        "partial_rho_given_has_speech": partial_spearman(rdm_t, rdm_a, rdm_has),
        "partial_rho_given_low_level": partial_spearman(rdm_t, rdm_a, rdm_low),
        "loo_min": float(min(loo)), "loo_max": float(max(loo)),
        "top_single": single[:5],
    })
    print("annotation drivers:", json.dumps(C.TABLES.joinpath("e3_annotation_drivers.json").read_text()[:400]))
    np.savez_compressed(C.TABLES / "e3_rdms.npz", tribe=rdm_t, vlm_desc=rdm_d, vlm_ann=rdm_a, clip_of_window=cw)

    # per-ROI RSA (TRIBE pattern restricted to the ROI's vertices)
    roi_rows = []
    m = C.masks()
    for roi in ROI_IDS:
        Troi = np.vstack([window_means(C.tribe_vertices(c, "noaudio", zscore=False)[:, m[roi]]) for c in clips])
        r_t = rdm(Troi, "correlation")
        for name, r_b, Xb, mb in (("vlm_desc", rdm_d, D, "cosine"), ("vlm_ann", rdm_a, Ann, "correlation")):
            obs = rsa_stat(r_t, r_b)
            null = clip_block_null(Troi, Xb, cw, "correlation", mb, A["n_permutations"], rng)
            roi_rows.append({"roi": roi, "model_rdm": name, "spearman_rho": obs, "null_95": float(np.quantile(null, 0.95)),
                             "p_perm": float((1 + (null >= obs).sum()) / (1 + len(null)))})
    from src import stats as st
    for name in ("vlm_desc", "vlm_ann"):
        sub = [r for r in roi_rows if r["model_rdm"] == name]
        rej, adj = st.bh_fdr(np.array([r["p_perm"] for r in sub]), A["fdr_q"])
        for r, a, j in zip(sub, adj, rej):
            r["p_fdr"] = a; r["sig_fdr"] = int(j)
    C.save_table("e3_roi_rsa", roi_rows)


if __name__ == "__main__":
    run()
