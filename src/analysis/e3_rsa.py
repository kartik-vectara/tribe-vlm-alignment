"""E3: representational similarity analysis on windows of the analysed seconds.

All RDMs are built from un-z-scored data (within-clip z-scoring forces the windows of a clip apart). RDM_tribe:
1 - Pearson r between window-mean vertex patterns; RDM_vlm_desc: 1 - cosine; RDM_vlm_ann: correlation distance over
the 30 annotations; low-level: Euclidean on globally standardised features; CLIP: cosine. Low-dimensional blocks
(single annotations, the four speech annotations, the has-speech indicator) use Euclidean distance so that no
distance is ever undefined (rdm() asserts this).
Primary statistic: Spearman rho between the upper triangles over *between-clip* window pairs (within-clip pairs are
close in every representation and would inflate the agreement); the all-pairs rho is reported alongside.
Null: permute clip labels (windows move as clip blocks), 1000x; p-values are BH-corrected across the four model
RDMs. Partial correlations get the same clip-permutation null.
Outputs: results/tables/e3_rsa.csv, e3_roi_rsa.csv, e3_rdms.npz, e3_annotation_drivers.json, e3_single_annotation_rsa.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import stats as st  # noqa: E402
from src.analysis import common as C  # noqa: E402
from src.prompts import ANN_IDS  # noqa: E402
from src.rois import ROI_IDS  # noqa: E402

A = C.CFG["analysis"]
W = int(A["rsa_window_s"])


def window_means(x: np.ndarray) -> np.ndarray:
    """Split the analysed seconds into n = floor(len / W) nearly equal windows (sizes differ by at most one)."""
    x = x[C.T0:C.T1]
    n = max(1, x.shape[0] // W)
    return np.stack([part.mean(0) for part in np.array_split(x, n)])


def between_mask(cw: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(len(cw), 1)
    return cw[iu[0]] != cw[iu[1]]


def rdm(X: np.ndarray, metric: str) -> np.ndarray:
    d = pdist(X, metric=metric)
    assert not np.isnan(d).any(), f"undefined distances with metric {metric} (constant rows?)"
    return d


def rsa_stat(a: np.ndarray, b: np.ndarray) -> float:
    return float(spearmanr(a, b).statistic)


def partial_spearman(a, b, *controls):
    ra, rb = rankdata(a), rankdata(b)
    Xc = np.column_stack([np.ones(len(ra))] + [rankdata(c) for c in controls])
    res_a = ra - Xc @ np.linalg.lstsq(Xc, ra, rcond=None)[0]
    res_b = rb - Xc @ np.linalg.lstsq(Xc, rb, rcond=None)[0]
    return float(np.corrcoef(res_a, res_b)[0, 1])


def block_orders(clip_of_window: np.ndarray, n_perm: int, rng) -> list[np.ndarray]:
    """Row orders that permute clip identities: window i of clip c is paired with window i of clip pi(c)."""
    clips = np.unique(clip_of_window)
    orders = []
    for _ in range(n_perm):
        perm = rng.permutation(clips)
        orders.append(np.concatenate([np.where(clip_of_window == perm[j])[0] for j in range(len(clips))]))
    return orders


def clip_block_null(Xa: np.ndarray, Xb: np.ndarray, clip_of_window: np.ndarray, metric_a: str, metric_b: str,
                    n_perm: int, rng, mask=None, controls: list[np.ndarray] | None = None) -> np.ndarray:
    """Null of rsa_stat(rdm(Xa), rdm(Xb[order])) (or of the partial rho given fixed control RDMs) over clip permutations."""
    base = rdm(Xa, metric_a)
    null = np.empty(n_perm)
    for p, order in enumerate(block_orders(clip_of_window, n_perm, rng)):
        d = rdm(Xb[order], metric_b)
        a, b = (base, d) if mask is None else (base[mask], d[mask])
        if controls:
            null[p] = partial_spearman(a, b, *[(c if mask is None else c[mask]) for c in controls])
        else:
            null[p] = rsa_stat(a, b)
    return null


def pval(obs, null):
    return float((1 + (null >= obs).sum()) / (1 + len(null)))


def run():
    clips = [c for c in C.clip_ids("main") if C.tribe_available(c) and "vlm_desc" in C.features(c)]
    rng = np.random.default_rng(C.CFG["seed"])
    T, D, Ann, cw = [], [], [], []
    for c in clips:
        f = C.features(c)
        t = window_means(C.tribe_vertices(c, "noaudio", zscore=False))
        T.append(t); D.append(window_means(f["vlm_desc"])); Ann.append(window_means(f["vlm_ann"])); cw += [c] * t.shape[0]
    T, D, Ann, cw = np.vstack(T), np.vstack(D), np.vstack(Ann), np.array(cw)
    bm = between_mask(cw)
    low = np.vstack([window_means(C.features(c)["low_level"]) for c in clips]); low = (low - low.mean(0)) / (low.std(0) + 1e-8)
    ce = np.vstack([window_means(C.features(c)["clip_emb"]) for c in clips])
    rdm_t = rdm(T, "correlation")
    models = {"vlm_desc": (D, "cosine"), "vlm_ann": (Ann, "correlation"), "low_level": (low, "euclidean"), "clip_emb": (ce, "cosine")}
    rdms = {k: rdm(X, m) for k, (X, m) in models.items()}
    rows = []
    for name, (Xb, mb) in models.items():
        r_b = rdms[name]
        obs_b = rsa_stat(rdm_t[bm], r_b[bm]); obs_all = rsa_stat(rdm_t, r_b)
        null_b = clip_block_null(T, Xb, cw, "correlation", mb, A["n_permutations"], rng, mask=bm)
        null_all = clip_block_null(T, Xb, cw, "correlation", mb, A["n_permutations"], rng)
        rows.append({"model_rdm": name, "rho_between_clips": obs_b, "null_mean_between": float(null_b.mean()),
                     "null_95_between": float(np.quantile(null_b, 0.95)), "p_perm_between": pval(obs_b, null_b),
                     "spearman_rho": obs_all, "null_mean": float(null_all.mean()), "null_95": float(np.quantile(null_all, 0.95)),
                     "p_perm": pval(obs_all, null_all), "n_windows": int(T.shape[0]), "n_clips": len(clips),
                     "n_windows_per_clip": int(T.shape[0] // len(clips))})
        print(name, rows[-1])
    for col, out in (("p_perm_between", "p_fdr_between"), ("p_perm", "p_fdr")):
        rej, adj = st.bh_fdr(np.array([r[col] for r in rows]), A["fdr_q"])
        for r, a, j in zip(rows, adj, rej):
            r[out] = float(a); r["sig_" + out] = int(j)
    C.save_table("e3_rsa", rows)

    # --- what drives the annotation match: single annotations, speech block, has-speech indicator, partials with nulls
    single = []
    for j, key in enumerate(ANN_IDS):
        col = Ann[:, j:j + 1]
        if col.std() == 0:
            continue
        single.append({"annotation": key, "rho_between_clips": rsa_stat(rdm_t[bm], rdm(col, "euclidean")[bm]),
                       "spearman_rho": rsa_stat(rdm_t, rdm(col, "euclidean"))})
    single.sort(key=lambda r: -r["rho_between_clips"])
    C.save_table("e3_single_annotation_rsa", single)
    speech_keys = ["speech", "speaker_visible", "word_rate", "language_complexity"]
    sp_idx = [ANN_IDS.index(k) for k in speech_keys]
    nonspeech_idx = [i for i in range(len(ANN_IDS)) if i not in sp_idx]
    man = C.manifest_by_id()
    has_speech_clip = np.array([[int(man[c]["has_speech"])] for c in cw], float)      # clip-level indicator from the manifest
    speech_block = Ann[:, sp_idx]
    nonspeech_block = Ann[:, nonspeech_idx]
    rdm_speech = rdm(speech_block, "euclidean"); rdm_has = rdm(has_speech_clip, "euclidean")
    rdm_non = rdm(nonspeech_block, "correlation")
    rdm_a, rdm_low, rdm_ce = rdms["vlm_ann"], rdms["low_level"], rdms["clip_emb"]
    nperm = A["n_permutations"]
    drivers = {}
    for key, Xb, mb, in (("has_speech_indicator", has_speech_clip, "euclidean"), ("speech_annotations_only", speech_block, "euclidean"),
                         ("nonspeech_annotations_only", nonspeech_block, "correlation")):
        r_b = rdm(Xb, mb)
        obs = rsa_stat(rdm_t[bm], r_b[bm]); null = clip_block_null(T, Xb, cw, "correlation", mb, nperm, rng, mask=bm)
        drivers[f"rho_{key}"] = obs; drivers[f"p_{key}"] = pval(obs, null); drivers[f"null95_{key}"] = float(np.quantile(null, 0.95))
    # partial rho of each model RDM with the TRIBE RDM given control RDMs; null permutes the model RDM's clips, controls fixed
    for name, Xb, mb in (("vlm_ann", Ann, "correlation"), ("low_level", low, "euclidean"), ("clip_emb", ce, "cosine"), ("vlm_desc", D, "cosine")):
        for cname, ctrl in (("has_speech", [rdm_has]), ("has_speech_low_level", [rdm_has, rdm_low]), ("low_level", [rdm_low])):
            if name == "low_level" and "low_level" in cname:
                continue
            obs = partial_spearman(rdm_t[bm], rdms[name][bm], *[c[bm] for c in ctrl])
            null = clip_block_null(T, Xb, cw, "correlation", mb, nperm, rng, mask=bm, controls=ctrl)
            drivers[f"partial_{name}_given_{cname}"] = obs; drivers[f"p_partial_{name}_given_{cname}"] = pval(obs, null)
    loo = []
    for c in np.unique(cw):
        keep = cw != c
        Mt = squareform(rdm_t)[np.ix_(keep, keep)]; Ma = squareform(rdm_a)[np.ix_(keep, keep)]
        iu = np.triu_indices(keep.sum(), 1); sub_cw = cw[keep]
        m2 = sub_cw[iu[0]] != sub_cw[iu[1]]
        loo.append(rsa_stat(Mt[iu][m2], Ma[iu][m2]))
    drivers.update({"loo_min": float(min(loo)), "loo_max": float(max(loo)), "top_single": single[:5],
                    "n_windows_has_speech": int(has_speech_clip.sum()), "n_windows": int(len(cw)),
                    "mean_dist_tribe_within": float(rdm_t[~bm].mean()), "mean_dist_tribe_between": float(rdm_t[bm].mean()),
                    "mean_dist_ann_within": float(rdm_a[~bm].mean()), "mean_dist_ann_between": float(rdm_a[bm].mean())})
    C.save_json("e3_annotation_drivers", drivers)
    print("annotation drivers:", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in drivers.items() if k != "top_single"}))
    np.savez_compressed(C.TABLES / "e3_rdms.npz", tribe=rdm_t, vlm_desc=rdms["vlm_desc"], vlm_ann=rdm_a, low_level=rdm_low, clip_emb=rdm_ce, clip_of_window=cw)

    # per-ROI RSA (TRIBE pattern restricted to the ROI's vertices), between-clip pairs; one FDR family per model RDM
    roi_rows = []
    m = C.masks()
    for roi in ROI_IDS:
        Troi = np.vstack([window_means(C.tribe_vertices(c, "noaudio", zscore=False)[:, m[roi]]) for c in clips])
        r_t = rdm(Troi, "correlation")
        for name, Xb, mb in (("vlm_desc", D, "cosine"), ("vlm_ann", Ann, "correlation")):
            obs = rsa_stat(r_t[bm], rdms[name][bm])
            null = clip_block_null(Troi, Xb, cw, "correlation", mb, nperm, rng, mask=bm)
            roi_rows.append({"roi": roi, "model_rdm": name, "rho_between_clips": obs, "null_mean": float(null.mean()),
                             "null_95": float(np.quantile(null, 0.95)), "p_perm": pval(obs, null)})
    for name in ("vlm_desc", "vlm_ann"):
        sub = [r for r in roi_rows if r["model_rdm"] == name]
        rej, adj = st.bh_fdr(np.array([r["p_perm"] for r in sub]), A["fdr_q"])
        for r, a, j in zip(sub, adj, rej):
            r["p_fdr"] = a; r["sig_fdr"] = int(j)
    C.save_table("e3_roi_rsa", roi_rows)


if __name__ == "__main__":
    run()
