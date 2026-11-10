"""E2: learned simulation. Ridge regression from feature sets to TRIBE (ROIs and all vertices),
leave-clip-out GroupKFold (5 folds), inner RidgeCV over the alpha grid.

Outputs: results/tables/e2_roi.csv (feature_set x roi: CV r, CI), e2_summary.csv (feature_set: mean ROI r,
mean vertex r, median vertex r), e2_vertex_r_<set>.npy (20484,), e2_h3_contrasts.json, e2_fir.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import stats as st  # noqa: E402
from src.analysis import common as C  # noqa: E402
from src.analysis.e1_zero_shot import GROUPS  # noqa: E402
from src.rois import ROI_IDS  # noqa: E402

A = C.CFG["analysis"]
SETS = {
    "vlm_ann": ["vlm_ann"],
    "vlm_desc": ["vlm_desc"],
    "vlm_roi": ["vlm_roi"],
    "low_level": ["low_level"],
    "clip_emb": ["clip_emb"],
    "vlm_ann+desc": ["vlm_ann", "vlm_desc"],
    "vlm_all": ["vlm_ann", "vlm_desc", "vlm_roi"],
    "vlm_ann+low_level": ["vlm_ann", "low_level"],
    "clip_emb+vlm_ann": ["clip_emb", "vlm_ann"],
}


def fir_expand(X: np.ndarray, delays: list[int]) -> np.ndarray:
    return np.concatenate([np.vstack([np.repeat(X[:1], d, 0), X[:-d]]) if d else X for d in delays], axis=1)


def build(clips: list[str], keys: list[str], delays: list[int] | None, condition: str, vertices: bool):
    Xs, Ys, G = [], [], []
    for gi, c in enumerate(clips):
        f = C.features(c)
        X = np.concatenate([C.zscore_cols(f[k]) for k in keys], axis=1)
        if delays:
            X = fir_expand(X, delays)
        Y = C.tribe_vertices(c, condition) if vertices else C.tribe_rois(c, condition)
        X, Y = X[C.VALID], Y[C.VALID]
        Xs.append(X); Ys.append(Y); G += [gi] * X.shape[0]
    return np.vstack(Xs), np.vstack(Ys), np.array(G)


def _ridge_grid(Xtr, Ytr, Xte, alphas):
    """Ridge predictions for every alpha at once (SVD of the standardised training design).
    Returns {alpha: (n_te, n_targets)}; intercept handled by centring on the training set."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    ymu = Ytr.mean(0); Ytr = Ytr - ymu
    with np.errstate(all="ignore"):   # macOS Accelerate emits spurious overflow warnings in matmul; outputs are checked finite
        return _ridge_grid_inner(Xtr, Ytr, Xte, alphas, mu, sd, ymu)


def _ridge_grid_inner(Xtr, Ytr, Xte, alphas, mu, sd, ymu):
    U, s_, Vt = np.linalg.svd(Xtr, full_matrices=False)
    UtY = U.T @ Ytr
    out = {}
    for a in alphas:
        W = Vt.T @ ((s_ / (s_ ** 2 + a))[:, None] * UtY)
        out[a] = Xte @ W + ymu
        assert np.isfinite(out[a]).all()
    return out


CHOSEN_ALPHAS: list[dict] = []


def cv_predict(X, Y, groups, n_splits: int, alphas, tag: str = "") -> np.ndarray:
    """Leave-clip-out predictions. The ridge penalty is chosen per outer fold by an inner
    leave-clip-out CV on the training clips (mean validation r over targets), so that the within-clip
    autocorrelation can never make a small alpha look good (sklearn's RidgeCV uses efficient LOO over
    *samples*, which is not group-aware and overfits badly here)."""
    pred = np.zeros_like(Y, dtype=float)
    alphas = [float(a) for a in alphas]
    for tr, te in GroupKFold(n_splits=n_splits).split(X, Y, groups):
        gtr = groups[tr]
        n_inner = min(3, len(np.unique(gtr)))
        score = {a: [] for a in alphas}
        for itr, ite in GroupKFold(n_splits=n_inner).split(X[tr], Y[tr], gtr):
            preds = _ridge_grid(X[tr][itr], Y[tr][itr], X[tr][ite], alphas)
            for a in alphas:
                score[a].append(np.nanmean(st.columnwise_pearson(preds[a], Y[tr][ite])))
        best = max(alphas, key=lambda a: np.mean(score[a]))
        CHOSEN_ALPHAS.append({"tag": tag, "fold": int(groups[te][0]), "alpha": best, "inner_r": float(np.mean(score[best]))})
        pred[te] = _ridge_grid(X[tr], Y[tr], X[te], [best])[best]
    return pred


def per_clip_r(pred, Y, groups) -> np.ndarray:
    """(n_clips, n_targets) within-clip r of prediction vs target."""
    out = []
    for g in np.unique(groups):
        m = groups == g
        out.append(st.columnwise_pearson(pred[m], Y[m]))
    return np.array(out)


def run(condition: str = "noaudio"):
    clips = [c for c in C.clip_ids("main") if C.tribe_available(c) and (C.FEAT_DIR / f"{c}.npz").exists()
             and "vlm_ann" in C.features(c)]
    rng = np.random.default_rng(C.CFG["seed"])
    alphas = A["ridge_alphas"]
    roi_rows, summary, per_set_clip_roi = [], [], {}
    for name, keys in SETS.items():
        X, Y, G = build(clips, keys, None, condition, vertices=False)
        n_splits = min(A["cv"]["n_splits"], len(clips))
        pred = cv_predict(X, Y, G, n_splits, alphas, tag=f"{name}:{condition}:roi")
        rc = per_clip_r(pred, Y, G)                       # (clips, 21)
        per_set_clip_roi[name] = rc
        for k, roi in enumerate(ROI_IDS):
            point, lo, hi = st.bootstrap_ci(rc[:, k], A["n_bootstrap"], rng)
            roi_rows.append({"feature_set": name, "condition": condition, "roi": roi, "cv_r": point, "ci_lo": lo, "ci_hi": hi})
        # vertices
        Xv, Yv, Gv = build(clips, keys, None, condition, vertices=True)
        predv = cv_predict(Xv, Yv, Gv, n_splits, alphas, tag=f"{name}:{condition}:vertex")
        rv = per_clip_r(predv, Yv, Gv)                    # (clips, 20484)
        rv_mean = np.array([st.fisher_mean(rv[:, j]) for j in range(rv.shape[1])])
        np.save(C.TABLES / f"e2_vertex_r_{name}_{condition}.npy", rv_mean.astype(np.float32))
        summary.append({"feature_set": name, "condition": condition, "n_features": X.shape[1],
                        "mean_roi_r": st.fisher_mean(rc.ravel()), "mean_vertex_r": float(np.nanmean(rv_mean)),
                        "median_vertex_r": float(np.nanmedian(rv_mean)), "frac_vertices_r_gt_0.1": float((rv_mean > 0.1).mean())})
        print(f"{name:<20} roi r {summary[-1]['mean_roi_r']:.3f}  vertex r {summary[-1]['mean_vertex_r']:.3f}")
    C.save_table(f"e2_roi_{condition}" if condition != "noaudio" else "e2_roi", roi_rows)
    C.save_table(f"e2_alphas_{condition}", CHOSEN_ALPHAS); CHOSEN_ALPHAS.clear()
    C.save_table(f"e2_summary_{condition}" if condition != "noaudio" else "e2_summary", summary)
    np.savez(C.TABLES / f"e2_per_clip_roi_{condition}.npz", clips=np.array(clips), **per_set_clip_roi)

    if condition == "noaudio":
        # H3 contrasts: vlm_ann vs low_level per ROI group; vlm_ann vs clip_emb overall
        def gmean(rc, g):
            idx = [ROI_IDS.index(x) for x in GROUPS[g]] if g != "V1" else [ROI_IDS.index("V1")]
            return np.array([st.fisher_mean(rc[i, idx]) for i in range(rc.shape[0])])
        out = {}
        for g in ("category_selective", "language_sts", "dmn", "V1", "auditory"):
            d = st.fisher_z(gmean(per_set_clip_roi["vlm_ann"], g)) - st.fisher_z(gmean(per_set_clip_roi["low_level"], g))
            p, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.mean)
            out[f"ann_minus_lowlevel_{g}"] = {"dz": p, "ci_lo": lo, "ci_hi": hi}
        all_ann = np.array([st.fisher_mean(per_set_clip_roi["vlm_ann"][i]) for i in range(len(clips))])
        all_clip = np.array([st.fisher_mean(per_set_clip_roi["clip_emb"][i]) for i in range(len(clips))])
        all_low = np.array([st.fisher_mean(per_set_clip_roi["low_level"][i]) for i in range(len(clips))])
        for nm, d in (("ann_minus_clip_all", st.fisher_z(all_ann) - st.fisher_z(all_clip)),
                      ("ann_minus_lowlevel_all", st.fisher_z(all_ann) - st.fisher_z(all_low))):
            p, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.mean)
            out[nm] = {"dz": p, "ci_lo": lo, "ci_hi": hi}
        C.save_json("e2_h3_contrasts", out)

        # FIR variant for the three key sets
        rows = []
        for name in ("vlm_ann", "low_level", "clip_emb"):
            X, Y, G = build(clips, SETS[name], A["fir_delays_tr"], condition, vertices=False)
            rc = per_clip_r(cv_predict(X, Y, G, n_splits, alphas, tag=f"{name}:fir"), Y, G)
            rows.append({"feature_set": name, "fir_delays": str(A["fir_delays_tr"]), "mean_roi_r": st.fisher_mean(rc.ravel()),
                         "mean_roi_r_no_fir": next(s["mean_roi_r"] for s in summary if s["feature_set"] == name)})
        C.save_table("e2_fir", rows)


if __name__ == "__main__":
    run("noaudio")
    run("full")
