"""E2: learned simulation. Ridge regression from feature sets to TRIBE (ROIs and all vertices),
leave-clip-out GroupKFold (5 folds); the penalty is chosen *per target* and per outer fold by an inner
leave-clip-out CV on the training clips.

Variants: (i) within-clip standardisation of features and targets (preregistered; the metric is the within-clip r),
(ii) global standardisation (pooled over clips; the metric is reported both as within-clip r and as pooled r,
which includes between-clip variance), (iii) a PCA-reduced CLIP baseline whose dimension is chosen in the inner
loop, (iv) low-level and CLIP baselines resampled to the VLM's 0.5 Hz cadence, (v) FIR delays 0-4 TRs.
Null: clip-label permutation of the targets (whole clips of Y re-assigned to other clips' X), n_cv_null times,
for the ROI targets.

Outputs: results/tables/e2_roi.csv (feature_set x roi: CV r, CI), e2_summary.csv, e2_vertex_r_<set>_<cond>.npy,
e2_h3_contrasts.json, e2_fir.csv, e2_alphas_<cond>.csv, e2_alphas_fir.csv, e2_alpha_hist.csv, e2_global.csv,
e2_cadence.csv, e2_null.csv, e2_pca_dims.csv
"""
from __future__ import annotations

import sys
from collections import Counter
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
RATED_SECONDS = np.arange(1, C.DURATION, 2)   # the VLM rates at t = 1, 3, ..., 29 and the ratings are interpolated to 1 Hz


def fir_expand(X: np.ndarray, delays: list[int]) -> np.ndarray:
    return np.concatenate([np.vstack([np.repeat(X[:1], d, 0), X[:-d]]) if d else X for d in delays], axis=1)


def to_vlm_cadence(X: np.ndarray) -> np.ndarray:
    """Resample a 1 Hz feature matrix to the VLM's protocol: keep the rated seconds, linearly interpolate back."""
    full = np.arange(X.shape[0], dtype=float)
    return np.stack([np.interp(full, RATED_SECONDS.astype(float), X[RATED_SECONDS, j]) for j in range(X.shape[1])], 1)


def build(clips: list[str], keys: list[str], delays: list[int] | None, condition: str, vertices: bool,
          standardise: str = "within", cadence: str = "native"):
    """X (n, d), Y (n, targets), groups (n,). `standardise`: 'within' = z-score features and targets within clip
    (over the analysed seconds); 'global' = z-score pooled over clips (between-clip differences kept)."""
    Xs, Ys, G = [], [], []
    for gi, c in enumerate(clips):
        f = C.features(c)
        parts = []
        for k in keys:
            x = np.asarray(f[k], float)
            if cadence == "vlm" and k in ("low_level", "clip_emb"):
                x = to_vlm_cadence(x)
            parts.append(x)
        X = np.concatenate(parts, axis=1)
        if delays:
            X = fir_expand(X, delays)
        Y = C.tribe_vertices(c, condition, zscore=False) if vertices else C.tribe_rois(c, condition, zscore=False)
        X, Y = X[C.VALID], Y[C.VALID]
        if standardise == "within":
            X = C.zscore_cols(X); Y = C.zscore_cols(Y)
        Xs.append(X); Ys.append(Y); G += [gi] * X.shape[0]
    X, Y, G = np.vstack(Xs), np.vstack(Ys), np.array(G)
    if standardise == "global":
        X = C.zscore_cols(X); Y = C.zscore_cols(Y)
    return X, Y, G


def _ridge_grid(Xtr, Ytr, Xte, alphas):
    """Ridge predictions for every alpha at once (SVD of the standardised training design).
    Returns {alpha: (n_te, n_targets)}; intercept handled by centring on the training set."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    ymu = Ytr.mean(0); Ytr = Ytr - ymu
    with np.errstate(all="ignore"):   # macOS Accelerate emits spurious overflow warnings in matmul; outputs are checked finite
        return _ridge_grid_inner(Xtr, Ytr, Xte, alphas, ymu)


def _ridge_grid_inner(Xtr, Ytr, Xte, alphas, ymu):
    U, s_, Vt = np.linalg.svd(Xtr, full_matrices=False)
    UtY = U.T @ Ytr
    out = {}
    for a in alphas:
        W = Vt.T @ ((s_ / (s_ ** 2 + a))[:, None] * UtY)
        out[a] = Xte @ W + ymu
        assert np.isfinite(out[a]).all()
    return out


CHOSEN_ALPHAS: list[dict] = []
CHOSEN_DIMS: list[dict] = []


def _pca_fit(Xtr, n_comp):
    mu = Xtr.mean(0)
    _, _, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)
    return mu, Vt[:n_comp].T


def cv_predict(X, Y, groups, n_splits: int, alphas, tag: str = "", pca_dims: list[int] | None = None,
               record: bool = True) -> np.ndarray:
    """Leave-clip-out predictions. For every outer fold an inner leave-clip-out CV on the training clips scores
    each (alpha [, PCA dimension]) by the mean within-clip r of each target; the best alpha is chosen *per target*
    (and the PCA dimension per fold, by the mean over targets). sklearn's RidgeCV uses efficient LOO over samples,
    which is not group-aware and overfits the within-clip autocorrelation."""
    pred = np.zeros_like(Y, dtype=float)
    alphas = [float(a) for a in alphas]
    dims = [None] if not pca_dims else [int(d) for d in pca_dims]
    for tr, te in GroupKFold(n_splits=n_splits).split(X, Y, groups):
        gtr = groups[tr]
        n_inner = min(3, len(np.unique(gtr)))
        # score[(dim, alpha)] -> (n_inner_folds, n_targets)
        score = {(d, a): [] for d in dims for a in alphas}
        for itr, ite in GroupKFold(n_splits=n_inner).split(X[tr], Y[tr], gtr):
            for d in dims:
                Xi_tr, Xi_te = X[tr][itr], X[tr][ite]
                if d is not None:
                    mu, P = _pca_fit(Xi_tr, d); Xi_tr, Xi_te = (Xi_tr - mu) @ P, (Xi_te - mu) @ P
                preds = _ridge_grid(Xi_tr, Y[tr][itr], Xi_te, alphas)
                for a in alphas:
                    score[(d, a)].append(np.nanmean(per_clip_r(preds[a], Y[tr][ite], gtr[ite]), axis=0))
        S = {key: np.nanmean(np.array(v), axis=0) for key, v in score.items()}     # (n_targets,) per (dim, alpha)
        best_dim = dims[0]
        if len(dims) > 1:
            best_dim = max(dims, key=lambda d: np.nanmean([np.nanmax([S[(d, a)][j] for a in alphas]) for j in range(Y.shape[1])]))
            if record:
                CHOSEN_DIMS.append({"tag": tag, "fold": int(groups[te][0]), "dim": best_dim})
        best_alpha = np.array([alphas[int(np.nanargmax([S[(best_dim, a)][j] for a in alphas]))] for j in range(Y.shape[1])])
        if record:
            cnt = Counter(best_alpha.tolist())
            CHOSEN_ALPHAS.append({"tag": tag, "fold": int(groups[te][0]), "n_targets": int(Y.shape[1]),
                                  "median_log10_alpha": float(np.median(np.log10(best_alpha))),
                                  "frac_top_of_grid": float(np.mean(best_alpha == max(alphas))),
                                  "frac_bottom_of_grid": float(np.mean(best_alpha == min(alphas))),
                                  "counts": " ".join(f"{int(np.log10(a))}:{c}" for a, c in sorted(cnt.items())),
                                  "mean_inner_r": float(np.nanmean([S[(best_dim, a)][j] for j, a in enumerate(best_alpha)]))})
        Xtr_, Xte_ = X[tr], X[te]
        if best_dim is not None:
            mu, P = _pca_fit(Xtr_, best_dim); Xtr_, Xte_ = (Xtr_ - mu) @ P, (Xte_ - mu) @ P
        preds = _ridge_grid(Xtr_, Y[tr], Xte_, sorted(set(best_alpha.tolist())))
        out = np.empty((len(te), Y.shape[1]))
        for j, a in enumerate(best_alpha):
            out[:, j] = preds[a][:, j]
        pred[te] = out
    return pred


def per_clip_r(pred, Y, groups) -> np.ndarray:
    """(n_clips, n_targets) within-clip r of prediction vs target."""
    out = []
    for g in np.unique(groups):
        m = groups == g
        out.append(st.columnwise_pearson(pred[m], Y[m]))
    return np.array(out)


def permute_clips(Y, groups, rng):
    """Re-assign whole clips of Y to other clips (a derangement), keeping each clip's own temporal structure."""
    clips = np.unique(groups)
    while True:
        perm = rng.permutation(len(clips))
        if not np.any(perm == np.arange(len(clips))):
            break
    out = np.empty_like(Y)
    for a, b in zip(clips, clips[perm]):
        out[groups == a] = Y[groups == b]
    return out


def run(condition: str = "noaudio"):
    clips = [c for c in C.clip_ids("main") if C.tribe_available(c) and (C.FEAT_DIR / f"{c}.npz").exists()
             and "vlm_ann" in C.features(c)]
    rng = np.random.default_rng(C.CFG["seed"])
    alphas = A["ridge_alphas"]
    n_splits = min(A["cv"]["n_splits"], len(clips))
    roi_rows, summary, per_set_clip_roi = [], [], {}
    sets = dict(SETS); sets["clip_emb_pca"] = ["clip_emb"]
    for name, keys in sets.items():
        pca = A["pca_dims"] if name == "clip_emb_pca" else None
        X, Y, G = build(clips, keys, None, condition, vertices=False)
        pred = cv_predict(X, Y, G, n_splits, alphas, tag=f"{name}:{condition}:roi", pca_dims=pca)
        rc = per_clip_r(pred, Y, G)                       # (clips, 21)
        per_set_clip_roi[name] = rc
        for k, roi in enumerate(ROI_IDS):
            point, lo, hi = st.bootstrap_ci(rc[:, k], A["n_bootstrap"], rng)
            roi_rows.append({"feature_set": name, "condition": condition, "roi": roi, "cv_r": point, "ci_lo": lo, "ci_hi": hi})
        # vertices
        Xv, Yv, Gv = build(clips, keys, None, condition, vertices=True)
        predv = cv_predict(Xv, Yv, Gv, n_splits, alphas, tag=f"{name}:{condition}:vertex", pca_dims=pca)
        rv = per_clip_r(predv, Yv, Gv)                    # (clips, 20484)
        rv_mean = np.array([st.fisher_mean(rv[:, j]) for j in range(rv.shape[1])])
        np.save(C.TABLES / f"e2_vertex_r_{name}_{condition}.npy", rv_mean.astype(np.float32))
        summary.append({"feature_set": name, "condition": condition, "n_features": X.shape[1],
                        "mean_roi_r": st.fisher_mean(rc.ravel()), "mean_vertex_r": float(np.nanmean(rv_mean)),
                        "median_vertex_r": float(np.nanmedian(rv_mean)), "frac_vertices_r_gt_0.1": float((rv_mean > 0.1).mean())})
        print(f"{name:<20} roi r {summary[-1]['mean_roi_r']:.3f}  vertex r {summary[-1]['mean_vertex_r']:.3f}")
    C.save_table(f"e2_roi_{condition}" if condition != "noaudio" else "e2_roi", roi_rows)
    C.save_table(f"e2_alphas_{condition}", CHOSEN_ALPHAS); CHOSEN_ALPHAS.clear()
    if CHOSEN_DIMS:
        C.save_table(f"e2_pca_dims_{condition}" if condition != "noaudio" else "e2_pca_dims", CHOSEN_DIMS); CHOSEN_DIMS.clear()
    C.save_table(f"e2_summary_{condition}" if condition != "noaudio" else "e2_summary", summary)
    np.savez(C.TABLES / f"e2_per_clip_roi_{condition}.npz", clips=np.array(clips), **per_set_clip_roi)

    if condition == "noaudio":
        # H3 contrasts: vlm_ann vs low_level per ROI group; vlm_ann vs clip_emb (and PCA CLIP) overall
        def gmean(rc, g):
            idx = [ROI_IDS.index(x) for x in GROUPS[g]] if g != "V1" else [ROI_IDS.index("V1")]
            return np.array([st.fisher_mean(rc[i, idx]) for i in range(rc.shape[0])])
        out = {}
        for g in ("category_selective", "language_sts", "dmn", "V1", "auditory"):
            d = st.fisher_z(gmean(per_set_clip_roi["vlm_ann"], g)) - st.fisher_z(gmean(per_set_clip_roi["low_level"], g))
            p, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.mean)
            out[f"ann_minus_lowlevel_{g}"] = {"dz": p, "ci_lo": lo, "ci_hi": hi}
        allm = {s: np.array([st.fisher_mean(per_set_clip_roi[s][i]) for i in range(len(clips))]) for s in ("vlm_ann", "clip_emb", "clip_emb_pca", "low_level")}
        for nm, d in (("ann_minus_clip_all", st.fisher_z(allm["vlm_ann"]) - st.fisher_z(allm["clip_emb"])),
                      ("ann_minus_clippca_all", st.fisher_z(allm["vlm_ann"]) - st.fisher_z(allm["clip_emb_pca"])),
                      ("ann_minus_lowlevel_all", st.fisher_z(allm["vlm_ann"]) - st.fisher_z(allm["low_level"]))):
            p, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.mean)
            out[nm] = {"dz": p, "ci_lo": lo, "ci_hi": hi}
        C.save_json("e2_h3_contrasts", out)

        # clip-label permutation null of the mean ROI r (within-clip standardisation) for the key sets
        null_rows = []
        for name in ("vlm_ann", "low_level", "clip_emb", "clip_emb_pca", "vlm_roi"):
            keys = sets[name]; pca = A["pca_dims"] if name == "clip_emb_pca" else None
            X, Y, G = build(clips, keys, None, condition, vertices=False)
            obs = st.fisher_mean(per_set_clip_roi[name].ravel())
            null = []
            for _ in range(int(A["n_cv_null"])):
                Yp = permute_clips(Y, G, rng)
                null.append(st.fisher_mean(per_clip_r(cv_predict(X, Yp, G, n_splits, alphas, record=False, pca_dims=pca), Yp, G).ravel()))
            null = np.array(null)
            null_rows.append({"feature_set": name, "mean_roi_r": obs, "null_mean": float(null.mean()), "null_95": float(np.quantile(null, 0.95)),
                              "p_perm": st.perm_pvalue(obs, null, "greater"), "n_perm": len(null)})
            print("null", null_rows[-1])
        C.save_table("e2_null", null_rows)

        # global standardisation variant (features and targets z-scored pooled over clips): within-clip r and pooled r
        grows = []
        for name in ("vlm_ann", "low_level", "clip_emb", "clip_emb_pca", "vlm_roi", "vlm_desc"):
            keys = sets[name]; pca = A["pca_dims"] if name == "clip_emb_pca" else None
            X, Y, G = build(clips, keys, None, condition, vertices=False, standardise="global")
            pred = cv_predict(X, Y, G, n_splits, alphas, tag=f"{name}:{condition}:roi:global", pca_dims=pca)
            rc = per_clip_r(pred, Y, G)
            pooled = st.columnwise_pearson(pred, Y)
            grows.append({"feature_set": name, "mean_roi_r_within": st.fisher_mean(rc.ravel()), "mean_roi_r_pooled": st.fisher_mean(pooled),
                          "mean_roi_r_within_std": next(s["mean_roi_r"] for s in summary if s["feature_set"] == name)})
            print("global", grows[-1])
        C.save_table("e2_global", grows)
        C.save_table("e2_alphas_global", CHOSEN_ALPHAS); CHOSEN_ALPHAS.clear(); CHOSEN_DIMS.clear()

        # baselines resampled to the VLM's 0.5 Hz cadence (sensitivity)
        crows = []
        for name in ("low_level", "clip_emb", "clip_emb_pca"):
            keys = sets[name]; pca = A["pca_dims"] if name == "clip_emb_pca" else None
            X, Y, G = build(clips, keys, None, condition, vertices=False, cadence="vlm")
            rc = per_clip_r(cv_predict(X, Y, G, n_splits, alphas, record=False, pca_dims=pca), Y, G)
            crows.append({"feature_set": name, "mean_roi_r_vlm_cadence": st.fisher_mean(rc.ravel()),
                          "mean_roi_r_native": next(s["mean_roi_r"] for s in summary if s["feature_set"] == name)})
        C.save_table("e2_cadence", crows)

        # FIR variant for the three key sets (separate alpha file)
        rows = []
        for name in ("vlm_ann", "low_level", "clip_emb"):
            X, Y, G = build(clips, SETS[name], A["fir_delays_tr"], condition, vertices=False)
            rc = per_clip_r(cv_predict(X, Y, G, n_splits, alphas, tag=f"{name}:fir"), Y, G)
            rows.append({"feature_set": name, "fir_delays": str(A["fir_delays_tr"]), "mean_roi_r": st.fisher_mean(rc.ravel()),
                         "mean_roi_r_no_fir": next(s["mean_roi_r"] for s in summary if s["feature_set"] == name)})
        C.save_table("e2_fir", rows)
        C.save_table("e2_alphas_fir", CHOSEN_ALPHAS); CHOSEN_ALPHAS.clear()


if __name__ == "__main__":
    run("noaudio")
    run("full")
