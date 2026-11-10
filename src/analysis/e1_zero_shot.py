"""E1: zero-shot simulation. VLM ROI ratings vs TRIBE ROI time courses.

  uv run python src/analysis/e1_zero_shot.py pilot    # choose lag / HRF / prompt variant (pilot clips only)
  uv run python src/analysis/e1_zero_shot.py main     # confirmatory results on the 24 main clips

Outputs (results/tables): e1_pilot_lag.csv, e1_pilot_variant.csv, e1_roi.csv, e1_roi_full.csv,
e1_group_contrasts.json, e1_across_clip.csv, e1_spatial.json, e1_h2_transcript.csv, e1_h4_condition.csv,
e1_selfconsistency.csv, e1_best_worst.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import stats as st  # noqa: E402
from src.analysis import common as C  # noqa: E402
from src.rois import ROI_IDS  # noqa: E402

A = C.CFG["analysis"]
GROUPS = {
    "category_selective": ["FFA", "PPA", "LOC", "VWFA"],
    "early_visual": ["V1", "V2V3"],
    "auditory": ["A1", "AudBelt", "AudAssoc"],
    "language_sts": ["IFG_lang", "ATL_lang", "pSTS", "aSTS"],
    "dmn": ["PCC_Prec", "mPFC"],
}


def transform(v: np.ndarray, lag: int, hrf: bool) -> np.ndarray:
    """Apply lag (seconds; positive = VLM delayed relative to TRIBE) and optional HRF to (T, K) ratings."""
    out = np.empty_like(v)
    for k in range(v.shape[1]):
        x = v[:, k]
        if hrf:
            x = st.convolve_hrf(x)
        out[:, k] = st.lagged(x, lag)
    return out


def per_clip_r(clips: list[str], condition: str, variant: str, lag: int, hrf: bool, suffix: str = "",
               method: str = "pearson") -> np.ndarray:
    """(n_clips, 21) within-clip correlations (NaN where undefined)."""
    out = np.full((len(clips), len(ROI_IDS)), np.nan)
    for i, cid in enumerate(clips):
        v = C.vlm_roi(cid, variant, suffix)
        if v is None or not C.tribe_available(cid):
            continue
        t = C.tribe_rois(cid, condition)
        vv = transform(v, lag, hrf)
        for k in range(len(ROI_IDS)):
            out[i, k] = st.pearson(vv[:, k], t[:, k]) if method == "pearson" else st.spearman(vv[:, k], t[:, k])
    return out


def pilot():
    clips = C.clip_ids("pilot")
    rows = []
    best = None
    for variant in ("direct", "describe_then_rate"):
        if any(C.vlm_roi(c, variant) is None for c in clips):
            print(f"pilot: variant {variant} missing"); continue
        for hrf in (False, True):
            for lag in A["lags_s"]:
                r = per_clip_r(clips, "noaudio", variant, lag, hrf)
                m = st.fisher_mean(r[~np.isnan(r)])
                rows.append({"variant": variant, "hrf": int(hrf), "lag_s": lag, "mean_r": m,
                             "mean_r_catsel": st.fisher_mean(r[:, [ROI_IDS.index(x) for x in GROUPS["category_selective"]]].ravel())})
                if best is None or m > best[0]:
                    best = (m, variant, hrf, lag)
    C.save_table("e1_pilot_lag", rows)
    # variant comparison at each variant's own best lag/hrf
    vrows = []
    for variant in ("direct", "describe_then_rate"):
        sub = [x for x in rows if x["variant"] == variant]
        if sub:
            b = max(sub, key=lambda x: x["mean_r"])
            vrows.append(b)
    C.save_table("e1_pilot_variant", vrows)
    C.save_json("e1_pilot_choice", {"mean_r": best[0], "variant": best[1], "hrf": bool(best[2]), "lag_s": int(best[3])})
    print("pilot choice:", best)


def main():
    choice = __import__("json").loads((C.TABLES / "e1_pilot_choice.json").read_text())
    variant, hrf, lag = choice["variant"], choice["hrf"], choice["lag_s"]
    clips = C.clip_ids("main")
    clips = [c for c in clips if C.tribe_available(c) and C.vlm_roi(c, variant) is not None]
    C.save_json("e1_clips_used", clips)
    rng = np.random.default_rng(C.CFG["seed"])
    res = {}
    for cond in ("noaudio", "full"):
        rp = per_clip_r(clips, cond, variant, lag, hrf)
        rs = per_clip_r(clips, cond, variant, lag, hrf, method="spearman")
        rows = []
        for k, roi in enumerate(ROI_IDS):
            point, lo, hi = st.bootstrap_ci(rp[:, k], A["n_bootstrap"], rng)
            # circular-shift null per clip, aggregated with Fisher z like the observed statistic
            nulls = []
            for i, cid in enumerate(clips):
                v = transform(C.vlm_roi(cid, variant), lag, hrf)[:, k]
                t = C.tribe_rois(cid, cond)[:, k]
                nulls.append(st.circular_shift_null(v, t, A["n_permutations"] // 10, rng))
            nulls = np.array(nulls)  # (clips, nperm)
            null_mean = np.array([st.fisher_mean(nulls[:, j]) for j in range(nulls.shape[1])])
            p = st.perm_pvalue(point, null_mean)
            rows.append({"condition": cond, "roi": roi, "r_pearson": point, "ci_lo": lo, "ci_hi": hi,
                         "r_spearman": st.fisher_mean(rs[:, k]), "null_mean": float(np.nanmean(null_mean)),
                         "null_95": float(np.nanquantile(null_mean, 0.95)), "p_perm": p, "n_clips": int((~np.isnan(rp[:, k])).sum())})
        rej, adj = st.bh_fdr(np.array([r["p_perm"] for r in rows]), A["fdr_q"])
        for r, a, j in zip(rows, adj, rej):
            r["p_fdr"] = a; r["sig_fdr"] = int(j)
        res[cond] = (rp, rows)
        C.save_table("e1_roi" if cond == "noaudio" else "e1_roi_full", rows)
    rp_na, rp_full = res["noaudio"][0], res["full"][0]

    # H1: group contrasts (paired bootstrap over clips)
    def group_mean(rp, g):
        idx = [ROI_IDS.index(x) for x in GROUPS[g]]
        return np.array([st.fisher_mean(rp[i, idx]) for i in range(rp.shape[0])])
    contrasts = {}
    cs = group_mean(rp_na, "category_selective")
    for g in ("early_visual", "dmn"):
        d = cs - group_mean(rp_na, g)
        point, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.mean)
        contrasts[f"catsel_minus_{g}"] = {"diff": point, "ci_lo": lo, "ci_hi": hi, "n": int((~np.isnan(d)).sum())}
    for g in GROUPS:
        point, lo, hi = st.bootstrap_ci(group_mean(rp_na, g), A["n_bootstrap"], rng)
        contrasts[f"group_{g}"] = {"r": point, "ci_lo": lo, "ci_hi": hi}
    C.save_json("e1_group_contrasts", contrasts)

    # H4: noaudio - full per ROI
    rows = []
    for k, roi in enumerate(ROI_IDS):
        d = st.fisher_z(rp_na[:, k]) - st.fisher_z(rp_full[:, k])
        point, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.mean)
        rows.append({"roi": roi, "dz_noaudio_minus_full": point, "ci_lo": lo, "ci_hi": hi,
                     "r_noaudio": st.fisher_mean(rp_na[:, k]), "r_full": st.fisher_mean(rp_full[:, k])})
    C.save_table("e1_h4_condition", rows)

    # across-clip r on clip means (does the VLM know which clips drive each ROI most?)
    rows = []
    for k, roi in enumerate(ROI_IDS):
        vm = np.array([transform(C.vlm_roi(c, variant), lag, hrf)[:, k].mean() for c in clips])
        tm = np.array([C.tribe_vertices(c, "noaudio", zscore=False)[:, C.masks()[roi]].mean() for c in clips])
        rows.append({"roi": roi, "r_across_clips": st.pearson(vm, tm), "rho_across_clips": st.spearman(vm, tm), "n_clips": len(clips)})
    C.save_table("e1_across_clip", rows)

    # spatial-pattern r per timestep (21-ROI profile)
    sp = []
    for c in clips:
        v = transform(C.vlm_roi(c, variant), lag, hrf); t = C.tribe_rois(c, "noaudio")
        sp.append(np.nanmean([st.pearson(v[j], t[j]) for j in range(v.shape[0])]))
    point, lo, hi = st.bootstrap_ci(np.array(sp), A["n_bootstrap"], rng)
    C.save_json("e1_spatial", {"r": point, "ci_lo": lo, "ci_hi": hi, "per_clip": dict(zip(clips, map(float, sp)))})

    # H2: transcript withheld (5 clips)
    rows = []
    for k, roi in enumerate(ROI_IDS):
        pairs = []
        for i, c in enumerate(clips):
            if C.vlm_roi(c, variant, "__notranscript") is None:
                continue
            r_wo = st.pearson(transform(C.vlm_roi(c, variant, "__notranscript"), lag, hrf)[:, k], C.tribe_rois(c, "noaudio")[:, k])
            pairs.append((rp_na[i, k], r_wo))
        if pairs:
            a = np.array(pairs)
            d = st.fisher_z(a[:, 0]) - st.fisher_z(a[:, 1])
            point, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.mean)
            rows.append({"roi": roi, "r_with_transcript": st.fisher_mean(a[:, 0]), "r_without": st.fisher_mean(a[:, 1]),
                         "dz_with_minus_without": point, "ci_lo": lo, "ci_hi": hi, "n_clips": len(pairs)})
    if rows:
        C.save_table("e1_h2_transcript", rows)

    # self-consistency reliability (k = 2 samples, T = 0.7)
    rows = []
    for c in clips:
        s0, s1 = C.vlm_roi_rated(c, variant, "__sc0"), C.vlm_roi_rated(c, variant, "__sc1")
        if s0 is None or s1 is None:
            continue
        t0 = C.vlm_roi_rated(c, variant)  # computed on the rated (0.5 Hz) values, not the interpolated series
        rr = [st.pearson(s0[:, k], s1[:, k]) for k in range(len(ROI_IDS))]
        r_ref = [st.pearson(s0[:, k], t0[:, k]) for k in range(len(ROI_IDS))]
        rows.append({"clip": c, "mean_r_between_samples": st.fisher_mean(rr), "mean_r_sample_vs_T0": st.fisher_mean(r_ref),
                     "n_rois_defined": int(np.sum(~np.isnan(rr))), "mean_abs_diff": float(np.abs(s0 - s1).mean())})
    if rows:
        C.save_table("e1_selfconsistency", rows)

    # best / worst ROIs and clips
    roi_means = [st.fisher_mean(rp_na[:, k]) for k in range(len(ROI_IDS))]
    clip_means = [st.fisher_mean(rp_na[i]) for i in range(len(clips))]
    order_r = np.argsort(roi_means); order_c = np.argsort(clip_means)
    C.save_json("e1_best_worst", {
        "best_rois": [(ROI_IDS[k], roi_means[k]) for k in order_r[::-1][:5]],
        "worst_rois": [(ROI_IDS[k], roi_means[k]) for k in order_r[:5]],
        "best_clips": [(clips[i], clip_means[i]) for i in order_c[::-1][:5]],
        "worst_clips": [(clips[i], clip_means[i]) for i in order_c[:5]],
        "per_clip_mean_r": dict(zip(clips, map(float, clip_means))),
    })
    np.save(C.TABLES / "e1_r_per_clip_noaudio.npy", rp_na); np.save(C.TABLES / "e1_r_per_clip_full.npy", rp_full)
    # constant (flat) VLM rating time courses give undefined r; report how many clip x ROI pairs that is
    n_flat = sum(int((C.vlm_roi(c, variant).std(0) == 0).sum()) for c in clips)
    C.save_json("e1_flat_ratings", {"n_pairs": len(clips) * len(ROI_IDS), "n_flat": n_flat, "frac_flat": n_flat / (len(clips) * len(ROI_IDS)),
                                     "per_clip": {c: int((C.vlm_roi(c, variant).std(0) == 0).sum()) for c in clips}})
    print("E1 done:", {ROI_IDS[k]: round(roi_means[k], 3) for k in order_r[::-1][:6]})


if __name__ == "__main__":
    {"pilot": pilot, "main": main}[sys.argv[1]]()
