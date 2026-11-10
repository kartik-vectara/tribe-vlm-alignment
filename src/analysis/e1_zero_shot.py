"""E1: zero-shot simulation. VLM ROI ratings vs TRIBE ROI time courses.

  uv run python src/analysis/e1_zero_shot.py pilot    # choose lag / HRF / prompt variant (pilot clips only)
  uv run python src/analysis/e1_zero_shot.py main     # confirmatory results on the 24 main clips

All within-clip statistics use seconds >= analysis.start_s (TRIBE's onset transient excluded).
Primary null: clip-swap (VLM of clip i vs TRIBE of a different clip, 1000 derangements), which keeps
every clip's own temporal structure in both models. Secondary null: exhaustive circular shifts.

Outputs (results/tables): e1_pilot_lag.csv, e1_pilot_variant.csv, e1_pilot_choice.json, e1_roi.csv,
e1_roi_full.csv, e1_group_contrasts.json, e1_across_clip.csv, e1_spatial.json, e1_h2_transcript.csv,
e1_h4_condition.csv, e1_ceiling_full_vs_noaudio.csv, e1_selfconsistency.csv, e1_best_worst.json,
e1_flat_ratings.json, e1_clips_used.json
"""
from __future__ import annotations

import json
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
V = C.VALID


def transform(v: np.ndarray, lag: int, hrf: bool) -> np.ndarray:
    """Apply optional HRF (edge-padded) and lag (seconds; positive = VLM delayed) to (T, K) ratings."""
    out = np.empty_like(v, dtype=float)
    for k in range(v.shape[1]):
        x = v[:, k].astype(float)
        if hrf:
            x = st.convolve_hrf(x)
        out[:, k] = st.lagged(x, lag)
    return out


def _vlm(clips, variant, lag, hrf, suffix=""):
    return {c: transform(C.vlm_roi(c, variant, suffix), lag, hrf) for c in clips if C.vlm_roi(c, variant, suffix) is not None}


def _tribe(clips, cond):
    return {c: C.tribe_rois(c, cond) for c in clips if C.tribe_available(c)}


def r_matrix(vlm: dict, tribe: dict, clips: list[str], method="pearson") -> np.ndarray:
    """(n_clips, 21) within-clip correlations over the analysed seconds; NaN where the VLM rating is flat."""
    f = st.pearson if method == "pearson" else st.spearman
    out = np.full((len(clips), len(ROI_IDS)), np.nan)
    for i, c in enumerate(clips):
        if c not in vlm or c not in tribe:
            continue
        for k in range(len(ROI_IDS)):
            out[i, k] = f(vlm[c][V, k], tribe[c][V, k])
    return out


def pilot():
    clips = C.clip_ids("pilot")
    rows, best = [], None
    for variant in ("direct", "describe_then_rate"):
        if any(C.vlm_roi(c, variant) is None for c in clips):
            print(f"pilot: variant {variant} missing"); continue
        tribe = _tribe(clips, "noaudio")
        for hrf in (False, True):
            for lag in A["lags_s"]:
                r = r_matrix(_vlm(clips, variant, lag, hrf), tribe, clips)
                m = st.fisher_mean(r[~np.isnan(r)])
                rows.append({"variant": variant, "hrf": int(hrf), "lag_s": lag, "mean_r": m,
                             "mean_r_catsel": st.fisher_mean(r[:, [ROI_IDS.index(x) for x in GROUPS["category_selective"]]].ravel())})
                if best is None or m > best[0]:
                    best = (m, variant, hrf, lag)
    C.save_table("e1_pilot_lag", rows)
    vrows = []
    for variant in ("direct", "describe_then_rate"):
        sub = [x for x in rows if x["variant"] == variant]
        if sub:
            vrows.append(max(sub, key=lambda x: x["mean_r"]))
    C.save_table("e1_pilot_variant", vrows)
    C.save_json("e1_pilot_choice", {"mean_r": best[0], "variant": best[1], "hrf": bool(best[2]), "lag_s": int(best[3])})
    print("pilot choice:", best)


def main():
    choice = json.loads((C.TABLES / "e1_pilot_choice.json").read_text())
    variant, hrf, lag = choice["variant"], choice["hrf"], choice["lag_s"]
    lag_choice = lag
    clips = [c for c in C.clip_ids("main") if C.tribe_available(c) and C.vlm_roi(c, variant) is not None]
    C.save_json("e1_clips_used", clips)
    rng = np.random.default_rng(C.CFG["seed"])
    n = len(clips)
    vlm = _vlm(clips, variant, lag, hrf)
    res = {}
    T = int(V.sum())
    for cond in ("noaudio", "full"):
        tribe = _tribe(clips, cond)
        rp = r_matrix(vlm, tribe, clips)
        rs = r_matrix(vlm, tribe, clips, "spearman")

        def swap_stat(pairs, k):
            return st.fisher_mean([st.pearson(vlm[clips[i]][V, k], tribe[clips[j]][V, k]) for i, j in pairs])

        rows = []
        for k, roi in enumerate(ROI_IDS):
            point, lo, hi = st.bootstrap_ci(rp[:, k], A["n_bootstrap"], rng)
            swap = st.clip_swap_null(lambda pairs, k=k: swap_stat(pairs, k), n, A["n_swap_permutations"], rng)
            circ = np.array([st.fisher_mean([st.pearson(vlm[c][V, k], np.roll(tribe[c][V, k], s_)) for c in clips])
                             for s_ in range(5, T - 4)])            # exhaustive circular shifts >= 5 s
            rows.append({"condition": cond, "roi": roi, "r_pearson": point, "ci_lo": lo, "ci_hi": hi,
                         "r_spearman": st.fisher_mean(rs[:, k]), "n_clips": int((~np.isnan(rp[:, k])).sum()),
                         "r_flat_as_zero": st.fisher_mean(np.nan_to_num(rp[:, k], nan=0.0)),
                         "swap_null_mean": float(np.nanmean(swap)), "swap_null_95": float(np.nanquantile(swap, 0.95)),
                         "p_swap": st.perm_pvalue(point, swap),
                         "circ_null_mean": float(np.nanmean(circ)), "circ_null_95": float(np.nanquantile(circ, 0.95)),
                         "p_circ": st.perm_pvalue(point, circ)})
        rej, adj = st.bh_fdr(np.array([r["p_swap"] for r in rows]), A["fdr_q"])
        for r, a, j in zip(rows, adj, rej):
            r["p_fdr"] = a; r["sig_fdr"] = int(j)
        res[cond] = (rp, rows, tribe)
        C.save_table("e1_roi" if cond == "noaudio" else "e1_roi_full", rows)
    rp_na, rows_na, tribe_na = res["noaudio"]
    rp_full, rows_full, tribe_full = res["full"]

    # H1: group contrasts. Per clip: Fisher mean of r over the group's ROIs -> z; contrast = difference of z.
    def group_z(rp, g):
        idx = [ROI_IDS.index(x) for x in GROUPS[g]]
        return np.array([float(st.fisher_z(np.array([st.fisher_mean(rp[i, idx])]))[0]) for i in range(rp.shape[0])])
    contrasts = {}
    cs = group_z(rp_na, "category_selective")
    for g in ("early_visual", "dmn"):
        d = cs - group_z(rp_na, g)
        point, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.nanmean)
        contrasts[f"catsel_minus_{g}"] = {"dz": point, "ci_lo": lo, "ci_hi": hi, "n": int((~np.isnan(d)).sum())}
    for g in GROUPS:
        idx = [ROI_IDS.index(x) for x in GROUPS[g]]
        per_clip = np.array([st.fisher_mean(rp_na[i, idx]) for i in range(n)])
        point, lo, hi = st.bootstrap_ci(per_clip, A["n_bootstrap"], rng)
        contrasts[f"group_{g}"] = {"r": point, "ci_lo": lo, "ci_hi": hi}
    C.save_json("e1_group_contrasts", contrasts)

    # H4: noaudio - full per ROI (z units) + the audio-dependence ceiling (TRIBE full vs noaudio agreement)
    rows, ceil = [], []
    for k, roi in enumerate(ROI_IDS):
        d = st.fisher_z(rp_na[:, k]) - st.fisher_z(rp_full[:, k])
        point, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.nanmean)
        rows.append({"roi": roi, "dz_noaudio_minus_full": point, "ci_lo": lo, "ci_hi": hi,
                     "r_noaudio": st.fisher_mean(rp_na[:, k]), "r_full": st.fisher_mean(rp_full[:, k])})
        rr = np.array([st.pearson(tribe_full[c][V, k], tribe_na[c][V, k]) for c in clips])
        p2, l2, h2 = st.bootstrap_ci(rr, A["n_bootstrap"], rng)
        ceil.append({"roi": roi, "r_full_vs_noaudio": p2, "ci_lo": l2, "ci_hi": h2})
    C.save_table("e1_h4_condition", rows)
    C.save_table("e1_ceiling_full_vs_noaudio", ceil)

    # lag x HRF sensitivity on the main set (observed mean r and the clip-swap null mean), to show that the
    # within-clip result does not hinge on the pilot's choice
    sens = []
    for hrf in (False, True):
        for lag in A["lags_s"]:
            vl = _vlm(clips, variant, lag, hrf)
            rr = r_matrix(vl, tribe_na, clips)
            obs = st.fisher_mean(rr[~np.isnan(rr)])
            def swap_all(pairs):
                vals = []
                for k in range(len(ROI_IDS)):
                    vals += [st.pearson(vl[clips[i]][V, k], tribe_na[clips[j]][V, k]) for i, j in pairs]
                return st.fisher_mean(vals)
            null = st.clip_swap_null(swap_all, n, 100, rng)
            sens.append({"hrf": int(hrf), "lag_s": lag, "mean_r": obs, "swap_null_mean": float(np.nanmean(null)),
                         "swap_null_95": float(np.nanquantile(null, 0.95)), "chosen": int(hrf == bool(choice["hrf"]) and lag == lag_choice)})
    C.save_table("e1_lag_sensitivity", sens)

    # across-clip r on clip means (raw, un-z-scored TRIBE ROI means), with p-values and FDR across ROIs
    from scipy import stats as sps
    rows = []
    for k, roi in enumerate(ROI_IDS):
        vm = np.array([vlm[c][V, k].mean() for c in clips])
        tm = np.array([C.tribe_rois(c, "noaudio", zscore=False)[V, k].mean() for c in clips])
        pr = sps.pearsonr(vm, tm)
        rows.append({"roi": roi, "r_across_clips": float(pr.statistic), "p": float(pr.pvalue), "rho_across_clips": st.spearman(vm, tm), "n_clips": n})
    rej, adj = st.bh_fdr(np.array([r["p"] for r in rows]), A["fdr_q"])
    for r, a, j in zip(rows, adj, rej):
        r["p_fdr"] = float(a); r["sig_fdr"] = int(j)
    C.save_table("e1_across_clip", rows)

    # spatial-pattern r per timestep over the 21-ROI profile (both sides z-scored per ROI within clip)
    sp = []
    for c in clips:
        v = vlm[c][V]; v = (v - v.mean(0)) / (v.std(0) + 1e-8)
        t = tribe_na[c][V]
        sp.append(np.nanmean([st.pearson(v[j], t[j]) for j in range(v.shape[0])]))
    point, lo, hi = st.bootstrap_ci(np.array(sp), A["n_bootstrap"], rng)
    C.save_json("e1_spatial", {"r": point, "ci_lo": lo, "ci_hi": hi, "per_clip": dict(zip(clips, map(float, sp)))})

    # H2: transcript withheld
    vlm_nt = _vlm(clips, variant, lag, hrf, "__notranscript")
    rows = []
    for k, roi in enumerate(ROI_IDS):
        pairs = [(rp_na[i, k], st.pearson(vlm_nt[c][V, k], tribe_na[c][V, k])) for i, c in enumerate(clips) if c in vlm_nt]
        if pairs:
            a = np.array(pairs, dtype=float)
            d = st.fisher_z(a[:, 0]) - st.fisher_z(a[:, 1])
            point, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.nanmean)
            rows.append({"roi": roi, "r_with_transcript": st.fisher_mean(a[:, 0]), "r_without": st.fisher_mean(a[:, 1]),
                         "dz_with_minus_without": point, "ci_lo": lo, "ci_hi": hi, "n_clips": len(pairs)})
    if rows:
        C.save_table("e1_h2_transcript", rows)

    # self-consistency on the rated (0.5 Hz) values; Fisher mean (|r| clipped at 0.99) and plain mean
    rows = []
    for c in clips:
        s0, s1 = C.vlm_roi_rated(c, variant, "__sc0"), C.vlm_roi_rated(c, variant, "__sc1")
        if s0 is None or s1 is None:
            continue
        t0 = C.vlm_roi_rated(c, variant)
        rr = np.array([st.pearson(s0[:, k], s1[:, k]) for k in range(len(ROI_IDS))])
        r_ref = np.array([st.pearson(s0[:, k], t0[:, k]) for k in range(len(ROI_IDS))])
        rows.append({"clip": c, "mean_r_between_samples": st.fisher_mean(rr), "plain_mean_r_between_samples": float(np.nanmean(rr)),
                     "mean_r_sample_vs_T0": st.fisher_mean(r_ref), "n_rois_defined": int(np.sum(~np.isnan(rr))),
                     "mean_abs_diff": float(np.abs(s0 - s1).mean())})
    if rows:
        C.save_table("e1_selfconsistency", rows)

    roi_means = [st.fisher_mean(rp_na[:, k]) for k in range(len(ROI_IDS))]
    clip_means = [st.fisher_mean(rp_na[i]) for i in range(n)]
    order_r = np.argsort(roi_means); order_c = np.argsort(clip_means)
    C.save_json("e1_best_worst", {
        "best_rois": [(ROI_IDS[k], roi_means[k]) for k in order_r[::-1][:5]],
        "worst_rois": [(ROI_IDS[k], roi_means[k]) for k in order_r[:5]],
        "best_clips": [(clips[i], clip_means[i]) for i in order_c[::-1][:5]],
        "worst_clips": [(clips[i], clip_means[i]) for i in order_c[:5]],
        "per_clip_mean_r": dict(zip(clips, map(float, clip_means))),
    })
    np.save(C.TABLES / "e1_r_per_clip_noaudio.npy", rp_na); np.save(C.TABLES / "e1_r_per_clip_full.npy", rp_full)
    n_flat = sum(int((C.vlm_roi(c, variant)[V].std(0) == 0).sum()) for c in clips)
    C.save_json("e1_flat_ratings", {"n_pairs": n * len(ROI_IDS), "n_flat": n_flat, "frac_flat": n_flat / (n * len(ROI_IDS)),
                                     "per_clip": {c: int((C.vlm_roi(c, variant)[V].std(0) == 0).sum()) for c in clips}})
    print("E1 done:", {ROI_IDS[k]: round(roi_means[k], 3) for k in order_r[::-1][:6]}, "| mean", round(st.fisher_mean(rp_na[~np.isnan(rp_na)]), 3))


if __name__ == "__main__":
    {"pilot": pilot, "main": main}[sys.argv[1]]()
