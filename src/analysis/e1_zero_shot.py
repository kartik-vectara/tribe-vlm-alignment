"""E1: zero-shot simulation. VLM ROI ratings vs TRIBE ROI time courses.

  uv run python src/analysis/e1_zero_shot.py pilot    # preregistered selection procedure (pilot clips only)
  uv run python src/analysis/e1_zero_shot.py main     # results on the 24 main clips

All within-clip statistics use the analysed seconds (analysis.start_s <= t < analysis.end_s; TRIBE's onset and
end transients excluded, see e1_onset_curve.csv). Three settings of the VLM transform are reported:
  primary : HRF-convolved rating advanced by 5 s (TRIBE's output is already stimulus-aligned, so only the HRF
            dispersion is modelled); fixed from TRIBE v2's documentation, not from data
  raw0    : raw interpolated rating, lag 0
  prereg  : the setting chosen by the preregistered pilot procedure (max mean r over the lag x transform grid)
Primary null: clip-swap (VLM of clip i vs TRIBE of a different clip, 1000 derangements), two-sided p-values with
BH-FDR across ROIs, plus a pooled-over-ROIs test. Pairs whose raw VLM rating is constant over the analysed
seconds are undefined (NaN) under every transform.

Outputs (results/tables): e1_pilot_lag.csv, e1_pilot_variant.csv, e1_pilot_choice.json, e1_roi.csv (primary),
e1_roi_full.csv, e1_roi_raw0.csv, e1_roi_prereg.csv, e1_pooled.csv, e1_variants.csv, e1_roi_template.csv,
e1_group_contrasts.json, e1_across_clip.csv, e1_across_global.json, e1_spatial.json, e1_h2_transcript.csv,
e1_h4_condition.csv, e1_ceiling_full_vs_noaudio.csv, e1_selfconsistency.csv, e1_best_worst.json,
e1_flat_ratings.json, e1_clips_used.json, e1_lag_sensitivity.csv, e1_onset_curve.csv, e1_neff.json,
e1_revised_rois.csv, e1_a1_by_clip_type.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import rois  # noqa: E402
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
NSWAP = int(A["n_swap_permutations"])


def transform(v: np.ndarray, lag: int, hrf: bool) -> np.ndarray:
    """Apply optional HRF (edge-padded) and lag (seconds; positive = VLM delayed, negative = advanced) to (T, K)."""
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


def raw_flat(clips, variant, suffix="", valid=None) -> np.ndarray:
    """(n_clips, 21) True where the raw VLM rating is constant over the analysed seconds (no correlation exists,
    whatever the transform does to the series afterwards)."""
    valid = V if valid is None else valid
    out = np.ones((len(clips), len(ROI_IDS)), bool)
    for i, c in enumerate(clips):
        r = C.vlm_roi(c, variant, suffix)
        if r is not None:
            out[i] = r[valid].std(0) == 0
    return out


def cross_r(vlm: dict, tribe: dict, clips: list[str], flat: np.ndarray, valid=None, method="pearson") -> np.ndarray:
    """(21, n, n) correlations R[k, i, j] = corr(VLM clip i, TRIBE clip j) over the analysed seconds; NaN where the
    raw VLM rating of clip i is flat. The diagonal is the observed within-clip statistic, the off-diagonal the
    clip-swap null."""
    valid = V if valid is None else valid
    f = st.pearson if method == "pearson" else st.spearman
    n = len(clips)
    R = np.full((len(ROI_IDS), n, n), np.nan)
    for k in range(len(ROI_IDS)):
        for i, ci in enumerate(clips):
            if flat[i, k] or ci not in vlm:
                continue
            x = vlm[ci][valid, k]
            for j, cj in enumerate(clips):
                if cj in tribe:
                    R[k, i, j] = f(x, tribe[cj][valid, k])
    return R


def r_matrix(vlm: dict, tribe: dict, clips: list[str], flat: np.ndarray, valid=None, method="pearson") -> np.ndarray:
    """(n_clips, 21) within-clip correlations; NaN where the raw VLM rating is flat over the analysed seconds."""
    valid = V if valid is None else valid
    f = st.pearson if method == "pearson" else st.spearman
    out = np.full((len(clips), len(ROI_IDS)), np.nan)
    for i, c in enumerate(clips):
        if c not in vlm or c not in tribe:
            continue
        for k in range(len(ROI_IDS)):
            if not flat[i, k]:
                out[i, k] = f(vlm[c][valid, k], tribe[c][valid, k])
    return out


def derangements(n: int, n_perm: int, rng) -> np.ndarray:
    out = np.empty((n_perm, n), int)
    for p in range(n_perm):
        while True:
            perm = rng.permutation(n)
            if not np.any(perm == np.arange(n)):
                break
        out[p] = perm
    return out


def swap_null_from_R(R: np.ndarray, perms: np.ndarray, rois_idx=None) -> np.ndarray:
    """Null distribution of the Fisher mean over (ROIs x clips) of R[k, i, pi(i)] for each derangement pi."""
    ks = range(R.shape[0]) if rois_idx is None else rois_idx
    out = np.empty(len(perms))
    ar = np.arange(R.shape[1])
    for p, perm in enumerate(perms):
        vals = np.concatenate([R[k, ar, perm] for k in ks])
        out[p] = st.fisher_mean(vals)
    return out


def pilot():
    clips = C.clip_ids("pilot")
    rows, best = [], None
    for variant in ("direct", "describe_then_rate"):
        if any(C.vlm_roi(c, variant) is None for c in clips):
            print(f"pilot: variant {variant} missing"); continue
        tribe = _tribe(clips, "noaudio")
        flat = raw_flat(clips, variant)
        for hrf in (False, True):
            for lag in A["lags_s"]:
                r = r_matrix(_vlm(clips, variant, lag, hrf), tribe, clips, flat)
                m = st.fisher_mean(r[~np.isnan(r)])
                rows.append({"variant": variant, "hrf": int(hrf), "lag_s": lag, "mean_r": m,
                             "mean_r_catsel": st.fisher_mean(r[:, [ROI_IDS.index(x) for x in GROUPS["category_selective"]]].ravel()),
                             "n_pairs": int((~np.isnan(r)).sum())})
                if best is None or m > best[0]:
                    best = (m, variant, hrf, lag)
    C.save_table("e1_pilot_lag", rows)
    vrows = []
    for variant in ("direct", "describe_then_rate"):
        sub = [x for x in rows if x["variant"] == variant]
        if sub:
            vrows.append(max(sub, key=lambda x: x["mean_r"]))
    C.save_table("e1_pilot_variant", vrows)
    C.save_json("e1_pilot_choice", {"mean_r": best[0], "variant": best[1], "hrf": bool(best[2]), "lag_s": int(best[3]),
                                    "procedure": "max mean within-clip r over the lag x transform grid on the 3 pilot clips (PREREGISTRATION.md)"})
    print("pilot choice:", best)


def onset_curve(clips):
    """Mean within-clip z (z-scored over all 30 s) per ROI and second, averaged over clips: TRIBE and VLM."""
    masks = C.masks()
    tt = np.array([(lambda x: (x - x.mean(0)) / (x.std(0) + 1e-8))(rois.aggregate(C.tribe_vertices(c, "noaudio", zscore=False), masks, zscore=False)) for c in clips])
    vv = []
    for c in clips:
        x = C.vlm_roi(c); sd = x.std(0)
        z = (x - x.mean(0)) / np.where(sd > 0, sd, np.nan)
        vv.append(z)
    vv = np.array(vv)
    mt, mv = tt.mean(0), np.nanmean(vv, 0)
    rows = []
    for t in range(C.DURATION):
        row = {"t": t, "tribe_mean_all_rois": float(mt[t].mean()), "tribe_mean_abs_all_rois": float(np.abs(mt[t]).mean()),
               "vlm_mean_all_rois": float(np.nanmean(mv[t]))}
        for k, roi in enumerate(ROI_IDS):
            row[f"tribe_{roi}"] = float(mt[t, k]); row[f"vlm_{roi}"] = float(mv[t, k])
        rows.append(row)
    C.save_table("e1_onset_curve", rows)
    return mt


def roi_rows(R: np.ndarray, rs: np.ndarray, vlm, tribe, clips, perms, rng, cond, neff: dict) -> list[dict]:
    rows = []
    n = len(clips); ar = np.arange(n)
    T = int(V.sum())
    for k, roi in enumerate(ROI_IDS):
        rp = R[k, ar, ar]
        point, lo, hi = st.bootstrap_ci(rp, A["n_bootstrap"], rng)
        swap = np.array([st.fisher_mean(R[k, ar, perm]) for perm in perms])
        circ = np.array([st.fisher_mean([st.pearson(vlm[c][V, k], np.roll(tribe[c][V, k], s_)) for i, c in enumerate(clips) if not np.isnan(rp[i])])
                         for s_ in range(5, T - 4)])            # exhaustive circular shifts >= 5 s (secondary, descriptive)
        rows.append({"condition": cond, "roi": roi, "r_pearson": point, "ci_lo": lo, "ci_hi": hi,
                     "r_spearman": st.fisher_mean(rs[:, k]), "n_clips": int((~np.isnan(rp)).sum()),
                     "r_flat_as_zero": st.fisher_mean(np.nan_to_num(rp, nan=0.0)),
                     "swap_null_mean": float(np.nanmean(swap)), "swap_null_05": float(np.nanquantile(swap, 0.05)),
                     "swap_null_95": float(np.nanquantile(swap, 0.95)),
                     "p_swap": st.perm_pvalue(point - float(np.nanmean(swap)), swap - float(np.nanmean(swap)), "two-sided"),
                     "p_swap_greater": st.perm_pvalue(point, swap, "greater"),
                     "circ_null_mean": float(np.nanmean(circ)), "circ_null_95": float(np.nanquantile(circ, 0.95)),
                     "p_circ": st.perm_pvalue(point, circ, "greater"), "n_eff": neff.get(roi, np.nan)})
    rej, adj = st.bh_fdr(np.array([r["p_swap"] for r in rows]), A["fdr_q"])
    for r, a, j in zip(rows, adj, rej):
        r["p_fdr"] = a; r["sig_fdr"] = int(j)
    return rows


def pooled_row(R: np.ndarray, perms: np.ndarray, label: str, rois_idx=None, extra: dict | None = None) -> dict:
    ar = np.arange(R.shape[1])
    ks = range(R.shape[0]) if rois_idx is None else rois_idx
    obs_vals = np.concatenate([R[k, ar, ar] for k in ks])
    obs = st.fisher_mean(obs_vals)
    null = swap_null_from_R(R, perms, rois_idx)
    mu = float(np.nanmean(null))
    row = {"label": label, "mean_r": obs, "n_pairs": int((~np.isnan(obs_vals)).sum()), "swap_null_mean": mu,
           "swap_null_05": float(np.nanquantile(null, 0.05)), "swap_null_95": float(np.nanquantile(null, 0.95)),
           "p_swap": st.perm_pvalue(obs - mu, null - mu, "two-sided"), "p_swap_greater": st.perm_pvalue(obs, null, "greater")}
    if extra:
        row.update(extra)
    return row


def group_z(rp, g):
    idx = [ROI_IDS.index(x) for x in GROUPS[g]]
    return np.array([float(st.fisher_z(np.array([st.fisher_mean(rp[i, idx])]))[0]) for i in range(rp.shape[0])])


def h1_contrasts(rp, rng, n):
    contrasts = {}
    cs = group_z(rp, "category_selective")
    for g in ("early_visual", "dmn"):
        d = cs - group_z(rp, g)
        point, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.nanmean)
        contrasts[f"catsel_minus_{g}"] = {"dz": point, "ci_lo": lo, "ci_hi": hi, "n": int((~np.isnan(d)).sum())}
    for g in GROUPS:
        idx = [ROI_IDS.index(x) for x in GROUPS[g]]
        per_clip = np.array([st.fisher_mean(rp[i, idx]) for i in range(n)])
        point, lo, hi = st.bootstrap_ci(per_clip, A["n_bootstrap"], rng)
        contrasts[f"group_{g}"] = {"r": point, "ci_lo": lo, "ci_hi": hi, "n": int((~np.isnan(per_clip)).sum())}
    return contrasts


def main():
    choice = json.loads((C.TABLES / "e1_pilot_choice.json").read_text())
    variant = choice["variant"]
    SETTINGS = {"primary": (bool(A["primary_transform"]["hrf"]), int(A["primary_transform"]["lag_s"])),
                "raw0": (bool(A["raw_transform"]["hrf"]), int(A["raw_transform"]["lag_s"])),
                "prereg": (bool(choice["hrf"]), int(choice["lag_s"]))}
    clips = [c for c in C.clip_ids("main") if C.tribe_available(c) and C.vlm_roi(c, variant) is not None]
    C.save_json("e1_clips_used", clips)
    rng = np.random.default_rng(C.CFG["seed"])
    n = len(clips)
    flat = raw_flat(clips, variant)
    perms = derangements(n, NSWAP, rng)
    onset_curve(clips)
    tribe = {cond: _tribe(clips, cond) for cond in ("noaudio", "full")}
    R = {}          # (setting, cond) -> (21, n, n)
    RP = {}         # (setting, cond) -> (n, 21) observed
    pooled, contrasts_all, h4_all = [], {}, {}
    neff_all = {}
    for sname, (hrf, lag) in SETTINGS.items():
        vlm = _vlm(clips, variant, lag, hrf)
        for cond in ("noaudio", "full"):
            R[sname, cond] = cross_r(vlm, tribe[cond], clips, flat)
            rs = r_matrix(vlm, tribe[cond], clips, flat, method="spearman")
            ar = np.arange(n)
            RP[sname, cond] = R[sname, cond][:, ar, ar].T.copy()
            # effective degrees of freedom (Bartlett) per ROI, mean over defined pairs
            neff = {}
            for k, roi in enumerate(ROI_IDS):
                vals = [st.n_eff_bartlett(vlm[c][V, k], tribe[cond][c][V, k]) for i, c in enumerate(clips) if not flat[i, k]]
                neff[roi] = float(np.nanmean(vals)) if vals else np.nan
            neff_all[f"{sname}:{cond}"] = neff
            rows = roi_rows(R[sname, cond], rs, vlm, tribe[cond], clips, perms, rng, cond, neff)
            name = {"primary": "e1_roi", "raw0": "e1_roi_raw0", "prereg": "e1_roi_prereg"}[sname] + ("" if cond == "noaudio" else "_full")
            C.save_table(name, rows)
            pooled.append(pooled_row(R[sname, cond], perms, f"{sname}:{cond}", extra={"setting": sname, "condition": cond, "hrf": int(hrf), "lag_s": lag,
                                                                                   "n_eff_mean": float(np.nanmean(list(neff.values())))}))
            for g, members in GROUPS.items():
                pooled.append(pooled_row(R[sname, cond], perms, f"{sname}:{cond}:{g}", [ROI_IDS.index(x) for x in members],
                                         extra={"setting": sname, "condition": cond, "hrf": int(hrf), "lag_s": lag, "group": g}))
        contrasts_all[sname] = h1_contrasts(RP[sname, "noaudio"], rng, n)
        # H4: noaudio - full per ROI (z units)
        rows = []
        for k, roi in enumerate(ROI_IDS):
            d = st.fisher_z(RP[sname, "noaudio"][:, k]) - st.fisher_z(RP[sname, "full"][:, k])
            point, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.nanmean)
            rows.append({"setting": sname, "roi": roi, "dz_noaudio_minus_full": point, "ci_lo": lo, "ci_hi": hi,
                         "r_noaudio": st.fisher_mean(RP[sname, "noaudio"][:, k]), "r_full": st.fisher_mean(RP[sname, "full"][:, k]),
                         "n_clips": int((~np.isnan(d)).sum())})
        h4_all[sname] = rows
    C.save_json("e1_group_contrasts", contrasts_all)
    C.save_table("e1_pooled", pooled)
    C.save_table("e1_h4_condition", h4_all["primary"] + h4_all["prereg"] + h4_all["raw0"])
    C.save_json("e1_neff", neff_all)

    # audio-dependence ceiling: TRIBE full vs audio-masked agreement per ROI
    ceil = []
    for k, roi in enumerate(ROI_IDS):
        rr = np.array([st.pearson(tribe["full"][c][V, k], tribe["noaudio"][c][V, k]) for c in clips])
        p2, l2, h2 = st.bootstrap_ci(rr, A["n_bootstrap"], rng)
        ceil.append({"roi": roi, "r_full_vs_noaudio": p2, "ci_lo": l2, "ci_hi": h2})
    C.save_table("e1_ceiling_full_vs_noaudio", ceil)

    # ----- variants at the primary setting (audio-masked target)
    hrf, lag = SETTINGS["primary"]
    vlm_p = _vlm(clips, variant, lag, hrf)
    variants = []
    # (a) the analysed window as used (reference)
    variants.append(pooled_row(R["primary", "noaudio"], perms, "primary window", extra={"variant": "analysed window"}))
    # (b) full window 5-29 (what dropping the end transient changes)
    valid_full = np.arange(C.DURATION) >= C.T0
    flat_full = raw_flat(clips, variant, valid=valid_full)
    R_fw = cross_r(vlm_p, tribe["noaudio"], clips, flat_full, valid=valid_full)
    variants.append(pooled_row(R_fw, perms, "window 5-29", extra={"variant": "window to 29 s"}))
    # (c) template removed (leave-one-clip-out mean time course subtracted from both models)
    vlm_t = C.remove_template(vlm_p); tribe_t = C.remove_template(tribe["noaudio"])
    R_t = cross_r(vlm_t, tribe_t, clips, flat)
    variants.append(pooled_row(R_t, perms, "template removed", extra={"variant": "template removed"}))
    rs_t = r_matrix(vlm_t, tribe_t, clips, flat, method="spearman")
    C.save_table("e1_roi_template", roi_rows(R_t, rs_t, vlm_t, tribe_t, clips, perms, rng, "noaudio", {}))
    # (d) global signal removed from both models (across-ROI mean regressed out within clip)
    vlm_g = C.remove_global_signal(vlm_p); tribe_g = C.remove_global_signal(tribe["noaudio"])
    R_g = cross_r(vlm_g, tribe_g, clips, flat)
    variants.append(pooled_row(R_g, perms, "global signal removed", extra={"variant": "global signal removed"}))
    rs_g = r_matrix(vlm_g, tribe_g, clips, flat, method="spearman")
    C.save_table("e1_roi_globalsignal", roi_rows(R_g, rs_g, vlm_g, tribe_g, clips, perms, rng, "noaudio", {}))
    # (e) later start (10 s) for the language/STS group
    valid_late = (np.arange(C.DURATION) >= int(A["language_start_s"])) & (np.arange(C.DURATION) < C.T1)
    flat_late = raw_flat(clips, variant, valid=valid_late)
    R_late = cross_r(vlm_p, tribe["noaudio"], clips, flat_late, valid=valid_late)
    lang_idx = [ROI_IDS.index(x) for x in GROUPS["language_sts"]]
    variants.append(pooled_row(R_late, perms, "language/STS, start 10 s", lang_idx, extra={"variant": "language start 10 s", "group": "language_sts"}))
    variants.append(pooled_row(R["primary", "noaudio"], perms, "language/STS, start 5 s", lang_idx, extra={"variant": "language start 5 s", "group": "language_sts"}))
    variants.append(pooled_row(R_late, perms, "all ROIs, start 10 s", extra={"variant": "all start 10 s"}))
    # per-group means for the template-removed and global-signal variants
    for g, members in GROUPS.items():
        idx = [ROI_IDS.index(x) for x in members]
        variants.append(pooled_row(R_t, perms, f"template removed: {g}", idx, extra={"variant": "template removed", "group": g}))
        variants.append(pooled_row(R_g, perms, f"global signal removed: {g}", idx, extra={"variant": "global signal removed", "group": g}))
    C.save_table("e1_variants", variants)
    C.save_json("e1_group_contrasts_template", h1_contrasts(R_t[:, np.arange(n), np.arange(n)].T.copy(), rng, n))

    # ----- lag x transform sensitivity on the main set (1000 derangements, two-sided p)
    sens = []
    for h in (False, True):
        for lg in A["lags_s"]:
            vl = _vlm(clips, variant, lg, h)
            Rs = cross_r(vl, tribe["noaudio"], clips, flat)
            row = pooled_row(Rs, perms, f"hrf{int(h)}:lag{lg}")
            row.update({"hrf": int(h), "lag_s": lg, "chosen": int(h == bool(choice["hrf"]) and lg == int(choice["lag_s"])),
                        "primary": int(h == SETTINGS["primary"][0] and lg == SETTINGS["primary"][1])})
            sens.append(row)
    C.save_table("e1_lag_sensitivity", sens)

    # ----- across-clip r on clip means (raw VLM rating means, raw TRIBE ROI means), with the speech partition
    from scipy import stats as sps
    hs = C.has_speech(clips)
    vm = np.array([[C.vlm_roi(c, variant)[V, k].mean() for k in range(len(ROI_IDS))] for c in clips])
    tm = np.array([[C.tribe_rois(c, "noaudio", zscore=False)[V, k].mean() for k in range(len(ROI_IDS))] for c in clips])
    gv, gt = vm.mean(1), tm.mean(1)
    rows = []
    nosp = hs == 0
    for k, roi in enumerate(ROI_IDS):
        pr = sps.pearsonr(vm[:, k], tm[:, k])
        r_ps = st.partial_corr(vm[:, k], tm[:, k], hs)
        r_ns = st.pearson(vm[nosp, k], tm[nosp, k])
        rows.append({"roi": roi, "r_across_clips": float(pr.statistic), "p": float(pr.pvalue),
                     "p_perm": st.perm_pvalue_corr(vm[:, k], tm[:, k], 5000, rng),
                     "rho_across_clips": st.spearman(vm[:, k], tm[:, k]), "n_clips": n,
                     "r_speech_vlm": st.pearson(hs, vm[:, k]), "r_speech_tribe": st.pearson(hs, tm[:, k]),
                     "r_partial_speech": r_ps, "p_partial_speech": st.perm_pvalue_corr(vm[:, k], tm[:, k], 5000, rng, hs),
                     "r_nonspeech_clips": r_ns, "p_nonspeech_clips": float(sps.pearsonr(vm[nosp, k], tm[nosp, k]).pvalue), "n_nonspeech": int(nosp.sum()),
                     "r_partial_global": st.partial_corr(vm[:, k], tm[:, k], gv, gt)})
    for col, out in (("p", "p_fdr"), ("p_partial_speech", "p_fdr_partial_speech"), ("p_nonspeech_clips", "p_fdr_nonspeech")):
        rej, adj = st.bh_fdr(np.array([r[col] for r in rows]), A["fdr_q"])
        for r, a, j in zip(rows, adj, rej):
            r[out] = float(a); r["sig_fdr" if col == "p" else "sig_" + out] = int(j)
    C.save_table("e1_across_clip", rows)
    gp = sps.pearsonr(gv, gt)
    C.save_json("e1_across_global", {"r_global_means": float(gp.statistic), "p_global_means": float(gp.pvalue),
                                     "r_speech_vs_vlm_global": st.pearson(hs, gv), "r_speech_vs_tribe_global": st.pearson(hs, gt),
                                     "n_speech_clips": int(hs.sum()), "n_nonspeech_clips": int(nosp.sum()),
                                     "mean_r_partial_global": float(np.mean([r["r_partial_global"] for r in rows])),
                                     "n_sig_fdr": int(sum(r["sig_fdr"] for r in rows)),
                                     "n_sig_fdr_partial_speech": int(sum(r["sig_p_fdr_partial_speech"] for r in rows)),
                                     "n_sig_fdr_nonspeech": int(sum(r["sig_p_fdr_nonspeech"] for r in rows))})

    # ----- spatial-pattern r per timestep over the 21-ROI profile (primary setting)
    sp = []
    for c in clips:
        v = vlm_p[c][V]; v = (v - v.mean(0)) / (v.std(0) + 1e-8)
        t = tribe["noaudio"][c][V]
        sp.append(np.nanmean([st.pearson(v[j], t[j]) for j in range(v.shape[0])]))
    point, lo, hi = st.bootstrap_ci(np.array(sp), A["n_bootstrap"], rng)
    C.save_json("e1_spatial", {"r": point, "ci_lo": lo, "ci_hi": hi, "per_clip": dict(zip(clips, map(float, sp)))})

    # ----- H2: transcript withheld (exploratory; primary setting)
    vlm_nt = _vlm(clips, variant, lag, hrf, "__notranscript")
    nt_clips = [c for c in clips if c in vlm_nt]
    flat_nt = raw_flat(nt_clips, variant, "__notranscript")
    rows = []
    rp_p = RP["primary", "noaudio"]
    for k, roi in enumerate(ROI_IDS):
        with_, without = [], []
        for c in nt_clips:
            i = clips.index(c); j = nt_clips.index(c)
            with_.append(rp_p[i, k])
            without.append(np.nan if flat_nt[j, k] else st.pearson(vlm_nt[c][V, k], tribe["noaudio"][c][V, k]))
        a = np.array([with_, without], float).T
        d = st.fisher_z(a[:, 0]) - st.fisher_z(a[:, 1])
        point, lo, hi = st.bootstrap_ci(d, A["n_bootstrap"], rng, agg=np.nanmean)
        rows.append({"roi": roi, "r_with_transcript": st.fisher_mean(a[:, 0]), "r_without": st.fisher_mean(a[:, 1]),
                     "dz_with_minus_without": point, "ci_lo": lo, "ci_hi": hi, "n_clips": int((~np.isnan(d)).sum()), "n_clips_total": len(nt_clips)})
    if rows:
        C.save_table("e1_h2_transcript", rows)

    # ----- self-consistency on the rated (0.5 Hz) values within the analysed seconds
    rows = []
    for c in clips:
        s0, s1 = C.vlm_roi_rated(c, variant, "__sc0"), C.vlm_roi_rated(c, variant, "__sc1")
        if s0 is None or s1 is None:
            continue
        run0 = C.vlm_run(c, variant, "__sc0"); rated = np.array(run0["rated_seconds"], int)
        keep = (rated >= C.T0) & (rated < C.T1)
        t0 = C.vlm_roi_rated(c, variant)
        s0, s1, t0 = s0[keep], s1[keep], t0[keep]
        rr = np.array([st.pearson(s0[:, k], s1[:, k]) for k in range(len(ROI_IDS))])
        r_ref = np.array([st.fisher_mean([st.pearson(s0[:, k], t0[:, k]), st.pearson(s1[:, k], t0[:, k])]) for k in range(len(ROI_IDS))])
        rows.append({"clip": c, "n_rated_points": int(keep.sum()), "mean_r_between_samples": st.fisher_mean(rr),
                     "plain_mean_r_between_samples": float(np.nanmean(rr)), "median_r_between_samples": float(np.nanmedian(rr)),
                     "mean_r_sample_vs_T0": st.fisher_mean(r_ref), "plain_mean_r_sample_vs_T0": float(np.nanmean(r_ref)),
                     "n_rois_defined": int(np.sum(~np.isnan(rr))), "mean_abs_diff": float(np.abs(s0 - s1).mean())})
    if rows:
        C.save_table("e1_selfconsistency", rows)

    # ----- best/worst clips (primary), flat accounting
    roi_means = [st.fisher_mean(rp_p[:, k]) for k in range(len(ROI_IDS))]
    clip_means = [st.fisher_mean(rp_p[i]) for i in range(n)]
    order_r = np.argsort(roi_means); order_c = np.argsort(clip_means)
    C.save_json("e1_best_worst", {
        "best_rois": [(ROI_IDS[k], roi_means[k]) for k in order_r[::-1][:5]],
        "worst_rois": [(ROI_IDS[k], roi_means[k]) for k in order_r[:5]],
        "best_clips": [(clips[i], clip_means[i]) for i in order_c[::-1][:5]],
        "worst_clips": [(clips[i], clip_means[i]) for i in order_c[:5]],
        "per_clip_mean_r": dict(zip(clips, map(float, clip_means))),
        "median_clip": clips[order_c[n // 2]],
    })
    np.save(C.TABLES / "e1_r_per_clip_noaudio.npy", rp_p); np.save(C.TABLES / "e1_r_per_clip_full.npy", RP["primary", "full"])
    C.save_json("e1_flat_ratings", {"n_pairs": n * len(ROI_IDS), "n_flat": int(flat.sum()), "frac_flat": float(flat.mean()),
                                     "per_clip": {c: int(flat[i].sum()) for i, c in enumerate(clips)},
                                     "per_roi": {roi: int(flat[:, k].sum()) for k, roi in enumerate(ROI_IDS)}})

    # ----- post-hoc revised TRIBE-side ROI definitions (VLM rating fixed; TRIBE vertex set changed)
    rev_masks = rois.revised_vertex_masks()
    rows = []
    orig_rows = {r["roi"]: r for r in C.csv_rows("e1_roi")}
    across = {r["roi"]: r for r in C.csv_rows("e1_across_clip")}
    for rid, rated, hemi, parcels, reason in rois.ROI_DEFS_REVISED:
        k = ROI_IDS.index(rated)
        # TRIBE time course of the revised vertex set, z-scored within clip over the analysed seconds
        tr = {}
        for c in clips:
            x = C.tribe_vertices(c, "noaudio", zscore=False)[:, rev_masks[rid]].mean(1)
            tr[c] = ((x - x[V].mean()) / (x[V].std() + 1e-8))[:, None]
        Rk = np.full((1, n, n), np.nan)
        for i, ci in enumerate(clips):
            if flat[i, k]:
                continue
            for j, cj in enumerate(clips):
                Rk[0, i, j] = st.pearson(vlm_p[ci][V, k], tr[cj][V, 0])
        pr = pooled_row(Rk, perms, rid)
        ar = np.arange(n)
        _, lo, hi = st.bootstrap_ci(Rk[0, ar, ar], A["n_bootstrap"], rng)
        tmr = np.array([C.tribe_vertices(c, "noaudio", zscore=False)[V][:, rev_masks[rid]].mean() for c in clips])
        pa = sps.pearsonr(vm[:, k], tmr)
        rows.append({"revised_id": rid, "rated_roi": rated, "parcels": " ".join(parcels), "n_vertices": int(rev_masks[rid].sum()),
                     "r_within": pr["mean_r"], "ci_lo": lo, "ci_hi": hi, "swap_null_mean": pr["swap_null_mean"], "p_swap": pr["p_swap"],
                     "n_clips": pr["n_pairs"], "r_within_original": float(orig_rows[rated]["r_pearson"]), "p_swap_original": float(orig_rows[rated]["p_swap"]),
                     "r_across": float(pa.statistic), "p_across": float(pa.pvalue), "r_across_partial_speech": st.partial_corr(vm[:, k], tmr, hs),
                     "r_across_original": float(across[rated]["r_across_clips"]), "reason": reason})
    C.save_table("e1_revised_rois", rows)

    # ----- A1 by clip type in the full and audio-masked conditions (raw units, mean over analysed seconds)
    man = C.manifest_by_id()
    k = ROI_IDS.index("A1")
    types = {"speech": [c for c in clips if int(man[c]["has_speech"])],
             "no speech (all)": [c for c in clips if not int(man[c]["has_speech"])],
             "music, no speech": [c for c in clips if man[c]["category"] == "music_no_speech"],
             "silent film": [c for c in clips if man[c]["category"] == "places_architecture"]}
    rows = []
    for name, cs in types.items():
        full = [float(C.tribe_rois(c, "full", zscore=False)[V, k].mean()) for c in cs]
        na = [float(C.tribe_rois(c, "noaudio", zscore=False)[V, k].mean()) for c in cs]
        rows.append({"clip_type": name, "n_clips": len(cs), "a1_full": float(np.mean(full)), "a1_noaudio": float(np.mean(na)),
                     "a1_noaudio_minus_full": float(np.mean(na) - np.mean(full))})
    C.save_table("e1_a1_by_clip_type", rows)
    print("E1 done:", {ROI_IDS[k]: round(roi_means[k], 3) for k in order_r[::-1][:6]}, "| pooled primary",
          round(next(p["mean_r"] for p in pooled if p["label"] == "primary:noaudio"), 3))


if __name__ == "__main__":
    {"pilot": pilot, "main": main}[sys.argv[1]]()
