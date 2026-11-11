"""E5: follow-up experiments run after the adversarial reviews (new VLM and TRIBE calls).

  A. VLM protocol variants on the 24 main clips (direct prompt; alternative descriptions for the four ROIs the
     neuroscience review flagged; whole-clip context at 0.5 Hz; whole-clip context at 1 Hz; a second VLM,
     DeepSeek-V4.1-Flash) -> e5_vlm_variants.csv, e5_altdesc_rois.csv
  B. Self-consistency with k = 5 samples (T = 0.7) on 10 clips, and the sample-mean rating as a denoised
     predictor -> e5_selfconsistency5.csv, e5_sample_mean.csv
  C. TRIBE v2 on 60 s clips with the main 30 s clip in the middle (no onset/end transient inside the analysed
     window), with video-only and text-only conditions -> e5_tribe60_rois.csv, e5_tribe60_e1.csv,
     e5_tribe60_across.csv, e5_tribe60_onset.csv
  D. TRIBE v2 with the VLM's transcript injected (both models read the same words) -> e5_tribe_lt_rois.csv,
     e5_tribe_lt_e1.csv, e5_tribe_lt_across.csv
Every statistic uses the E1 machinery (primary transform, analysed seconds, clip-swap null, 1000 derangements).
Missing inputs are skipped, so the script can run on partial data.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import rois  # noqa: E402
from src import stats as st  # noqa: E402
from src.analysis import common as C  # noqa: E402
from src.analysis.e1_zero_shot import GROUPS, _tribe, _vlm, cross_r, derangements, pooled_row, r_matrix, raw_flat, roi_rows, transform  # noqa: E402
from src.rois import ROI_IDS  # noqa: E402

A = C.CFG["analysis"]
V = C.VALID
PRIMARY = (bool(A["primary_transform"]["hrf"]), int(A["primary_transform"]["lag_s"]))
RAW0 = (bool(A["raw_transform"]["hrf"]), int(A["raw_transform"]["lag_s"]))
VARIANTS = ["describe_then_rate", "direct", "dtr_altdesc", "dtr_wholeclip", "dtr_wholeclip_1hz", "dtr_deepseek"]
VARIANT_LABEL = {"describe_then_rate": "main protocol (describe-then-rate, 10 s windows, 0.5 Hz)",
                 "direct": "direct rating (no description step)", "dtr_altdesc": "alternative descriptions (pSTS, PCC/precuneus, mPFC, motor)",
                 "dtr_wholeclip": "whole-clip context (one call, 0.5 Hz)", "dtr_wholeclip_1hz": "whole-clip context, 1 Hz frames",
                 "dtr_deepseek": "second VLM: DeepSeek-V4.1-Flash"}
ALT_ROIS = ["pSTS", "PCC_Prec", "mPFC", "Motor"]


def across_rows(vm, tm, clips, hs, rng, label):
    from scipy import stats as sps
    rows = []
    for k, roi in enumerate(ROI_IDS):
        pr = sps.pearsonr(vm[:, k], tm[:, k])
        rows.append({"label": label, "roi": roi, "r_across": float(pr.statistic), "p": float(pr.pvalue),
                     "r_partial_speech": st.partial_corr(vm[:, k], tm[:, k], hs),
                     "p_partial_speech": st.perm_pvalue_corr(vm[:, k], tm[:, k], 2000, rng, hs)})
    for col, out in (("p", "p_fdr"), ("p_partial_speech", "p_fdr_partial")):
        rej, adj = st.bh_fdr(np.array([r[col] for r in rows]), A["fdr_q"])
        for r, a, j in zip(rows, adj, rej):
            r[out] = float(a); r["sig_" + out] = int(j)
    return rows


def clip_means_vlm(clips, variant):
    return np.array([[C.vlm_roi(c, variant)[V, k].mean() for k in range(len(ROI_IDS))] for c in clips])


def clip_means_tribe(tribe_raw: dict, clips):
    return np.array([[tribe_raw[c][V, k].mean() for k in range(len(ROI_IDS))] for c in clips])


# ------------------------------------------------------------------------------------------------ A
def part_a(clips_all, rng):
    rows, roi_rows_out, across_all = [], [], []
    tribe = _tribe(clips_all, "noaudio")
    tribe_raw = {c: C.tribe_rois(c, "noaudio", zscore=False) for c in clips_all}
    hs_all = C.has_speech(clips_all)
    for variant in VARIANTS:
        clips = [c for c in clips_all if C.vlm_roi(c, variant) is not None]
        if len(clips) < 12:
            print(f"A: {variant}: only {len(clips)} clips, skipped"); continue
        n = len(clips)
        perms = derangements(n, int(A["n_swap_permutations"]), rng)
        flat = raw_flat(clips, variant)
        tr = {c: tribe[c] for c in clips}
        hs = np.array([hs_all[clips_all.index(c)] for c in clips])
        for sname, (hrf, lag) in (("primary", PRIMARY), ("raw0", RAW0)):
            vlm = _vlm(clips, variant, lag, hrf)
            R = cross_r(vlm, tr, clips, flat)
            ar_ = np.arange(n)
            diag = np.concatenate([R[k, ar_, ar_] for k in range(len(ROI_IDS))])
            row = pooled_row(R, perms, f"{variant}:{sname}", extra={"variant": variant, "label": VARIANT_LABEL[variant], "setting": sname,
                                                                    "n_clips": n, "frac_flat": float(flat.mean()),
                                                                    "r_flat_as_zero": st.fisher_mean(np.nan_to_num(diag, nan=0.0))})
            for g, members in GROUPS.items():
                idx = [ROI_IDS.index(x) for x in members]
                gr = pooled_row(R, perms, f"{variant}:{sname}:{g}", idx)
                row[f"r_{g}"] = gr["mean_r"]; row[f"p_{g}"] = gr["p_swap"]
            rows.append(row)
            if sname == "primary":
                # per-ROI rows for the four ROIs whose description changed (and their swap null)
                ar = np.arange(n)
                for roi in ALT_ROIS:
                    k = ROI_IDS.index(roi)
                    swap = np.array([st.fisher_mean(R[k, ar, perm]) for perm in perms])
                    obs = st.fisher_mean(R[k, ar, ar])
                    roi_rows_out.append({"variant": variant, "roi": roi, "r_within": obs, "n_clips": int((~np.isnan(R[k, ar, ar])).sum()),
                                         "swap_null_mean": float(np.nanmean(swap)),
                                         "p_swap": st.perm_pvalue(obs - float(np.nanmean(swap)), swap - float(np.nanmean(swap)), "two-sided")})
        vm = clip_means_vlm(clips, variant); tm = clip_means_tribe(tribe_raw, clips)
        ar_rows = across_rows(vm, tm, clips, hs, rng, variant)
        across_all += ar_rows
        rows[-2].update({"across_mean_r": float(np.mean([r["r_across"] for r in ar_rows])), "across_n_fdr": int(sum(r["sig_p_fdr"] for r in ar_rows)),
                         "across_n_fdr_partial": int(sum(r["sig_p_fdr_partial"] for r in ar_rows))})
        for rr in roi_rows_out:
            if rr["variant"] == variant:
                a = next(x for x in ar_rows if x["roi"] == rr["roi"])
                rr["r_across"] = a["r_across"]; rr["p_across"] = a["p"]; rr["r_across_partial_speech"] = a["r_partial_speech"]
    if rows:
        C.save_table("e5_vlm_variants", rows)
        C.save_table("e5_altdesc_rois", roi_rows_out)
        C.save_table("e5_vlm_variants_across", across_all)
    return rows


# ------------------------------------------------------------------------------------------------ B
def part_b(clips_all, rng):
    variant = C.CFG["vlm"]["prompt_variant"]
    rows, means = [], {}
    for c in clips_all:
        samples = [C.vlm_roi_rated(c, variant, f"__sc{i}") for i in range(5)]
        samples = [s for s in samples if s is not None]
        if len(samples) < 3:
            continue
        run0 = C.vlm_run(c, variant, "__sc0"); rated = np.array(run0["rated_seconds"], int)
        keep = (rated >= C.T0) & (rated < C.T1)
        S = np.stack([s[keep] for s in samples])          # (k, T, 21)
        pair_r = []
        for a in range(len(S)):
            for b in range(a + 1, len(S)):
                pair_r += [st.pearson(S[a][:, k], S[b][:, k]) for k in range(len(ROI_IDS))]
        pair_r = np.array(pair_r)
        t0 = C.vlm_roi_rated(c, variant)[keep]
        vs_t0 = np.array([st.pearson(S[a][:, k], t0[:, k]) for a in range(len(S)) for k in range(len(ROI_IDS))])
        rows.append({"clip": c, "k": len(S), "n_rated_points": int(keep.sum()), "mean_r_pairs": st.fisher_mean(pair_r),
                     "plain_mean_r_pairs": float(np.nanmean(pair_r)), "median_r_pairs": float(np.nanmedian(pair_r)),
                     "frac_pairs_defined": float(np.mean(~np.isnan(pair_r))), "mean_r_vs_T0": st.fisher_mean(vs_t0),
                     "n_flat_rois_T0": int((t0.std(0) == 0).sum()), "n_flat_rois_sample_mean": int((S.mean(0).std(0) == 0).sum())})
        # sample-mean rating interpolated to 1 Hz for the E1 comparison
        full = np.arange(C.DURATION, dtype=float)
        rated_all = np.array(run0["rated_seconds"], float)
        Sm = np.mean([s for s in samples], axis=0)       # (T_rated, 21)
        means[c] = np.stack([np.interp(full, rated_all, Sm[:, k]) for k in range(len(ROI_IDS))], 1)
    if not rows:
        print("B: no k=5 self-consistency data"); return
    C.save_table("e5_selfconsistency5", rows)
    clips = list(means)
    n = len(clips)
    if n >= 5:
        perms = derangements(n, int(A["n_swap_permutations"]), rng)
        tribe = _tribe(clips, "noaudio")
        hrf, lag = PRIMARY
        out = []
        # T=0 run on the same clips
        flat0 = raw_flat(clips, variant)
        R0 = cross_r(_vlm(clips, variant, lag, hrf), tribe, clips, flat0)
        out.append(pooled_row(R0, perms, "T=0 run", extra={"predictor": "temperature-0 run", "n_clips": n, "frac_flat": float(flat0.mean())}))
        # mean of the 5 samples
        vlm_m = {c: transform(means[c], lag, hrf) for c in clips}
        flat_m = np.array([[means[c][V, k].std() == 0 for k in range(len(ROI_IDS))] for c in clips])
        Rm = cross_r(vlm_m, tribe, clips, flat_m)
        out.append(pooled_row(Rm, perms, "mean of 5 samples", extra={"predictor": "mean of 5 samples (T = 0.7)", "n_clips": n, "frac_flat": float(flat_m.mean())}))
        # single samples
        for i in range(5):
            vi = {c: transform(np.stack([np.interp(np.arange(C.DURATION, dtype=float), np.array(C.vlm_run(c, variant, f"__sc{i}")["rated_seconds"], float),
                                                   C.vlm_roi_rated(c, variant, f"__sc{i}")[:, k]) for k in range(len(ROI_IDS))], 1), lag, hrf)
                  for c in clips if C.vlm_roi_rated(c, variant, f"__sc{i}") is not None}
            cc = list(vi)
            if len(cc) < n:
                continue
            fl = np.array([[C.vlm_roi_rated(c, variant, f"__sc{i}")[V[np.array(C.vlm_run(c, variant, f"__sc{i}")["rated_seconds"], int)], k].std() == 0
                            for k in range(len(ROI_IDS))] for c in cc])
            Ri = cross_r(vi, tribe, cc, fl)
            out.append(pooled_row(Ri, perms, f"sample {i}", extra={"predictor": f"single sample {i} (T = 0.7)", "n_clips": n, "frac_flat": float(fl.mean())}))
        C.save_table("e5_sample_mean", out)


# ------------------------------------------------------------------------------------------------ C / D helpers
def load_alt_tribe(path: Path, cond: str, offset: int, zscore: bool):
    z = np.load(path)
    seg = np.round(z["segments"][:, 0]).astype(int)
    T = int(seg.max()) + 1
    if f"roi_{cond}" in z.files:                      # server-side ROI means (60 s runs: vertices only for one condition)
        p = z[f"roi_{cond}"].astype(np.float64)
        x = np.full((T, p.shape[1]), np.nan); x[seg] = p
    elif f"preds_{cond}" in z.files:
        p = z[f"preds_{cond}"].astype(np.float64)
        full = np.full((T, p.shape[1]), np.nan); full[seg] = p
        x = rois.aggregate(full, C.masks(), zscore=False)
    else:
        return None
    x = x[offset: offset + C.DURATION]
    if x.shape[0] < C.DURATION:                       # clip shorter than 60 s (football): pad with edge values
        x = np.vstack([x, np.repeat(x[-1:], C.DURATION - x.shape[0], 0)])
    if zscore:
        v = x[V]; x = (x - v.mean(0)) / (v.std(0) + 1e-8)
    return x


def alt_tribe_set(dirname: str, cond: str, offsets: dict, clips_all, zscore=True):
    out = {}
    for c in clips_all:
        p = C.ROOT / "results" / dirname / f"{c}.npz"
        if p.exists():
            x = load_alt_tribe(p, cond, offsets.get(c, 0), zscore)
            if x is not None:
                out[c] = x
    return out


def compare_targets(tribe_a: dict, tribe_b: dict, clips, label):
    """Per-ROI within-clip correlation between two TRIBE targets (Fisher mean over clips) + onset profile of b."""
    rows = []
    for k, roi in enumerate(ROI_IDS):
        rr = [st.pearson(tribe_a[c][V, k], tribe_b[c][V, k]) for c in clips]
        rr_full = [st.pearson(tribe_a[c][:, k], tribe_b[c][:, k]) for c in clips]
        rows.append({"label": label, "roi": roi, "r_analysed_window": st.fisher_mean(rr), "r_full_30s": st.fisher_mean(rr_full)})
    return rows


def e1_against(target: dict, clips_all, variant, rng, label, valid=None, per_roi: list | None = None):
    """Pooled E1 rows against an alternative TRIBE target; optionally appends per-ROI rows (primary setting,
    clip-swap null, FDR) to `per_roi`."""
    clips = [c for c in clips_all if c in target and C.vlm_roi(c, variant) is not None]
    n = len(clips)
    perms = derangements(n, int(A["n_swap_permutations"]), rng)
    out = []
    for sname, (hrf, lag) in (("primary", PRIMARY), ("raw0", RAW0)):
        vlm = _vlm(clips, variant, lag, hrf)
        flat = raw_flat(clips, variant, valid=valid)
        tgt = {c: target[c] for c in clips}
        R = cross_r(vlm, tgt, clips, flat, valid=valid)
        row = pooled_row(R, perms, f"{label}:{sname}", extra={"target": label, "setting": sname, "n_clips": n})
        for g, members in GROUPS.items():
            gr = pooled_row(R, perms, f"{label}:{sname}:{g}", [ROI_IDS.index(x) for x in members])
            row[f"r_{g}"] = gr["mean_r"]; row[f"p_{g}"] = gr["p_swap"]
        out.append(row)
        if per_roi is not None and sname == "primary" and valid is None:
            rs = r_matrix(vlm, tgt, clips, flat, method="spearman")
            for rr in roi_rows(R, rs, vlm, tgt, clips, perms, rng, label, {}):
                rr["target"] = label; per_roi.append(rr)
    return out, clips


def part_c(clips_all, rng):
    man60 = C.ROOT / "data" / "clips60" / "manifest60.csv"
    if not man60.exists():
        print("C: no 60 s manifest"); return
    offsets = {r["clip_id"]: int(float(r["offset_of_main_clip_s"])) for r in csv.DictReader(man60.open())}
    variant = C.CFG["vlm"]["prompt_variant"]
    sets = {cond: alt_tribe_set("tribe60", cond, offsets, clips_all) for cond in ("full", "noaudio", "video_only", "text_only")}
    clips = [c for c in clips_all if c in sets["noaudio"]]
    if len(clips) < 12:
        print(f"C: only {len(clips)} 60 s clips"); return
    tribe30 = {c: C.tribe_rois(c, "noaudio") for c in clips}
    tribe30_full = {c: C.tribe_rois(c, "full") for c in clips}
    rows = compare_targets(tribe30, {c: sets["noaudio"][c] for c in clips}, clips, "30 s run vs central 30 s of the 60 s run (audio-masked)")
    rows += compare_targets(tribe30_full, {c: sets["full"][c] for c in clips}, clips, "30 s run vs central 30 s of the 60 s run (trimodal)")
    rows += compare_targets({c: sets["full"][c] for c in clips}, {c: sets["video_only"][c] for c in clips}, clips, "60 s: trimodal vs video-only")
    rows += compare_targets({c: sets["full"][c] for c in clips}, {c: sets["text_only"][c] for c in clips}, clips, "60 s: trimodal vs text-only")
    rows += compare_targets({c: sets["noaudio"][c] for c in clips}, {c: sets["video_only"][c] for c in clips}, clips, "60 s: audio-masked vs video-only")
    C.save_table("e5_tribe60_rois", rows)
    # onset profile of the central 30 s (z over the 30 s, mean over clips) vs the 30 s run
    onset = []
    raw60 = alt_tribe_set("tribe60", "noaudio", offsets, clips_all, zscore=False)
    for t in range(C.DURATION):
        z60 = np.mean([((raw60[c] - raw60[c].mean(0)) / (raw60[c].std(0) + 1e-8))[t].mean() for c in clips])
        x30 = [C.tribe_rois(c, "noaudio", zscore=False) for c in clips]
        z30 = np.mean([((x - x.mean(0)) / (x.std(0) + 1e-8))[t].mean() for x in x30])
        onset.append({"t": t, "z_central_of_60s": float(z60), "z_30s_run": float(z30)})
    C.save_table("e5_tribe60_onset", onset)
    e1, per_roi = [], []
    full_window = np.ones(C.DURATION, bool)
    for cond in ("noaudio", "full", "video_only", "text_only"):
        tgt = {c: sets[cond][c] for c in clips}
        r, _ = e1_against(tgt, clips, variant, rng, f"60s:{cond}", per_roi=per_roi if cond in ("noaudio", "full") else None)
        e1 += r
        if cond in ("noaudio", "full"):
            tgt_fw = {c: load_alt_tribe(C.ROOT / "results" / "tribe60" / f"{c}.npz", cond, offsets[c], False) for c in clips}
            tgt_fw = {c: (x - x.mean(0)) / (x.std(0) + 1e-8) for c, x in tgt_fw.items()}
            r, _ = e1_against(tgt_fw, clips, variant, rng, f"60s:{cond}:all 30 s", valid=full_window)
            e1 += r
    C.save_table("e5_tribe60_e1", e1)
    C.save_table("e5_tribe60_roi", per_roi)
    hs = C.has_speech(clips)
    vm = clip_means_vlm(clips, variant)
    across = []
    for cond in ("noaudio", "full", "video_only", "text_only"):
        raw = alt_tribe_set("tribe60", cond, offsets, clips_all, zscore=False)
        tm = clip_means_tribe({c: raw[c] for c in clips}, clips)
        across += across_rows(vm, tm, clips, hs, rng, f"60s:{cond}")
    C.save_table("e5_tribe60_across", across)


def part_d(clips_all, rng):
    variant = C.CFG["vlm"]["prompt_variant"]
    lt = alt_tribe_set("tribe_lt", "noaudio", {}, clips_all)
    lt_full = alt_tribe_set("tribe_lt", "full", {}, clips_all)
    clips = [c for c in clips_all if c in lt]
    if len(clips) < 12:
        print(f"D: only {len(clips)} injected-transcript clips"); return
    tribe30 = {c: C.tribe_rois(c, "noaudio") for c in clips}
    rows = compare_targets(tribe30, {c: lt[c] for c in clips}, clips, "own WhisperX transcript vs injected VLM transcript (audio-masked)")
    rows += compare_targets({c: C.tribe_rois(c, "full") for c in clips}, {c: lt_full[c] for c in clips}, clips, "own WhisperX transcript vs injected VLM transcript (trimodal)")
    # split by whether TRIBE's own WhisperX hallucinated words on a non-speech clip
    man = C.manifest_by_id()
    halluc = [c for c in clips if not int(man[c]["has_speech"]) and len(json.loads(str(np.load(C.TRIBE_DIR / f"{c}.npz")["words_json"]))) > 0]
    if halluc:
        rows += compare_targets({c: tribe30[c] for c in halluc}, {c: lt[c] for c in halluc}, halluc, f"same, non-speech clips where WhisperX hallucinated words (n={len(halluc)})")
    C.save_table("e5_tribe_lt_rois", rows)
    per_roi = []
    e1, _ = e1_against({c: lt[c] for c in clips}, clips, variant, rng, "injected transcript: audio-masked", per_roi=per_roi)
    e1b, _ = e1_against({c: lt_full[c] for c in clips}, clips, variant, rng, "injected transcript: trimodal", per_roi=per_roi)
    C.save_table("e5_tribe_lt_e1", e1 + e1b)
    C.save_table("e5_tribe_lt_roi", per_roi)
    hs = C.has_speech(clips)
    vm = clip_means_vlm(clips, variant)
    raw = alt_tribe_set("tribe_lt", "noaudio", {}, clips_all, zscore=False)
    across = across_rows(vm, clip_means_tribe({c: raw[c] for c in clips}, clips), clips, hs, rng, "injected transcript: audio-masked")
    C.save_table("e5_tribe_lt_across", across)
    C.save_json("e5_tribe_lt_summary", {"n_clips": len(clips), "n_hallucinated_nonspeech": len(halluc), "hallucinated": halluc})


if __name__ == "__main__":
    rng = np.random.default_rng(C.CFG["seed"] + 5)
    clips_all = [c for c in C.clip_ids("main") if C.tribe_available(c)]
    parts = sys.argv[1:] or ["a", "b", "c", "d"]
    if "a" in parts: part_a(clips_all, rng)
    if "b" in parts: part_b(clips_all, rng)
    if "c" in parts: part_c(clips_all, rng)
    if "d" in parts: part_d(clips_all, rng)
    print("E5 done:", parts)
