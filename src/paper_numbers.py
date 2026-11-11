"""Generate paper/numbers.tex (\\newcommand macros) and results/tables/*.tex from the result files.
Every number in the paper comes from here. Run after the analyses. Numbers are emitted through siunitx's \\num
(true minus signs, usable in text and math mode); display names replace code identifiers."""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.common import CLIP_DISPLAY, FEATURE_DISPLAY, GROUP_DISPLAY, ROI_DISPLAY  # noqa: E402
from src.analysis.e1_zero_shot import GROUPS  # noqa: E402
from src.rois import ROI_DEFS, ROI_DEFS_REVISED, ROI_IDS  # noqa: E402

T = ROOT / "results" / "tables"
CFG = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
macros: dict[str, str] = {}

_DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def macro_name(name: str) -> str:
    name = name.replace("+", "_plus_")
    parts = [p for p in re.split(r"[_\s:]+", name) if p]
    out = "".join(p[0].upper() + p[1:] for p in parts)
    out = "".join(_DIGITS.get(ch, ch) for ch in out)
    return re.sub(r"[^A-Za-z]", "", out)


def num(v, d=2) -> str:
    """siunitx number; '-0.00' becomes '0.00'."""
    s = f"{float(v):.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"
    return f"\\num{{{s}}}"


def pstr(p, d=3) -> str:
    p = float(p)
    floor = 10 ** (-d)
    if p < floor:
        return f"\\ensuremath{{<}}\\num{{{floor:.{d}f}}}"
    return f"\\num{{{p:.{d}f}}}"


def mac(name: str, value, d=2, kind="num"):
    """kind: num (two decimals), int, p, str (verbatim)."""
    if kind == "str":
        macros[macro_name(name)] = value
    elif kind == "int":
        macros[macro_name(name)] = f"\\num{{{int(round(float(value)))}}}"
    elif kind == "p":
        macros[macro_name(name)] = pstr(value, 3 if d == 2 else d)
    else:
        macros[macro_name(name)] = num(value, d)


def read(name):
    p = T / f"{name}.csv"
    return list(csv.DictReader(p.open())) if p.exists() else []


def jload(name):
    p = T / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")


def disp(roi: str) -> str:
    return ROI_DISPLAY.get(roi, roi)


def fmt_ci(v, lo, hi, d=2):
    return f"{num(v, d)} [{num(lo, d)}, {num(hi, d)}]"


def f(x, d=2):
    return num(x, d)


def main():
    # ---------------- costs
    costs = list(csv.DictReader((ROOT / "results" / "costs.csv").open()))
    tribe_usd = sum(float(r["usd"]) for r in costs if r["service"] == "tribe_l4")
    tribe_min = sum(float(r["quantity"]) for r in costs if r["service"] == "tribe_l4")
    glm_usd = sum(float(r["usd"]) for r in costs if r["service"] == "glm")
    usage = list(csv.DictReader((ROOT / "results" / "vlm" / "usage.csv").open()))
    usage_pre = list(csv.DictReader((ROOT / "results" / "vlm" / "usage_pre_format_change.csv").open())) if (ROOT / "results" / "vlm" / "usage_pre_format_change.csv").exists() else []
    n_calls = len(usage) + len(usage_pre); n_ok_first = sum(1 for u in usage if u["ok"] == "1" and u["attempt"] == "1")
    tok_in = sum(int(u["prompt_tokens"]) - int(u["cached_tokens"]) for u in usage)
    tok_cached = sum(int(u["cached_tokens"]) for u in usage); tok_out = sum(int(u["completion_tokens"]) for u in usage)
    tok_reason = sum(int(u["reasoning_tokens"] or 0) for u in usage)
    usd_tokens = tok_in * 0.15e-6 + tok_cached * 0.03e-6 + tok_out * 0.5e-6
    usd_other = glm_usd - usd_tokens          # pre-format-change calls and the vision probe (in costs.csv, not in usage.csv)
    n_reason_calls = sum(1 for u in usage if int(u["reasoning_tokens"] or 0) > 0)
    n_clips_main = len(jload("e1_clips_used")) if jload("e1_clips_used") else 24
    video_min = (n_clips_main + 3) * CFG["clips"]["duration_s"] / 60
    mac("TribeUSD", tribe_usd); mac("TribeMinutes", tribe_min, kind="int"); mac("GlmUSD", glm_usd, 3)
    mac("GlmCalls", n_calls, kind="int"); mac("GlmFirstTryOK", n_ok_first, kind="int"); mac("GlmCallsMain", len(usage), kind="int")
    mac("GlmTokIn", tok_in / 1e3, kind="int"); mac("GlmTokCached", tok_cached / 1e3, kind="int"); mac("GlmTokOut", tok_out / 1e3, kind="int")
    mac("GlmTokReason", tok_reason, kind="int"); mac("GlmReasonCalls", n_reason_calls, kind="int")
    mac("VideoMinutes", video_min, 1); mac("TotalUSD", tribe_usd + glm_usd)
    tribe_predict = [r for r in costs if r["item"].startswith("predict:") and not r["item"].endswith("smoke")]
    if tribe_predict:
        warm = [float(r["quantity"]) for r in tribe_predict if float(r["quantity"]) < 10]
        per_clip = float(np.median(warm)); mac("TribeNWarm", len(warm), kind="int")
        mac("TribeMinPerClip", per_clip, 1); mac("TribeUSDPerVideoMin", per_clip * 0.85 / 60 / (CFG["clips"]["duration_s"] / 60))
        mac("TribeGPUHours", tribe_min / 60, 1)
    mac("GlmUSDPerVideoMin", glm_usd / max(video_min, 1e-9), 4)
    mac("NClipsMain", n_clips_main, kind="int")
    A = CFG["analysis"]
    mac("AnalysisStart", A["start_s"], kind="int"); mac("AnalysisEnd", A["end_s"] - 1, kind="int"); mac("NValidSamples", A["end_s"] - A["start_s"], kind="int")
    mac("NSwap", A["n_swap_permutations"], kind="int"); mac("NBoot", A["n_bootstrap"], kind="int"); mac("NPerm", A["n_permutations"], kind="int")
    mac("PrimaryLag", -int(A["primary_transform"]["lag_s"]), kind="int"); mac("LangStart", A["language_start_s"], kind="int")
    mac("NCvNull", A["n_cv_null"], kind="int")
    mac("PcaDims", ", ".join(str(d) for d in A["pca_dims"]), kind="str")

    # ---------------- E1
    ch = jload("e1_pilot_choice")
    if ch:
        mac("PilotVariant", ch["variant"].replace("_", "-"), kind="str"); mac("PilotLag", ch["lag_s"], kind="int")
        mac("PilotHRF", "HRF-convolved" if ch["hrf"] else "unconvolved", kind="str"); mac("PilotMeanR", ch["mean_r"])
    for r in read("e1_pilot_variant"):
        mac(f"PilotR_{r['variant']}", float(r["mean_r"]))
    e1 = read("e1_roi")
    if e1:
        rs = {r["roi"]: r for r in e1}
        for roi, r in rs.items():
            mac(f"EoneR_{roi}", float(r["r_pearson"])); mac(f"EoneCI_{roi}", fmt_ci(r["r_pearson"], r["ci_lo"], r["ci_hi"]), kind="str")
            mac(f"EoneP_{roi}", float(r["p_swap"]), kind="p"); mac(f"EonePFDR_{roi}", float(r["p_fdr"]), kind="p")
            mac(f"EoneN_{roi}", int(r["n_clips"]), kind="int"); mac(f"EoneNull_{roi}", float(r["swap_null_mean"]))
        mac("EoneNSig", sum(int(r["sig_fdr"]) for r in e1), kind="int")
        mac("EoneMinPFDR", min(float(r["p_fdr"]) for r in e1), 2)
        best = max(e1, key=lambda r: float(r["r_pearson"])); worst = min(e1, key=lambda r: float(r["r_pearson"]))
        mac("EoneBestROI", disp(best["roi"]), kind="str"); mac("EoneBestR", float(best["r_pearson"])); mac("EoneBestP", float(best["p_swap"]), kind="p")
        mac("EoneWorstROI", disp(worst["roi"]), kind="str"); mac("EoneWorstR", float(worst["r_pearson"]))
        mac("EoneSwapNinetyFive", np.mean([float(r["swap_null_95"]) for r in e1]))
        mac("EoneMinN", min(int(r["n_clips"]) for r in e1), kind="int"); mac("EoneMaxN", max(int(r["n_clips"]) for r in e1), kind="int")
        mac("EoneNUncorrected", sum(float(r["p_swap"]) < 0.05 for r in e1), kind="int")
        mac("EoneNeffMin", min(float(r["n_eff"]) for r in e1), 1); mac("EoneNeffMax", max(float(r["n_eff"]) for r in e1), 1)
        top = sorted(e1, key=lambda r: -float(r["r_pearson"]))[:4]
        mac("EoneTopROIs", ", ".join(f"{disp(r['roi'])} {num(r['r_pearson'])}" for r in top), kind="str")
    for sname, prefix in (("prereg", "EonePrereg"), ("raw0", "EoneRaw")):
        rows = read(f"e1_roi_{sname}")
        if rows:
            for r in rows:
                mac(f"{prefix}R_{r['roi']}", float(r["r_pearson"])); mac(f"{prefix}P_{r['roi']}", float(r["p_swap"]), kind="p")
                mac(f"{prefix}PFDR_{r['roi']}", float(r["p_fdr"]), kind="p")
            mac(f"{prefix}NSig", sum(int(r["sig_fdr"]) for r in rows), kind="int")
            sig = [r for r in rows if int(r["sig_fdr"])]
            mac(f"{prefix}SigROIs", ", ".join(f"{disp(r['roi'])} {num(r['r_pearson'])}" for r in sig) or "none", kind="str")
    pooled = read("e1_pooled")
    if pooled:
        P = {r["label"]: r for r in pooled}
        for lab, prefix in (("primary:noaudio", "EonePooled"), ("primary:full", "EonePooledFull"), ("raw0:noaudio", "EoneRawPooled"),
                            ("raw0:full", "EoneRawPooledFull"), ("prereg:noaudio", "EonePreregPooled"), ("prereg:full", "EonePreregPooledFull")):
            r = P[lab]
            mac(f"{prefix}R", float(r["mean_r"])); mac(f"{prefix}Null", float(r["swap_null_mean"])); mac(f"{prefix}NullNinetyFive", float(r["swap_null_95"]))
            mac(f"{prefix}P", float(r["p_swap"]), kind="p"); mac(f"{prefix}NPairs", int(r["n_pairs"]), kind="int")
            if r.get("n_eff_mean"):
                mac(f"{prefix}Neff", float(r["n_eff_mean"]), 1)
        for g in GROUPS:
            for cond, prefix in (("noaudio", "EoneGroup"), ("full", "EoneGroupFull")):
                r = P[f"primary:{cond}:{g}"]
                mac(f"{prefix}R_{g}", float(r["mean_r"])); mac(f"{prefix}P_{g}", float(r["p_swap"]), kind="p"); mac(f"{prefix}Null_{g}", float(r["swap_null_mean"]))
            r = P[f"prereg:noaudio:{g}"]; mac(f"EonePreregGroupR_{g}", float(r["mean_r"])); mac(f"EonePreregGroupP_{g}", float(r["p_swap"]), kind="p")
    var = read("e1_variants")
    if var:
        Vv = {r["label"]: r for r in var}
        for lab, prefix in (("window 5-29", "EoneVarWindowFull"), ("template removed", "EoneVarTemplate"), ("global signal removed", "EoneVarGlobal"),
                            ("language/STS, start 10 s", "EoneVarLangTen"), ("language/STS, start 5 s", "EoneVarLangFive"), ("all ROIs, start 10 s", "EoneVarAllTen"),
                            ("template removed: early_visual", "EoneVarTemplateEarlyVisual"), ("template removed: auditory", "EoneVarTemplateAuditory"),
                            ("template removed: language_sts", "EoneVarTemplateLanguageSts"), ("template removed: category_selective", "EoneVarTemplateCatsel")):
            r = Vv[lab]
            mac(f"{prefix}R", float(r["mean_r"])); mac(f"{prefix}Null", float(r["swap_null_mean"])); mac(f"{prefix}P", float(r["p_swap"]), kind="p")
    fl = jload("e1_flat_ratings")
    if fl:
        mac("EoneFlatFrac", 100 * fl["frac_flat"], kind="int"); mac("EoneFlatN", fl["n_flat"], kind="int"); mac("EoneFlatPairs", fl["n_pairs"], kind="int")
        worst_clip = max(fl["per_clip"], key=lambda c: fl["per_clip"][c]); mac("EoneFlatWorstClip", CLIP_DISPLAY.get(worst_clip, worst_clip), kind="str")
        mac("EoneFlatWorstClipN", fl["per_clip"][worst_clip], kind="int")
    gc = jload("e1_group_contrasts")
    for sname, prefix in (("primary", "Eone"), ("prereg", "EonePrereg"), ("raw0", "EoneRaw")):
        for k, v in gc.get(sname, {}).items():
            if "dz" in v:
                mac(f"{prefix}_{k}", fmt_ci(v["dz"], v["ci_lo"], v["ci_hi"]), kind="str"); mac(f"{prefix}N_{k}", v["n"], kind="int")
            else:
                mac(f"{prefix}_{k}", fmt_ci(v["r"], v["ci_lo"], v["ci_hi"]), kind="str")
    sp = jload("e1_spatial")
    if sp:
        mac("EoneSpatial", fmt_ci(sp["r"], sp["ci_lo"], sp["ci_hi"]), kind="str")
    neff = jload("e1_neff")
    if neff:
        mac("EoneNeffPrimary", np.nanmean(list(neff["primary:noaudio"].values())), 1); mac("EoneNeffRaw", np.nanmean(list(neff["raw0:noaudio"].values())), 1)
    h4 = [r for r in read("e1_h4_condition") if r["setting"] == "primary"]
    if h4:
        aud = [r for r in h4 if r["roi"] in GROUPS["auditory"]]
        mac("HfourAudDz", np.mean([float(r["dz_noaudio_minus_full"]) for r in aud]))
        mac("HfourAllDz", np.mean([float(r["dz_noaudio_minus_full"]) for r in h4]))
        mac("HfourNPos", sum(float(r["ci_lo"]) > 0 for r in h4), kind="int"); mac("HfourNNeg", sum(float(r["ci_hi"]) < 0 for r in h4), kind="int")
        mac("HfourNNegPoint", sum(float(r["dz_noaudio_minus_full"]) < 0 for r in h4), kind="int")
        for r in h4:
            mac(f"Hfour_{r['roi']}", fmt_ci(r["dz_noaudio_minus_full"], r["ci_lo"], r["ci_hi"]), kind="str")
            mac(f"HfourRFull_{r['roi']}", float(r["r_full"])); mac(f"HfourRMasked_{r['roi']}", float(r["r_noaudio"]))
        mac("HfourMeanRFullAll", np.tanh(np.mean([np.arctanh(float(r["r_full"])) for r in h4])))
        neg = sorted(h4, key=lambda r: float(r["dz_noaudio_minus_full"]))[:3]
        mac("HfourMostNegROIs", ", ".join(f"{disp(r['roi'])} {num(r['dz_noaudio_minus_full'])}" for r in neg), kind="str")
    ce = read("e1_ceiling_full_vs_noaudio")
    if ce:
        mac("CeilMin", min(float(r["r_full_vs_noaudio"]) for r in ce)); mac("CeilMax", max(float(r["r_full_vs_noaudio"]) for r in ce))
        aud = [float(r["r_full_vs_noaudio"]) for r in ce if r["roi"] in GROUPS["auditory"]]; mac("CeilAud", np.mean(aud))
        vis = [float(r["r_full_vs_noaudio"]) for r in ce if r["roi"] in ("V1", "V2V3", "V4_VO", "MT_plus", "FFA", "PPA", "LOC")]; mac("CeilVis", np.mean(vis))
    a1 = read("e1_a1_by_clip_type")
    for r in a1:
        key = {"speech": "Speech", "no speech (all)": "NoSpeech", "music, no speech": "Music", "silent film": "Silent"}[r["clip_type"]]
        mac(f"AOneFull{key}", float(r["a1_full"]), 3); mac(f"AOneMasked{key}", float(r["a1_noaudio"]), 3); mac(f"AOneN{key}", int(r["n_clips"]), kind="int")
    h2 = read("e1_h2_transcript")
    if h2:
        lang = [r for r in h2 if r["roi"] in GROUPS["language_sts"]]
        mac("HtwoLangDz", np.mean([float(r["dz_with_minus_without"]) for r in lang]))
        mac("HtwoLangWith", np.tanh(np.mean([np.arctanh(float(r["r_with_transcript"])) for r in lang])))
        mac("HtwoLangWithout", np.tanh(np.mean([np.arctanh(float(r["r_without"])) for r in lang])))
        mac("HtwoN", h2[0]["n_clips_total"], kind="int"); mac("HtwoNMin", min(int(r["n_clips"]) for r in h2), kind="int"); mac("HtwoNMax", max(int(r["n_clips"]) for r in h2), kind="int")
        mac("HtwoNCIExcl", sum((float(r["ci_lo"]) > 0) or (float(r["ci_hi"]) < 0) for r in h2), kind="int")
        for r in h2:
            mac(f"Htwo_{r['roi']}", fmt_ci(r["dz_with_minus_without"], r["ci_lo"], r["ci_hi"]), kind="str"); mac(f"HtwoN_{r['roi']}", int(r["n_clips"]), kind="int")
    sc = read("e1_selfconsistency")
    if sc:
        mac("SelfConsistencyR", np.mean([float(r["mean_r_between_samples"]) for r in sc])); mac("SelfConsistencyN", len(sc), kind="int")
        mac("SelfConsistencyPlain", np.mean([float(r["plain_mean_r_between_samples"]) for r in sc]))
        mac("SelfConsistencyMedian", np.median([float(r["median_r_between_samples"]) for r in sc]))
        mac("SelfConsistencyMin", min(float(r["plain_mean_r_between_samples"]) for r in sc)); mac("SelfConsistencyMax", max(float(r["plain_mean_r_between_samples"]) for r in sc))
        mac("SelfConsistencyNRated", sc[0]["n_rated_points"], kind="int")
        mac("SelfConsistencyVsTZero", np.mean([float(r["mean_r_sample_vs_T0"]) for r in sc]))
        worst = min(sc, key=lambda r: float(r["plain_mean_r_between_samples"]))
        mac("SelfConsistencyWorstClip", CLIP_DISPLAY.get(worst["clip"], worst["clip"]), kind="str"); mac("SelfConsistencyWorstR", float(worst["plain_mean_r_between_samples"]))
        mac("SelfConsistencyWorstVsTZero", float(worst["mean_r_sample_vs_T0"]))
        mac("SelfConsistencyNNeg", sum(float(r["plain_mean_r_between_samples"]) < 0 for r in sc), kind="int")
    ac = read("e1_across_clip")
    if ac:
        mac("AcrossClipMeanR", np.mean([float(r["r_across_clips"]) for r in ac]))
        for r in ac:
            mac(f"Across_{r['roi']}", float(r["r_across_clips"])); mac(f"AcrossP_{r['roi']}", float(r["p_fdr"]), kind="p")
            mac(f"AcrossPartial_{r['roi']}", float(r["r_partial_speech"])); mac(f"AcrossPartialP_{r['roi']}", float(r["p_fdr_partial_speech"]), kind="p")
            mac(f"AcrossNonSpeech_{r['roi']}", float(r["r_nonspeech_clips"])); mac(f"AcrossNonSpeechP_{r['roi']}", float(r["p_fdr_nonspeech"]), kind="p")
            mac(f"AcrossSpeechVlm_{r['roi']}", float(r["r_speech_vlm"])); mac(f"AcrossSpeechTribe_{r['roi']}", float(r["r_speech_tribe"]))
        sig = [r for r in ac if r["sig_fdr"] == "1"]
        mac("AcrossNFDR", len(sig), kind="int"); mac("AcrossFDRROIs", ", ".join(f"{disp(r['roi'])} {num(r['r_across_clips'])}" for r in sig), kind="str")
        vis_sig = [r for r in sig if r["roi"] in ("V1", "V2V3", "V4_VO", "LOC", "PPA", "MT_plus", "DorsalVis")]
        mac("AcrossFDRVisualROIs", ", ".join(f"{disp(r['roi'])} {num(r['r_across_clips'])} (speech-partialled {num(r['r_partial_speech'])})" for r in vis_sig), kind="str")
        aud_sig = [r for r in sig if r["roi"] not in ("V1", "V2V3", "V4_VO", "LOC", "PPA", "MT_plus", "DorsalVis")]
        mac("AcrossFDRAuditoryROIs", ", ".join(f"{disp(r['roi'])} {num(r['r_across_clips'])} (speech-partialled {num(r['r_partial_speech'])})" for r in aud_sig), kind="str")
        mac("AcrossMaxR", max(float(r["r_across_clips"]) for r in ac))
        mac("AcrossNNonSpeech", ac[0]["n_nonspeech"], kind="int")
        mac("AcrossMinPFDRPartial", min(float(r["p_fdr_partial_speech"]) for r in ac), kind="p")
        mac("AcrossMinPFDRNonSpeech", min(float(r["p_fdr_nonspeech"]) for r in ac), kind="p")
    ag = jload("e1_across_global")
    if ag:
        mac("AcrossGlobalR", ag["r_global_means"]); mac("AcrossGlobalP", ag["p_global_means"], kind="p"); mac("AcrossMeanPartialGlobal", ag["mean_r_partial_global"])
        mac("NClipsSpeech", ag["n_speech_clips"], kind="int"); mac("NClipsNonSpeech", ag["n_nonspeech_clips"], kind="int")
        mac("AcrossNFDRPartial", ag["n_sig_fdr_partial_speech"], kind="int"); mac("AcrossNFDRNonSpeech", ag["n_sig_fdr_nonspeech"], kind="int")
        mac("AcrossSpeechVsVlmGlobal", ag["r_speech_vs_vlm_global"]); mac("AcrossSpeechVsTribeGlobal", ag["r_speech_vs_tribe_global"])
    sens = read("e1_lag_sensitivity")
    if sens:
        best = max(sens, key=lambda r: float(r["mean_r"]))
        mac("SensMaxR", float(best["mean_r"])); mac("SensBestSetting", ("HRF" if best["hrf"] == "1" else "raw") + f", lag {int(best['lag_s']):+d}\\,s", kind="str")
        mac("SensNSig", sum(float(r["p_swap"]) < 0.05 for r in sens), kind="int"); mac("SensNSettings", len(sens), kind="int")
        chosen = next(r for r in sens if r["chosen"] == "1"); mac("SensChosenR", float(chosen["mean_r"])); mac("SensChosenNull", float(chosen["swap_null_mean"]))
        raw_peak = max((r for r in sens if r["hrf"] == "0"), key=lambda r: float(r["mean_r"])); mac("SensRawPeakLag", int(raw_peak["lag_s"]), kind="int")
        hrf_peak = max((r for r in sens if r["hrf"] == "1"), key=lambda r: float(r["mean_r"])); mac("SensHrfPeakLag", int(hrf_peak["lag_s"]), kind="int")
    oc = read("e1_onset_curve")
    if oc:
        row = {int(r["t"]): r for r in oc}
        mac("OnsetAOneTZero", float(row[0]["tribe_A1"])); mac("OnsetATLTFive", float(row[5]["tribe_ATL_lang"])); mac("OnsetATLTNine", float(row[9]["tribe_ATL_lang"]))
        mac("OnsetVOneTThree", float(row[3]["tribe_V1"])); mac("EndVFourTTwentyNine", float(row[29]["tribe_V4_VO"])); mac("EndASTSTTwentyNine", float(row[29]["tribe_aSTS"]))
        mac("EndMeanAbsTTwentyEight", float(row[28]["tribe_mean_abs_all_rois"])); mac("EndMeanAbsTTwentyNine", float(row[29]["tribe_mean_abs_all_rois"]))
        mac("MidMeanAbs", np.mean([float(row[t]["tribe_mean_abs_all_rois"]) for t in range(10, 26)]))
        mac("OnsetMeanAbsTFive", float(row[5]["tribe_mean_abs_all_rois"]))
    drv = jload("e3_annotation_drivers")
    if drv:
        mac("DrvHasSpeech", drv["rho_has_speech_indicator"]); mac("DrvHasSpeechP", drv["p_has_speech_indicator"], kind="p")
        mac("DrvSpeechOnly", drv["rho_speech_annotations_only"]); mac("DrvNonSpeech", drv["rho_nonspeech_annotations_only"]); mac("DrvNonSpeechP", drv["p_nonspeech_annotations_only"], kind="p")
        mac("DrvPartialHas", drv["partial_vlm_ann_given_has_speech"]); mac("DrvPartialHasP", drv["p_partial_vlm_ann_given_has_speech"], kind="p")
        mac("DrvPartialHasLow", drv["partial_vlm_ann_given_has_speech_low_level"]); mac("DrvPartialHasLowP", drv["p_partial_vlm_ann_given_has_speech_low_level"], kind="p")
        mac("DrvPartialLow", drv["partial_vlm_ann_given_low_level"]); mac("DrvPartialLowP", drv["p_partial_vlm_ann_given_low_level"], kind="p")
        mac("DrvLowPartialHas", drv["partial_low_level_given_has_speech"]); mac("DrvLowPartialHasP", drv["p_partial_low_level_given_has_speech"], kind="p")
        mac("DrvClipPartialHas", drv["partial_clip_emb_given_has_speech"]); mac("DrvClipPartialHasP", drv["p_partial_clip_emb_given_has_speech"], kind="p")
        mac("DrvClipPartialHasLow", drv["partial_clip_emb_given_has_speech_low_level"]); mac("DrvClipPartialHasLowP", drv["p_partial_clip_emb_given_has_speech_low_level"], kind="p")
        mac("DrvDescPartialHas", drv["partial_vlm_desc_given_has_speech"]); mac("DrvDescPartialHasP", drv["p_partial_vlm_desc_given_has_speech"], kind="p")
        mac("DrvLooMin", drv["loo_min"]); mac("DrvLooMax", drv["loo_max"])
        mac("DrvTopSingle", ", ".join(f"{tex_escape(x['annotation']).replace(chr(92) + '_', ' ')} {num(x['rho_between_clips'])}" for x in drv["top_single"][:4]), kind="str")
        mac("DrvNWindowsSpeech", drv["n_windows_has_speech"], kind="int")
        mac("DrvDistTribeWithin", drv["mean_dist_tribe_within"]); mac("DrvDistTribeBetween", drv["mean_dist_tribe_between"])
    bw = jload("e1_best_worst")
    if bw:
        mac("BestClips", ", ".join(CLIP_DISPLAY.get(c, c) for c, _ in bw["best_clips"]), kind="str"); mac("WorstClips", ", ".join(CLIP_DISPLAY.get(c, c) for c, _ in bw["worst_clips"]), kind="str")
        mac("BestClipR", bw["best_clips"][0][1]); mac("WorstClipR", bw["worst_clips"][0][1])
        mac("BestClip", CLIP_DISPLAY.get(bw["best_clips"][0][0], bw["best_clips"][0][0]), kind="str"); mac("MedianClip", CLIP_DISPLAY.get(bw["median_clip"], bw["median_clip"]), kind="str")
        mac("MedianClipR", bw["per_clip_mean_r"][bw["median_clip"]])
    rev = read("e1_revised_rois")
    for r in rev:
        mac(f"Rev_{r['revised_id']}_within", float(r["r_within"])); mac(f"Rev_{r['revised_id']}_across", float(r["r_across"]))
        mac(f"Rev_{r['revised_id']}_p", float(r["p_swap"]), kind="p")

    # ---------------- E2
    e2 = read("e2_summary")
    for r in e2:
        key = r["feature_set"]
        mac(f"EtwoROI_{key}", float(r["mean_roi_r"])); mac(f"EtwoVtx_{key}", float(r["mean_vertex_r"])); mac(f"EtwoNfeat_{key}", int(r["n_features"]), kind="int")
        mac(f"EtwoFracVtx_{key}", 100 * float(r["frac_vertices_r_gt_0.1"]), kind="int")
    h3 = jload("e2_h3_contrasts")
    for k, v in h3.items():
        mac(f"Hthree_{k}", fmt_ci(v["dz"], v["ci_lo"], v["ci_hi"]), kind="str")
    for r in read("e2_fir"):
        mac(f"FIR_{r['feature_set']}", float(r["mean_roi_r"]))
    for r in read("e2_null"):
        mac(f"EtwoNullMean_{r['feature_set']}", float(r["null_mean"])); mac(f"EtwoNullNinetyFive_{r['feature_set']}", float(r["null_95"])); mac(f"EtwoNullP_{r['feature_set']}", float(r["p_perm"]), kind="p")
    for r in read("e2_global"):
        mac(f"EtwoGlobalWithin_{r['feature_set']}", float(r["mean_roi_r_within"])); mac(f"EtwoGlobalPooled_{r['feature_set']}", float(r["mean_roi_r_pooled"]))
    for r in read("e2_cadence"):
        mac(f"EtwoCadence_{r['feature_set']}", float(r["mean_roi_r_vlm_cadence"]))
    al = read("e2_alphas_noaudio")
    if al:
        for s in ("vlm_ann", "low_level", "clip_emb", "clip_emb_pca", "vlm_desc", "vlm_roi"):
            sub = [a for a in al if a["tag"] == f"{s}:noaudio:roi"]
            if sub:
                mac(f"AlphaTopFrac_{s}", 100 * np.mean([float(a["frac_top_of_grid"]) for a in sub]), kind="int")
                mac(f"AlphaBottomFrac_{s}", 100 * np.mean([float(a["frac_bottom_of_grid"]) for a in sub]), kind="int")
                mac(f"AlphaMedianLog_{s}", np.median([float(a["median_log10_alpha"]) for a in sub]), 1)
        allroi = [a for a in al if a["tag"].endswith(":roi")]
        mac("AlphaTopFracAll", 100 * np.mean([float(a["frac_top_of_grid"]) for a in allroi]), kind="int")
    pd_ = read("e2_pca_dims")
    if pd_:
        from collections import Counter
        cnt = Counter(int(a["dim"]) for a in pd_ if a["tag"].endswith(":roi"))
        mac("PcaDimsChosen", ", ".join(f"{d} ({c}\\(\\times\\))" for d, c in sorted(cnt.items())), kind="str")
    e2roi = read("e2_roi")
    if e2roi:
        for s in ("vlm_ann", "low_level", "clip_emb", "clip_emb_pca", "vlm_roi"):
            sub = {r["roi"]: r for r in e2roi if r["feature_set"] == s}
            for roi in ROI_IDS:
                if roi in sub:
                    mac(f"Etwo_{s}_{roi}", float(sub[roi]["cv_r"])); mac(f"EtwoCI_{s}_{roi}", fmt_ci(sub[roi]["cv_r"], sub[roi]["ci_lo"], sub[roi]["ci_hi"]), kind="str")
            if sub:
                b = max(sub.values(), key=lambda r: float(r["cv_r"])); mac(f"EtwoBestROI_{s}", disp(b["roi"]), kind="str"); mac(f"EtwoBestR_{s}", float(b["cv_r"]))
                mac(f"EtwoNCIPos_{s}", sum(float(r["ci_lo"]) > 0 for r in sub.values()), kind="int")

    # ---------------- E3
    e3 = read("e3_rsa")
    for r in e3:
        mac(f"Ethree_{r['model_rdm']}", float(r["rho_between_clips"])); mac(f"EthreeP_{r['model_rdm']}", float(r["p_fdr_between"]), kind="p")
        mac(f"EthreeAll_{r['model_rdm']}", float(r["spearman_rho"])); mac(f"EthreeAllP_{r['model_rdm']}", float(r["p_fdr"]), kind="p")
        mac(f"EthreeNull_{r['model_rdm']}", float(r["null_95_between"])); mac(f"EthreeNullMean_{r['model_rdm']}", float(r["null_mean_between"]))
    if e3:
        mac("EthreeNWindows", e3[0]["n_windows"], kind="int"); mac("EthreeWindowsPerClip", e3[0]["n_windows_per_clip"], kind="int")
        mac("EthreeNSig", sum(int(r["sig_p_fdr_between"]) for r in e3), kind="int")
    e3r = read("e3_roi_rsa")
    if e3r:
        for name in ("vlm_desc", "vlm_ann"):
            sub = [r for r in e3r if r["model_rdm"] == name]
            mac(f"EthreeROINsig_{name}", sum(int(r.get("sig_fdr", 0)) for r in sub), kind="int")
            mac(f"EthreeROIMin_{name}", min(float(r["rho_between_clips"]) for r in sub)); mac(f"EthreeROIMax_{name}", max(float(r["rho_between_clips"]) for r in sub))

    # ---------------- E4
    e4 = read("e4_localizer")
    if e4:
        for c, target in (("faces", "FFA"), ("scenes", "PPA"), ("bodies", "LOC"), ("text", "VWFA")):
            for version in ("global", "within"):
                for src in ("tribe", "vlm"):
                    r = next(x for x in e4 if x["contrast"] == c and x["source"] == src and x["roi"] == target and x["version"] == version)
                    p = f"Efour_{c}_{version}_{src}"
                    mac(p, fmt_ci(r["diff_z"], r["ci_lo"], r["ci_hi"]), kind="str"); mac(p + "_rank", int(r["target_rank"]), kind="int")
                    mac(p + "_rankci", f"{r['rank_ci_lo']}--{r['rank_ci_hi']}", kind="str")
                sub = [x for x in e4 if x["contrast"] == c and x["source"] == "tribe" and x["version"] == version]
                top = sorted(sub, key=lambda x: -float(x["diff_z"]))[:3]
                mac(f"EfourTop_{c}_{version}", ", ".join(f"{disp(x['roi'])} {num(x['diff_z'])}" for x in top), kind="str")
            # bodies contrast in FFC, faces in STS
            if c == "bodies":
                r = next(x for x in e4 if x["contrast"] == c and x["source"] == "tribe" and x["roi"] == "FFA" and x["version"] == "global")
                mac("EfourBodiesFFC", fmt_ci(r["diff_z"], r["ci_lo"], r["ci_hi"]), kind="str")
                mac("EfourBodiesFFCRank", int((np.argsort([-float(x["diff_z"]) for x in sorted(sub, key=lambda x: ROI_IDS.index(x["roi"]))]) == ROI_IDS.index("FFA")).nonzero()[0][0]) + 1, kind="int")
    occ = read("e4_occupancy")
    for r in occ:
        c = r["contrast"]
        mac(f"EfourOccHigh_{c}", int(r["n_high"]), kind="int"); mac(f"EfourOccLow_{c}", int(r["n_low"]), kind="int"); mac(f"EfourOccN", int(r["n_timesteps"]), kind="int")
        mac(f"EfourOccHighPct_{c}", 100 * int(r["n_high"]) / int(r["n_timesteps"]), kind="int"); mac(f"EfourOccLowPct_{c}", 100 * int(r["n_low"]) / int(r["n_timesteps"]), kind="int")
        mac(f"EfourOccClipsHigh_{c}", int(r["n_clips_high"]), kind="int"); mac(f"EfourOccTopThree_{c}", 100 * float(r["top3_clip_share_high"]), kind="int")
        mac(f"EfourOccSpeechHigh_{c}", float(r["speech_frac_high"])); mac(f"EfourOccSpeechLow_{c}", float(r["speech_frac_low"]))
        mac(f"EfourOccAbsent_{c}", "present-vs-absent" if r["low_is_absent"] == "1" else "top-vs-bottom quartile", kind="str")
        top = r["high_clips"].split("; ")[:3]
        mac(f"EfourOccTopClips_{c}", ", ".join(CLIP_DISPLAY.get(x.split(" ")[0], x.split(" ")[0]) for x in top), kind="str")
    uq = read("e4_unique")
    if uq:
        for c, target in (("faces", "FFA"), ("scenes", "PPA"), ("bodies", "LOC"), ("text", "VWFA")):
            r = next(x for x in uq if x["contrast"] == c and x["roi"] == target)
            mac(f"EfourUnique_{c}", fmt_ci(r["beta_unique"], r["ci_lo"], r["ci_hi"]), kind="str"); mac(f"EfourUnique_{c}_rank", int(r["target_rank"]), kind="int")
            mac(f"EfourSimple_{c}", float(r["beta_simple"]))
            sub = [x for x in uq if x["contrast"] == c]; top = sorted(sub, key=lambda x: -float(x["beta_unique"]))[:3]
            mac(f"EfourUniqueTop_{c}", ", ".join(f"{disp(x['roi'])} {num(x['beta_unique'])}" for x in top), kind="str")
    par = read("e4_parcels")
    if par:
        for r in par:
            mac(f"EfourParcel_{r['contrast']}_{r['parcel']}", float(r["diff_z"]))
        for c in ("faces", "bodies", "scenes"):
            sub = {r["parcel"]: float(r["diff_z"]) for r in par if r["contrast"] == c}
            mac(f"EfourFFCMean_{c}", np.mean([sub["L_FFC"], sub["R_FFC"]]))
            order = sorted(sub.items(), key=lambda kv: -kv[1])
            mac(f"EfourParcelTop_{c}", ", ".join(f"{tex_escape(k)} {num(v)}" for k, v in order[:3]), kind="str")
            ventral = {k: v for k, v in sub.items() if any(k.endswith(x) for x in ("FFC", "PIT", "TE2p", "PH", "VVC", "V8", "VMV1", "VMV2", "VMV3", "PHA1", "PHA2", "PHA3", "V4"))}
            vo = sorted(ventral.items(), key=lambda kv: -kv[1]); rank = [k for k, _ in vo].index("L_FFC") + 1
            mac(f"EfourFFCVentralRank_{c}", rank, kind="int"); mac(f"EfourVentralN", len(vo), kind="int")
            mac(f"EfourVentralTop_{c}", ", ".join(f"{tex_escape(k)} {num(v)}" for k, v in vo[:3]), kind="str")

    # ---------------- E5 follow-up experiments (post-review API runs); every block is optional
    e5_macros_and_tables()

    # ---------------- prompts for the appendix
    from src import prompts
    (T / "prompt_direct.txt").write_text(prompts.SYSTEM_DIRECT + "\n\n[user turn example]\n" + prompts.window_user_text(0, 10, [1, 3, 5, 7, 9], [{"w": "hello", "s": 1.2}], [1, 3, 5, 7, 9]))
    (T / "prompt_dtr_diff.txt").write_text(prompts.SYSTEM_DESCRIBE_THEN_RATE[prompts.SYSTEM_DESCRIBE_THEN_RATE.index("Work describe"):])
    (T / "schema.json").write_text(json.dumps(prompts.schema(5), indent=1))

    # ---------------- write macros
    out = ["% auto-generated by src/paper_numbers.py -- do not edit"]
    assert len(set(macros)) == len(macros)
    for k, v in macros.items():
        out.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (ROOT / "paper" / "numbers.tex").write_text("\n".join(out) + "\n")
    print(f"{len(macros)} macros written")
    write_tables(e1, e2, e3, e4, sens, ac, ce, tribe_min, tribe_usd, tok_in, tok_cached, tok_out, tok_reason, usd_other, glm_usd)


def group_of(roi):
    return next((g for g, m in GROUPS.items() if roi in m), "other")


def write_tables(e1, e2, e3, e4, sens, ac, ce, tribe_min, tribe_usd, tok_in, tok_cached, tok_out, tok_reason, usd_other, glm_usd):
    def tab(name, lines):
        (T / f"{name}.tex").write_text("\n".join(lines) + "\n")

    # E1 per ROI (primary), with the preregistered-procedure and raw settings alongside
    if e1:
        pre = {r["roi"]: r for r in read("e1_roi_prereg")}; raw = {r["roi"]: r for r in read("e1_roi_raw0")}; full = {r["roi"]: r for r in read("e1_roi_full")}
        lines = ["\\begin{tabular}{llrrrrrrrr}", "\\toprule",
                 "ROI & group & $n$ & $r$ & 95\\% CI & null mean & $p$ & $p_\\mathrm{FDR}$ & $r$ (raw, lag 0) & $r$ (pilot) \\\\", "\\midrule"]
        for r in e1:
            lines.append(f"{disp(r['roi'])} & {GROUP_DISPLAY[group_of(r['roi'])]} & {r['n_clips']} & {f(r['r_pearson'])} & [{f(r['ci_lo'])}, {f(r['ci_hi'])}] & "
                         f"{f(r['swap_null_mean'])} & {pstr(r['p_swap'])} & {pstr(r['p_fdr'])} & {f(raw[r['roi']]['r_pearson'])} & {f(pre[r['roi']]['r_pearson'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e1_roi", lines)
        lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "ROI & $r$ (audio-masked) & $r$ (trimodal) & $\\rho$ & $r$ (flat$=0$) & $N_\\mathrm{eff}$ & null 95th pct \\\\", "\\midrule"]
        for r in e1:
            lines.append(f"{disp(r['roi'])} & {f(r['r_pearson'])} & {f(full[r['roi']]['r_pearson'])} & {f(r['r_spearman'])} & {f(r['r_flat_as_zero'])} & {f(r['n_eff'], 1)} & {f(r['swap_null_95'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e1_roi_extra", lines)
    # pooled and variants
    pooled = read("e1_pooled"); var = read("e1_variants")
    if pooled:
        lab = {"primary": "HRF, advanced 5\\,s (primary)", "raw0": "raw, lag 0", "prereg": "HRF, lag $+2$\\,s (pilot procedure)"}
        lines = ["\\begin{tabular}{llrrrrr}", "\\toprule", "VLM transform & target & pairs & mean $r$ & null mean & null 95th pct & $p$ \\\\", "\\midrule"]
        for r in pooled:
            if "group" in r and r.get("group"):
                continue
            lines.append(f"{lab[r['setting']]} & {'audio-masked' if r['condition'] == 'noaudio' else 'trimodal'} & {r['n_pairs']} & {f(r['mean_r'])} & {f(r['swap_null_mean'])} & {f(r['swap_null_95'])} & {pstr(r['p_swap'])} \\\\")
        lines.append("\\midrule")
        for r in var:
            if r.get("group") and r["variant"] not in ("language start 10 s", "language start 5 s"):
                continue
            if r["variant"] == "analysed window":
                continue
            name = {"window to 29 s": "primary, window to 29\\,s", "template removed": "primary, template removed", "global signal removed": "primary, global signal removed",
                    "language start 10 s": "primary, language/STS ROIs, start 10\\,s", "language start 5 s": "primary, language/STS ROIs, start 5\\,s", "all start 10 s": "primary, all ROIs, start 10\\,s"}[r["variant"]]
            lines.append(f"{name} & audio-masked & {r['n_pairs']} & {f(r['mean_r'])} & {f(r['swap_null_mean'])} & {f(r['swap_null_95'])} & {pstr(r['p_swap'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e1_pooled", lines)
        lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "group & pairs & $r$ (primary) & $p$ & $r$ (trimodal) & $r$ (raw, lag 0) & $r$ (pilot) \\\\", "\\midrule"]
        P = {r["label"]: r for r in pooled}
        for g in GROUPS:
            a, b, c, d = P[f"primary:noaudio:{g}"], P[f"primary:full:{g}"], P[f"raw0:noaudio:{g}"], P[f"prereg:noaudio:{g}"]
            lines.append(f"{GROUP_DISPLAY[g]} & {a['n_pairs']} & {f(a['mean_r'])} & {pstr(a['p_swap'])} & {f(b['mean_r'])} & {f(c['mean_r'])} & {f(d['mean_r'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e1_groups", lines)
    if e2:
        nul = {r["feature_set"]: r for r in read("e2_null")}; glob = {r["feature_set"]: r for r in read("e2_global")}
        lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "feature set & $d$ & mean ROI $r$ & null 95th pct & $p$ & mean vertex $r$ & vertices $r>0.1$ \\\\", "\\midrule"]
        for r in e2:
            k = r["feature_set"]
            n95 = f(nul[k]["null_95"]) if k in nul else "--"; pp = pstr(nul[k]["p_perm"]) if k in nul else "--"
            lines.append(f"{FEATURE_DISPLAY.get(k, k)} & {r['n_features']} & {f(r['mean_roi_r'])} & {n95} & {pp} & {f(r['mean_vertex_r'])} & {100 * float(r['frac_vertices_r_gt_0.1']):.0f}\\% \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e2_summary", lines)
        if glob:
            cad = {r["feature_set"]: r for r in read("e2_cadence")}
            lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "feature set & within-clip std.: $r$ & global std.: within-clip $r$ & global std.: pooled $r$ & VLM cadence: $r$ \\\\", "\\midrule"]
            for k, r in glob.items():
                c = f(cad[k]["mean_roi_r_vlm_cadence"]) if k in cad else "--"
                lines.append(f"{FEATURE_DISPLAY.get(k, k)} & {f(r['mean_roi_r_within_std'])} & {f(r['mean_roi_r_within'])} & {f(r['mean_roi_r_pooled'])} & {c} \\\\")
            lines += ["\\bottomrule", "\\end{tabular}"]
            tab("e2_global", lines)
        al = read("e2_alphas_noaudio")
        if al:
            lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "feature set (targets) & median $\\log_{10}\\alpha$ & top of grid & bottom of grid & mean inner-CV $r$ \\\\", "\\midrule"]
            for s in ("vlm_ann", "vlm_desc", "vlm_roi", "low_level", "clip_emb", "clip_emb_pca"):
                for tgt in ("roi", "vertex"):
                    sub = [a for a in al if a["tag"] == f"{s}:noaudio:{tgt}"]
                    if sub:
                        lines.append(f"{FEATURE_DISPLAY.get(s, s)} ({'21 ROIs' if tgt == 'roi' else 'vertices'}) & {np.median([float(a['median_log10_alpha']) for a in sub]):.1f} & "
                                     f"{100 * np.mean([float(a['frac_top_of_grid']) for a in sub]):.0f}\\% & {100 * np.mean([float(a['frac_bottom_of_grid']) for a in sub]):.0f}\\% & {f(np.mean([float(a['mean_inner_r']) for a in sub]))} \\\\")
            lines += ["\\bottomrule", "\\end{tabular}"]
            tab("e2_alphas", lines)
        e2roi = read("e2_roi")
        if e2roi:
            setsel = ["low_level", "vlm_ann", "vlm_roi", "vlm_desc", "clip_emb", "clip_emb_pca"]
            lines = ["\\begin{tabular}{l" + "r" * len(setsel) + "}", "\\toprule", "ROI & " + " & ".join(FEATURE_DISPLAY[s] for s in setsel) + " \\\\", "\\midrule"]
            for roi in ROI_IDS:
                vals = []
                for s in setsel:
                    r = next((x for x in e2roi if x["feature_set"] == s and x["roi"] == roi), None)
                    vals.append(f"{f(r['cv_r'])}{'$^*$' if float(r['ci_lo']) > 0 else ''}" if r else "--")
                lines.append(f"{disp(roi)} & " + " & ".join(vals) + " \\\\")
            lines += ["\\bottomrule", "\\end{tabular}"]
            tab("e2_roi", lines)
    if e3:
        lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "model RDM & $\\rho$ (between-clip pairs) & null 95th pct & $p_\\mathrm{FDR}$ & $\\rho$ (all pairs) & null 95th pct & $p_\\mathrm{FDR}$ \\\\", "\\midrule"]
        for r in e3:
            lines.append(f"{FEATURE_DISPLAY.get(r['model_rdm'], r['model_rdm'])} & {f(r['rho_between_clips'])} & {f(r['null_95_between'])} & {pstr(r['p_fdr_between'])} & {f(r['spearman_rho'])} & {f(r['null_95'])} & {pstr(r['p_fdr'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e3_rsa", lines)
        drv = jload("e3_annotation_drivers")
        lines = ["\\begin{tabular}{lrr}", "\\toprule", "RDM & $\\rho$ with TRIBE~v2 (between-clip pairs) & $p$ \\\\", "\\midrule",
                 f"has-speech indicator (clip level) & {f(drv['rho_has_speech_indicator'])} & {pstr(drv['p_has_speech_indicator'])} \\\\",
                 f"four speech annotations only & {f(drv['rho_speech_annotations_only'])} & {pstr(drv['p_speech_annotations_only'])} \\\\",
                 f"26 non-speech annotations only & {f(drv['rho_nonspeech_annotations_only'])} & {pstr(drv['p_nonspeech_annotations_only'])} \\\\", "\\midrule",
                 f"annotations, partial given has-speech & {f(drv['partial_vlm_ann_given_has_speech'])} & {pstr(drv['p_partial_vlm_ann_given_has_speech'])} \\\\",
                 f"annotations, partial given has-speech and low-level & {f(drv['partial_vlm_ann_given_has_speech_low_level'])} & {pstr(drv['p_partial_vlm_ann_given_has_speech_low_level'])} \\\\",
                 f"annotations, partial given low-level & {f(drv['partial_vlm_ann_given_low_level'])} & {pstr(drv['p_partial_vlm_ann_given_low_level'])} \\\\",
                 f"low-level, partial given has-speech & {f(drv['partial_low_level_given_has_speech'])} & {pstr(drv['p_partial_low_level_given_has_speech'])} \\\\",
                 f"CLIP, partial given has-speech & {f(drv['partial_clip_emb_given_has_speech'])} & {pstr(drv['p_partial_clip_emb_given_has_speech'])} \\\\",
                 f"CLIP, partial given has-speech and low-level & {f(drv['partial_clip_emb_given_has_speech_low_level'])} & {pstr(drv['p_partial_clip_emb_given_has_speech_low_level'])} \\\\",
                 f"descriptions, partial given has-speech & {f(drv['partial_vlm_desc_given_has_speech'])} & {pstr(drv['p_partial_vlm_desc_given_has_speech'])} \\\\",
                 "\\bottomrule", "\\end{tabular}"]
        tab("e3_drivers", lines)
    if e4:
        uq = {(r["contrast"], r["roi"]): r for r in read("e4_unique")}
        lines = ["\\begin{tabular}{llrrr}", "\\toprule", "contrast & target & global $z$: $\\Delta z$ [CI], rank [CI] & within-clip $z$: $\\Delta z$ [CI], rank [CI] & unique $\\beta$ [CI], rank \\\\", "\\midrule"]
        for c, target in (("faces", "FFA"), ("scenes", "PPA"), ("bodies", "LOC"), ("text", "VWFA")):
            g = next(x for x in e4 if x["contrast"] == c and x["source"] == "tribe" and x["roi"] == target and x["version"] == "global")
            w = next(x for x in e4 if x["contrast"] == c and x["source"] == "tribe" and x["roi"] == target and x["version"] == "within")
            v = next(x for x in e4 if x["contrast"] == c and x["source"] == "vlm" and x["roi"] == target and x["version"] == "global")
            u = uq[(c, target)]
            lines.append(f"{c} & {disp(target)} & {fmt_ci(g['diff_z'], g['ci_lo'], g['ci_hi'])}, {g['target_rank']} [{g['rank_ci_lo']}--{g['rank_ci_hi']}] & "
                         f"{fmt_ci(w['diff_z'], w['ci_lo'], w['ci_hi'])}, {w['target_rank']} [{w['rank_ci_lo']}--{w['rank_ci_hi']}] & "
                         f"{fmt_ci(u['beta_unique'], u['ci_lo'], u['ci_hi'])}, {u['target_rank']} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e4_localizer", lines)
        par = read("e4_parcels")
        if par:
            parcels = ["FFC", "PIT", "TE2p", "PH", "VVC", "V8", "VMV1", "VMV2", "VMV3", "PHA1", "PHA2", "PHA3", "V4", "LO1", "LO2", "LO3", "MT", "STSvp", "STSdp", "TPOJ1"]
            lines = ["\\begin{tabular}{l" + "rr" * 4 + "}", "\\toprule", "parcel & \\multicolumn{2}{c}{faces} & \\multicolumn{2}{c}{scenes} & \\multicolumn{2}{c}{bodies} & \\multicolumn{2}{c}{text} \\\\",
                     " & L & R & L & R & L & R & L & R \\\\", "\\midrule"]
            d = {(r["contrast"], r["parcel"]): float(r["diff_z"]) for r in par}
            for p in parcels:
                lines.append(f"{tex_escape(p)} & " + " & ".join(f"{f(d[(c, f'{h}_{p}')])}" for c in ("faces", "scenes", "bodies", "text") for h in ("L", "R")) + " \\\\")
            lines += ["\\bottomrule", "\\end{tabular}"]
            tab("e4_parcels", lines)
        occ = read("e4_occupancy")
        if occ:
            lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "contrast & high set & low set & low set is `absent' & clips in high set & top-3 clips' share & has-speech, high / low \\\\", "\\midrule"]
            for r in occ:
                lines.append(f"{r['contrast']} & {r['n_high']} & {r['n_low']} & {'yes' if r['low_is_absent'] == '1' else 'no'} & {r['n_clips_high']} & {100 * float(r['top3_clip_share_high']):.0f}\\% & {float(r['speech_frac_high']):.2f} / {float(r['speech_frac_low']):.2f} \\\\")
            lines += ["\\bottomrule", "\\end{tabular}"]
            tab("e4_occupancy", lines)
    if ac and ce:
        ced = {r["roi"]: r for r in ce}
        lines = ["\\begin{tabular}{lrrrrrrr}", "\\toprule", "ROI & $r$ & $p_\\mathrm{FDR}$ & $r$ | has-speech & $p_\\mathrm{FDR}$ & $r$ (non-speech clips) & $p_\\mathrm{FDR}$ & TRIBE~v2 trimodal vs.\\ masked $r$ \\\\", "\\midrule"]
        for r in ac:
            star = "$^*$" if r.get("sig_fdr") == "1" else ""
            lines.append(f"{disp(r['roi'])} & {f(r['r_across_clips'])}{star} & {pstr(r['p_fdr'])} & {f(r['r_partial_speech'])} & {pstr(r['p_fdr_partial_speech'])} & {f(r['r_nonspeech_clips'])} & {pstr(r['p_fdr_nonspeech'])} & {f(ced[r['roi']]['r_full_vs_noaudio'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e1_across_clip", lines)
    if sens:
        lags = sorted(set(int(r["lag_s"]) for r in sens))
        lines = ["\\begin{tabular}{l" + "r" * len(lags) + "}", "\\toprule", "VLM transform, lag (s) & " + " & ".join((f"${l:+d}$" if l else "0") for l in lags) + " \\\\", "\\midrule"]
        for hrf, label in (("0", "raw ratings"), ("1", "HRF-convolved")):
            vals = {int(r["lag_s"]): r for r in sens if r["hrf"] == hrf}
            def cell(r):
                s = f(r["mean_r"])
                if r["primary"] == "1":
                    return f"\\textbf{{{s}}}"
                if r["chosen"] == "1":
                    return f"\\underline{{{s}}}"
                return s
            lines.append(f"{label}: mean $r$ & " + " & ".join(cell(vals[l]) for l in lags) + " \\\\")
            lines.append("\\quad null mean & " + " & ".join(f(vals[l]["swap_null_mean"]) for l in lags) + " \\\\")
            lines.append("\\quad null 95th pct & " + " & ".join(f(vals[l]["swap_null_95"]) for l in lags) + " \\\\")
            lines.append("\\quad $p$ & " + " & ".join(pstr(vals[l]["p_swap"], 2) for l in lags) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e1_lag_sensitivity", lines)
    # H2 and H4 tables
    h2 = read("e1_h2_transcript")
    if h2:
        lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "ROI & $n$ & $r$ with transcript & $r$ without & $\\Delta z$ [CI] \\\\", "\\midrule"]
        for r in h2:
            lines.append(f"{disp(r['roi'])} & {r['n_clips']} & {f(r['r_with_transcript'])} & {f(r['r_without'])} & {fmt_ci(r['dz_with_minus_without'], r['ci_lo'], r['ci_hi'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e1_h2", lines)
    h4 = [r for r in read("e1_h4_condition") if r["setting"] == "primary"]
    if h4:
        lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "ROI & $r$ vs.\\ audio-masked & $r$ vs.\\ trimodal & $\\Delta z$ (masked $-$ trimodal) [CI] & TRIBE~v2 trimodal vs.\\ masked $r$ \\\\", "\\midrule"]
        ced = {r["roi"]: r for r in ce}
        for r in h4:
            lines.append(f"{disp(r['roi'])} & {f(r['r_noaudio'])} & {f(r['r_full'])} & {fmt_ci(r['dz_noaudio_minus_full'], r['ci_lo'], r['ci_hi'])} & {f(ced[r['roi']]['r_full_vs_noaudio'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e1_h4", lines)
    sc = read("e1_selfconsistency")
    if sc:
        lines = ["\\begin{tabular}{lrrrrr}", "\\toprule", "clip & ROIs defined & Fisher mean $r$ & plain mean $r$ & median $r$ & samples vs.\\ $T=0$ run \\\\", "\\midrule"]
        for r in sc:
            lines.append(f"{CLIP_DISPLAY.get(r['clip'], r['clip'])} & {r['n_rois_defined']} & {f(r['mean_r_between_samples'])} & {f(r['plain_mean_r_between_samples'])} & {f(r['median_r_between_samples'])} & {f(r['mean_r_sample_vs_T0'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e1_selfconsistency", lines)
    a1 = read("e1_a1_by_clip_type")
    if a1:
        lines = ["\\begin{tabular}{lrrr}", "\\toprule", "clip type & $n$ & A1, trimodal & A1, audio-masked \\\\", "\\midrule"]
        for r in a1:
            lines.append(f"{r['clip_type']} & {r['n_clips']} & {f(r['a1_full'], 3)} & {f(r['a1_noaudio'], 3)} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e1_a1_by_clip_type", lines)
    rev = read("e1_revised_rois")
    if rev:
        lines = ["\\begin{tabular}{llp{4.2cm}rrrrr}", "\\toprule", "revised set & rated ROI & parcels & within-clip $r$ (orig.) & $p$ & across-clip $r$ (orig.) & $r$ | has-speech \\\\", "\\midrule"]
        for r in rev:
            lines.append(f"{tex_escape(r['revised_id'])} & {disp(r['rated_roi'])} & {tex_escape(r['parcels'].replace(' ', ', '))} & {f(r['r_within'])} ({f(r['r_within_original'])}) & {pstr(r['p_swap'])} & {f(r['r_across'])} ({f(r['r_across_original'])}) & {f(r['r_across_partial_speech'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e1_revised_rois", lines)
    # ROI definition table (display name, id, parcels, description)
    sizes = json.loads((T / "roi_sizes.json").read_text())
    lines = ["\\begin{tabular}{llp{3.6cm}rp{5.6cm}}", "\\toprule", "ROI & hemi & HCP-MMP1 parcels & vertices & description given to the VLM \\\\", "\\midrule"]
    for roi, hemi, parcels, desc in ROI_DEFS:
        lines.append(f"{disp(roi)} & {hemi} & {tex_escape(', '.join(parcels))} & {sizes[roi]} & {tex_escape(desc)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tab("roi_definitions", lines)
    # clip table (longtable: it spans more than one page)
    man = list(csv.DictReader((ROOT / "data" / "clips" / "manifest.csv").open()))
    lines = ["\\begin{longtable}{lllp{1.6cm}p{5.8cm}}", "\\caption{Clips, licences and attributions. Each source is a Wikimedia Commons file; the manifest "
             "(\\texttt{data/clips/manifest.csv}) has the file-page URL, the download URL and the start time of the 30\\,s excerpt.}\\label{tab:clips}\\\\",
             "\\toprule", "clip & set & category & licence & source / attribution \\\\", "\\midrule", "\\endfirsthead",
             "\\toprule", "clip & set & category & licence & source / attribution \\\\", "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot"]
    for r in man:
        if r["set"] in ("pilot", "main"):
            lines.append(f"{CLIP_DISPLAY.get(r['clip_id'], r['clip_id'])} & {r['set']} & {tex_escape(r['category']).replace(chr(92) + '_', ' / ')} & {tex_escape(r['license'])} & {tex_escape(r['source_title'])}; {tex_escape(r['attribution'])} \\\\")
    lines += ["\\end{longtable}"]
    tab("clips", lines)
    # cost table (sums to the total)
    lines = ["\\begin{tabular}{lrrr}", "\\toprule", "item & quantity & rate & USD \\\\", "\\midrule",
             f"TRIBE~v2, one L4 GPU, all billed minutes & {tribe_min:.0f} min & \\$0.85/h & {tribe_usd:.3f} \\\\",
             f"GLM-5.3-Flash input tokens (uncached) & {tok_in / 1e3:.0f}k & \\$0.15/M & {tok_in * 0.15e-6:.3f} \\\\",
             f"GLM-5.3-Flash cached input tokens & {tok_cached / 1e3:.0f}k & \\$0.03/M & {tok_cached * 0.03e-6:.3f} \\\\",
             f"GLM-5.3-Flash output tokens (incl.\\ {tok_reason} reasoning) & {tok_out / 1e3:.0f}k & \\$0.50/M & {tok_out * 0.5e-6:.3f} \\\\",
             f"GLM-5.3-Flash, abandoned output formats and vision probe & & & {usd_other:.3f} \\\\",
             "\\midrule", f"total & & & {tribe_usd + glm_usd:.3f} \\\\", "\\bottomrule", "\\end{tabular}"]
    tab("costs", lines)
    # revised ROI definition table
    rev_def = read("roi_definitions_revised")
    if rev_def:
        lines = ["\\begin{tabular}{llp{3.2cm}rp{6cm}}", "\\toprule", "revised set & rated ROI & parcels & vertices & reason \\\\", "\\midrule"]
        for r in rev_def:
            lines.append(f"{tex_escape(r['revised_id'])} & {disp(r['rated_roi'])} & {tex_escape(r['parcels'].replace(' ', ', '))} & {r['n_vertices']} & {tex_escape(r['reason'])} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("roi_definitions_revised", lines)




VARIANT_SHORT = {"describe_then_rate": "main protocol", "direct": "direct rating", "dtr_altdesc": "alternative descriptions",
                 "dtr_wholeclip": "whole-clip context, 0.5\\,Hz", "dtr_wholeclip_1hz": "whole-clip context, 1\\,Hz",
                 "dtr_deepseek": "DeepSeek-V4.1-Flash"}
TARGET_SHORT = {"60s:noaudio": "60\\,s run, audio-masked", "60s:full": "60\\,s run, trimodal", "60s:video_only": "60\\,s run, video-only",
                "60s:text_only": "60\\,s run, text-only", "60s:noaudio:all 30 s": "60\\,s run, audio-masked, all 30\\,s",
                "60s:full:all 30 s": "60\\,s run, trimodal, all 30\\,s", "injected transcript: audio-masked": "injected transcript, audio-masked",
                "injected transcript: trimodal": "injected transcript, trimodal"}


def hdr(label: str) -> str:
    """Column header for a long condition label: break at ' (' and ', ' inside a shortstack."""
    parts = label.replace(" (", "\n(").replace(", ", ",\n").replace(": ", ":\n").split("\n")
    return "\\shortstack[r]{" + " \\\\ ".join(parts) + "}"


def e5_macros_and_tables():
    def tab(name, lines):
        (T / f"{name}.tex").write_text("\n".join(lines) + "\n")

    v5 = read("e5_vlm_variants")
    if v5:
        prim = [r for r in v5 if r["setting"] == "primary"]; raw0 = {r["variant"]: r for r in v5 if r["setting"] == "raw0"}
        for r in prim:
            v = r["variant"]
            mac(f"Efive_r_{v}", float(r["mean_r"])); mac(f"Efive_p_{v}", float(r["p_swap"]), kind="p"); mac(f"Efive_null_{v}", float(r["swap_null_mean"]))
            mac(f"Efive_rraw_{v}", float(raw0[v]["mean_r"])); mac(f"Efive_praw_{v}", float(raw0[v]["p_swap"]), kind="p")
            mac(f"Efive_flat_{v}", 100 * float(r["frac_flat"]), 0); mac(f"Efive_n_{v}", int(r["n_clips"]), kind="int")
            if r.get("across_mean_r", "") != "":
                mac(f"Efive_across_{v}", float(r["across_mean_r"])); mac(f"Efive_acrossfdr_{v}", int(r["across_n_fdr"]), kind="int")
                mac(f"Efive_acrosspartial_{v}", int(r["across_n_fdr_partial"]), kind="int")
            for g in GROUPS:
                mac(f"Efive_{v}_{g}", float(r[f"r_{g}"]))
        lines = ["\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
                 "protocol variant & flat & pairs & pooled $r$ & null & $p$ & flat$=0$ & raw $r$ & across-clip $\\bar r$ & FDR (partial) \\\\", "\\midrule"]
        for r in prim:
            v = r["variant"]
            mac(f"Efive_rflat_{v}", float(r["r_flat_as_zero"])); mac(f"Efive_pairs_{v}", int(r["n_pairs"]), kind="int")
            ac_ = f"{num(float(r['across_mean_r']))} & {r['across_n_fdr']} ({r['across_n_fdr_partial']})" if r.get("across_mean_r", "") != "" else "-- & --"
            lines.append(f"{VARIANT_SHORT.get(v, v)} & {100 * float(r['frac_flat']):.0f}\\% & {r['n_pairs']} & {num(float(r['mean_r']))} & {num(float(r['swap_null_mean']))} & {pstr(r['p_swap'])} & {num(float(r['r_flat_as_zero']))} & {num(float(raw0[v]['mean_r']))} & {ac_} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e5_variants", lines)
    alt = read("e5_altdesc_rois")
    if alt:
        lines = ["\\begin{tabular}{llrrrrr}", "\\toprule", "ROI & descriptions & $n$ & within-clip $r$ & null & $p$ & across-clip $r$ \\\\", "\\midrule"]
        for r in alt:
            if r["variant"] in ("describe_then_rate", "dtr_altdesc"):
                lab = "original" if r["variant"] == "describe_then_rate" else "alternative"
                lines.append(f"{disp(r['roi'])} & {lab} & {r['n_clips']} & {num(float(r['r_within']))} & {num(float(r['swap_null_mean']))} & {pstr(r['p_swap'])} & {num(float(r.get('r_across', 'nan')))} \\\\")
                mac(f"Alt_{r['variant']}_{r['roi']}", float(r["r_within"])); mac(f"AltAcross_{r['variant']}_{r['roi']}", float(r.get("r_across", "nan")))
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e5_altdesc", lines)
    sc5 = read("e5_selfconsistency5")
    if sc5:
        mac("SCfiveN", len(sc5), kind="int"); mac("SCfiveMedian", float(np.median([float(r["median_r_pairs"]) for r in sc5])))
        mac("SCfivePlain", float(np.mean([float(r["plain_mean_r_pairs"]) for r in sc5]))); mac("SCfiveMin", min(float(r["plain_mean_r_pairs"]) for r in sc5)); mac("SCfiveMax", max(float(r["plain_mean_r_pairs"]) for r in sc5))
        mac("SCfiveFlatTzero", float(np.mean([float(r["n_flat_rois_T0"]) for r in sc5]))); mac("SCfiveFlatMean", float(np.mean([float(r["n_flat_rois_sample_mean"]) for r in sc5])))
    sm = read("e5_sample_mean")
    if sm:
        lines = ["\\begin{tabular}{lrrrrr}", "\\toprule", "predictor & $n$ & flat & pooled $r$ & null & $p$ \\\\", "\\midrule"]
        for r in sm:
            lines.append(f"{r['predictor']} & {r['n_clips']} & {100 * float(r['frac_flat']):.0f}\\% & {num(float(r['mean_r']))} & {num(float(r['swap_null_mean']))} & {pstr(r['p_swap'])} \\\\")
            key = "Tzero" if r["predictor"].startswith("temperature") else ("MeanFive" if r["predictor"].startswith("mean") else None)
            if key:
                mac(f"SampleMean_r_{key}", float(r["mean_r"])); mac(f"SampleMean_p_{key}", float(r["p_swap"]), kind="p"); mac(f"SampleMean_flat_{key}", 100 * float(r["frac_flat"]), 0)
        singles = [float(r["mean_r"]) for r in sm if r["predictor"].startswith("single")]
        if singles:
            mac("SampleMeanSinglesMean", float(np.mean(singles)))
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e5_sample_mean", lines)
    t60 = read("e5_tribe60_rois")
    if t60:
        labels = sorted(set(r["label"] for r in t60), key=lambda l: [r["label"] for r in t60].index(l))
        lines = ["\\begin{tabular}{l" + "r" * len(labels) + "}", "\\toprule", "ROI & " + " & ".join(hdr(l) for l in labels) + " \\\\", "\\midrule"]
        by = {l: {r["roi"]: r for r in t60 if r["label"] == l} for l in labels}
        for roi in ROI_IDS:
            lines.append(f"{disp(roi)} & " + " & ".join(num(float(by[l][roi]["r_analysed_window"])) for l in labels) + " \\\\")
        lines.append("\\midrule"); lines.append("mean & " + " & ".join(num(float(np.mean([float(by[l][roi]["r_analysed_window"]) for roi in ROI_IDS]))) for l in labels) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e5_tribe60_rois", lines)
        for i, l in enumerate(labels):
            vals = [float(by[l][roi]["r_analysed_window"]) for roi in ROI_IDS]
            mac(f"TsixtyAgree_{i}", float(np.mean(vals))); mac(f"TsixtyAgreeMin_{i}", min(vals))
            aud = [float(by[l][roi]["r_analysed_window"]) for roi in GROUPS["auditory"]]; mac(f"TsixtyAgreeAud_{i}", float(np.mean(aud)))
            lang = [float(by[l][roi]["r_analysed_window"]) for roi in GROUPS["language_sts"]]; mac(f"TsixtyAgreeLang_{i}", float(np.mean(lang)))
    for name, prefix in (("e5_tribe60_roi", "TsixtyRoi"), ("e5_tribe_lt_roi", "TltRoi")):
        rows = read(name)
        if rows:
            targets = list(dict.fromkeys(r["target"] for r in rows))
            lines = ["\\begin{tabular}{l" + "rrr" * len(targets) + "}", "\\toprule",
                     "ROI & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{TARGET_SHORT.get(t, t)}}}" for t in targets) + " \\\\",
                     " & " + " & ".join("$r$ & $n$ & $p_\\mathrm{FDR}$" for _ in targets) + " \\\\", "\\midrule"]
            by = {t: {r["roi"]: r for r in rows if r["target"] == t} for t in targets}
            for roi in ROI_IDS:
                cells = []
                for t in targets:
                    r = by[t][roi]; star = "$^*$" if r["sig_fdr"] == "1" else ""
                    cells.append(f"{num(float(r['r_pearson']))}{star} & {r['n_clips']} & {pstr(r['p_fdr'])}")
                lines.append(f"{disp(roi)} & " + " & ".join(cells) + " \\\\")
            lines += ["\\bottomrule", "\\end{tabular}"]
            tab(name, lines)
            for t in targets:
                key = t.replace("60s:", "").replace(": ", "_").replace(" ", "")
                sig = [r for r in rows if r["target"] == t and r["sig_fdr"] == "1"]
                mac(f"{prefix}_nsig_{key}", len(sig), kind="int")
                mac(f"{prefix}_sig_{key}", ", ".join(f"{disp(r['roi'])} {num(float(r['r_pearson']))}" for r in sorted(sig, key=lambda r: -float(r["r_pearson"]))) or "none", kind="str")
                for r in rows:
                    if r["target"] == t:
                        mac(f"{prefix}_{key}_{r['roi']}", float(r["r_pearson"]))
    on = read("e5_tribe60_onset")
    if on:
        mac("TsixtyOnsetFirstFive", float(np.mean([float(r["z_central_of_60s"]) for r in on[:5]])))
        mac("TthirtyOnsetFirstFive", float(np.mean([float(r["z_30s_run"]) for r in on[:5]])))
        mac("TsixtyEndTwo", float(np.mean([float(r["z_central_of_60s"]) for r in on[-2:]]))); mac("TthirtyEndTwo", float(np.mean([float(r["z_30s_run"]) for r in on[-2:]])))
    for name, prefix in (("e5_tribe60_e1", "Tsixty"), ("e5_tribe_lt_e1", "Tlt")):
        rows = read(name)
        if rows:
            lines = ["\\begin{tabular}{llrrrrr}", "\\toprule", "TRIBE~v2 target & VLM transform & $n$ & pooled $r$ & null & $p$ & language/STS $r$ \\\\", "\\midrule"]
            for r in rows:
                lines.append(f"{TARGET_SHORT.get(r['target'], r['target'])} & {r['setting']} & {r['n_clips']} & {num(float(r['mean_r']))} & {num(float(r['swap_null_mean']))} & {pstr(r['p_swap'])} & {num(float(r['r_language_sts']))} \\\\")
                key = r["target"].replace("60s:", "").replace(": ", "_").replace(" ", "").replace("all30s", "all")
                mac(f"{prefix}_r_{key}_{r['setting']}", float(r["mean_r"])); mac(f"{prefix}_p_{key}_{r['setting']}", float(r["p_swap"]), kind="p")
                for g in GROUPS:
                    mac(f"{prefix}_{g}_{key}_{r['setting']}", float(r[f"r_{g}"]))
            lines += ["\\bottomrule", "\\end{tabular}"]
            tab(name, lines)
    for name, prefix in (("e5_tribe60_across", "TsixtyAcross"), ("e5_tribe_lt_across", "TltAcross"), ("e5_vlm_variants_across", "VarAcross")):
        rows = read(name)
        if rows:
            for lab in sorted(set(r["label"] for r in rows)):
                sub = [r for r in rows if r["label"] == lab]
                key = lab.replace("60s:", "").replace(": ", "_").replace(" ", "")
                mac(f"{prefix}_mean_{key}", float(np.mean([float(r["r_across"]) for r in sub])))
                mac(f"{prefix}_nfdr_{key}", int(sum(int(r["sig_p_fdr"]) for r in sub)), kind="int")
                mac(f"{prefix}_nfdrpartial_{key}", int(sum(int(r["sig_p_fdr_partial"]) for r in sub)), kind="int")
                for r in sub:
                    mac(f"{prefix}_{key}_{r['roi']}", float(r["r_across"]))
    lt = read("e5_tribe_lt_rois")
    if lt:
        labels = sorted(set(r["label"] for r in lt), key=lambda l: [r["label"] for r in lt].index(l))
        for i, l in enumerate(labels):
            vals = [float(r["r_analysed_window"]) for r in lt if r["label"] == l]
            mac(f"TltAgree_{i}", float(np.mean(vals))); mac(f"TltAgreeMin_{i}", min(vals))
            lang = [float(r["r_analysed_window"]) for r in lt if r["label"] == l and r["roi"] in GROUPS["language_sts"]]; mac(f"TltAgreeLang_{i}", float(np.mean(lang)))
            aud = [float(r["r_analysed_window"]) for r in lt if r["label"] == l and r["roi"] in GROUPS["auditory"]]; mac(f"TltAgreeAud_{i}", float(np.mean(aud)))
        lines = ["\\begin{tabular}{l" + "r" * len(labels) + "}", "\\toprule", "ROI & " + " & ".join(hdr(l) for l in labels) + " \\\\", "\\midrule"]
        by = {l: {r["roi"]: r for r in lt if r["label"] == l} for l in labels}
        for roi in ROI_IDS:
            lines.append(f"{disp(roi)} & " + " & ".join(num(float(by[l][roi]["r_analysed_window"])) for l in labels) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        tab("e5_tribe_lt_rois", lines)
    summ = jload("e5_tribe_lt_summary")
    if summ:
        mac("TltNHalluc", int(summ["n_hallucinated_nonspeech"]), kind="int"); mac("TltN", int(summ["n_clips"]), kind="int")


if __name__ == "__main__":
    main()
