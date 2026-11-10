"""Generate paper/numbers.tex (\\newcommand macros) and results/tables/*.tex from the result files.
Every number in the paper comes from here. Run after the analyses."""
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
from src.analysis.e1_zero_shot import GROUPS  # noqa: E402
from src.rois import ROI_DEFS, ROI_IDS  # noqa: E402

T = ROOT / "results" / "tables"
CFG = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
macros: dict[str, str] = {}


_DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def macro_name(name: str) -> str:
    """'Eone_r_V1' / 'EoneR_IFG_lang' -> 'EoneRVOne', 'EoneRIFGLang': digits become words, each
    underscore/plus-separated part is capitalised, everything else is dropped."""
    name = name.replace("+", "_plus_")
    parts = [p for p in re.split(r"[_\s]+", name) if p]
    out = "".join(p[0].upper() + p[1:] for p in parts)
    out = "".join(_DIGITS.get(ch, ch) for ch in out)
    return re.sub(r"[^A-Za-z]", "", out)


def mac(name: str, value, fmt="{:.2f}"):
    macros[macro_name(name)] = fmt.format(value) if not isinstance(value, str) else value


def read(name):
    p = T / f"{name}.csv"
    return list(csv.DictReader(p.open())) if p.exists() else []


def jload(name):
    p = T / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")


def fmt_ci(v, lo, hi, d=2):
    return f"{float(v):.{d}f} [{float(lo):.{d}f}, {float(hi):.{d}f}]"


def main():
    # ---------------- costs
    costs = list(csv.DictReader((ROOT / "results" / "costs.csv").open()))
    tribe_usd = sum(float(r["usd"]) for r in costs if r["service"] == "tribe_l4")
    tribe_min = sum(float(r["quantity"]) for r in costs if r["service"] == "tribe_l4")
    glm_usd = sum(float(r["usd"]) for r in costs if r["service"] == "glm")
    usage = list(csv.DictReader((ROOT / "results" / "vlm" / "usage.csv").open()))
    n_calls = len(usage); n_ok_first = sum(1 for u in usage if u["ok"] == "1" and u["attempt"] == "1")
    tok_in = sum(int(u["prompt_tokens"]) - int(u["cached_tokens"]) for u in usage)
    tok_cached = sum(int(u["cached_tokens"]) for u in usage); tok_out = sum(int(u["completion_tokens"]) for u in usage)
    tok_reason = sum(int(u["reasoning_tokens"] or 0) for u in usage)
    n_clips_main = len(jload("e1_clips_used")) if jload("e1_clips_used") else 24
    video_min = (n_clips_main + 3) * CFG["clips"]["duration_s"] / 60
    mac("TribeUSD", tribe_usd); mac("TribeMinutes", tribe_min, "{:.0f}"); mac("GlmUSD", glm_usd, "{:.3f}")
    mac("GlmCalls", n_calls, "{:d}"); mac("GlmFirstTryOK", n_ok_first, "{:d}")
    mac("GlmTokIn", tok_in / 1e3, "{:.0f}"); mac("GlmTokCached", tok_cached / 1e3, "{:.0f}"); mac("GlmTokOut", tok_out / 1e3, "{:.0f}")
    mac("GlmTokReason", tok_reason, "{:d}")
    mac("VideoMinutes", video_min, "{:.1f}")
    tribe_predict = [r for r in costs if r["item"].startswith("predict:") and not r["item"].endswith("smoke")]
    if tribe_predict:
        warm = [float(r["quantity"]) for r in tribe_predict if float(r["quantity"]) < 10]   # exclude cold-start clips
        per_clip = float(np.median(warm)); mac("TribeNWarm", len(warm), "{:d}")
        mac("TribeMinPerClip", per_clip); mac("TribeUSDPerVideoMin", per_clip * 0.85 / 60 / (CFG["clips"]["duration_s"] / 60))
    mac("GlmUSDPerVideoMin", glm_usd / max(video_min, 1e-9), "{:.4f}")
    mac("NClipsMain", n_clips_main, "{:d}")

    # ---------------- E1
    ch = jload("e1_pilot_choice")
    if ch:
        mac("PilotVariant", ch["variant"].replace("_", "-")); mac("PilotLag", ch["lag_s"], "{:d}"); mac("PilotHRF", "HRF-convolved" if ch["hrf"] else "unconvolved"); mac("PilotMeanR", ch["mean_r"])
    pv = read("e1_pilot_variant")
    for r in pv:
        mac(f"PilotR_{r['variant']}", float(r["mean_r"]))
    e1 = read("e1_roi")
    if e1:
        rs = {r["roi"]: r for r in e1}
        for roi, r in rs.items():
            mac(f"EoneR_{roi}", float(r["r_pearson"])); mac(f"EoneCI_{roi}", fmt_ci(r["r_pearson"], r["ci_lo"], r["ci_hi"]))
        mac("EoneMeanR", np.tanh(np.mean([np.arctanh(float(r["r_pearson"])) for r in e1])))
        mac("EoneNSig", sum(int(r["sig_fdr"]) for r in e1), "{:d}")
        best = max(e1, key=lambda r: float(r["r_pearson"])); worst = min(e1, key=lambda r: float(r["r_pearson"]))
        mac("EoneBestROI", tex_escape(best["roi"])); mac("EoneBestR", float(best["r_pearson"]))
        mac("EoneWorstROI", tex_escape(worst["roi"])); mac("EoneWorstR", float(worst["r_pearson"]))
        mac("EoneSwapNinetyFive", np.mean([float(r["swap_null_95"]) for r in e1]))
        mac("EoneSwapMean", np.mean([float(r["swap_null_mean"]) for r in e1]))
        mac("EoneMeanRFlatZero", np.tanh(np.mean([np.arctanh(float(r["r_flat_as_zero"])) for r in e1])))
        mac("EoneNSigCirc", sum(float(r["p_circ"]) < 0.05 for r in e1), "{:d}")
        mac("EoneMinN", min(int(r["n_clips"]) for r in e1), "{:d}"); mac("EoneMaxN", max(int(r["n_clips"]) for r in e1), "{:d}")
        for roi, r in rs.items():
            mac(f"EoneN_{roi}", int(r["n_clips"]), "{:d}"); mac(f"EoneFlatZero_{roi}", float(r["r_flat_as_zero"]))
        neg = [r for r in e1 if float(r["ci_hi"]) < 0]; mac("EoneNNegCI", len(neg), "{:d}")
        mac("EoneNegROIs", ", ".join(tex_escape(r["roi"]) for r in neg) or "none")
        pos = [r for r in e1 if float(r["ci_lo"]) > 0]; mac("EoneNPosCI", len(pos), "{:d}")
        mac("EonePosROIs", ", ".join(tex_escape(r["roi"]) for r in pos) or "none")
    fl = jload("e1_flat_ratings")
    if fl:
        mac("EoneFlatFrac", 100 * fl["frac_flat"], "{:.0f}"); mac("EoneFlatN", fl["n_flat"], "{:d}"); mac("EoneFlatPairs", fl["n_pairs"], "{:d}")
    gc = jload("e1_group_contrasts")
    for k, v in gc.items():
        if "dz" in v:
            mac(f"Eone_{k}", fmt_ci(v["dz"], v["ci_lo"], v["ci_hi"]))
        else:
            mac(f"Eone_{k}", fmt_ci(v["r"], v["ci_lo"], v["ci_hi"]))
    sp = jload("e1_spatial")
    if sp:
        mac("EoneSpatial", fmt_ci(sp["r"], sp["ci_lo"], sp["ci_hi"]))
    h4 = read("e1_h4_condition")
    if h4:
        aud = [r for r in h4 if r["roi"] in GROUPS["auditory"]]
        mac("HfourAudDz", np.mean([float(r["dz_noaudio_minus_full"]) for r in aud]))
        mac("HfourAllDz", np.mean([float(r["dz_noaudio_minus_full"]) for r in h4]))
        mac("HfourNPos", sum(float(r["ci_lo"]) > 0 for r in h4), "{:d}")
        for r in aud:
            mac(f"Hfour_{r['roi']}", fmt_ci(r["dz_noaudio_minus_full"], r["ci_lo"], r["ci_hi"]))
        mac("HfourMeanRFullAll", np.tanh(np.mean([np.arctanh(float(r["r_full"])) for r in h4])))
        mac("HfourNNeg", sum(float(r["ci_hi"]) < 0 for r in h4), "{:d}")
        top = sorted(h4, key=lambda r: -float(r["dz_noaudio_minus_full"]))[:3]
        mac("HfourTopROIs", ", ".join(f"{tex_escape(r['roi'])} {float(r['dz_noaudio_minus_full']):.2f}" for r in top))
    ce = read("e1_ceiling_full_vs_noaudio")
    if ce:
        mac("CeilMin", min(float(r["r_full_vs_noaudio"]) for r in ce)); mac("CeilMax", max(float(r["r_full_vs_noaudio"]) for r in ce))
        aud = [float(r["r_full_vs_noaudio"]) for r in ce if r["roi"] in GROUPS["auditory"]]; mac("CeilAud", np.mean(aud))
        vis = [float(r["r_full_vs_noaudio"]) for r in ce if r["roi"] in ("V1", "V2V3", "V4_VO", "MT_plus", "FFA", "PPA", "LOC")]; mac("CeilVis", np.mean(vis))
    h2 = read("e1_h2_transcript")
    if h2:
        lang = [r for r in h2 if r["roi"] in GROUPS["language_sts"]]
        mac("HtwoLangDz", np.mean([float(r["dz_with_minus_without"]) for r in lang]))
        mac("HtwoLangWith", np.tanh(np.mean([np.arctanh(float(r["r_with_transcript"])) for r in lang])))
        mac("HtwoLangWithout", np.tanh(np.mean([np.arctanh(float(r["r_without"])) for r in lang])))
        mac("HtwoN", lang[0]["n_clips"], "{}")
        for r in h2:
            mac(f"Htwo_{r['roi']}", fmt_ci(r["dz_with_minus_without"], r["ci_lo"], r["ci_hi"]))
    sc = read("e1_selfconsistency")
    if sc:
        mac("SelfConsistencyR", np.mean([float(r["mean_r_between_samples"]) for r in sc])); mac("SelfConsistencyN", len(sc), "{:d}")
        mac("SelfConsistencyPlain", np.mean([float(r["plain_mean_r_between_samples"]) for r in sc]))
        mac("SelfConsistencyMin", min(float(r["plain_mean_r_between_samples"]) for r in sc)); mac("SelfConsistencyMax", max(float(r["plain_mean_r_between_samples"]) for r in sc))
    ac = read("e1_across_clip")
    if ac:
        mac("AcrossClipMeanR", np.mean([float(r["r_across_clips"]) for r in ac]))
        mac("AcrossNAboveHalf", sum(float(r["r_across_clips"]) > 0.4 for r in ac), "{:d}")
        for r in ac:
            mac(f"Across_{r['roi']}", float(r["r_across_clips"]))
    sens = read("e1_lag_sensitivity")
    if sens:
        mac("SensMaxR", max(float(r["mean_r"]) for r in sens)); mac("SensMaxNull", max(float(r["swap_null_mean"]) for r in sens))
        raw0 = next(r for r in sens if r["hrf"] == "0" and r["lag_s"] == "0"); mac("SensRawLagZero", float(raw0["mean_r"])); mac("SensRawLagZeroNull", float(raw0["swap_null_mean"]))
        best = max(sens, key=lambda r: float(r["mean_r"])); mac("SensBestSetting", ("HRF" if best["hrf"] == "1" else "raw") + f", lag {int(best['lag_s']):+d}\\,s")
        ch = next(r for r in sens if r["chosen"] == "1"); mac("SensChosenR", float(ch["mean_r"])); mac("SensChosenNull", float(ch["swap_null_mean"]))
    ac2 = read("e1_across_clip")
    if ac2 and "sig_fdr" in ac2[0]:
        sig = [r for r in ac2 if r["sig_fdr"] == "1"]
        mac("AcrossNFDR", len(sig), "{:d}"); mac("AcrossFDRROIs", ", ".join(f"{tex_escape(r['roi'])} {float(r['r_across_clips']):.2f}" for r in sig))
        for r in ac2:
            mac(f"AcrossP_{r['roi']}", float(r["p_fdr"]), "{:.3f}")
    drv = jload("e3_annotation_drivers")
    if drv:
        mac("DrvHasSpeech", drv["rho_has_speech_indicator"]); mac("DrvSpeechOnly", drv["rho_speech_annotations_only"]); mac("DrvNonSpeech", drv["rho_nonspeech_annotations_only"])
        mac("DrvPartialSpeech", drv["partial_rho_given_speech_annotations"]); mac("DrvPartialHas", drv["partial_rho_given_has_speech"]); mac("DrvPartialLow", drv["partial_rho_given_low_level"])
        mac("DrvLooMin", drv["loo_min"]); mac("DrvLooMax", drv["loo_max"])
        mac("DrvTopSingle", ", ".join(f"{tex_escape(x['annotation'])} {x['spearman_rho']:.2f}" for x in drv["top_single"][:4]))
    bw = jload("e1_best_worst")
    if bw:
        mac("BestClips", ", ".join(tex_escape(c) for c, _ in bw["best_clips"])); mac("WorstClips", ", ".join(tex_escape(c) for c, _ in bw["worst_clips"]))
        mac("BestClipR", bw["best_clips"][0][1]); mac("WorstClipR", bw["worst_clips"][0][1])

    # ---------------- E2
    e2 = read("e2_summary")
    for r in e2:
        key = r["feature_set"]
        mac(f"EtwoROI_{key}", float(r["mean_roi_r"])); mac(f"EtwoVtx_{key}", float(r["mean_vertex_r"])); mac(f"EtwoNfeat_{key}", int(r["n_features"]), "{:d}")
    h3 = jload("e2_h3_contrasts")
    for k, v in h3.items():
        mac(f"Hthree_{k}", fmt_ci(v["dz"], v["ci_lo"], v["ci_hi"]))
    fir = read("e2_fir")
    for r in fir:
        mac(f"FIR_{r['feature_set']}", float(r["mean_roi_r"]))
    al = read("e2_alphas_noaudio")
    if al:
        from collections import Counter
        for s in ("vlm_ann", "low_level", "clip_emb", "vlm_desc", "vlm_roi"):
            vals = [float(a["alpha"]) for a in al if a["tag"] == f"{s}:noaudio:roi"]
            mac(f"Alpha_{s}", "/".join(f"$10^{{{int(np.log10(v))}}}$" for v in vals))
    e2roi = read("e2_roi")
    if e2roi:
        for s in ("vlm_ann", "low_level", "clip_emb"):
            sub = {r["roi"]: float(r["cv_r"]) for r in e2roi if r["feature_set"] == s}
            for roi in ("V1", "FFA", "PPA", "A1", "IFG_lang", "PCC_Prec"):
                mac(f"Etwo_{s}_{roi}", sub[roi])

    # ---------------- E3
    e3 = read("e3_rsa")
    for r in e3:
        mac(f"Ethree_{r['model_rdm']}", float(r["spearman_rho"])); mac(f"EthreeP_{r['model_rdm']}", float(r["p_perm"]), "{:.3f}")
        mac(f"EthreeNull_{r['model_rdm']}", float(r["null_95"])); mac(f"EthreeBetween_{r['model_rdm']}", float(r["rho_between_clips"]))
    if e3:
        mac("EthreeNWindows", e3[0]["n_windows"], "{}")
    e3r = read("e3_roi_rsa")
    if e3r:
        for name in ("vlm_desc", "vlm_ann"):
            sub = [r for r in e3r if r["model_rdm"] == name]
            mac(f"EthreeROINsig_{name}", sum(int(r.get("sig_fdr", 0)) for r in sub), "{:d}")
            b = max(sub, key=lambda r: float(r["spearman_rho"])); mac(f"EthreeROIBest_{name}", tex_escape(b["roi"])); mac(f"EthreeROIBestRho_{name}", float(b["spearman_rho"]))

    # ---------------- E4
    e4 = read("e4_localizer")
    if e4:
        for c, target in (("faces", "FFA"), ("scenes", "PPA"), ("bodies", "LOC"), ("text", "VWFA")):
            for src in ("tribe", "vlm"):
                r = next(x for x in e4 if x["contrast"] == c and x["source"] == src and x["roi"] == target)
                mac(f"Efour_{c}_{src}", fmt_ci(r["diff_z"], r["ci_lo"], r["ci_hi"])); mac(f"Efour_{c}_{src}_rank", r["target_rank"], "{}")

    # ---------------- prompts for the appendix
    from src import prompts
    (T / "prompt_direct.txt").write_text(prompts.SYSTEM_DIRECT + "\n\n[user turn example]\n" + prompts.window_user_text(0, 10, [1, 3, 5, 7, 9], [{"w": "hello", "s": 1.2}], [1, 3, 5, 7, 9]))
    (T / "prompt_dtr_diff.txt").write_text(prompts.SYSTEM_DESCRIBE_THEN_RATE[prompts.SYSTEM_DESCRIBE_THEN_RATE.index("Work describe"):])
    (T / "schema.json").write_text(json.dumps(prompts.schema(5), indent=1))

    # ---------------- write macros
    out = ["% auto-generated by src/numbers.py -- do not edit"]
    for k, v in macros.items():
        out.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (ROOT / "paper" / "numbers.tex").write_text("\n".join(out) + "\n")
    print(f"{len(macros)} macros written")

    # ---------------- LaTeX tables
    if e1:
        lines = ["\\begin{tabular}{llrrrrrrr}", "\\toprule", "ROI & group & $n$ & $r$ (no-audio) & 95\\% CI & $r$ (flat$=0$) & $\\rho$ & $r$ (trimodal) & $p_\\mathrm{FDR}$ \\\\", "\\midrule"]
        full = {r["roi"]: r for r in read("e1_roi_full")}
        for r in e1:
            g = next((g for g, m in GROUPS.items() if r["roi"] in m), "other").replace("_", " ")
            star = "$^*$" if int(r["sig_fdr"]) else ""
            lines.append(f"{tex_escape(r['roi'])} & {g} & {r['n_clips']} & {float(r['r_pearson']):.2f}{star} & [{float(r['ci_lo']):.2f}, {float(r['ci_hi']):.2f}] & {float(r['r_flat_as_zero']):.2f} & {float(r['r_spearman']):.2f} & {float(full[r['roi']]['r_pearson']):.2f} & {float(r['p_fdr']):.3f} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (T / "e1_roi.tex").write_text("\n".join(lines) + "\n")
    if e2:
        lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "feature set & $d$ & mean ROI $r$ & mean vertex $r$ & frac.\\ vertices $r>0.1$ \\\\", "\\midrule"]
        for r in e2:
            lines.append(f"{tex_escape(r['feature_set'])} & {r['n_features']} & {float(r['mean_roi_r']):.3f} & {float(r['mean_vertex_r']):.3f} & {float(r['frac_vertices_r_gt_0.1']):.2f} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (T / "e2_summary.tex").write_text("\n".join(lines) + "\n")
    if e3:
        lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "model RDM & Spearman $\\rho$ (all pairs) & $\\rho$ (between-clip pairs) & null 95th pct & $p$ \\\\", "\\midrule"]
        for r in e3:
            lines.append(f"{tex_escape(r['model_rdm'])} & {float(r['spearman_rho']):.3f} & {float(r['rho_between_clips']):.3f} & {float(r['null_95']):.3f} & {float(r['p_perm']):.3f} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (T / "e3_rsa.tex").write_text("\n".join(lines) + "\n")
    if e4:
        lines = ["\\begin{tabular}{llrrr}", "\\toprule", "contrast & target ROI & TRIBE v2 $\\Delta z$ [CI] (rank) & VLM ratings $\\Delta z$ [CI] (rank) \\\\", "\\midrule"]
        for c, target in (("faces", "FFA"), ("scenes", "PPA"), ("bodies", "LOC"), ("text", "VWFA")):
            rt = next(x for x in e4 if x["contrast"] == c and x["source"] == "tribe" and x["roi"] == target)
            rv = next(x for x in e4 if x["contrast"] == c and x["source"] == "vlm" and x["roi"] == target)
            lines.append(f"{c} & {tex_escape(target)} & {fmt_ci(rt['diff_z'], rt['ci_lo'], rt['ci_hi'])} ({rt['target_rank']}) & {fmt_ci(rv['diff_z'], rv['ci_lo'], rv['ci_hi'])} ({rv['target_rank']}) \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (T / "e4_localizer.tex").write_text("\n".join(lines) + "\n")
    ac = read("e1_across_clip"); ce = read("e1_ceiling_full_vs_noaudio")
    if ac and ce:
        ced = {r["roi"]: r for r in ce}
        lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "ROI & across-clip $r$ & $p_\\mathrm{FDR}$ & across-clip $\\rho$ & TRIBE full vs.\\ no-audio $r$ \\\\", "\\midrule"]
        for r in ac:
            star = "$^*$" if r.get("sig_fdr") == "1" else ""
            lines.append(f"{tex_escape(r['roi'])} & {float(r['r_across_clips']):.2f}{star} & {float(r.get('p_fdr', 'nan')):.3f} & {float(r['rho_across_clips']):.2f} & {float(ced[r['roi']]['r_full_vs_noaudio']):.2f} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (T / "e1_across_clip.tex").write_text("\n".join(lines) + "\n")
    if sens:
        lags = sorted(set(int(r["lag_s"]) for r in sens))
        lines = ["\\begin{tabular}{l" + "r" * len(lags) + "}", "\\toprule", "VLM transform & " + " & ".join(f"{l:+d}" for l in lags) + " \\\\", "\\midrule"]
        for hrf, label in (("0", "raw ratings, lag (s)"), ("1", "HRF-convolved, lag (s)")):
            vals = {int(r["lag_s"]): r for r in sens if r["hrf"] == hrf}
            lines.append(label + " & " + " & ".join((f"\\textbf{{{float(vals[l]['mean_r']):.2f}}}" if vals[l]["chosen"] == "1" else f"{float(vals[l]['mean_r']):.2f}") for l in lags) + " \\\\")
            lines.append("\\quad clip-swap null mean & " + " & ".join(f"{float(vals[l]['swap_null_mean']):.2f}" for l in lags) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (T / "e1_lag_sensitivity.tex").write_text("\n".join(lines) + "\n")
    # ROI definition table
    lines = ["\\begin{tabular}{llp{5.5cm}r}", "\\toprule", "ROI & hemi & HCP-MMP1 parcels & vertices \\\\", "\\midrule"]
    sizes = json.loads((T / "roi_sizes.json").read_text())
    for roi, hemi, parcels, _ in ROI_DEFS:
        lines.append(f"{tex_escape(roi)} & {hemi} & {tex_escape(', '.join(parcels))} & {sizes[roi]} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (T / "roi_definitions.tex").write_text("\n".join(lines) + "\n")
    # clip table (longtable: it spans more than one page)
    man = list(csv.DictReader((ROOT / "data" / "clips" / "manifest.csv").open()))
    lines = ["\\begin{longtable}{llllp{5.2cm}}", "\\caption{Clips, licences and attributions. Each source is a Wikimedia Commons file; the manifest "
             "(\\texttt{data/clips/manifest.csv}) has the file-page URL, the download URL and the start time of the 30\\,s excerpt.}\\label{tab:clips}\\\\",
             "\\toprule", "clip & set & category & licence & source / attribution \\\\", "\\midrule", "\\endfirsthead",
             "\\toprule", "clip & set & category & licence & source / attribution \\\\", "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot"]
    for r in man:
        if r["set"] in ("pilot", "main"):
            lines.append(f"{tex_escape(r['clip_id'])} & {r['set']} & {tex_escape(r['category'])} & {tex_escape(r['license'])} & {tex_escape(r['source_title'])}; {tex_escape(r['attribution'])} \\\\")
    lines += ["\\end{longtable}"]
    (T / "clips.tex").write_text("\n".join(lines) + "\n")
    # cost table
    lines = ["\\begin{tabular}{lrrr}", "\\toprule", "item & quantity & rate & USD \\\\", "\\midrule",
             f"TRIBE v2, Baseten L4 (build, cold starts, inference) & {tribe_min:.0f} min & \\$0.85/h & {tribe_usd:.2f} \\\\",
             f"GLM-5.3-Flash input tokens (uncached) & {tok_in/1e3:.0f}k & \\$0.15/M & {tok_in*0.15e-6:.3f} \\\\",
             f"GLM-5.3-Flash cached input tokens & {tok_cached/1e3:.0f}k & \\$0.03/M & {tok_cached*0.03e-6:.3f} \\\\",
             f"GLM-5.3-Flash output tokens (incl.\\ {tok_reason} reasoning) & {tok_out/1e3:.0f}k & \\$0.50/M & {tok_out*0.5e-6:.3f} \\\\",
             "\\midrule", f"total & & & {tribe_usd + glm_usd:.2f} \\\\", "\\bottomrule", "\\end{tabular}"]
    (T / "costs.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
