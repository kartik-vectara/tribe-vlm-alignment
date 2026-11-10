"""Compare the local faster-whisper transcript (what the VLM saw) with TRIBE v2's own WhisperX
transcript (returned by the endpoint) for every clip -> results/tables/transcript_compare.{csv,tex}."""
from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.analysis import common as C  # noqa: E402


def norm(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower())


def compare(local: list[dict], tribe: list[dict]) -> dict:
    a = [norm(w["w"]) for w in local]; b = [norm(w["text"]) for w in tribe]
    a_t = [w["s"] for w in local]; b_t = [w["start"] for w in tribe]
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    matched, offsets = 0, []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            matched += i2 - i1
            offsets += [b_t[j] - a_t[i] for i, j in zip(range(i1, i2), range(j1, j2))]
    denom = max(len(a), len(b), 1)
    return {"n_local": len(a), "n_tribe": len(b), "n_matched": matched, "word_agreement": matched / denom,
            "median_abs_offset_s": float(np.median(np.abs(offsets))) if offsets else float("nan")}


def run():
    rows = []
    for cid in C.clip_ids("pilot") + C.clip_ids("main"):
        p = C.ROOT / "data" / "transcripts" / f"{cid}.json"
        if not p.exists() or not C.tribe_available(cid):
            continue
        local = json.loads(p.read_text())["words"]
        tribe = json.loads(str(np.load(C.TRIBE_DIR / f"{cid}.npz")["words_json"]))
        rows.append({"clip": cid, **compare(local, tribe)})
    C.save_table("transcript_compare", rows)
    speech = [r for r in rows if r["n_local"] >= 5 or r["n_tribe"] >= 5]
    n_halluc = sum(1 for r in rows if r["n_local"] == 0 and r["n_tribe"] > 0)
    lines = ["The VLM received a local faster-whisper (\\texttt{medium}) transcript; TRIBE~v2's text modality received the model's own WhisperX (large-v3) transcript. ",
             "Word agreement = matched words / max(words). ",
             f"Over the {len(speech)} clips where either model found $\\geq 5$ words, mean agreement was "
             f"{np.mean([r['word_agreement'] for r in speech]):.2f} and the median timing offset of matched words "
             f"{np.nanmedian([r['median_abs_offset_s'] for r in speech]):.2f}\\,s. On {n_halluc} clips without local words TRIBE~v2's transcript "
             "contains words (hallucinated on music, animal calls or noise); clips with no words in either transcript are omitted from the table.",
             "", "\\begin{table}[H]", "\\centering\\scriptsize",
             "\\caption{Local vs.\\ TRIBE~v2 transcripts for the clips where either transcript has at least five words.}", "\\label{tab:transcripts}",
             "\\begin{tabular}{lrrrrr}", "\\toprule",
             "clip & local words & TRIBE~v2 words & matched & agreement & median $|\\Delta t|$ (s) \\\\", "\\midrule"]
    for r in speech:
        name = C.CLIP_DISPLAY.get(r["clip"], r["clip"])
        dt = f"{r['median_abs_offset_s']:.2f}" if r["median_abs_offset_s"] == r["median_abs_offset_s"] else "--"
        lines.append(f"{name} & {r['n_local']} & {r['n_tribe']} & {r['n_matched']} & {r['word_agreement']:.2f} & {dt} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (C.TABLES / "transcript_compare.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} clips compared; {len(speech)} with speech")


if __name__ == "__main__":
    run()
