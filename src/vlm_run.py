"""Run GLM-5.3-Flash over clips, one call per 15 s window, and store per-second outputs.

  uv run python src/vlm_run.py pilot                 # both prompt variants on the 3 pilot clips
  uv run python src/vlm_run.py main                  # chosen variant (configs/experiment.yaml) on the 24 main clips
  uv run python src/vlm_run.py notranscript          # H2 ablation: 5 speech-richest main clips, transcript withheld
  uv run python src/vlm_run.py selfconsistency       # k=2 samples at T=0.7 on 5 main clips
  uv run python src/vlm_run.py estimate              # token/$ extrapolation from what is cached so far

Output: results/vlm/runs/<clip>__<variant>[__notranscript|__sc<i>].json
  {"clip_id", "variant", "seconds": [...], "roi": [[...]], "ann": [[...]], "desc": [...],
   "windows": [{"t0", "t1", "usage", "cached", "key"}]}
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import prompts  # noqa: E402
from src.stimuli import read_manifest  # noqa: E402
from src.vlm_client import chat  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
V = CFG["vlm"]
RUNS = ROOT / "results" / "vlm" / "runs"
FRAMES = ROOT / "data" / "clips" / "frames"
TRANSCRIPTS = ROOT / "data" / "transcripts"
DURATION = int(CFG["clips"]["duration_s"])
WINDOW = int(V["window_s"])

VARIANTS = {"direct": prompts.SYSTEM_DIRECT, "describe_then_rate": prompts.SYSTEM_DESCRIBE_THEN_RATE}


def frame_paths(clip_id: str) -> list[tuple[float, Path]]:
    out = []
    for p in sorted((FRAMES / clip_id).glob("*.jpg")):
        t = float(p.stem.split("_t")[-1])
        out.append((t, p))
    return out


def load_words(clip_id: str) -> list[dict]:
    p = TRANSCRIPTS / f"{clip_id}.json"
    return json.loads(p.read_text())["words"] if p.exists() else []


def img_part(p: Path) -> dict:
    b64 = base64.b64encode(p.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": V["image_detail"]}}


def run_clip(clip_id: str, variant: str, *, transcript: bool = True, temperature: float = 0.0,
             sample_idx: int | None = None, tag_suffix: str = "") -> dict:
    name = f"{clip_id}__{variant}" + ("" if transcript else "__notranscript") + (f"__sc{sample_idx}" if sample_idx is not None else "")
    out_path = RUNS / f"{name}.json"
    if out_path.exists():
        return json.loads(out_path.read_text())
    frames = frame_paths(clip_id)
    words = load_words(clip_id) if transcript else None
    result = {"clip_id": clip_id, "variant": variant, "transcript": transcript, "temperature": temperature,
              "seconds": [], "roi": [], "ann": [], "desc": [], "windows": []}
    for t0 in range(0, DURATION, WINDOW):
        t1 = min(t0 + WINDOW, DURATION)
        wf = [(t, p) for t, p in frames if t0 <= t < t1]
        ww = None if words is None else [w for w in words if t0 <= w["s"] < t1]
        secs = [int(round(t)) for t, _ in wf]              # rate at the frame times (0.5 Hz), interpolate to 1 Hz later
        content = [{"type": "text", "text": prompts.window_user_text(t0, t1, [t for t, _ in wf], ww, secs)}]
        content += [img_part(p) for _, p in wf]
        messages = [{"role": "system", "content": VARIANTS[variant]}, {"role": "user", "content": content}]
        n = len(secs)
        res = chat(messages, max_tokens=V["max_tokens"], temperature=temperature, schema=prompts.schema(n),
                   tag=f"{name}:{t0}-{t1}", session=f"tribe-vlm-{variant}",
                   seed=None if sample_idx is None else CFG["seed"] + sample_idx)
        c = res["content"]
        roi, ann, desc, missing = prompts.to_arrays(c["s"])
        result["seconds"] += secs                          # trust position; the model's own t is recorded below
        result["roi"] += roi; result["ann"] += ann; result["desc"] += desc
        result["n_missing_keys"] = result.get("n_missing_keys", 0) + missing
        result["windows"].append({"t0": t0, "t1": t1, "usage": res["usage"], "cached": res["cached"], "key": res["key"],
                                  "t_reported": [e["t"] for e in c["s"]]})
    # interpolate the 0.5 Hz ratings to 1 Hz (linear, edge-held); descriptions are repeated to the nearest rated second
    import numpy as np
    rated = np.array(result["seconds"], float); full = np.arange(DURATION, dtype=float)
    result["rated_seconds"] = result["seconds"]; result["roi_rated"] = result["roi"]; result["ann_rated"] = result["ann"]; result["desc_rated"] = result["desc"]
    result["roi"] = np.stack([np.interp(full, rated, np.array(result["roi"], float)[:, k]) for k in range(len(prompts.ROI_IDS))], 1).round(3).tolist()
    result["ann"] = np.stack([np.interp(full, rated, np.array(result["ann"], float)[:, k]) for k in range(len(prompts.ANN_IDS))], 1).round(3).tolist()
    nearest = np.abs(full[:, None] - rated[None, :]).argmin(1)
    result["desc"] = [result["desc_rated"][j] for j in nearest]
    result["seconds"] = full.astype(int).tolist()
    RUNS.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False))
    u = [w["usage"] for w in result["windows"]]
    print(f"{name:<48} prompt={sum(x['prompt_tokens'] for x in u):>5} cached={sum((x.get('prompt_tokens_details') or {}).get('cached_tokens', 0) for x in u):>5} "
          f"out={sum(x['completion_tokens'] for x in u):>5}")
    return result


def speech_richest_main(k: int) -> list[str]:
    rows = [r for r in read_manifest("main")]
    counts = {r["clip_id"]: len(load_words(r["clip_id"])) for r in rows}
    return sorted(counts, key=lambda c: -counts[c])[:k]


def estimate():
    """Extrapolate the main run cost from all cached calls so far (per 30 s clip)."""
    import csv
    rows = list(csv.DictReader((ROOT / "results" / "vlm" / "usage.csv").open()))
    rows = [r for r in rows if r["ok"] == "1"]
    per_call_in = sum(int(r["prompt_tokens"]) - int(r["cached_tokens"]) for r in rows) / len(rows)
    per_call_cached = sum(int(r["cached_tokens"]) for r in rows) / len(rows)
    per_call_out = sum(int(r["completion_tokens"]) for r in rows) / len(rows)
    calls_per_clip = DURATION // WINDOW
    n_main = 24
    extra = 5 * calls_per_clip + 5 * 2 * calls_per_clip  # notranscript + self-consistency
    n_calls = n_main * calls_per_clip + extra
    usd = n_calls * (per_call_in * 0.15e-6 + per_call_cached * 0.03e-6 + per_call_out * 0.5e-6)
    print(f"calls so far {len(rows)}: mean uncached-in {per_call_in:.0f}, cached {per_call_cached:.0f}, out {per_call_out:.0f} tokens")
    print(f"main run estimate: {n_calls} calls -> ${usd:.3f}  (cap $3)")
    return usd


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pilot":
        for r in read_manifest("pilot"):
            for v in VARIANTS:
                run_clip(r["clip_id"], v)
        estimate()
    elif mode == "main":
        for r in read_manifest("main"):
            run_clip(r["clip_id"], V["prompt_variant"])
    elif mode == "notranscript":
        for cid in speech_richest_main(V["transcript_ablation_clips"]):
            run_clip(cid, V["prompt_variant"], transcript=False)
    elif mode == "selfconsistency":
        sc = V["self_consistency"]
        rows = read_manifest("main")
        import random
        rng = random.Random(CFG["seed"])
        chosen = sorted(rng.sample([r["clip_id"] for r in rows], sc["clips"]))
        print("self-consistency clips:", chosen)
        for cid in chosen:
            for i in range(sc["k"]):
                run_clip(cid, V["prompt_variant"], temperature=sc["temperature"], sample_idx=i)
    elif mode == "estimate":
        estimate()
    else:
        raise SystemExit(f"unknown mode {mode}")
