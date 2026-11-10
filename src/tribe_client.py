"""Call the TRIBE v2 Baseten deployment and store predictions as results/tribe/<clip_id>.npz.

Usage:
  uv run python src/tribe_client.py --clip data/clips/pilot_01.mp4 [--conditions full noaudio]
                                    [--deployment <id>] [--out results/tribe/pilot_01.npz]
  uv run python src/tribe_client.py --batch data/clips/manifest.csv [--only pilot|main]

The video is sent base64-encoded (no public hosting needed). The server streams whitespace
heartbeats and then one JSON line (see deploy/truss_tribev2/model/model.py).
Each call logs the wall-clock seconds of GPU time to results/costs.csv.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.costs import baseten_api_key, log_l4_minutes  # noqa: E402

MODEL_ID = "3mz1k1zw"
ROOT = Path(__file__).resolve().parents[1]


def predict_url(deployment: str | None) -> str:
    if deployment:
        return f"https://model-{MODEL_ID}.api.baseten.co/deployment/{deployment}/predict"
    return f"https://model-{MODEL_ID}.api.baseten.co/production/predict"


def call(payload: dict, deployment: str | None = None, timeout: float = 1500) -> dict:
    headers = {"Authorization": f"Api-Key {baseten_api_key()}"}
    t0 = time.time()
    with requests.post(predict_url(deployment), json=payload, headers=headers, stream=True,
                       timeout=(30, timeout)) as r:
        r.raise_for_status()
        chunks = []
        for chunk in r.iter_content(chunk_size=None):
            if chunk:
                chunks.append(chunk)
    text = b"".join(chunks).decode().strip()
    if not text:
        raise RuntimeError("empty response from TRIBE deployment")
    out = json.loads(text.splitlines()[-1])
    out["_client_seconds"] = round(time.time() - t0, 1)
    if "error" in out:
        raise RuntimeError(f"TRIBE server error: {out['error']}")
    return out


def decode_npy(b64: str) -> np.ndarray:
    return np.load(io.BytesIO(base64.b64decode(b64)), allow_pickle=False)


def run_clip(video: Path, out: Path, conditions: list[str], deployment: str | None, clip_id: str) -> dict:
    payload = {
        "video_base64": base64.b64encode(video.read_bytes()).decode(),
        "filename": video.name,
        "conditions": conditions,
    }
    t0 = time.time()
    try:
        res = call(payload, deployment)
    except Exception as e:
        # the replica was billed while it ran WhisperX / feature extraction before failing: log it anyway
        log_l4_minutes((time.time() - t0) / 60, f"predict_failed:{clip_id}", f"conditions={','.join(conditions)} error={str(e)[:80]}")
        raise
    arrays = {c: decode_npy(b) for c, b in res["predictions_npy_base64"].items()}
    seg = np.array([[s["start"], s["duration"]] for s in res["segments"]], dtype=np.float32)
    words = res.get("words", [])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        tr_seconds=np.float32(res["tr_seconds"]),
        hemodynamic_offset_s=np.float32(res.get("hemodynamic_offset_s", np.nan)),
        segments=seg,
        words_json=np.array(json.dumps(words)),
        timing_json=np.array(json.dumps(res["timing"])),
        **{f"preds_{c}": a.astype(np.float16) for c, a in arrays.items()},
    )
    minutes = res["_client_seconds"] / 60
    log_l4_minutes(minutes, f"predict:{clip_id}", f"conditions={','.join(conditions)} "
                   f"server_total_s={res['timing'].get('total_s')}")
    shapes = {c: a.shape for c, a in arrays.items()}
    print(f"{clip_id}: {shapes} words={len(words)} server={res['timing']} client={res['_client_seconds']}s")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=Path)
    ap.add_argument("--clip-id")
    ap.add_argument("--batch", type=Path, help="manifest.csv with columns clip_id,set,file")
    ap.add_argument("--only", choices=["pilot", "main"])
    ap.add_argument("--conditions", nargs="+", default=["full", "noaudio"])
    ap.add_argument("--deployment")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.clip:
        cid = args.clip_id or args.clip.stem
        out = args.out or ROOT / "results" / "tribe" / f"{cid}.npz"
        run_clip(args.clip, out, args.conditions, args.deployment, cid)
        return
    rows = list(csv.DictReader(args.batch.open()))
    if args.only:
        rows = [r for r in rows if r["set"] == args.only]
    for r in rows:
        out = ROOT / "results" / "tribe" / f"{r['clip_id']}.npz"
        if out.exists() and not args.force:
            print(f"{r['clip_id']}: cached")
            continue
        video = ROOT / r["file"]
        for attempt in range(2):
            try:
                run_clip(video, out, args.conditions, args.deployment, r["clip_id"])
                break
            except Exception as e:  # one retry, then move on (logged)
                print(f"{r['clip_id']}: attempt {attempt + 1} failed: {e}", file=sys.stderr)
                time.sleep(10)


if __name__ == "__main__":
    main()
