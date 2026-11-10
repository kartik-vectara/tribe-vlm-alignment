"""Stimulus pipeline: download sources, cut standardized clips, extract frames / audio.

  uv run python src/stimuli.py build   [--only pilot|main]   # manifest -> data/clips/*.mp4 (+ frames, wav)
  uv run python src/stimuli.py frames  --clip-id X           # re-extract frames only
  uv run python src/stimuli.py probe   URL START             # view a candidate frame (curation helper)

Standard clip: H.264 mp4, long side 640 px (480p-class), 25 fps, yuv420p; AAC mono 16 kHz audio
(silent sources get a real silent track so every clip has identical container structure).
Frames for the VLM: JPEG q=80, long side `vlm.frame_long_side`, every `1/vlm.frame_hz` s, centred
in each 1 s TR bin at t = k/frame_hz + 0.5/frame_hz... (t = 1.0, 3.0, 5.0 ... for 0.5 Hz).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLIPS = ROOT / "data" / "clips"
MANIFEST = CLIPS / "manifest.csv"
CFG = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())

MANIFEST_FIELDS = ["clip_id", "set", "category", "source_title", "source_url", "download_url", "source_file",
                   "license", "attribution", "start_s", "duration_s", "file", "has_speech", "notes"]


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    sh(["curl", "-L", "-sS", "--retry", "3", "-C", "-", "-A", "tribe-vlm-alignment/0.1 (kartik@vectara.com)",
        "-o", str(dest), url])
    return dest


def ffprobe(path: Path) -> dict:
    out = sh(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)]).stdout
    return json.loads(out)


def has_audio(path: Path) -> bool:
    return any(s["codec_type"] == "audio" for s in ffprobe(path)["streams"])


def cut(src: Path, start: float, duration: float, dest: Path) -> Path:
    """Trim + standardize. Re-encodes so cuts are frame-accurate."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    vf = "scale='if(gt(iw,ih),640,-2)':'if(gt(iw,ih),-2,640)',fps=25,format=yuv420p"
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src)]
    if not has_audio(src):
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=16000"]
    cmd += ["-t", f"{duration:.3f}", "-map", "0:v:0", "-map", "1:a:0" if not has_audio(src) else "0:a:0",
            "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-c:a", "aac", "-ac", "1", "-ar", "16000", "-b:a", "64k", "-movflags", "+faststart",
            "-shortest", str(dest)]
    sh(cmd)
    return dest


def extract_wav(clip: Path, dest: Path | None = None) -> Path:
    dest = dest or clip.with_suffix(".wav")
    sh(["ffmpeg", "-y", "-v", "error", "-i", str(clip), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dest)])
    return dest


def extract_frames(clip: Path, out_dir: Path, hz: float, long_side: int, quality: int = 80) -> list[Path]:
    """One JPEG per 1/hz s, taken at the centre of each window: t = (k + 0.5) / hz."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = float(ffprobe(clip)["format"]["duration"])
    n = int(round(dur * hz))
    paths = []
    for k in range(n):
        t = (k + 0.5) / hz
        if t >= dur:
            break
        p = out_dir / f"{clip.stem}_t{t:06.2f}.jpg"
        if not p.exists():
            vf = f"scale='if(gt(iw,ih),{long_side},-2)':'if(gt(iw,ih),-2,{long_side})'"
            sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(clip), "-frames:v", "1", "-vf", vf,
                "-q:v", str(int(round((100 - quality) / 3.2)) or 2), str(p)])
        paths.append(p)
    return paths


def read_manifest(only: str | None = None) -> list[dict]:
    rows = list(csv.DictReader(MANIFEST.open()))
    if only is None:
        return [r for r in rows if r["set"] in ("pilot", "main")]
    return [r for r in rows if r["set"] == only]


def build(only: str | None):
    rows = read_manifest(only)
    vlm = CFG["vlm"]
    for r in rows:
        src = ROOT / r["source_file"]
        dest = ROOT / r["file"]
        if not dest.exists():                       # the cut clips are committed; sources are only needed to re-cut
            download(r["download_url"], src)
            cut(src, float(r["start_s"]), float(r["duration_s"]), dest)
        info = ffprobe(dest)
        d = float(info["format"]["duration"])
        assert abs(d - float(r["duration_s"])) < 0.6, f"{r['clip_id']}: duration {d}"
        if not dest.with_suffix(".wav").exists():
            extract_wav(dest)
        frames = extract_frames(dest, CLIPS / "frames" / r["clip_id"], vlm["frame_hz"], vlm["frame_long_side"])
        print(f"{r['clip_id']:<12} {d:5.1f}s  {len(frames)} frames  {dest.stat().st_size/1e6:.1f} MB")


def probe(url: str, start: float):
    """Curation helper: grab one frame at `start` seconds from a remote/local source."""
    out = ROOT / "data" / "raw" / "probe.jpg"
    sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-i", url, "-frames:v", "1", "-vf", "scale=480:-2", str(out)])
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--only", choices=["pilot", "main"])
    f = sub.add_parser("frames"); f.add_argument("--clip-id", required=True)
    p = sub.add_parser("probe"); p.add_argument("url"); p.add_argument("start", type=float)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.only)
    elif a.cmd == "frames":
        r = next(r for r in read_manifest() if r["clip_id"] == a.clip_id)
        print(len(extract_frames(ROOT / r["file"], CLIPS / "frames" / r["clip_id"], CFG["vlm"]["frame_hz"], CFG["vlm"]["frame_long_side"])))
    else:
        probe(a.url, a.start)
