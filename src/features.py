"""Feature matrices at 1 Hz (one row per TR / second) for every clip -> results/features/<clip>.npz

  low_level  (T, 5):   luminance, RMS contrast, frame-difference motion energy, audio RMS envelope, word rate
  clip_emb   (T, 512): open_clip ViT-B/32 (laion2b) image embedding of the nearest 0.5 Hz frame
  vlm_ann    (T, 30):  VLM structured annotations (chosen variant)
  vlm_roi    (T, 21):  VLM zero-shot ROI ratings
  vlm_desc   (T, 384): MiniLM-L6 embedding of the per-second description
Low-level and CLIP features use dedicated 1 Hz frames (t = 0.5, 1.5, ...) extracted here.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stimuli import read_manifest  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
OUT = ROOT / "results" / "features"
F1 = ROOT / "data" / "clips" / "frames_1hz"
DURATION = int(CFG["clips"]["duration_s"])


def frames_1hz(clip: Path, clip_id: str) -> list[Path]:
    d = F1 / clip_id
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for k in range(DURATION):
        p = d / f"{clip_id}_{k:02d}.jpg"
        if not p.exists():
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{k + 0.5:.3f}", "-i", str(clip), "-frames:v", "1",
                            "-vf", "scale=320:-2", "-q:v", "3", str(p)], check=True)
        paths.append(p)
    return paths


def low_level(clip: Path, clip_id: str, words: list[dict]) -> np.ndarray:
    imgs = [np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255 for p in frames_1hz(clip, clip_id)]
    lum = np.array([im.mean() for im in imgs])
    con = np.array([im.std() for im in imgs])
    mot = np.array([np.abs(imgs[k] - imgs[k - 1]).mean() for k in range(1, len(imgs))])
    mot = np.concatenate([[mot[0]], mot])            # t = 0 copies t = 1 (no artificial onset marker)
    # audio RMS per second from the 16 kHz mono wav
    import wave
    with wave.open(str(clip.with_suffix(".wav"))) as w:
        sr = w.getframerate(); a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    rms = np.array([np.sqrt(np.mean(a[k * sr:(k + 1) * sr] ** 2)) if len(a[k * sr:(k + 1) * sr]) else 0.0 for k in range(DURATION)])
    wr = np.zeros(DURATION)
    for wd in words:
        k = int(wd["s"])
        if 0 <= k < DURATION:
            wr[k] += 1
    return np.stack([lum, con, mot, rms, wr], axis=1)


def clip_embeddings(clip: Path, clip_id: str, model_bundle) -> np.ndarray:
    import torch
    model, preprocess = model_bundle
    ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in frames_1hz(clip, clip_id)])
    with torch.no_grad():
        e = model.encode_image(ims).float()
        e = e / e.norm(dim=-1, keepdim=True)
    return e.numpy()


def load_vlm(clip_id: str, variant: str):
    p = ROOT / "results" / "vlm" / "runs" / f"{clip_id}__{variant}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return np.array(r["roi"], float), np.array(r["ann"], float), r["desc"]


def main():
    import open_clip
    from sentence_transformers import SentenceTransformer
    OUT.mkdir(parents=True, exist_ok=True)
    arch, pretrained = CFG["analysis"]["clip_embedding_model"].split("/")
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
    model.eval()
    st = SentenceTransformer(CFG["analysis"]["embedding_model"])
    variant = CFG["vlm"]["prompt_variant"]
    for r in read_manifest():
        cid = r["clip_id"]; clip = ROOT / r["file"]
        words = json.loads((ROOT / "data" / "transcripts" / f"{cid}.json").read_text())["words"]
        feats = {"low_level": low_level(clip, cid, words), "clip_emb": clip_embeddings(clip, cid, (model, preprocess))}
        v = load_vlm(cid, variant)
        if v is not None:
            roi, ann, desc = v
            feats.update(vlm_roi=roi, vlm_ann=ann, vlm_desc=st.encode(desc, normalize_embeddings=True))
        np.savez_compressed(OUT / f"{cid}.npz", **feats)
        print(cid, {k: v.shape for k, v in feats.items()})


if __name__ == "__main__":
    main()
