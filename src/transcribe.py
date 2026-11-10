"""Local word-level transcription of every clip with faster-whisper (CPU, int8).

Writes data/transcripts/<clip_id>.json: {"model", "language", "words": [{"w", "s", "e"}], "text"}.
The VLM gets these words (it cannot hear); TRIBE's own WhisperX transcript (returned by the
endpoint) is compared against them in src/analysis/transcript_compare.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stimuli import read_manifest  # noqa: E402

MODEL = "medium"          # multilingual; pinned via faster-whisper's Systran/faster-whisper-medium
OUT = ROOT / "data" / "transcripts"


def transcribe(wav: Path, model) -> dict:
    segments, info = model.transcribe(str(wav), word_timestamps=True, vad_filter=True, beam_size=5)
    words, text = [], []
    for seg in segments:
        text.append(seg.text.strip())
        for w in seg.words or []:
            words.append({"w": w.word.strip(), "s": round(w.start, 2), "e": round(w.end, 2), "p": round(w.probability, 3)})
    return {"model": f"faster-whisper/{MODEL}", "language": info.language, "language_prob": round(info.language_probability, 3),
            "words": words, "text": " ".join(text)}


def main(only: str | None = None):
    OUT.mkdir(parents=True, exist_ok=True)
    model = None   # constructed lazily: with all transcripts committed, no model (and no download) is needed
    for r in read_manifest(only):
        out = OUT / f"{r['clip_id']}.json"
        if out.exists():
            continue
        if model is None:
            from faster_whisper import WhisperModel
            model = WhisperModel(MODEL, device="cpu", compute_type="int8")   # fetches Systran/faster-whisper-medium on first use
        wav = (ROOT / r["file"]).with_suffix(".wav")
        res = transcribe(wav, model)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=0))
        print(f"{r['clip_id']:<16} {res['language']} ({res['language_prob']:.2f}) {len(res['words']):>3} words: {res['text'][:80]!r}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
