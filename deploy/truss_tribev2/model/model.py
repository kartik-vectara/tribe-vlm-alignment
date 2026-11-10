"""Baseten Truss model wrapping facebook/tribev2 (TRIBE v2).

Request (one input, one of):
  {"video_url": "https://.../clip.mp4"}
  {"audio_url": "https://.../clip.wav"}
  {"text": "Some text that will be synthesised, transcribed and encoded."}
  {"video_base64": "<b64>", "filename": "clip.mp4"}   (also audio_base64)
Optional:
  "conditions": ["full", "noaudio"]   modality ablations computed from the SAME events / features.
        full       = video + audio + text (trimodal, the default)
        noaudio    = video + text (the VLM-matched condition: frames + transcript, no sound)
        video_only, audio_only, text_only
        A masked modality is replaced by zeros in the encoder input, which is exactly what TRIBE's
        training-time modality dropout (p = 0.3 in the released config) does.
  "transcript_words": [{"w": str, "s": float, "e": float}, ...]
        Use these word timings instead of running WhisperX (e.g. to give TRIBE exactly the transcript
        another model saw). Words are grouped into pseudo-sentences at pauses > 0.8 s or every 15 words.
        An empty list = no speech.
  "roi_masks_b64": base64 of np.packbits(bool array (n_rois, 20484))   -> "roi_means": {cond: (T, n_rois) lists}
  "return_vertices": true | false | [conditions]   which conditions include the full (T, 20484) array
        (a 60 s clip x 4 conditions is ~13 MB of base64 and does not get through the sync gateway)
  "format": "json"                    nested lists instead of base64 float16 .npy
  "stream": false                     plain JSON response (only for inputs you know finish quickly)

Response (one JSON line at the end of a whitespace-heartbeat stream):
  {"shape": [n_timesteps, n_vertices], "tr_seconds": 1.0, "hemodynamic_offset_s": 5.0,
   "segments": [{"start", "duration"}, ...],
   "words": [{"text", "start", "duration"}, ...],              TRIBE's own WhisperX transcript
   "predictions_npy_base64": {"full": "<float16 .npy>", "noaudio": ...},
   "timing": {"events_s", "predict_s": {cond: s}, "total_s"}}
"""

import base64
import contextlib
import io
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import requests
import torch

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

TRIBE_DIR = "/models/tribev2"
LLAMA_DIR = "/models/llama-3.2-3b"
VJEPA2_DIR = "/models/vjepa2-vitg-fpc64-256"  # path must keep "vjepa2" in it (neuralset dispatches on the name)
W2V_DIR = "/models/w2v-bert-2.0"
WHISPER_DIR = "/models/whisper-large-v3"
WHISPERX_BIN = os.environ.get("WHISPERX_BIN", "/app/uv-bin/whisperx")
CACHE_DIR = Path(os.environ.get("TRIBE_CACHE", "/tmp/tribe_cache"))

SUFFIXES = {
    "video": {".mp4", ".avi", ".mkv", ".mov", ".webm"},
    "audio": {".wav", ".mp3", ".flac", ".ogg"},
}

# condition name -> modalities zeroed in the encoder input
CONDITIONS = {
    "full": [],
    "noaudio": ["audio"],
    "video_only": ["audio", "text"],
    "audio_only": ["video", "text"],
    "text_only": ["video", "audio"],
}


_INJECTED_WORDS = None   # set per request when the caller supplies transcript_words


def _words_to_tribe_df(words):
    """[{w, s, e}] -> TRIBE word-event DataFrame with sentence / sequence_id fields."""
    import pandas as pd

    rows, sent, sid, last_end = [], [], 0, None
    groups = []
    for w in sorted(words, key=lambda x: float(x["s"])):
        if sent and (float(w["s"]) - last_end > 0.8 or len(sent) >= 15):
            groups.append(sent); sent = []
        sent.append(w); last_end = float(w["e"])
    if sent:
        groups.append(sent)
    for sid, g in enumerate(groups):
        sentence = " ".join(str(x["w"]).replace('"', "") for x in g)
        for x in g:
            rows.append({"text": str(x["w"]).replace('"', ""), "start": float(x["s"]),
                         "duration": max(float(x["e"]) - float(x["s"]), 0.05), "sequence_id": sid, "sentence": sentence})
    return pd.DataFrame(rows, columns=["text", "start", "duration", "sequence_id", "sentence"])


def _transcript_from_audio(wav_filename: Path, language: str):
    """Drop-in for tribev2.eventstransforms.ExtractWordsFromAudio._get_transcript_from_audio.

    Same CLI call as upstream, but uses the WhisperX binary baked into the image instead of
    `uvx whisperx` (no network / env build on a cold start) and the BDN-mounted large-v3 weights.
    If the request supplied transcript_words, those are used instead (no WhisperX run).
    """
    import pandas as pd

    if _INJECTED_WORDS is not None:
        logger.info("using %d injected transcript words instead of WhisperX", len(_INJECTED_WORDS))
        return _words_to_tribe_df(_INJECTED_WORDS)

    language_codes = dict(english="en", french="fr", spanish="es", dutch="nl", chinese="zh")
    if language not in language_codes:
        raise ValueError(f"Language {language} not supported")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    with tempfile.TemporaryDirectory() as output_dir:
        cmd = [
            WHISPERX_BIN, str(wav_filename),
            "--model", WHISPER_DIR,
            "--language", language_codes[language],
            "--device", device,
            "--compute_type", compute_type,
            "--batch_size", "16",
            "--output_dir", output_dir,
            "--output_format", "json",
        ]
        if language == "english":
            cmd += ["--align_model", "WAV2VEC2_ASR_LARGE_LV60K_960H"]
        env = {k: v for k, v in os.environ.items() if k != "MPLBACKEND"}
        env["PYTHONUNBUFFERED"] = "1"
        t0 = time.time()
        lines = _run_logged(cmd, env, "whisperx")
        logger.info("whisperx done in %.1fs", time.time() - t0)
        if lines is None:
            raise RuntimeError("whisperx failed, see log")
        json_path = Path(output_dir) / f"{wav_filename.stem}.json"
        transcript = json.loads(json_path.read_text())

    words = []
    for i, segment in enumerate(transcript["segments"]):
        sentence = segment["text"].replace('"', "")
        for word in segment["words"]:
            if "start" not in word:
                continue
            words.append({
                "text": word["word"].replace('"', ""),
                "start": word["start"],
                "duration": word["end"] - word["start"],
                "sequence_id": i,
                "sentence": sentence,
            })
    return pd.DataFrame(words)


def _run_logged(cmd, env, tag):
    """Run a subprocess, logging each output line with the elapsed time. Returns the lines, or
    None on a non-zero exit."""
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    lines = []
    for line in proc.stdout:
        line = line.rstrip()
        if not line or "it/s]" in line or "s/it]" in line:
            continue
        lines.append(f"[{time.time() - t0:7.1f}s] {line}")
        logger.info("%s %s", tag, lines[-1][:300])
    proc.wait()
    return lines if proc.returncode == 0 else None


def _allow_local_hf_paths(paths):
    """neuralset validates every HuggingFace model_name against an offline whitelist (falling back
    to the Hub API), so local BDN mount paths are rejected. Load the whitelist, then add our paths."""
    from neuralset.extractors import base as nsb

    repos = nsb.HuggingFaceMixin._REPOS
    if not repos:
        fp = Path(nsb.__file__).with_name("data") / "huggingface-repos.txt"
        repos.extend(fp.read_text("utf8").splitlines())
    repos.extend(p for p in paths if p not in repos)


def _speed_up_video_model():
    """neuralset runs V-JEPA2 ViT-g in fp32 (about 7 s per 4 s clip on an L4). Run its forward
    pass under bf16 autocast and hand back fp32 hidden states, which is what the caller expects."""
    from neuralset.extractors import video as nsv

    orig = nsv._HFVideoModel.predict_hidden_states
    if getattr(orig, "_tribe_patched", False):
        return

    def predict_hidden_states(self, images, audio=None):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            out = orig(self, images, audio)
        return out.float()

    predict_hidden_states._tribe_patched = True
    nsv._HFVideoModel.predict_hidden_states = predict_hidden_states


@contextlib.contextmanager
def _masked_modalities(encoder: torch.nn.Module, masked: list[str]):
    """Temporarily hide `masked` modalities from the encoder.

    FmriEncoderModel.aggregate_features substitutes zeros for any modality in feature_dims that is
    absent from batch.data, so popping the keys for the duration of forward() is the ablation.
    """
    if not masked:
        yield
        return
    unknown = [m for m in masked if m not in encoder.feature_dims]
    if unknown:
        raise ValueError(f"Unknown modalities {unknown}; model has {list(encoder.feature_dims)}")
    orig_forward = encoder.forward

    def forward(batch, *args, **kwargs):
        saved = {m: batch.data.pop(m) for m in masked if m in batch.data}
        try:
            return orig_forward(batch, *args, **kwargs)
        finally:
            batch.data.update(saved)

    encoder.forward = forward
    try:
        yield
    finally:
        del encoder.forward  # restore the class method


class Model:
    def __init__(self, **kwargs):
        self._secrets = kwargs.get("secrets") or {}
        self._model = None

    def load(self):
        try:
            token = self._secrets["hf_access_token"]
        except Exception:  # secret not configured; everything is mounted anyway
            token = None
        if token:
            os.environ.setdefault("HF_TOKEN", token)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

        import tribev2.eventstransforms as et
        et.ExtractWordsFromAudio._get_transcript_from_audio = staticmethod(_transcript_from_audio)
        _allow_local_hf_paths([LLAMA_DIR, W2V_DIR, VJEPA2_DIR])
        _speed_up_video_model()
        from tribev2 import TribeModel

        config_update = {
            # local BDN mounts instead of Hub ids
            "data.text_feature.model_name": LLAMA_DIR,
            "data.audio_feature.model_name": W2V_DIR,
            "data.video_feature.image.model_name": VJEPA2_DIR,
            # "accelerate" = fp16 + device_map auto for Llama 3.2 3B (6.4 GB instead of 12.9 GB fp32),
            # which is what makes the whole stack fit on one 24 GiB L4
            "data.text_feature.device": "accelerate",
            "data.num_workers": 2,
        }
        t0 = time.time()
        self._model = TribeModel.from_pretrained(
            TRIBE_DIR, cache_folder=str(CACHE_DIR), config_update=config_update
        )
        logger.info("TRIBE checkpoint loaded in %.1fs", time.time() - t0)

        # Warm the text and audio extractors now so the first request doesn't pay for it.
        # (neuralset instantiates the V-JEPA2 video model per call; it cannot be preloaded.)
        t0 = time.time()
        self._model.data.text_feature.model
        self._model.data.audio_feature.model
        logger.info("Llama + w2v-bert loaded in %.1fs", time.time() - t0)
        if torch.cuda.is_available():
            logger.info("GPU memory allocated after load: %.1f GiB",
                        torch.cuda.memory_allocated() / 2**30)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _fetch(url: str, dest: Path):
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)

    def _materialize_input(self, req: dict, workdir: Path) -> dict:
        """Return kwargs for TribeModel.get_events_dataframe."""
        if req.get("text"):
            p = workdir / "input.txt"
            p.write_text(req["text"], encoding="utf-8")
            return {"text_path": str(p)}
        for kind in ("video", "audio"):
            url = req.get(f"{kind}_url")
            b64 = req.get(f"{kind}_base64")
            if not (url or b64):
                continue
            name = req.get("filename") or (url.split("?")[0].rsplit("/", 1)[-1] if url else "")
            suffix = Path(name).suffix.lower()
            if suffix not in SUFFIXES[kind]:
                suffix = ".mp4" if kind == "video" else ".wav"
            p = workdir / f"input{suffix}"
            if url:
                self._fetch(url, p)
            else:
                p.write_bytes(base64.b64decode(b64))
            return {f"{kind}_path": str(p)}
        raise ValueError("Provide one of: text, video_url, audio_url, video_base64, audio_base64")

    @staticmethod
    def _encode(preds: np.ndarray, fmt: str | None):
        if fmt == "json":
            return preds.astype(np.float32).tolist()
        buf = io.BytesIO()
        np.save(buf, preds.astype(np.float16))
        return base64.b64encode(buf.getvalue()).decode()

    # ------------------------------------------------------------------ predict
    def predict(self, model_input: dict):
        """Streams a whitespace heartbeat every few seconds while the pipeline runs (requests can
        take many minutes), then the result as a single JSON line. Pass {"stream": false} to get a
        plain JSON response instead (only for inputs you know finish quickly)."""
        if model_input.get("stream") is False:
            return self._run(model_input)
        return self._stream(model_input)

    def _stream(self, model_input: dict):
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(self._run, model_input)
            while True:
                try:
                    out = fut.result(timeout=5)
                    break
                except FutTimeout:
                    yield " "
                except Exception as e:  # surface errors in-band; the HTTP status is already 200
                    logger.exception("predict failed")
                    yield json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n"
                    return
        yield json.dumps(out) + "\n"

    def _run(self, model_input: dict) -> dict:
        op = model_input.get("op", "predict")
        if op == "ping":
            return {"ok": True, "cuda": torch.cuda.is_available(),
                    "modalities": list(self._model._model.feature_dims)}
        conditions = model_input.get("conditions") or ["full"]
        bad = [c for c in conditions if c not in CONDITIONS]
        if bad:
            raise ValueError(f"Unknown conditions {bad}; choose from {list(CONDITIONS)}")

        workdir = Path(tempfile.mkdtemp(prefix="tribe_req_"))
        roi_masks = None
        if model_input.get("roi_masks_b64"):
            packed = np.frombuffer(base64.b64decode(model_input["roi_masks_b64"]), dtype=np.uint8)
            n_rois = int(model_input.get("n_rois", 0))
            roi_masks = np.unpackbits(packed)[: n_rois * 20484].reshape(n_rois, 20484).astype(bool)
        rv = model_input.get("return_vertices", True)
        global _INJECTED_WORDS
        _INJECTED_WORDS = model_input.get("transcript_words")
        try:
            t0 = time.time()
            kwargs = self._materialize_input(model_input, workdir)
            events = self._model.get_events_dataframe(**kwargs)
            t_events = time.time() - t0
            words = []
            if "type" in events:
                w = events[events.type == "Word"]
                words = [{"text": str(r.text), "start": float(r.start), "duration": float(r.duration)}
                         for r in w.itertuples()]
            if op == "transcribe_only":
                return {"events_s": round(t_events, 1), "n_words": len(words), "words": words}

            out = {
                "tr_seconds": float(self._model.data.TR),
                "hemodynamic_offset_s": float(getattr(self._model.data.neuro, "offset", float("nan"))),
                "n_words": len(words),
                "words": words,
                "conditions": conditions,
                "predictions_npy_base64" if model_input.get("format") != "json" else "predictions": {},
                "timing": {"events_s": round(t_events, 1), "predict_s": {}},
            }
            key = "predictions" if model_input.get("format") == "json" else "predictions_npy_base64"
            encoder = self._model._model
            for cond in conditions:
                t1 = time.time()
                with _masked_modalities(encoder, CONDITIONS[cond]):
                    preds, segments = self._model.predict(events=events, verbose=False)
                out["timing"]["predict_s"][cond] = round(time.time() - t1, 1)
                if "shape" not in out:
                    out["shape"] = list(preds.shape)
                    out["segments"] = [
                        {"start": float(getattr(s, "offset", getattr(s, "start", 0.0))),
                         "duration": float(s.duration)}
                        for s in segments
                    ]
                elif list(preds.shape) != out["shape"]:
                    raise RuntimeError(f"{cond}: shape {preds.shape} != {out['shape']}")
                if roi_masks is not None:
                    out.setdefault("roi_means", {})[cond] = np.stack([preds[:, m].mean(1) for m in roi_masks], 1).astype(np.float32).tolist()
                if rv is True or (isinstance(rv, list) and cond in rv):
                    out[key][cond] = self._encode(preds, model_input.get("format"))
                logger.info("condition %s done: shape %s in %.1fs", cond, preds.shape,
                            out["timing"]["predict_s"][cond])
            out["timing"]["total_s"] = round(time.time() - t0, 1)
            return out
        finally:
            _INJECTED_WORDS = None
            shutil.rmtree(workdir, ignore_errors=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
