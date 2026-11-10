"""Prompt text and JSON schema for the VLM. Static parts first (cacheable prefix), per-window last.

One call per window. The reply is one compact JSON object:
  {"t": [t0, t1, ...],                 # integer seconds (window-relative absolute clip seconds)
   "roi": ["652...", ...],            # per timestep: a string of exactly 21 digits 0-9, ROI order fixed (ROI_IDS)
   "ann": ["03...", ...],             # per timestep: a string of exactly 30 digits 0-9 (ANN_KEYS order)
   (digit strings instead of integer arrays: fewer tokens and no length slips)
   "desc": ["...", ...]}               # per timestep: <= 15 words
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.rois import ROI_DEFS, ROI_IDS

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
SCALE_MAX = CFG["vlm"]["rating_scale_max"]

# 30 interpretable per-timestep annotations, all integers 0..9 (0 = absent / none, 9 = maximal)
ANN_KEYS: list[tuple[str, str]] = [
    ("faces", "number/prominence of visible human faces (0 none, 9 large close-up face)"),
    ("face_frontal", "a face looking toward the camera / viewer"),
    ("bodies", "visible human bodies or body parts (not just faces)"),
    ("hands_tools", "hands manipulating objects or tools"),
    ("body_motion", "amount of human body movement (dance, sport, walking)"),
    ("animals", "visible animals"),
    ("cartoon", "animated / cartoon (not live action)"),
    ("indoor", "indoor scene (0 outdoor, 9 clearly indoor)"),
    ("natural_scene", "natural landscape (water, sky, vegetation, snow)"),
    ("urban", "urban / built environment, buildings, streets"),
    ("scene_depth", "wide open scene layout with depth (0 flat/close-up, 9 vast vista)"),
    ("objects", "prominent inanimate objects / close-up objects"),
    ("text_on_screen", "readable written text on screen"),
    ("motion", "overall visual motion magnitude between consecutive frames"),
    ("camera_motion", "camera moving (pan, drone, travelling)"),
    ("scene_cut", "a shot change / cut occurred at this timestep"),
    ("speech", "someone is speaking (from the transcript and visible mouth movement)"),
    ("speaker_visible", "the speaking person is visible"),
    ("music", "music likely present (musicians, dance, credits, film score context)"),
    ("language_complexity", "complexity/abstractness of the spoken language at this time"),
    ("word_rate", "how many words are spoken around this second"),
    ("valence", "emotional valence (0 very negative, 5 neutral, 9 very positive)"),
    ("arousal", "emotional intensity / excitement"),
    ("social", "social interaction between people (or characters)"),
    ("gaze_contact", "characters looking at each other"),
    ("event_boundary", "a narrative event boundary / something new begins"),
    ("brightness", "image brightness"),
    ("saturation", "colour saturation (0 greyscale, 9 vivid)"),
    ("clutter", "visual clutter / number of distinct things in view"),
    ("food", "food or cooking visible"),
]
ANN_IDS = [k for k, _ in ANN_KEYS]


def roi_block() -> str:
    lines = [f"{i + 1}. {roi}: {desc}" for i, (roi, _, _, desc) in enumerate(ROI_DEFS)]  # id = word before the colon
    return "\n".join(lines)


def ann_block() -> str:
    return "\n".join(f"{i + 1}. {k}: {d}" for i, (k, d) in enumerate(ANN_KEYS))


SYSTEM_DIRECT = f"""You are an expert in human cognitive neuroscience and fMRI. You will see frames from a video clip (one frame every 2 seconds, each labelled with its time in seconds) and a time-aligned transcript of any speech. You cannot hear the audio; infer sound from the transcript and the visuals.

For EACH requested second (the frame times), estimate how strongly each of the following {len(ROI_DEFS)} cortical regions of a typical human viewer would be activated at that second, on an integer scale 0 (at or below baseline) to {SCALE_MAX} (maximal activation for this kind of stimulus). Rate each region independently from the stimulus content at that second (use the nearest frames and the words spoken around that second). Keep ratings varying over time when the content changes; do not give the same vector for every second unless the content is truly constant.

Regions (fixed order; answer with one digit per region, in exactly this order):
{roi_block()}

Also give, for every second, {len(ANN_KEYS)} content annotations as digits 0-{SCALE_MAX} in this fixed order:
{ann_block()}

And a description of the visual and spoken content at that second in at most 15 words.

Reply with ONLY a compact JSON object, no prose, no markdown, of the form
{{"s": [{{"t": <second>, "r": {{"<region id>": <0-{SCALE_MAX}>, ... all {len(ROI_DEFS)} regions ...}}, "a": {{"<annotation id>": <0-{SCALE_MAX}>, ... all {len(ANN_KEYS)} annotations ...}}, "d": "<description, at most 15 words>"}}, ...]}}
with exactly one entry per requested second, in order. Use the region ids and annotation ids exactly as written above (the word before the colon)."""

SYSTEM_DESCRIBE_THEN_RATE = SYSTEM_DIRECT.replace(
    "Reply with ONLY a compact JSON object, no prose, no markdown, of the form",
    "Work describe-then-rate: for each second first write the description d (what is visible, what is spoken, what is "
    "happening), then derive the annotations a and finally the region ratings r from that description. "
    "Reply with ONLY a compact JSON object, no prose, no markdown, of the form"
).replace('"r": {', '"d": "<description, at most 15 words>", "r": {', 1).replace(', "d": "<description, at most 15 words>"}, ...]}', '}, ...]}')

# the transcript-withheld ablation uses the same system prompt; the user turn simply says no transcript is available


def window_user_text(t_start: int, t_end: int, frame_times: list[float], words: list[dict] | None,
                     secs: list[int] | None = None) -> str:
    secs = list(range(t_start, t_end)) if secs is None else secs
    if words is None:
        tr = "Transcript: not available for this clip."
    elif len(words) == 0:
        tr = "Transcript: (no speech in this window)"
    else:
        tr = "Transcript (word @ start second): " + " ".join(f"{w['w']}@{w['s']:.1f}" for w in words)
    return (f"Clip window {t_start}-{t_end - 1} s. Frames follow, taken at t = "
            + ", ".join(f"{t:.0f}" for t in frame_times) + " s (in order). "
            + tr + f"\nRequested seconds: {secs}. Return exactly {len(secs)} entries per list.")


def schema(n_seconds: int) -> dict:
    rating = {"type": "integer", "minimum": 0, "maximum": SCALE_MAX}
    return {
        "type": "object", "required": ["s"],
        "properties": {"s": {"type": "array", "minItems": n_seconds, "maxItems": n_seconds, "items": {
            "type": "object", "required": ["t", "r", "a", "d"],
            "properties": {"t": {"type": "integer"},
                           "r": {"type": "object", "additionalProperties": rating},
                           "a": {"type": "object", "additionalProperties": rating},
                           "d": {"type": "string"}}}}},
    }


def to_arrays(entries: list[dict]) -> tuple[list[list[int]], list[list[int]], list[str], int]:
    """Keyed per-second objects -> (roi rows, ann rows, descs, n_missing_keys). A missing key is filled
    from the previous second (or 0 for the first second) and counted."""
    roi, ann, desc, missing = [], [], [], 0
    for e in entries:
        rr, aa = [], []
        for ids, src, dst in ((ROI_IDS, e["r"], rr), (ANN_IDS, e["a"], aa)):
            for k in ids:
                if k in src:
                    dst.append(int(src[k]))
                else:
                    missing += 1
                    prev = (roi if ids is ROI_IDS else ann)
                    dst.append(prev[-1][ids.index(k)] if prev else 0)
        roi.append(rr); ann.append(aa); desc.append(str(e["d"]))
    return roi, ann, desc, missing


if __name__ == "__main__":
    print(SYSTEM_DIRECT)
    print("\n--- chars:", len(SYSTEM_DIRECT))
    print(json.dumps(schema(15))[:300])



# ---------------------------------------------------------------------------------------------
# Protocol variants added after the adversarial reviews (the main-run prompts above are unchanged).
# ALT_DESCRIPTIONS: the four descriptions the neuroscience review flagged as inappropriate for
# naturalistic viewing ("low during demanding external stimulation", "rest", biological-motion pSTS over
# the speech-STS parcels, "speech articulation" in motor cortex), replaced by neutral ones.
ALT_DESCRIPTIONS = {
    "pSTS": "posterior superior temporal sulcus: speech and voice processing, audiovisual speech, social communication",
    "PCC_Prec": "posterior cingulate / precuneus / retrosplenial cortex: scene layout and spatial context, episodic and narrative processing during rich naturalistic scenes",
    "mPFC": "medial prefrontal cortex: social and emotional evaluation, thinking about other people's mental states",
    "Motor": "sensorimotor / premotor cortex: observed hand and body actions, tool use, movement of the people on screen",
}


def roi_block_with(descriptions: dict[str, str] | None) -> str:
    descriptions = descriptions or {}
    return "\n".join(f"{i + 1}. {roi}: {descriptions.get(roi, desc)}" for i, (roi, _, _, desc) in enumerate(ROI_DEFS))


def build_system(describe_then_rate: bool = True, descriptions: dict[str, str] | None = None, frame_step_s: int = 2) -> str:
    """Same wording as the main prompts, with optional alternative ROI descriptions and frame cadence."""
    base = SYSTEM_DESCRIBE_THEN_RATE if describe_then_rate else SYSTEM_DIRECT
    out = base.replace(roi_block(), roi_block_with(descriptions))
    if frame_step_s != 2:
        out = out.replace("(one frame every 2 seconds, each labelled with its time in seconds)",
                          f"(one frame every {frame_step_s} second{'s' if frame_step_s != 1 else ''}, each labelled with its time in seconds)")
    assert out != base or (descriptions is None and frame_step_s == 2)
    return out
