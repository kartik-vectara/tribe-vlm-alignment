# tribe-vlm-alignment

Does a vision–language model (GLM-5.3-Flash) reproduce what an fMRI encoding model (TRIBE v2, Meta FAIR)
computes? A small preregistered experiment, plus follow-up runs that test the protocol itself, with a LaTeX
write-up in `paper/main.pdf` ("Can a vision–language model simulate an in-silico brain? Modestly, and only
in sensory cortex").

- `PREREGISTRATION.md` — hypotheses and analysis plan, written before the main runs.
- `NOTES.md` — verified facts, every decision, incidents, deviations, costs.
- `configs/experiment.yaml` — all knobs and seeds.
- `deploy/truss_tribev2/` — the Baseten Truss for TRIBE v2 (conditions trimodal / audio-masked / video-only /
  text-only, optional injected transcript, server-side ROI means).
- `src/` — `stimuli.py`, `transcribe.py`, `tribe_client.py`, `vlm_client.py`, `vlm_run.py`,
  `prompts.py`, `rois.py`, `features.py`, `stats.py`, `analysis/e1..e4`, `analysis/e5_followup.py`
  (follow-ups: VLM variants, second VLM, repeated samples, TRIBE on 60 s excerpts, injected transcript), `figures.py`,
  `paper_numbers.py` (every number in the paper is a generated macro).
- `data/clips/` — the 27 standardized 30 s clips (CC BY / CC BY-SA / public domain; see
  `manifest.csv`), transcripts in `data/transcripts/`; `data/clips60/` — the same clips inside 60 s excerpts
  for the follow-up (`manifest60.csv`).
- `results/tribe/*.npz` — TRIBE v2 predictions (float16, both conditions); `results/tribe60/`, `results/tribe_lt/`
  — the 60 s-context and injected-transcript follow-up runs; `results/vlm/cache/` —
  every VLM response (keyed by request hash) so re-runs cost $0; `results/tables/`, `results/figures/`.
- `results/costs.csv` — every billable event (incl. a manually reconciled row for two failed TRIBE attempts).
- `results/features/*.npz` — committed feature matrices (low-level, CLIP, VLM outputs, description embeddings).

Network-fetched inputs that a clean machine needs only to *rebuild* inputs that are already committed:
Wikimedia Commons sources (`make stimuli`), `ffmpeg`/`ffprobe`, the faster-whisper `medium` weights (only if a
transcript is missing), the open_clip ViT-B/32 LAION-2B and all-MiniLM-L6-v2 weights from the Hugging Face hub
(only if a feature file is missing), and nilearn's fsaverage5 mesh (surface figure). `make analyze` and
`make paper` need none of the API keys. The VLM disk cache is keyed by the full request including the frame
JPEG bytes; the committed `results/vlm/runs/*.json` files are the data the analyses read, so do not delete them.

## Reproduce

```bash
make setup      # uv sync (Python 3.11, pinned lockfile)
make test       # unit tests (rois, stats, VLM schema, analysis invariants)
make all        # stimuli -> tribe -> vlm -> analyze -> paper   ($0 with the committed caches)
```

`make tribe` / `make vlm` only call the APIs for clips that are not cached. To re-deploy TRIBE v2
(`make deploy`) you need a Baseten account; set `BASETEN_API_KEY` or log in with the Baseten CLI.
The PDF is built with `tectonic`.

TRIBE v2 is CC BY-NC 4.0: this is non-commercial research.
