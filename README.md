# tribe-vlm-alignment

Can a vision–language model (GLM-5.3-Flash, Baseten Model APIs) simulate an fMRI encoding model
(TRIBE v2, Meta FAIR, on a dedicated Baseten L4)? A small preregistered experiment with a LaTeX
write-up in `paper/main.pdf`.

- `PREREGISTRATION.md` — hypotheses and analysis plan, written before the main runs.
- `NOTES.md` — verified facts, every decision, incidents, deviations, costs.
- `configs/experiment.yaml` — all knobs and seeds.
- `deploy/truss_tribev2/` — the Baseten Truss for TRIBE v2 (trimodal + no-audio conditions).
- `src/` — `stimuli.py`, `transcribe.py`, `tribe_client.py`, `vlm_client.py`, `vlm_run.py`,
  `prompts.py`, `rois.py`, `features.py`, `stats.py`, `analysis/e1..e4`, `figures.py`,
  `paper_numbers.py` (every number in the paper is a generated macro).
- `data/clips/` — the 27 standardized 30 s clips (CC BY / CC BY-SA / public domain; see
  `manifest.csv`), transcripts in `data/transcripts/`.
- `results/tribe/*.npz` — TRIBE v2 predictions (float16, both conditions); `results/vlm/cache/` —
  every VLM response (keyed by request hash) so re-runs cost $0; `results/tables/`, `results/figures/`.
- `results/costs.csv` — every billable event.

## Reproduce

```bash
make setup      # uv sync (Python 3.11, pinned lockfile)
make test       # unit tests (rois, stats, VLM schema)
make all        # stimuli -> tribe -> vlm -> analyze -> paper   ($0 with the committed caches)
```

`make tribe` / `make vlm` only call the APIs for clips that are not cached. To re-deploy TRIBE v2
(`make deploy`) you need a Baseten account; set `BASETEN_API_KEY` or log in with the Baseten CLI.
The PDF is built with `tectonic`.

TRIBE v2 is CC BY-NC 4.0: this is non-commercial research.
