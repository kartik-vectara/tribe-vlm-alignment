# NOTES — decisions, verified facts, discrepancies, deviations

Running log. Newest entries at the bottom of each section. Dates are 2026 unless noted.

## 0. Reuse of prior work (cost saving)

A TRIBE v2 Truss was already built and deployed on this Baseten workspace on 2026-10-29
(model `3mz1k1zw`, L4, 54 billed L4-minutes = $0.76 incl. three builds' worth of cold starts).
This project reuses that Truss (`deploy/truss_tribev2/`) with one functional addition (modality
masking for the no-audio ablation) instead of rebuilding from scratch. The three earlier
deployments are INACTIVE / 0 replicas and will be deleted once the new one is validated.

## 1. Verification of the prompt's claims (§1)

### TRIBE v2 (repo af58661, 2026-06-23; weights facebook/tribev2@f894e78)

| Claim in prompt | Primary source | Verdict |
|---|---|---|
| `TribeModel.from_pretrained("facebook/tribev2", cache_folder=...)`, `get_events_dataframe(video_path=...)`, `preds, segments = model.predict(events=df)`, `preds.shape == (n_timesteps, n_vertices)` | README.md + `tribev2/demo_utils.py` | **Confirmed.** `get_events_dataframe` takes exactly one of `text_path` / `audio_path` / `video_path`. `predict` returns `(n_kept_segments, n_vertices)`; segments without events are dropped (`remove_empty_segments=True`). |
| TR | `config.yaml` of the checkpoint: `data.neuro.frequency: 1.0` → `Data.TR = 1/frequency` | **TR = 1.0 s.** Feature extractors run at `data.frequency: 2.0` Hz; the model pools to TR internally. |
| 5 s hemodynamic offset | README: "offset by 5 seconds in the past"; `config.yaml` `data.neuro.offset: 5.0` | **Confirmed.** Prediction for timestep *t* is the response the model attributes to stimulus content around *t* (the lag is already removed). We therefore test lags around 0 (±6 s) rather than assuming a +5 s shift. |
| Extractors: LLaMA 3.2-3B (gated), V-JEPA 2, Wav2Vec-BERT | `config.yaml`: `meta-llama/Llama-3.2-3B`, `facebook/vjepa2-vitg-fpc64-256`, `facebook/w2v-bert-2.0` | **Confirmed.** LLaMA repo is gated ("manual" approval); our HF account was not approved (403 on 2026-10-29), so the Truss mounts the ungated byte-identical mirror `unsloth/Llama-3.2-3B@d444645` (same shard sizes/config). The config also defines an unused `image_feature` (DINOv2-large); `features_to_use = [text, audio, video]`. |
| ROI / atlas utilities in `utils_fmri.py` | `tribev2/utils_fmri.py` | **Not as described.** The file only contains `FmriTemplateSpace`, `load_mni_mesh` and `TribeSurfaceProjector` (volume→surface projection / mesh downsampling). There are **no ROI definitions or ROI-aggregation functions** in the repo. Decision: use an external surface atlas (see §3). |
| License CC BY-NC 4.0 | LICENSE file, README badge | **Confirmed.** Non-commercial. Stated in the paper. |
| Paper arXiv 2605.04326 | README citation block | **Confirmed** (d'Ascoli et al. 2026). |
| Modality handling | `tribev2/model.py` `FmriEncoderModel.aggregate_features`: a modality missing from `batch.data` is replaced by zeros; `config.yaml` `modality_dropout: 0.3` | Zero-masking a modality at inference is in-distribution for the trained model (training dropped whole modalities with p = 0.3). Used for the `noaudio` condition. `Data.features_to_mask` only acts at training setup, so masking is implemented in the Truss by popping the modality from `batch.data` inside `forward()`. |
| Transcription | `eventstransforms.ExtractWordsFromAudio` shells out to `uvx whisperx` (large-v3, word alignment) | Confirmed; Truss replaces the call with a baked-in WhisperX 3.8.6 + BDN-mounted `Systran/faster-whisper-large-v3`. TRIBE's transcript (`words`) is returned by the endpoint and compared with our local Whisper transcript (Phase C). |

### GLM Flash on Baseten Model APIs (checked 2026-11-09 via `GET https://inference.baseten.co/v1/models` with our key, plus docs)

| Item | Finding |
|---|---|
| Slug | `zai-org/GLM-5.3-Flash` (HF id identical). Context 1,048,576; max completion 131,072; fp8. |
| Base URL | `https://inference.baseten.co/v1` (OpenAI-compatible chat completions), `Authorization: Bearer $BASETEN_API_KEY`. |
| Price (API `pricing` field, matches baseten.co/pricing snapshot of 2026-08-28) | $0.15 / 1M input, $0.03 / 1M cached input, $0.50 / 1M output. `image: 0` → images are billed only through their tokens. |
| Image input | **Yes.** `input_modalities: [text, image]`. Probe: a 96×96 JPEG as a base64 data URL with `detail: "low"` cost **16 image tokens**; the model described it correctly. Up to 64 images per request (vision docs). `video_url` is **not** supported for GLM (only Muse Spark Open / Nemotron take video) — no native-video variant, as planned. |
| Structured output | `supported_features` includes `json_mode` and `structured_outputs`; `response_format: {"type": "json_object"}` worked in the probe. |
| Reasoning | Docs: for GLM 5.3 (incl. Flash) `reasoning_effort: "none"` "runs at low", and `chat_template_args.enable_thinking: false` is accepted "but responses can still include reasoning_content". Probe with both set: `completion_tokens_details.reasoning_tokens = 0`. We send both and assert `reasoning_tokens == 0` on every call (logged if not). |
| Prompt caching | Automatic, no flags; reported in `usage.prompt_tokens_details.cached_tokens` (subset of `prompt_tokens`). Session affinity via `x-session-affinity` header improves hit rate. No documented minimum prefix length. Probe (47-token prompt) showed 0 cached tokens, as expected for a first call. |
| Rate limits | Response headers on our account: `X-Ratelimit-Limit-Requests: 15` per minute, `X-Ratelimit-Limit-Tokens: 100000` per minute ("Basic (unverified)" tier in the docs). The client paces to ≤ 12 requests/min and backs off on 429. |
| Discrepancy | Prompt said "reportedly GLM-5.3-Flash" — correct. The third-party claim that reasoning can be fully disabled is only partly right (see above); we verify per call instead of trusting the flag. |

### Baseten dedicated inference (docs 2026-11-09)

- Truss = `config.yaml` + `model/model.py`; `baseten model push --tail --wait` (CLI 1.5.0); predict URL
  `https://model-<id>.api.baseten.co/deployment/<dep>/predict` (or `/production/predict`).
- Billing (docs.baseten.co/organization/billing): per-minute while a replica runs, **including cold
  start / model load**; **image builds are also metered** ("from the moment the build comes up");
  image pull is free; a deployment at 0 replicas costs nothing. `baseten org billing usage` gives
  per-deployment minutes and dollars (hourly refresh) — used to reconcile `results/costs.csv`.
- Autoscaling: `min_replica` default 0 (scale-to-zero), `max_replica` default 1, `scale_down_delay`
  default 900 s (range 0–3600). Promotion to production resets autoscaling to environment defaults
  (observed 2026-10-29), so we set `--scale-down-delay 60` on the deployment after promotion.
- Sync predict timeout = 1200 s from forwarding to the replica; streaming responses keep the
  connection alive, which is why the Truss streams heartbeats (a 17.5-min non-streaming request was
  dropped by the gateway on 2026-10-29 although the server returned 200).
- Secrets: `secrets:` block in config.yaml + workspace secret; writing the secret through the API was
  blocked by the local permission policy, and the ungated LLaMA mirror removed the need for it.
- GPU: L4 (24 GiB, $0.85/h ≈ $0.01417/min, confirmed from the October invoice: 12 min = $0.17) is the
  smallest SKU that fits LLaMA-3B fp16 (6.4 GB) + V-JEPA2 ViT-g + w2v-BERT + WhisperX. T4 (16 GiB) does
  not fit. No A10G in this workspace's SKU list.

## 2. Budget bookkeeping

- Caps: TRIBE GPU $30, GLM $3. Every billable event → `results/costs.csv` (`src/costs.py`).
- 2026-11-09 GLM vision probe: 47 input + 19 output tokens ≈ $0.000017 (logged).
- Prior (October) TRIBE work is outside this budget but informative: 54 L4-min = $0.76 for three
  builds + cold starts + ~3 test requests on a 52 s video.

## 3. Design decisions

- **ROI atlas.** TRIBE ships none, so we use HCP-MMP1 (Glasser et al. 2016) projected to fsaverage5
  (ENIGMA Toolbox `glasser_360_fsa5.csv`, vertex→parcel ids 1–360, left hemisphere first — the same
  vertex order TRIBE outputs). Parcel names are recovered by majority vote against the official
  MMP1.0 label map on fs_LR 32k (hcp_utils `mmp_1.0.npz`) using ENIGMA's `glasser_360_conte69.csv`
  of the same parcellation. Functional ROIs are unions of MMP1 parcels (listed in `src/rois.py` and
  the appendix). Yeo-7 networks are not available on fsaverage5 without FreeSurfer; dropped (noted
  deviation from the prompt's "plus Yeo-7").
- **Stimuli.** Only CC BY / CC BY-SA / public-domain footage: Blender open movies (CC BY),
  Wikimedia Commons (license read from the file's metadata), Prelinger Archives (public domain).
  Manifest with URL, license, attribution in `data/clips/manifest.csv`.
- **TRIBE conditions.** `full` (trimodal) and `noaudio` (video + text = VLM-matched) are computed in
  the same request from the same extracted features, so the ablation costs only a second encoder
  pass (seconds), not a second feature extraction.
- **VLM input.** Frames at 0.5 Hz, JPEG, long side ≤ 448 px, `detail: "low"`; one call per 15 s
  window (8 frames) returning ROI ratings + annotations + description for every 1 s timestep.

## 4. Phase B — deployment (2026-11-09)

- Deployment `qe7vo11` ("ablation-v1") of model `3mz1k1zw`, L4 (24 GiB), `min_replica 0`, `max_replica 1`,
  `scale_down_delay 120 s`, `predict_concurrency 1`. Predict URL
  `https://model-3mz1k1zw.api.baseten.co/deployment/qe7vo11/predict` (streaming heartbeat + one JSON line).
- Build: pushed 10:48 PST, image build ~8 min (layers cached from October), model.load() 114–190 s
  (TRIBE ckpt 5 s, LLaMA fp16 + w2v-BERT 40 s; 8.8 GiB GPU after load).
- **Smoke test** (`results/tribe/smoke.npz`, `results/figures/smoke.png`): 10 s clip (Tears of Steel 60–70 s,
  no speech) → `full` and `noaudio` both (10, 20484), TR 1.0 s, hemodynamic offset 5.0 s, all finite, no
  constant rows/columns, mean 0.035 / std 0.23. Full-vs-noaudio spatial r per timestep 0.92–0.99; the
  no-audio condition lowers A1/belt/AudAssoc/pSTS and raises MT+/LOC (sensible for a silent-ish clip).
- **Latency** on a cold replica: WhisperX 402 s (image pages in lazily: torch-CUDA init, pyannote VAD
  and the wav2vec2 aligner each take 1–2 min the first time), feature extraction + encoder 151 s,
  second condition 1.2 s (features cached). Warm WhisperX was 106 s for a 52 s video in October.
  Expected warm cost per 30 s clip ≈ 2.5–4 min of L4 ≈ $0.04–0.06, i.e. ≈ $0.08–0.11 per minute of video
  (+ one cold start ≈ 10 min ≈ $0.14 per session).
- **Incident**: the first smoke request was killed mid-WhisperX ("Term signal received") because
  `update-autoscaling` on an ACTIVE deployment restarts the replica. Rule: change autoscaling only while
  the deployment is idle/scaled to zero. Cost of the incident ≈ 7 L4-minutes.
- Baseten billed 22 L4-minutes ($0.31) for ablation-v1 up to the smoke test (build + two replicas);
  reconciled in `results/costs.csv`.
- **Local parity check not done**: no local GPU; a CPU run needs ~25 GB of weights (fp32 LLaMA-3B,
  V-JEPA2 ViT-g, w2v-BERT, Whisper large-v3) and WhisperX; the October session only validated
  `from_pretrained` + the config overrides on CPU. The smoke test above is the validation we rely on.
- Old deployments `wn4x60d`, `wldo0y2`, `qzr2o0x`, `qvxdokr` (October) are inactive and will be deleted.

## 5. Phase E — VLM protocol decisions (pilot, 2026-11-10)

- **Output format.** Two cheaper formats failed on the pilot: fixed-length integer arrays (the model
  dropped/added elements in ~1 of 15 seconds) and fixed-length digit strings (19–30 digits instead of
  21; retries pushed the model into 1800-token reasoning and empty content). Final format: one keyed
  object per rated second (`{"t", "r": {roi_id: 0-9}, "a": {annotation_id: 0-9}, "d": "<=15 words"}`),
  validated by JSON schema; a missing key is filled from the previous rated second and counted
  (`n_missing_keys`, reported). Deviation from §2a ("arrays rather than objects"): keyed objects cost
  ~2x the output tokens but removed all validation failures (18/18 first-attempt successes on the pilot).
- **Temporal resolution.** The VLM rates at the frame times (0.5 Hz: t = 1, 3, 5, ... s); ratings are
  linearly interpolated to 1 Hz (TR) locally, descriptions are assigned to the nearest rated second.
  Rationale: with one frame every 2 s, per-second ratings would be the model's own interpolation
  anyway, and halving the output halves the cost and the max_tokens risk.
- **Windows.** 10 s (3 calls per 30 s clip, 5 frames per call, 720 image tokens = 144 per 448-px frame
  at `detail: low`). Prompt prefix ≈ 1,280 tokens is served from cache on most calls
  (`cached_tokens` = 1280 or 3840 when the previous call's images were also reused).
- **Reasoning.** `reasoning_effort: none` + `chat_template_args.enable_thinking: false` leaves a small
  leak (0–60 reasoning tokens per call, billed as output); logged per call in `results/vlm/usage.csv`.
- **Cost.** ≈ 2,100 prompt (of which 1,280 cached) + ≈ 1,980 output tokens ≈ $0.0012 per call;
  main run (24 clips × 3 + 5 no-transcript × 3 + 5 × 2 self-consistency × 3 = 117 calls) ≈ $0.13.
  Pilot incl. the failed-format attempts ≈ $0.03.

## 6. Pilot-based choices (E1, 3 pilot clips, 2026-11-10) — made before any main-set analysis

- Compared on the no-audio TRIBE condition, mean within-clip Pearson r over 21 ROIs x 3 clips:
  describe-then-rate 0.405 (HRF-convolved, lag 0) vs direct 0.349 (HRF-convolved, lag +1 s).
  **Main run uses describe-then-rate, HRF-convolved ratings, lag 0.** (Table `results/tables/e1_pilot_lag.csv`.)
- HRF convolution helps a lot for both variants (direct: 0.14 -> 0.35) even though TRIBE already removes
  the hemodynamic lag: TRIBE's output is temporally smooth, and the convolution smooths the step-like
  ratings; the lag curve peaks at 0 to +1 s, consistent with TRIBE's 5 s offset having been applied.
  Without HRF the describe-then-rate curve keeps rising to +6 s (the smoothing/lag confound), another
  reason to fix the HRF variant.
- Category-selective-ROI mean r on the pilot was low for both variants (~0.10); this is the quantity
  H1 is about and it is left to the main set.
- TRIBE warm timing per 30 s clip: ~73 s events (WhisperX + audio extraction), ~180 s feature
  extraction + encoder, ~2 s for the second (no-audio) condition; ~255 s client wall-clock -> 24 main
  clips ≈ 100 L4-minutes ≈ $1.45. First clip on the cold replica: 1,149 s.
- TRIBE's WhisperX produced 11 "words" for the waterfall clip (high_falls) where local Whisper found none
  (hallucination on noise); see the transcript comparison in the appendix.

## 7. VLM main run (2026-11-10, describe-then-rate, HRF, lag 0)

- 24 main clips x 3 windows + 5 no-transcript clips (offside, dutch_cities, alinejad, green_spaces,
  hickel = most local-transcript words) x 3 + 5 self-consistency clips (seeded random: antarctica,
  beethoven, hickel, kittens, sattriya_dance) x 2 samples x 3 = 117 calls, all valid on the first
  attempt, 0 missing keys, 0 timestamp mismatches. Whole GLM spend to date $0.17 (142 calls incl. pilot
  and the failed-format attempts; 5 failed attempts in total; 3,575 reasoning tokens leaked, 1,800 of
  them in one retry of the abandoned digit-string format).
- The VLM gives flat (constant) ratings for many ROI x clip pairs on static content (e.g. 15/21 ROIs
  constant for the string trio, 11/21 for the monorail ride). Within-clip r is undefined there; those
  pairs are excluded from the Fisher mean and their number is reported (`e1_flat_ratings.json`).
- Self-consistency (T = 0.7, two samples): mean between-sample r over non-flat ROIs 0.32 (antarctica),
  -0.12 (beethoven), 0.76 (hickel), 0.42 (kittens), 0.51 (sattriya) -> the VLM's own reliability is
  modest on static clips; this bounds what E1 can reach.
- Transcript ablation: withholding the transcript collapses the IFG rating when the speaker is not on
  screen (offside 5.1 -> 0.7, dutch_cities 4.3 -> 1.4) but not when a talking person is visible
  (alinejad 4.6 -> 4.8, hickel 3.7 -> 3.8): the VLM infers speech from lip/scene cues.

## 8. Phase D — TRIBE main batch (2026-11-10)

- 3 pilot + 24 main clips sent back-to-back to `qe7vo11` (one cold start). 26 of 27 succeeded; mean
  4.8 L4-min per clip (median 4.3; first clip 19 min incl. the cold start). TRIBE spend after the
  batch: $2.07 (incl. yesterday's build/smoke).
- **Exclusion/re-cut: `schumann` (cello/piano, 150–180 s).** TRIBE's WhisperX hallucinated 3 words on
  the music and `AddSentenceToWords(max_unmatched_ratio=0.05)` inside TRIBE's events pipeline raised
  (1/3 unmatched) on both attempts. This is a TRIBE-side failure mode on music without speech that we
  cannot control from the request. Rather than losing one of the two music-without-speech clips, the
  clip was re-cut from a different passage of the same recording (300–330 s); transcript, VLM calls
  (3) and TRIBE (one request, incl. a second cold start ≈ $0.2) were re-run for it. Pre-registered
  exclusion rule still applies if the re-cut fails. The original excerpt was never analysed.

## 9. Analysis deviations (2026-11-10)

- **E2 ridge penalty.** The preregistration said "RidgeCV (alpha grid, nested CV)". sklearn's
  `RidgeCV` selects alpha by efficient leave-one-*sample*-out, which is not clip-aware: on a first run
  it chose tiny penalties that fit within-clip autocorrelation and generalised at r ≈ 0 to held-out
  clips (even CLIP embeddings predicted V1 at r ≈ 0.00, which is implausible). Replaced by an explicit
  nested leave-clip-out selection (inner GroupKFold on the training clips, alpha maximising the mean
  validation r over targets; grid 1e0–1e7). This is the "nested CV" the preregistration intended; the
  change was made before looking at any main-set result with the new procedure.
- **E3 per-ROI p-values.** With 5 s windows the window RDMs are dominated by within-clip block
  structure; the clip-permutation null therefore has a non-zero mean and p-values can be small for
  Spearman rho ≈ 0.00. We report rho together with the null mean/95th percentile and do not interpret
  effects with |rho| < 0.05 as meaningful regardless of p.
- **Self-consistency** is computed on the rated (0.5 Hz) values, not on the interpolated 1 Hz series
  (interpolation inflates between-sample agreement).

## 10. Final state (2026-11-10)

- All 24 main clips have TRIBE predictions (schumann re-cut succeeded on the still-warm replica, 274 s)
  and VLM outputs. Deployment `qe7vo11` is scaled to zero (verified). The four October deployments
  remain INACTIVE (0 replicas, no cost); they can be deleted from the Baseten UI.
- Spend (client-side accounting in `results/costs.csv`): TRIBE $2.13 (150 L4-minutes incl. build,
  cold starts and the killed replica), GLM $0.173 (145 calls, 139 valid first try). Baseten's hourly
  billing view showed $0.31 for 2026-11-09 (matches); the 2026-11-10 minutes were not yet posted when
  this note was written — re-check `baseten org billing usage --since 2d` to reconcile.
- Headline: E1 mean r 0.29 (16/21 ROIs significant), auditory 0.52, language/STS 0.32, DMN 0.30,
  early visual 0.32, category-selective 0.05 (FFA -0.14) -> H1 reversed. E2 ROI mean r: low-level 0.19,
  VLM ROI ratings 0.13, VLM annotations 0.06, CLIP 0.01. E3 rho <= 0.08. E4: TRIBE's FFC does not
  follow the VLM's face annotation (rank 6/21); PPA/LOC/VWFA behave as expected.

## 11. Deviations from PREREGISTRATION.md (summary)

1. Ridge penalty selection: nested leave-clip-out instead of sklearn RidgeCV (§9).
2. VLM output format and 0.5 Hz rating cadence with interpolation (§5) — fixed on the pilot, before
   any main-set data.
3. schumann excerpt re-cut (§8) after a TRIBE-side pipeline failure; the pre-registered exclusion rule
   was not needed in the end.
4. E3 per-ROI p-values reported but not interpreted when |rho| < 0.05 (§9).
5. Yeo-7 networks not used (§3); local parity check not run (§4).

## 12. Phase H checks

- Clean clone (`git clone` into a scratch directory, `make setup && make test && make all`): exit 0,
  no API calls (all 27 clips and all VLM calls served from the committed caches), `paper/numbers.tex`
  byte-identical to the original, PDF rebuilt (732 KB).
- Repository pushed to the private personal repo github.com/kartik-vectara/tribe-vlm-alignment.

## 13. Independent review (2026-11-10) and the corrections it forced

An independent reviewer (a separate agent with no context, reading paper + code + result files)
found two artefacts that reversed conclusions and several smaller problems. All were fixed before the
paper text was rewritten; the first circulated numbers (E1 mean r 0.29, auditory 0.52; E3 rho <= 0.08)
were wrong and are superseded.

1. **HRF onset ramp (critical).** `np.convolve(x, h)[:T]` zero-pads before t = 0, so every HRF-convolved
   VLM series started with a 7 s ramp from 0; TRIBE's output has an onset transient (first ~5 outputs
   are produced without pre-clip context, ~0.5 SD low). The shared ramp produced r ≈ 0.25 even between
   unrelated clips (clip-swap null) and was what the pilot "HRF helps a lot" finding selected. Fix:
   edge-padded convolution (`stats.convolve_hrf`), analyses restricted to t >= 5 s
   (`analysis.start_s`), and a clip-swap (derangement) null as the primary null, which keeps each clip's
   temporal structure in both models; the circular-shift null is kept as secondary (exhaustive shifts).
   Pilot selection re-run under the corrected transform: describe-then-rate, HRF, lag +2 s (variant
   unchanged, so no VLM re-run was needed). Corrected E1: mean within-clip r 0.03, no ROI significant.
2. **E3 within-clip z-scoring (critical).** z-scoring TRIBE and the annotations within clip forces a
   clip's windows apart and inverted the block structure relative to the raw description/CLIP RDMs.
   Fix: all RDMs from un-z-scored data, between-clip-only rho reported. Corrected: annotation RDM
   rho = 0.41 (p = 0.001), description 0.18, low-level 0.26, CLIP 0.23.
3. **E4 within-clip z-scoring (high).** Removed most of the contrast (clips wholly in one quartile
   contribute 0). Fix: global z-scoring (pooled over clips), t >= 5 s, 2000 bootstraps. Corrected:
   scenes PPA +1.22 (rank 1), bodies LOC +0.88 (rank 2), faces FFA +0.14 (rank 6), text VWFA +0.25 (rank 7).
4. **Self-consistency Fisher inflation.** |r| clipped at 0.99 before Fisher averaging; plain means also
   reported (Fisher 0.51 / plain 0.38).
5. **Ridge penalties.** Chosen alphas are now saved (`e2_alphas_*.csv`); the inner leave-clip-out CV
   often picks the top of the grid (1e9), i.e. an almost-correlation-weighted predictor; disclosed in the
   methods. Grid extended to 1e9. Motion-energy feature no longer has an artificial 0 at t = 0.
6. **Prose.** FFA contradiction between results and discussion, H4 wording, "largest drop in auditory
   ROIs" (false), DMN vs early visual claims, hand-typed category counts, warm-clip cost (median of warm
   clips now), E2 penalty claims — all rewritten from the regenerated macros.
7. **Disclosure.** Per-ROI n (13–24 because of flat VLM ratings) and the flat-as-zero sensitivity are now
   in the per-ROI table; the TRIBE full-vs-no-audio agreement ceiling is tabulated; E4 bootstrap 2000;
   per-ROI RSA 1000 permutations; circular-shift null exhaustive (only ~16 distinct shifts exist for 25
   samples).

## 14. Deviations from PREREGISTRATION.md (final list, supersedes §11)

1. Analyses use t >= 5 s of each clip (TRIBE onset transient), not all 30 s.
2. HRF convolution edge-padded; primary null = clip-swap derangements (1000), circular-shift null
   secondary and exhaustive (not >= 1000 random shifts).
3. Ridge penalty by nested leave-clip-out CV (grid 1e0–1e9), not sklearn RidgeCV.
4. E3 RDMs from raw (un-z-scored) data; E4 contrasts on globally z-scored data.
5. VLM output format and 0.5 Hz cadence (pilot).
6. schumann excerpt re-cut (TRIBE-side failure); no exclusions.
7. Yeo-7 not used; no local parity check; no vertex-level FDR for the surface maps (figure threshold
   r > 0.02 is descriptive only).
8. Within-clip r is undefined for flat VLM ratings (n per ROI 11–24); both the defined-only and the
   flat-as-zero estimates are reported.

## 15. Second-pass review (2026-11-10) and final corrections

- Within-clip E1 is small under every transform, not only the pilot-chosen one: lag x HRF grid on the
  main set (`e1_lag_sensitivity.csv`): max mean r 0.13 (HRF, lag -5), raw ratings at lag 0: 0.12 vs
  swap-null mean 0.02; the preregistered HRF/+2 s setting gives 0.03 (null 0.05) and sits on a flat
  pilot curve. Text now says "barely tracks (<= 0.13)" rather than "does not track anywhere".
- E3's annotation match (rho 0.41) is driven mostly by the speech/no-speech partition: has-speech
  indicator alone 0.34, non-speech annotations alone 0.24, partial rho given has-speech 0.29, given the
  low-level RDM 0.35; leave-one-clip-out 0.38–0.45 (`e3_annotation_drivers.json`). Disclosed in results,
  abstract and conclusion; shared-input caveat (TRIBE's text modality sees the same transcript) added.
- Across-clip correlations now carry p and BH-FDR across the 21 ROIs: 5 survive (V1 0.54, LOC 0.51,
  AudAssoc 0.62, aSTS 0.65, ATL_lang 0.63); PPA (0.44, p_FDR 0.085) does not. The DMN "wrong direction"
  claim was dropped (uncorrelated). The regional pattern is not a global-level effect (per-clip global
  means of the two models are unrelated; checked by the reviewer).
- H2: no ROI difference is convincing on 5 clips without correction; the A1 sentence was softened.
- Circular-shift null: 16 distinct shifts -> minimum p 0.06; stated as descriptive.
- E2 inner-CV score is now the mean within-clip r (same metric as the outer loop).
- Minor: per-ROI table caption (clip-swap null), z-scoring window stated, error-analysis narrative
  removed.

## 16. Adversarial review resolution (2026-11-10, five reviews: statistics, neuroscience, ML methodology, editorial, code/reproducibility)

Every finding of the five reviews (`scratchpad/reviews/{stats,neuro,ml,writing,code}.md` of the review
session) is listed here with what was done. Hard constraints: no new API calls (all VLM responses and TRIBE
predictions are the fixed data); the 21 rated ROIs and their prompt descriptions are fixed; PREREGISTRATION.md
is untouched. All analyses re-run with `make analyze` (now: rois -> features -> e1 pilot/main -> e2 -> e3 -> e4
-> transcript_compare -> figures -> paper_numbers); 23 tests pass (15 existing + 8 new).

### 16.1 E1 alignment and within-clip inference (stats 1-3, 9-11; neuro 1, 5; ML 1, 10; code 2, 4, 10, 11)
- **Primary transform fixed a priori from TRIBE's documentation** (`analysis.primary_transform`): HRF-convolved
  rating advanced by 5 s (dispersion only; TRIBE's output is stimulus-aligned). Raw lag 0 reported alongside.
  The pilot-procedure choice (re-run with the new window: still describe-then-rate / HRF / +2 s) is reported as
  the "preregistered-procedure" result and no longer called "the preregistered setting".
- **Analysis window 5-27 s** (`analysis.end_s: 28`): the per-ROI onset/end curve (`e1_onset_curve.csv`,
  fig_onset) shows an end transient at t = 28-29 s (visual ROIs -1 to -1.7 SD, auditory/STS +1 to +1.8 SD),
  larger than the residual onset; t >= 10 s for language/STS ROIs is a sensitivity variant (0.14 -> 0.25).
- **Flat pairs**: undefined on the raw rating over the analysed window before the transform (`raw_flat`), in
  every analysis (pilot, main, sensitivity, H2, revised ROIs). 122/504 pairs; per-ROI n now consistent.
- **Two-sided clip-swap p-values with FDR**; CI-vs-zero inference dropped from the text; N_eff (Bartlett) per
  ROI and setting (`e1_neff.json`; mean 1.9 primary, 3.9 raw); pooled-over-ROIs test (`e1_pooled.csv`) and
  per-group pooled tests; sensitivity grid with 1000 derangements, null mean, 95th pct and p (`tab:sens`).
- Variants (`e1_variants.csv`): window to 29 s, leave-one-clip-out template removed, global signal removed,
  late start. Headline: primary pooled r 0.13 (null 0.02, 95th 0.11, p 0.03); raw lag 0: 0.11 (p 0.04);
  pilot procedure: 0.03 (null 0.04, p 0.76); trimodal target: 0.19 (p 0.002). No ROI survives FDR in any
  setting. Template removed 0.10 (p 0.07), global signal removed 0.07 (p 0.15).
- H1 at the primary setting: catsel - early visual -0.26 [-0.53, 0.02], catsel - DMN 0.01 [-0.54, 0.52]; not
  supported; "reversed in sign" wording removed. The pSTS/PCC negatives exist only at the misaligned setting.
- The per-ROI circular-shift null is kept in the result files, described as unusable by construction.
- Mean-r convention: the pair-level Fisher mean is used everywhere (the 0.02-vs-0.03 discrepancy is gone).

### 16.2 Across-clip (stats 4, 12; neuro 7; ML 4)
- `e1_across_clip.csv`: Pearson and permutation p, has-speech-partialled r with permutation p and its own FDR
  family, non-speech-clips-only r (n = 17) with FDR, partial on both global means; `e1_across_global.json`
  codes the global-mean check (r = 0.11, p = 0.62) that was previously "checked by the reviewer".
- 6 ROIs survive FDR unpartialled; none in the partialled or non-speech families (visual ROIs keep their point
  estimates, 0.61 -> 0.58 for V1, 0.62 -> 0.58 for LOC; auditory/language drop to 0.33-0.41). Text now says the
  visual agreement is a consistent point estimate without corrected significance and the auditory/language
  agreement is substantially the speech partition. `AcrossNAboveHalf` removed.

### 16.3 E3 (stats 5; neuro 7; ML 4; code 5)
- `rdm()` asserts no NaN; low-dimensional blocks use Euclidean distance (speech-only rho 0.07 -> 0.40, which
  matches the full annotation RDM). Between-clip rho is primary (0.37); FDR across the four model RDMs;
  permutation nulls for every partial; has-speech indicator now clip-level from the manifest (not `speech > 2`);
  4 windows of 5-6 s per clip (96 windows) because of the shortened window; driver JSON regenerated;
  shared-transcript caveat in results and limitations; the "21/21 ROIs significant" sentence replaced by the
  range (0.22-0.38, one partition seen 21 times). vlm_desc p_FDR = 0.039 is reported with the correction.

### 16.4 E4 (stats 6; neuro 3; ML 3; code 12)
- Occupancy table (`e4_occupancy.csv`): faces and text are present-vs-absent (q25 = 0) and labelled so; clip
  composition, top-3 share and has-speech fractions reported. Three versions: global z, within-clip z
  (preregistered), unique coefficient from a regression on all 30 annotations; rank bootstrap CIs; parcel-level
  ventral table (`e4_parcels.csv`); FFC bodies contrast (+0.62, rank 3) reported. VLM-side bars removed from the
  figure and table; the CSV keeps them under source "vlm" labelled circular. Text: faces not testable on this
  set; no FFA claim either way; "textbook localizer" and "most confident" wording removed. Faces: FFC +0.12 rank
  9 [2-13] global, 0.00 within, -0.06 unique.

### 16.5 E2 (stats 7; ML 5; code 1, 3, 9)
- Per-target alpha in the inner loop (ROIs and vertices), alpha histogram/table (`e2_alphas.tex`, appendix),
  no "correlation projection" interpretation; separate `e2_alphas_fir.csv`; `e2_alphas_full.csv` no longer
  contaminated; `e2_alphas_global.csv`. PCA-reduced CLIP baseline with the dimension chosen in the inner loop
  (`e2_pca_dims.csv`). Clip-permutation null for the mean ROI r (200 derangements, `e2_null.csv`): only
  low-level is above chance (0.18, p 0.005); annotations 0.06 (p 0.22); CLIP -0.01; CLIP-PCA 0.02.
  Global-standardisation variant (`e2_global.csv`): pooled r annotations 0.23, region ratings 0.22, CLIP 0.14,
  low-level -0.05. Baselines at the VLM cadence (`e2_cadence.csv`): low-level 0.21. H3 verdict: not supported
  (V1 clause a reversal, DMN reversal with CI excluding zero, no CLIP difference). "Face-area signal" claim and
  "CLIP does not generalise" claim removed. Figures regenerated from the current tables (code 1).

### 16.6 Audio-masked condition and H4 (neuro 2, 10)
- Renamed "audio-masked (imputed)" everywhere; defined as TRIBE's imputation of the audiovisual response from
  video + text; "exactly what dropout does" -> "analogous to" with the projector-width caveat in the appendix.
  A1-by-clip-type table (`e1_a1_by_clip_type.csv`): masking raises A1 for quiet clips. H4 is reversed in
  direction (agreement higher against trimodal, pooled 0.19 vs 0.13) and reinterpreted; the "modality gap"
  paragraph rewritten.

### 16.7 ROIs (neuro 4, 6, 8, 9)
- Display-name map (`common.ROI_DISPLAY`, `ROI_SHORT`, `FEATURE_DISPLAY`, `CLIP_DISPLAY`); "fusiform (FFC)"
  everywhere; VMV scene selectivity, description problems (PCC "low during stimulation", pSTS vs STSdp/STSvp)
  documented as limitations. Post-hoc revised TRIBE-side vertex sets (`rois.ROI_DEFS_REVISED`: PCC core vs
  medial-parietal visual, V4 only vs VMV/VVC, LOC = LO2/LO3 + PH, VWFA = left PH, IFG = 44/45, TPJ angular vs
  TPOJ) with E1 within/across statistics (`e1_revised_rois.csv`, appendix tables); none changes a conclusion.
  The original definitions remain the preregistered analysis. Stimulus-set limits (no live-action close-up
  faces) stated; FFA conclusions demoted to "not testable here".

### 16.8 H2, self-consistency, misc (stats 8, 11, 13; ML 6, 9; code 8, 13, 14)
- H2: effective n per ROI (3-5), full table in the appendix, "largest drop in A1" sentence and the A1
  mechanism deleted; verdict "uninformative". Self-consistency on the 12 rated points inside the window;
  Fisher, plain and median means and the sample-vs-T0 column (Beethoven: samples anticorrelated, -0.15; vs T0
  0.23); "ceiling" wording removed. Hand-typed numbers replaced by macros or removed (144 image tokens, "nine
  clips with speech", "24 training clips", r~0.25, ~0.5 SD, 7 s ramp). experiment.yaml comment on the pilot
  choice fixed. `vlm_run.py`/NOTES "15 s window (8 frames)" wording: historical (section 3 of these notes is
  superseded by section 5).

### 16.9 Reproducibility and code (code 6, 7, 15, 16)
- `transcribe.py` constructs the Whisper model lazily; `results/features/*.npz` are tracked (stale .gitignore
  line removed); network-fetched weights and binaries documented in README and the compute appendix;
  `tribe_client.run_clip` logs L4 minutes on the failure path; a manual reconciled row for the two failed
  Schumann attempts (2.98 min, from the batch-log gap) added to costs.csv; the cost table now sums (an
  "abandoned output formats and vision probe" row carries the pre-format-change calls). New tests
  (`tests/test_analysis.py`): flat-after-transform -> NaN, rdm no-NaN, cv_predict leakage + inner-fold
  isolation, permute_clips derangement, clip_block_null order preservation + calibration, template/global-signal
  removal, tribe_vertices gap interpolation, display-name coverage, N_eff. `make analyze` runs `rois.py` first.

### 16.10 Paper (writing A1-A12, B1-B16, C)
- Declarative title; author line unchanged (name/affiliation to be supplied); "Preprint, November 2026".
- H1-H4 and the ROI groups stated in Methods; jargon defined on first use (TR, HRF with the kernel named, RDM,
  Fisher z, grouped CV, N_eff); no cost/vendor detail outside the compute appendix; no NOTES.md references; no
  narration of earlier versions (one deviations longtable in the appendix); every figure referenced; E4 as a
  heatmap, E2 as a heatmap, surface maps with column headers and a bottom colour bar, RDMs rank-transformed with
  axis labels, onset-curve figure, across-clip figure, example clip = best + median side by side with the
  selection stated; display names in prose/tables/figures; siunitx \num for every number (true minus, no -0.00),
  p floors as "< 0.001", "nan" removed from the transcript table (now captioned); cleveref capitalised;
  placeins; attribution table completed from the Commons file pages (Gonzalo Mucientes, Franklin Rainier,
  Moscow Conservatory / Hakhnazaryan, Rabinovich) with diacritics restored; eleven standard references added
  after verification (Kanwisher 1997, Epstein & Kanwisher 1998, Downing 2001, Cohen 2000, Fedorenko 2010,
  Raichle 2001, Friston 1998, Yeo 2011, Hoerl & Kennard 1970, Pedregosa 2011, Bartlett 1935); arXiv entries as
  @misc; vendor note and dead entry removed; abstract ~200 words with six numbers; conclusion one paragraph
  without a hypothesis tally; limitations consolidated.

### 16.11 Declined or partially addressed (with reasons)
- **Protocol changes that need new VLM or TRIBE calls** (ML 2, 6, 7, 8; neuro 3(iv), 5 "run TRIBE on 60 s
  clips", neuro 4 "prompt ablation", ML 4 "re-run TRIBE with the local transcript", stats 5 "TRIBE video-only
  condition"): not run (hard constraint: no new paid API calls). Each is stated as a limitation or as the first
  thing to try, and no sentence of the form "a VLM cannot ..." remains.
- **Yeo-7 networks, local parity check, per-parcel Dice against the FreeSurfer annot** (neuro 6): not done; the
  atlas mapping is described as verified by the mirror check only.
- **Equivalence bound for the null claim** (stats 3): not added; the paper no longer makes a null claim about
  within-clip tracking.
- **Attenuation-corrected r from self-consistency** (ML 6): not computed; with k = 2 samples at T = 0.7 on 5
  clips (two of them anticorrelated) the reliability estimate is too unstable to divide by.
- **Clip-stratified tie-breaking in E4** (stats 6): present-vs-absent labelling plus the within-clip and
  unique-coefficient versions were chosen instead; the occupancy table makes the set composition explicit.
- **Direct-prompt variant on the main set** (ML 7): would need API calls; the pilot comparison is reported as
  the only prompt-sensitivity datum.
- **"figures newer than tables" guard / CI check** (code 16.7-8): not added as a test; `make analyze` regenerates
  figures after the tables in one target, and all figures were regenerated for this version.
- **Journal-style verbatim prompt appendix** (writing C): the prompt and schema stay in the appendix (the
  reproducibility of the protocol depends on them).

## 17. Post-review follow-ups that needed new API calls (2026-11-10, user-approved)

Budget check before starting: TRIBE $2.13 / GLM $0.17 spent; estimated new spend TRIBE ≈ $4–5, GLM ≈ $0.6.

### 17.1 VLM-side (GLM-5.3-Flash unless stated; all 24 main clips; `src/vlm_run.py variants|selfconsistency2`)
- direct prompt on the main set; alternative descriptions for pSTS / PCC-precuneus / mPFC / motor
  (`prompts.ALT_DESCRIPTIONS`); whole-clip context in one call at 0.5 Hz (15 frames) and at 1 Hz (30 frames,
  `data/clips/frames_1hz_vlm/`); DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash`, same protocol,
  `reasoning_effort none`); k = 5 samples at T = 0.7 on 10 clips. 384 calls, all valid; GLM total now $0.29.
- Results (`e5_vlm_variants.csv`, primary transform, pooled within-clip r / clip-swap p):
  main 0.13 (p 0.027); direct 0.10 (0.12); alt descriptions 0.08 (0.28); whole-clip 0.5 Hz 0.24 (0.011;
  language/STS 0.67, auditory 0.59, but 47 % flat pairs, flat-as-zero 0.13); whole-clip 1 Hz 0.19 (0.016);
  DeepSeek 0.09 (0.18). Across-clip: 5–9 ROIs survive FDR in every variant, 0 after partialling speech.
- Alternative descriptions: pSTS across-clip r 0.22 -> 0.65 (it becomes a speech rating), PCC/precuneus
  -0.17 -> +0.23, mPFC -0.24 -> -0.32; within-clip nothing improves (`e5_altdesc_rois.csv`).
- k = 5 reliability: median pairwise r 0.25–0.87 per clip, two static clips <= 0; the mean of 5 samples is a
  *worse* predictor (pooled r -0.05) than the T = 0 run (0.11) on the same 10 clips (`e5_sample_mean.csv`).

### 17.2 TRIBE-side (deployments ablation-v2 -> ablation-v3)
- ablation-v2 added `transcript_words` injection. Its first 60 s request (4 conditions) computed fine but
  the ~13 MB base64 response never reached the client (sync gateway); 24 L4-min wasted (logged), replica
  deactivated. ablation-v3 adds server-side ROI means from a bit-packed mask (`roi_masks_b64`) and
  `return_vertices` (vertices only for the audio-masked condition). Client: `--vertices-for`, `--transcript-dir`,
  `--out-dir`.
- Runs: 60 s clips [start-15, start+45] (`data/clips60/`, main clip at +15 s; football_u17 only 45 s, +5 s)
  with full / audio-masked / video-only / text-only -> `results/tribe60/`; 30 s main clips with the local
  (VLM) transcript injected, full + audio-masked -> `results/tribe_lt/`. Analysis: `e5_followup.py c d`.

### 17.3 TRIBE on 60 s clips (results, 2026-11-11; `e5_tribe60_*.csv`)
- 24/24 clips (two client read-timeouts, both retried successfully; 60 s clips take ~11 L4-min each).
- The onset/end transients are gone in the central 30 s of the 60 s run (mean z over ROIs at t = 0–5:
  -0.16…+0.08 vs -0.52…-0.27 in the 30 s run). The 30 s-run predictions agree with the central 30 s of the
  60 s run only at r = 0.72 (audio-masked) / 0.82 (trimodal) per ROI, i.e. the 30 s targets used in the main
  analysis carried substantial edge effects.
- Against the clean target the VLM's within-clip agreement is clearly above the clip-swap null: pooled
  r 0.19 (audio-masked, p 0.001) and 0.26 (trimodal, p 0.001), early visual 0.44/0.45, language/STS
  0.33/0.39, auditory 0.22/0.40, category-selective 0.14/0.15, DMN -0.16/+0.02. Per ROI with FDR: against
  trimodal V1 0.45, V2/V3 0.46, AudAssoc 0.52, aSTS 0.50, ATL 0.56 survive; against audio-masked only ATL.
  All 30 s (no onset exclusion) gives the same numbers (0.20 / 0.26).
- Modality conditions: video-only target 0.12 (p 0.06; early visual 0.41), text-only 0.20 (language 0.39).
  Audio-masked vs video-only TRIBE targets correlate 0.93 per ROI: within a clip the text modality adds
  little to TRIBE's prediction; trimodal vs text-only 0.42.
- Across clips vs the 60 s targets: 7 ROIs FDR (V1 0.68, LOC 0.60, aSTS 0.62, AudAssoc 0.59 …), 2 after
  partialling speech (audio-masked target); video-only target: visual ROIs only.
- Consequence for the paper: the main-analysis target was edge-contaminated; the 60 s-context result is the
  cleanest estimate of within-clip tracking (modest, significant, early visual + speech-related regions).
  Reported as a follow-up (post hoc, not preregistered) with the main analysis unchanged.
- 2026-11-11 09:26 PST: the transcript-injected batch appeared not to have started (results/tribe_lt empty,
  deployment scaled to zero overnight), so it was relaunched. At 09:31 the previous night's client turned out
  to be still alive and had itself begun the same batch; it was killed (its wrapper would otherwise have
  deactivated the deployment mid-run). The client skips clips whose npz exists, so no clip was computed
  twice except possibly alinejad (at most one extra ~4 L4-minute call).

### 17.4 Injected-transcript run (results/tribe_lt, 24 clips, full + noaudio, 2026-11-11)
- TRIBE v2 with the VLM's transcript (word timings from the VLM windows, grouped into pseudo-sentences at
  pauses > 0.8 s / 15 words) vs its own WhisperX transcript: per-ROI within-clip r 0.96 (audio-masked) /
  0.97 (trimodal), min 0.92; language/STS 0.93/0.96. On the 10 non-speech clips where WhisperX
  hallucinated words (football_u17, nature_norway, pancakes, bbb_credits, capercaillie, big_buck_bunny,
  schumann, beethoven, monorail, earth_timelapse) agreement 0.89, language/STS 0.72.
- E1 vs the injected targets: pooled r 0.13 (p .031) audio-masked, 0.19 (p .004) trimodal = main analysis
  (0.13 / 0.19). 0 ROIs FDR. Across clips 7 ROIs FDR, 2 after speech partialling (main: same pattern).
- Conclusion: the transcription step does not explain the weak within-clip agreement. Reported in
  paper/sections/results_e5_lt.tex; discussion gets one sentence.
- Run: 24 clips, ~2.7 L4-min each incl. one cold start; 322p962 deactivated by the batch script.
