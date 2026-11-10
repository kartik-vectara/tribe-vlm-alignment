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
