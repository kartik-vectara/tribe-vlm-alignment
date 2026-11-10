# Preregistration — "Can a vision-language model simulate an in-silico brain?"

Written 2026-11-09, **before** any main-set TRIBE or VLM run (pilot data only; see NOTES.md for the
pilot-based choices). Deviations after this point are logged in NOTES.md with reasons.

## Models
- **Reference ("in-silico brain")**: TRIBE v2 (facebook/tribev2, checkpoint f894e78), run on a
  Baseten L4 deployment. Output: predicted fMRI for the average subject, fsaverage5 (20,484 vertices),
  TR = 1 s, hemodynamic lag already removed by the model (5 s). Two conditions per clip:
  `full` (video + audio + text) and `noaudio` (video + text; the VLM-matched condition).
- **Simulator**: GLM-5.3-Flash (`zai-org/GLM-5.3-Flash`) on Baseten Model APIs, reasoning off,
  temperature 0, JSON mode. Input per 15 s window: 0.5 Hz frames (JPEG, long side 448 px, low
  detail) with timestamps + the time-aligned transcript (local Whisper). The VLM never sees audio or
  any TRIBE output.

## Stimuli
- 3 pilot clips (tears_of_steel, high_falls, pasta) + 24 main clips, 30 s each, openly licensed,
  stratified over faces/dialogue, bodies/dance/sports, places/architecture, objects/close-ups,
  on-screen text, animals, music-without-speech, narration, silent, fast vs slow motion.
- Pilot clips are used only for (a) choosing the prompt variant (direct vs describe-then-rate),
  (b) choosing the lag / HRF option for E1, (c) the token-cost estimate. They are excluded from all
  main analyses.

## ROIs
21 ROIs defined as unions of HCP-MMP1 parcels on fsaverage5 (`src/rois.py`, appendix table):
V1, V2V3, V4_VO, MT_plus, FFA, PPA, LOC, VWFA (L), A1, AudBelt, AudAssoc, pSTS, aSTS, IFG_lang (L),
ATL_lang (L), TPJ, PCC_Prec, mPFC, DAN_IPS, Motor, DorsalVis. ROI time courses = vertex mean,
z-scored within clip. Groups used in hypotheses:
- *category-selective visual*: FFA, PPA, LOC, VWFA
- *early visual*: V1, V2V3
- *auditory*: A1, AudBelt, AudAssoc
- *language/STS*: IFG_lang, ATL_lang, pSTS, aSTS
- *DMN*: PCC_Prec, mPFC

## Hypotheses (confirmatory unless marked exploratory)
- **H1** (E1): zero-shot VLM ROI ratings correlate positively with TRIBE (`noaudio` condition) in
  category-selective visual ROIs, and the mean r over that group exceeds the mean r over early
  visual ROIs and over DMN ROIs. Test: Fisher-z mean of within-clip Pearson r across the 24 clips;
  group contrast by paired bootstrap over clips (95% CI of the difference excludes 0).
- **H2** (exploratory, 5 clips): in language/STS ROIs, E1 agreement drops when the transcript is
  withheld from the VLM (paired difference over the 5 speech clips with the most words; report the
  CI, no significance claim).
- **H3** (E2): ridge regression from VLM structured annotations predicts TRIBE ROI time courses
  better than low-level features in category-selective, language/STS and DMN ROIs, but not in V1;
  and worse than the CLIP image-embedding baseline on average over all ROIs. Metric: leave-clip-out
  cross-validated Pearson r (GroupKFold, 5 folds), paired bootstrap over clips.
- **H4** (E1 and E2): agreement is lower against `full` than against `noaudio` TRIBE, with the
  largest drop in auditory ROIs. Test: paired difference of r (noaudio − full) per ROI, bootstrap CI.

## Analyses and statistics
- **E1 zero-shot**: per ROI and clip, Pearson and Spearman r between the VLM rating time course (1 Hz,
  linearly interpolated from the window output) and the TRIBE ROI time course. Lag ∈ {−6..+6} s and
  HRF-convolved variant: chosen on the pilot by maximal mean r, then fixed. Also across-clip r of clip
  means (24 points per ROI) and per-timestep spatial r over the 21-ROI profile.
- **E2 learned mapping**: RidgeCV (alphas 1e-1..1e5, inner CV) with GroupKFold by clip (5 folds);
  targets = 21 ROI time courses and all 20,484 vertices. Feature sets: (a) VLM annotations (~30 dims),
  (b) VLM description embeddings (MiniLM-L6, 384 dims), (c) VLM zero-shot ROI ratings (21 dims),
  (d) low-level: luminance, RMS contrast, frame-difference motion energy, audio RMS envelope, word
  rate (5 dims), (e) CLIP ViT-B/32 image embedding per frame (512 dims), (f) concatenations
  (a+b, a+b+c, a+d). Variant: FIR delays 0–4 TRs. Metric: CV r per target.
- **E3 RSA**: 5 s windows; RDMs (1 − Pearson) from TRIBE whole-cortex patterns, from VLM description
  embeddings and from VLM annotations; Spearman correlation between RDMs; null by shuffling window
  labels within clip-level blocks (clips permuted as units), 1000 permutations. Also per ROI.
- **E4 in-silico localizer** (sanity check): contrast TRIBE ROI responses for the top vs bottom
  quartile of timesteps by VLM face / scene / body / text annotation; expect FFA > others for faces,
  PPA for scenes, LOC for bodies, VWFA for text. Report the same contrasts computed from VLM ROI ratings.
- **Nulls / ceilings**: circular time-shift permutation within clip (≥1000, min shift 5 s) for E1;
  clip-label shuffles for E3; VLM self-consistency (k = 2, T = 0.7, 5 clips) as a reliability bound;
  TRIBE full-vs-noaudio agreement per ROI as the audio-dependence ceiling.
- **Inference**: 95% bootstrap CIs over clips (2000 resamples, Fisher-z aggregation);
  Benjamini–Hochberg FDR (q = 0.05) across the 21 ROIs (and across vertices for maps).
- **Exclusions**: a clip is excluded from an analysis only if TRIBE returned < 25 timesteps or the
  VLM failed validation twice for ≥ 1 window of that clip (the window is dropped; the clip is dropped
  if > 1 window is missing). Any exclusion is listed in NOTES.md and the paper.
- **Seeds**: all in `configs/experiment.yaml` (`seed: 20261109`).

## What we will report regardless of outcome
All four hypotheses with effect sizes and CIs; the per-ROI table; the best/worst 5 ROIs and clips;
the full cost table (GPU-minutes, tokens, dollars, cost per minute of video for each model).
