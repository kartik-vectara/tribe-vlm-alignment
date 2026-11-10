"""All paper figures -> paper/figures/*.pdf (vector) and results/figures/*.png (preview).
Colour-blind-safe categorical palette (Okabe-Ito), one-hue sequential and two-hue diverging maps with a grey
midpoint. Every number plotted is read from results/; display names come from src/analysis/common.py."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import common as C  # noqa: E402
from src.analysis.e1_zero_shot import GROUPS, transform  # noqa: E402
from src.rois import ROI_IDS  # noqa: E402

OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
      "red": "#D55E00", "pink": "#CC79A7", "black": "#000000", "grey": "#999999"}
GROUP_COLOR = {"early_visual": OI["blue"], "category_selective": OI["orange"], "auditory": OI["green"],
               "language_sts": OI["pink"], "dmn": OI["red"]}
GROUP_ORDER = ["early_visual", "category_selective", "auditory", "language_sts", "dmn"]
DIVERGING = LinearSegmentedColormap.from_list("bluegreyorange", [OI["blue"], "#f0f0f0", OI["red"]])
PAPER_FIGS = C.ROOT / "paper" / "figures"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
A = C.CFG["analysis"]


def roi_color(roi):
    for g, members in GROUPS.items():
        if roi in members:
            return GROUP_COLOR[g]
    return OI["grey"]


def short(roi):
    return C.ROI_SHORT.get(roi, roi)


def save(fig, name):
    PAPER_FIGS.mkdir(parents=True, exist_ok=True); C.FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(C.FIGS / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def read(name):
    return list(csv.DictReader((C.TABLES / f"{name}.csv").open()))


def group_legend(ax, extra=None, **kw):
    handles = [Patch(color=GROUP_COLOR[g], label=C.GROUP_DISPLAY[g]) for g in GROUP_ORDER] + [Patch(color=OI["grey"], label="other")]
    if extra:
        handles += extra
    ax.legend(handles=handles, frameon=False, **kw)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 2.3)); ax.axis("off")
    boxes = [(0.02, 0.55, "24 main + 3 pilot clips\n30 s, 640 px, 25 fps,\nmono 16 kHz audio", OI["grey"]),
             (0.25, 0.78, "TRIBE v2 (encoding model)\nvideo + audio + text\n-> fsaverage5, 1 Hz\ntrimodal / audio-masked", OI["blue"]),
             (0.25, 0.22, "GLM-5.3-Flash (VLM)\n0.5 Hz frames + transcript\n-> per-window JSON:\n21 region ratings, 30 annotations,\ndescription", OI["orange"]),
             (0.60, 0.78, "21 ROI time courses\n(HCP-MMP1 unions),\nseconds 5-27", OI["blue"]),
             (0.60, 0.22, "feature matrices:\nVLM outputs, low-level, CLIP", OI["orange"]),
             (0.84, 0.5, "E1 zero-shot r\nE2 ridge, leave-clip-out\nE3 RSA\nE4 localizer", OI["green"])]
    for x, y, text, colr in boxes:
        ax.text(x, y, text, ha="left", va="center", fontsize=7, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=colr, lw=1.5), transform=ax.transAxes)
    for (x0, y0, x1, y1) in [(0.19, 0.6, 0.245, 0.75), (0.19, 0.5, 0.245, 0.3), (0.5, 0.78, 0.595, 0.78), (0.53, 0.22, 0.595, 0.22), (0.78, 0.74, 0.835, 0.58), (0.76, 0.26, 0.835, 0.42)]:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="0.3"))
    save(fig, "fig_pipeline")


def fig_onset():
    rows = read("e1_onset_curve")
    t = np.array([int(r["t"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, src, title in zip(axes, ("tribe", "vlm"), ("TRIBE v2 (audio-masked)", "VLM ratings (raw)")):
        for roi in ROI_IDS:
            y = np.array([float(r[f"{src}_{roi}"]) for r in rows])
            ax.plot(t, y, color=roi_color(roi), lw=0.8, alpha=0.8)
        ax.plot(t, [float(r[f"{src}_mean_all_rois"]) for r in rows], color="k", lw=1.6, label="mean over ROIs")
        ax.axvspan(-0.5, A["start_s"] - 0.5, color="0.9", zorder=0); ax.axvspan(A["end_s"] - 0.5, 29.5, color="0.9", zorder=0)
        ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("time in clip (s)"); ax.set_title(title, fontsize=8)
        ax.set_xlim(-0.5, 29.5)
    axes[0].set_ylabel("mean z (within clip, over 30 s)\naveraged over 24 clips")
    group_legend(axes[1], extra=[plt.Line2D([], [], color="k", lw=1.6, label="mean over ROIs"), Patch(color="0.9", label="excluded seconds")], ncol=2, loc="lower left")
    save(fig, "fig_onset")


def fig_example_clip():
    bw = json.loads((C.TABLES / "e1_best_worst.json").read_text())
    hrf, lag = bool(A["primary_transform"]["hrf"]), int(A["primary_transform"]["lag_s"])
    rois_show = ["V1", "MT_plus", "A1", "AudAssoc", "FFA", "PPA"]
    idx = [ROI_IDS.index(r) for r in rois_show]
    ranked = sorted(bw["per_clip_mean_r"].items(), key=lambda kv: -kv[1])
    best = next((c for c, _ in ranked if (C.vlm_roi(c)[C.VALID][:, idx].std(0) > 0).all()), ranked[0][0])
    median = bw["median_clip"]
    tt = np.arange(C.DURATION)[C.VALID]
    fig, axes = plt.subplots(len(rois_show), 2, figsize=(7.0, 4.4), sharex=True)
    for j, (clip, label) in enumerate(((best, "best-matched clip"), (median, "median clip"))):
        t = C.tribe_rois(clip, "noaudio")[C.VALID]; v = C.zscore_cols(transform(C.vlm_roi(clip), lag, hrf)[C.VALID])
        for ax, roi in zip(axes[:, j], rois_show):
            k = ROI_IDS.index(roi)
            ax.plot(tt, t[:, k], color=OI["blue"], lw=1.2, label="TRIBE v2 (audio-masked)")
            if C.vlm_roi(clip)[C.VALID][:, k].std() > 0:
                ax.plot(tt, v[:, k], color=OI["orange"], lw=1.2, label="VLM rating (HRF, advanced 5 s)")
                r = np.corrcoef(t[:, k], v[:, k])[0, 1]; ax.text(1.0, 0.85, f"r = {r:.2f}", transform=ax.transAxes, ha="right", fontsize=7)
            else:
                ax.text(1.0, 0.85, "rating flat", transform=ax.transAxes, ha="right", fontsize=7, color="0.4")
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(short(roi), rotation=0, ha="right", va="center")
        axes[0, j].set_title(f"{label}: {C.CLIP_DISPLAY.get(clip, clip)} (mean r = {bw['per_clip_mean_r'][clip]:.2f})", fontsize=8)
        axes[-1, j].set_xlabel("time in clip (s)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(h_pad=0.3)
    save(fig, "fig_example_clip")


def fig_e1_bars():
    rows = read("e1_roi"); raw = {r["roi"]: r for r in read("e1_roi_raw0")}; pre = {r["roi"]: r for r in read("e1_roi_prereg")}
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    x = np.arange(len(rows))
    for i, r in enumerate(rows):
        v, lo, hi = float(r["r_pearson"]), float(r["ci_lo"]), float(r["ci_hi"])
        ax.bar(i, v, color=roi_color(r["roi"]), width=0.6, edgecolor="none")
        ax.plot([i, i], [lo, hi], color="k", lw=0.8)
        ax.plot(i - 0.22, float(raw[r["roi"]]["r_pearson"]), marker="o", color="k", ms=2.5, ls="")
        ax.plot(i + 0.22, float(pre[r["roi"]]["r_pearson"]), marker="s", color="0.45", ms=2.5, ls="")
    lo5 = [float(r["swap_null_05"]) for r in rows]; hi95 = [float(r["swap_null_95"]) for r in rows]
    ax.fill_between(x, lo5, hi95, color="0.88", zorder=0, step=None)
    ax.axhline(0, color="k", lw=0.6); ax.set_xticks(x); ax.set_xticklabels([short(r["roi"]) for r in rows], rotation=55, ha="right")
    ax.set_ylabel("within-clip Pearson r\n(Fisher-z mean over clips)")
    group_legend(ax, extra=[Patch(color="0.88", label="clip-swap null, 5th-95th pct"),
                            plt.Line2D([], [], marker="o", color="k", ls="", ms=3, label="raw rating, lag 0"),
                            plt.Line2D([], [], marker="s", color="0.45", ls="", ms=3, label="pilot-procedure setting (HRF, +2 s)")],
                 ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    save(fig, "fig_e1_bars")


def fig_across():
    rows = read("e1_across_clip")
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    x = np.arange(len(rows)); w = 0.38
    for i, r in enumerate(rows):
        ax.bar(i - w / 2, float(r["r_across_clips"]), width=w, color=roi_color(r["roi"]), edgecolor="none")
        ax.bar(i + w / 2, float(r["r_partial_speech"]), width=w, color=roi_color(r["roi"]), alpha=0.45, edgecolor="none", hatch="////")
        if r["sig_fdr"] == "1":
            ax.text(i - w / 2, float(r["r_across_clips"]) + 0.02, "*", ha="center", fontsize=8)
    ax.axhline(0, color="k", lw=0.6); ax.set_xticks(x); ax.set_xticklabels([short(r["roi"]) for r in rows], rotation=55, ha="right")
    ax.set_ylabel("across-clip Pearson r\n(24 clip means)")
    group_legend(ax, extra=[Patch(facecolor="0.6", label="r (* = FDR q = 0.05)"), Patch(facecolor="0.6", alpha=0.45, hatch="////", label="r, has-speech partialled")], ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    save(fig, "fig_across")


def fig_e2_surface():
    from nilearn import datasets, plotting
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    sets = ["low_level", "vlm_ann", "vlm_roi", "clip_emb_pca"]
    fig, axes = plt.subplots(len(sets), 4, figsize=(7.0, 1.45 * len(sets)), subplot_kw={"projection": "3d"})
    vmax = 0.0; maps = {}
    for s in sets:
        p = C.TABLES / f"e2_vertex_r_{s}_noaudio.npy"
        if p.exists():
            maps[s] = np.load(p); vmax = max(vmax, np.nanquantile(maps[s], 0.99))
    vmax = float(np.round(vmax, 2)) or 0.3
    cmap = LinearSegmentedColormap.from_list("whiteblue", ["#deebf7", OI["blue"], "#08306b"])
    views = [("left", "lateral"), ("left", "medial"), ("right", "lateral"), ("right", "medial")]
    for i, s in enumerate(sets):
        if s not in maps:
            continue
        m = np.clip(maps[s], 0, None)
        for j, (hemi, view) in enumerate(views):
            data = m[:10242] if hemi == "left" else m[10242:]
            plotting.plot_surf_stat_map(fs[f"infl_{hemi}"], data, hemi=hemi, view=view, bg_map=fs[f"sulc_{hemi}"],
                                        colorbar=False, threshold=0.05, vmax=vmax, cmap=cmap, axes=axes[i, j], figure=fig)
            if i == 0:
                axes[i, j].set_title(f"{hemi} {view}", fontsize=7, pad=0)
        axes[i, 0].text2D(-0.05, 0.5, C.FEATURE_DISPLAY[s], transform=axes[i, 0].transAxes, rotation=90, va="center", ha="center", fontsize=7)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax)); sm.set_array([])
    fig.subplots_adjust(hspace=0.0, wspace=0.0, bottom=0.08)
    cax = fig.add_axes([0.35, 0.03, 0.3, 0.02])
    fig.colorbar(sm, cax=cax, orientation="horizontal", label="leave-clip-out r (threshold 0.05)")
    PAPER_FIGS.mkdir(parents=True, exist_ok=True); C.FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_FIGS / "fig_e2_surface.png", dpi=300, bbox_inches="tight")
    fig.savefig(C.FIGS / "fig_e2_surface.png", dpi=120, bbox_inches="tight"); plt.close(fig)


def fig_e2_heat():
    rows = read("e2_roi")
    sets = ["low_level", "vlm_ann", "vlm_roi", "vlm_desc", "clip_emb", "clip_emb_pca"]
    M = np.full((len(sets), len(ROI_IDS)), np.nan); S = np.zeros_like(M, bool)
    for r in rows:
        if r["feature_set"] in sets:
            i, k = sets.index(r["feature_set"]), ROI_IDS.index(r["roi"])
            M[i, k] = float(r["cv_r"]); S[i, k] = float(r["ci_lo"]) > 0
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    lim = float(np.nanmax(np.abs(M)))
    im = ax.imshow(M, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(len(sets)):
        for k in range(len(ROI_IDS)):
            ax.text(k, i, f"{M[i, k]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=5.2, fontweight="bold" if S[i, k] else "normal", color="k")
    ax.set_xticks(range(len(ROI_IDS))); ax.set_xticklabels([short(r) for r in ROI_IDS], rotation=55, ha="right")
    ax.set_yticks(range(len(sets))); ax.set_yticklabels([C.FEATURE_DISPLAY[s] for s in sets])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="leave-clip-out r", pad=0.01)
    save(fig, "fig_e2_heat")


def fig_rdm():
    z = np.load(C.TABLES / "e3_rdms.npz", allow_pickle=True)
    from scipy.spatial.distance import squareform
    from scipy.stats import rankdata
    keys = [("tribe", "TRIBE v2 whole cortex"), ("vlm_ann", "VLM annotations"), ("low_level", "low-level"), ("clip_emb", "CLIP")]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.1))
    cw = z["clip_of_window"]; bounds = np.where(cw[1:] != cw[:-1])[0] + 0.5
    cmap = LinearSegmentedColormap.from_list("whiteblue", ["#f7fbff", OI["blue"], "#08306b"])
    for ax, (key, title) in zip(axes, keys):
        d = rankdata(z[key]) / len(z[key])
        M = squareform(d); np.fill_diagonal(M, np.nan)
        im = ax.imshow(M, cmap=cmap, interpolation="nearest", vmin=0, vmax=1)
        ax.set_title(title, fontsize=7); ax.set_xticks([]); ax.set_yticks([])
        for b in bounds:
            ax.axhline(b, color="w", lw=0.3); ax.axvline(b, color="w", lw=0.3)
        ax.set_xlabel("windows (ordered by clip)", fontsize=6)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="dissimilarity (rank, 0-1)", pad=0.02)
    save(fig, "fig_rdm")


def fig_e4():
    rows = read("e4_localizer"); uq = read("e4_unique")
    contrasts = ["faces", "scenes", "bodies", "text"]; targets = {"faces": "FFA", "scenes": "PPA", "bodies": "LOC", "text": "VWFA"}
    panels = [("global", "global z (between + within clip)"), ("within", "within-clip z (preregistered)"), ("unique", "unique coefficient, all 30 annotations")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.0, 4.6), sharex=True)
    for ax, (version, title) in zip(axes, panels):
        M = np.full((len(contrasts), len(ROI_IDS)), np.nan)
        for j, c in enumerate(contrasts):
            if version == "unique":
                sub = [r for r in uq if r["contrast"] == c]
                for r in sub:
                    M[j, ROI_IDS.index(r["roi"])] = float(r["beta_unique"])
            else:
                sub = [r for r in rows if r["contrast"] == c and r["source"] == "tribe" and r["version"] == version]
                for r in sub:
                    M[j, ROI_IDS.index(r["roi"])] = float(r["diff_z"])
        lim = float(np.nanmax(np.abs(M)))
        im = ax.imshow(M, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
        for j, c in enumerate(contrasts):
            k = ROI_IDS.index(targets[c])
            ax.add_patch(Rectangle((k - 0.5, j - 0.5), 1, 1, fill=False, ec="k", lw=1.5))
            for kk in range(len(ROI_IDS)):
                ax.text(kk, j, f"{M[j, kk]:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=5.0)
        ax.set_yticks(range(len(contrasts))); ax.set_yticklabels(contrasts); ax.set_title(title, fontsize=8, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
        fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01, label="high − low" if version != "unique" else "β")
    axes[-1].set_xticks(range(len(ROI_IDS))); axes[-1].set_xticklabels([short(r) for r in ROI_IDS], rotation=55, ha="right")
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig_e4")


if __name__ == "__main__":
    fig_pipeline()
    for fn in (fig_onset, fig_example_clip, fig_e1_bars, fig_across, fig_e2_heat, fig_e2_surface, fig_rdm, fig_e4):
        try:
            fn(); print("ok", fn.__name__)
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)
