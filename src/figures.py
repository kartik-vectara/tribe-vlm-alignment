"""All paper figures -> paper/figures/*.pdf (vector) and results/figures/*.png (preview).
Colour-blind-safe palette (Okabe-Ito). Every number plotted is read from results/."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import common as C  # noqa: E402
from src.analysis.e1_zero_shot import GROUPS, transform  # noqa: E402
from src.rois import ROI_IDS  # noqa: E402

OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
      "red": "#D55E00", "pink": "#CC79A7", "black": "#000000", "grey": "#999999"}
GROUP_COLOR = {"category_selective": OI["orange"], "early_visual": OI["blue"], "auditory": OI["green"],
               "language_sts": OI["pink"], "dmn": OI["red"]}
PAPER_FIGS = C.ROOT / "paper" / "figures"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def roi_color(roi):
    for g, members in GROUPS.items():
        if roi in members:
            return GROUP_COLOR[g]
    return OI["grey"]


def save(fig, name):
    PAPER_FIGS.mkdir(parents=True, exist_ok=True); C.FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(C.FIGS / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def read(name):
    return list(csv.DictReader((C.TABLES / f"{name}.csv").open()))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 2.3)); ax.axis("off")
    boxes = [(0.02, 0.55, "27 open-licence clips\n30 s, 640 px, 25 fps\nmono 16 kHz", OI["grey"]),
             (0.27, 0.78, "TRIBE v2 (Baseten L4)\nvideo + audio + text\n-> fsaverage5, TR 1 s\nfull / no-audio", OI["blue"]),
             (0.27, 0.22, "GLM-5.3-Flash (Model API)\n0.5 Hz frames + transcript\n-> per-second JSON:\n21 ROI ratings, 30 annotations, description", OI["orange"]),
             (0.60, 0.78, "21 ROI time courses\n(HCP-MMP1 unions)\nz-scored within clip", OI["blue"]),
             (0.60, 0.22, "feature matrices\nVLM / low-level / CLIP", OI["orange"]),
             (0.84, 0.5, "E1 zero-shot r\nE2 ridge, leave-clip-out\nE3 RSA\nE4 localizer", OI["green"])]
    for x, y, text, colr in boxes:
        ax.text(x, y, text, ha="left", va="center", fontsize=7, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=colr, lw=1.5), transform=ax.transAxes)
    for (x0, y0, x1, y1) in [(0.2, 0.6, 0.265, 0.75), (0.2, 0.5, 0.265, 0.3), (0.5, 0.78, 0.595, 0.78), (0.52, 0.22, 0.595, 0.22), (0.78, 0.74, 0.835, 0.58), (0.74, 0.26, 0.835, 0.42)]:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="0.3"))
    save(fig, "fig_pipeline")


def fig_example_clip():
    choice = json.loads((C.TABLES / "e1_pilot_choice.json").read_text())
    bw = json.loads((C.TABLES / "e1_best_worst.json").read_text())
    rois_show = ["FFA", "PPA", "A1", "IFG_lang", "V1", "MT_plus"]
    idx = [ROI_IDS.index(r) for r in rois_show]
    # best-matched clip whose VLM ratings are non-flat in all six displayed ROIs (flat ratings have no r)
    ranked = sorted(bw["per_clip_mean_r"].items(), key=lambda kv: -kv[1])
    clip = next((c for c, _ in ranked if (C.vlm_roi(c, choice["variant"])[C.VALID][:, idx].std(0) > 0).all()), ranked[0][0])
    t = C.tribe_rois(clip, "noaudio")[C.VALID]; v = transform(C.vlm_roi(clip, choice["variant"]), choice["lag_s"], choice["hrf"])[C.VALID]
    v = C.zscore_cols(v)
    fig, axes = plt.subplots(len(rois_show), 1, figsize=(5.0, 4.2), sharex=True)
    for ax, roi in zip(axes, rois_show):
        k = ROI_IDS.index(roi)
        ax.plot(t[:, k], color=OI["blue"], lw=1.2, label="TRIBE v2 (no-audio)")
        ax.plot(v[:, k], color=OI["orange"], lw=1.2, label="GLM-5.3-Flash rating")
        r = np.corrcoef(t[:, k], v[:, k])[0, 1]
        ax.set_ylabel(roi, rotation=0, ha="right", va="center"); ax.set_yticks([])
        ax.text(1.0, 0.8, f"r = {r:.2f}", transform=ax.transAxes, ha="right", fontsize=7)
    axes[0].legend(loc="upper left", fontsize=6, ncol=2, frameon=False); axes[-1].set_xlabel(f"time in clip (s, from {C.T0} s)")
    fig.suptitle(f"clip: {clip}", fontsize=8)
    save(fig, "fig_example_clip")


def fig_e1_bars():
    rows = read("e1_roi"); rows_full = {r["roi"]: r for r in read("e1_roi_full")}
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    x = np.arange(len(rows))
    for i, r in enumerate(rows):
        v, lo, hi = float(r["r_pearson"]), float(r["ci_lo"]), float(r["ci_hi"])
        ax.bar(i, v, color=roi_color(r["roi"]), alpha=0.9 if int(r["sig_fdr"]) else 0.45, edgecolor="none")
        ax.plot([i, i], [lo, hi], color="k", lw=0.8)
        ax.plot(i + 0.3, float(rows_full[r["roi"]]["r_pearson"]), marker="_", color="k", ms=6, mew=1.2)
    nul = [float(r["swap_null_95"]) for r in rows]
    ax.fill_between(x, [float(r["swap_null_mean"]) - (n - float(r["swap_null_mean"])) for r, n in zip(rows, nul)], nul,
                    color="0.85", zorder=0, label="clip-swap null (mean ± 95th pct)")
    ax.axhline(0, color="k", lw=0.6); ax.set_xticks(x); ax.set_xticklabels([r["roi"] for r in rows], rotation=60, ha="right")
    ax.set_ylabel("within-clip Pearson r\n(Fisher-z mean over clips)")
    from matplotlib.patches import Patch
    handles = [Patch(color=GROUP_COLOR[g], label=g.replace("_", " ")) for g in GROUP_COLOR] + [Patch(color=OI["grey"], label="other")]
    handles.append(plt.Line2D([], [], marker="_", color="k", ls="", label="vs. trimodal TRIBE"))
    ax.legend(handles=handles, fontsize=6, ncol=4, frameon=False, loc="upper right")
    save(fig, "fig_e1_bars")


def fig_e2_surface():
    from nilearn import datasets, plotting
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    sets = ["vlm_ann", "low_level", "clip_emb", "vlm_ann+desc"]
    fig, axes = plt.subplots(len(sets), 4, figsize=(7.0, 1.55 * len(sets)), subplot_kw={"projection": "3d"})
    vmax = 0.0
    maps = {}
    for s in sets:
        p = C.TABLES / f"e2_vertex_r_{s}_noaudio.npy"
        if p.exists():
            maps[s] = np.load(p); vmax = max(vmax, np.nanquantile(maps[s], 0.99))
    vmax = float(np.round(vmax, 2)) or 0.3
    for i, s in enumerate(sets):
        if s not in maps:
            continue
        m = np.clip(maps[s], 0, None)
        for j, (hemi, view) in enumerate([("left", "lateral"), ("left", "medial"), ("right", "lateral"), ("right", "medial")]):
            data = m[:10242] if hemi == "left" else m[10242:]
            plotting.plot_surf_stat_map(fs[f"infl_{hemi}"], data, hemi=hemi, view=view, bg_map=fs[f"sulc_{hemi}"],
                                        colorbar=False, threshold=0.02, vmax=vmax, cmap="viridis", axes=axes[i, j], figure=fig)
        axes[i, 0].text2D(-0.15, 0.5, s, transform=axes[i, 0].transAxes, rotation=90, va="center", fontsize=7)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, vmax)); sm.set_array([])
    fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.4, label="cross-validated r")
    # 3-D surface meshes make a huge vector PDF; the paper uses a 200-dpi raster for this figure only
    PAPER_FIGS.mkdir(parents=True, exist_ok=True); C.FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_FIGS / "fig_e2_surface.png", dpi=200, bbox_inches="tight")
    fig.savefig(C.FIGS / "fig_e2_surface.png", dpi=120, bbox_inches="tight"); plt.close(fig)


def fig_e2_bars():
    rows = read("e2_roi")
    sets = ["low_level", "clip_emb", "vlm_ann", "vlm_desc", "vlm_roi", "vlm_ann+desc"]
    cols = [OI["grey"], OI["black"], OI["orange"], OI["pink"], OI["yellow"], OI["red"]]
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    w = 0.8 / len(sets)
    for si, (s, c) in enumerate(zip(sets, cols)):
        sub = {r["roi"]: r for r in rows if r["feature_set"] == s}
        for k, roi in enumerate(ROI_IDS):
            r = sub[roi]
            ax.bar(k + si * w - 0.4 + w / 2, float(r["cv_r"]), width=w, color=c, label=s if k == 0 else None)
            ax.plot([k + si * w - 0.4 + w / 2] * 2, [float(r["ci_lo"]), float(r["ci_hi"])], color="k", lw=0.5)
    ax.set_xticks(range(len(ROI_IDS))); ax.set_xticklabels(ROI_IDS, rotation=60, ha="right"); ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("leave-clip-out CV r"); ax.legend(fontsize=6, ncol=6, frameon=False, loc="upper right")
    save(fig, "fig_e2_bars")


def fig_rdm():
    z = np.load(C.TABLES / "e3_rdms.npz", allow_pickle=True)
    from scipy.spatial.distance import squareform
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    for ax, key, title in zip(axes, ["tribe", "vlm_desc", "vlm_ann"], ["TRIBE v2 whole-cortex", "VLM description embedding", "VLM annotations"]):
        M = squareform(z[key]); im = ax.imshow(M, cmap="magma", interpolation="nearest")
        ax.set_title(title, fontsize=7); ax.set_xticks([]); ax.set_yticks([])
        cw = z["clip_of_window"]; bounds = np.where(cw[1:] != cw[:-1])[0] + 0.5
        for b in bounds:
            ax.axhline(b, color="w", lw=0.2); ax.axvline(b, color="w", lw=0.2)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="dissimilarity")
    save(fig, "fig_rdm")


def fig_e4():
    rows = read("e4_localizer")
    contrasts = ["faces", "scenes", "bodies", "text"]; targets = {"faces": "FFA", "scenes": "PPA", "bodies": "LOC", "text": "VWFA"}
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.2), sharey="row")
    for j, c in enumerate(contrasts):
        for i, src in enumerate(["tribe", "vlm"]):
            sub = [r for r in rows if r["contrast"] == c and r["source"] == src]
            ax = axes[i, j]
            vals = [float(r["diff_z"]) for r in sub]
            ax.bar(range(len(sub)), vals, color=[OI["red"] if r["roi"] == targets[c] else ("0.6" if src == "tribe" else OI["orange"]) for r in sub])
            for k, r in enumerate(sub):
                ax.plot([k, k], [float(r["ci_lo"]), float(r["ci_hi"])], color="k", lw=0.4)
            ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(len(sub))); ax.set_xticklabels([r["roi"] for r in sub], rotation=90, fontsize=6)
            if i == 0:
                ax.set_title(f"{c} (target {targets[c]})", fontsize=7)
            if j == 0:
                ax.set_ylabel(("TRIBE v2" if src == "tribe" else "VLM ratings") + "\nhigh - low (z)")
    save(fig, "fig_e4")


if __name__ == "__main__":
    fig_pipeline()
    for fn in (fig_example_clip, fig_e1_bars, fig_e2_bars, fig_e2_surface, fig_rdm, fig_e4):
        try:
            fn(); print("ok", fn.__name__)
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)
