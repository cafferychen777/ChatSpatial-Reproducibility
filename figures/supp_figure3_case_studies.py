#!/usr/bin/env python3
"""Supplementary Figure 3: OSCC deconvolution triangulation and HGSOC subclone contiguity.

  a, Three-method deconvolution triangulation (CARD, RCTD, FlashDeconv) in the
     12-patient OSCC cohort: median within-sample log2 fold change (LE / TC).
  b, Spatial contiguity (6-NN same-cluster % vs. 1,000-permutation null) and
     tumor-proportion separation (epsilon^2) across all eight HGSOC patients (P1-P8).

Inputs: data/Case2_OSCC/llm_sonnet/figure_inputs_run2_audit2/triangulation_methods.csv and
data/Case1_HGSOC/llm_sonnet/run1_audit2_A/analysis/cnv_cluster_tumor_and_spatial.csv.
Writes supp_fig3.pdf / .png and source_data/SuppFig3*.csv.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figure_style import (
    COBALT,
    DOUBLE_COL,
    HAIRLINE,
    INK,
    PANEL_LABEL_FONT,
    RUST,
    apply_style,
)

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
DATA_DIR = ROOT / "data"
SOURCE_DIR = ROOT / "source_data"
SOURCE_DIR.mkdir(exist_ok=True)

GREY = "#8C8C8C"
GREY_LIGHT = "#D4D4D4"
GREY_MID = "#9E9E9E"
GREY_PALE = "#F2F4F7"
SLATE = "#6B6B6B"


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_fig(fig: plt.Figure, stem: Path) -> None:
    for ext in ("pdf", "png"):
        out = stem.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300, facecolor="white")
        print(f"Saved: {out.name}")


# =============================================================================
# Supplementary Figure 3: OSCC 3-method triangulation & HGSOC subclone contiguity
# =============================================================================
def build_supp_fig3() -> None:
    apply_style()
    plt.rcParams["savefig.bbox"] = "standard"

    fig = plt.figure(figsize=(DOUBLE_COL, 3.05))
    gs = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.12, 1.0],
        wspace=0.32,
        left=0.10, right=0.985, top=0.80, bottom=0.19,
    )

    # ── Panel a: OSCC 3-method deconvolution triangulation ──
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)

    tri = pd.read_csv(
        ROOT / "experiments" / "case_studies" / "oscc" / "figure_inputs" / "triangulation_methods.csv"
    )
    ct_order = [
        "CAF (Myofibroblast)", "Fibroblast", "Macrophage", "Endothelial", "Myocyte",
        "B cell", "T cell", "Dendritic", "Mast cell", "Cancer",
    ]
    ct_short = {c: ("CAF" if c == "CAF (Myofibroblast)" else c) for c in ct_order}
    methods = [
        ("CARD", "#4D4D4D", "s", -0.22),
        ("RCTD", "#9A9A9A", "^", 0.0),
        ("FlashDeconv", COBALT, "o", +0.22),
    ]

    y_pos = np.arange(len(ct_order))
    ax_a.axvline(0.0, color=INK, lw=0.6, ls="-", zorder=2)
    ax_a.axhline(len(ct_order) - 1.5, color=HAIRLINE, lw=0.6, ls=(0, (3, 2)), zorder=2)

    source_a_rows = []
    for yi, ct in enumerate(ct_order):
        if yi % 2 == 0:
            ax_a.axhspan(yi - 0.42, yi + 0.42, color=GREY_PALE, alpha=0.45, zorder=1)
        for m_name, col, marker, dy in methods:
            row = tri[(tri["method"] == m_name) & (tri["cell_type_display"] == ct)]
            if row.empty or not bool(row["estimated"].iloc[0]):
                if m_name == "RCTD" and ct in ("CAF (Myofibroblast)", "Myocyte"):
                    ax_a.text(
                        0.15, yi + dy, "n.e. (<25 ref. cells)",
                        fontsize=5.2, color=GREY, va="center", ha="left", style="italic",
                    )
                continue
            lfc = float(row["median_log2fc"].iloc[0])
            q_val = float(row["q"].iloc[0])
            sig = q_val < 0.05
            ax_a.plot([0, lfc], [yi + dy, yi + dy], color=col, lw=0.85, alpha=0.85, zorder=3)
            ax_a.plot(
                lfc, yi + dy, marker=marker, ms=4.2,
                mfc=col if sig else "white", mec=col, mew=0.9, zorder=4,
            )
            source_a_rows.append({
                "cell_type": ct_short[ct],
                "method": m_name,
                "median_log2fc_le_over_tc": round(lfc, 4),
                "wilcoxon_q": round(q_val, 5),
                "significant_q_lt_0_05": bool(sig),
            })

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([ct_short[c] for c in ct_order], fontsize=5.8, color=INK)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-1.2, 4.2)
    ax_a.set_xticks([-1, 0, 1, 2, 3, 4])
    ax_a.set_xlabel(r"Median $\log_2$ fold change (LE / TC; filled, $q < 0.05$)", fontsize=7.3)
    ax_a.text(-0.6, -0.75, r"$\leftarrow$ TC enriched", fontsize=5.3, color=COBALT, ha="center", va="bottom")
    ax_a.text(2.0, -0.75, r"LE enriched $\rightarrow$", fontsize=5.3, color=RUST, ha="center", va="bottom")

    handles_a = [
        Line2D([0], [0], color=col, marker=mk, ms=4.2, mfc=col, mec=col, lw=0.85, label=m_name)
        for m_name, col, mk, _ in methods
    ]
    ax_a.legend(
        handles=handles_a, loc="lower left", bbox_to_anchor=(0.0, 1.03),
        ncol=3, frameon=False, fontsize=5.6, handlelength=1.2, handletextpad=0.4,
        columnspacing=1.0,
    )

    # ── Panel b: HGSOC CNV subclone spatial contiguity vs. permutation null ──
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)

    hgsoc = pd.read_csv(
        ROOT / "experiments" / "case_studies" / "hgsoc" / "run1" / "cnv_cluster_tumor_and_spatial.csv"
    )
    patients = hgsoc["patient"].tolist()
    px = np.arange(len(patients))

    obs_pct = hgsoc["nn6_same_cluster"].values * 100.0
    perm_mean_pct = hgsoc["nn6_perm_mean"].values * 100.0
    perm_max_pct = hgsoc["nn6_perm_max"].values * 100.0
    eps2 = hgsoc["epsilon2_tumor"].values

    bar_w = 0.34
    ax_b.bar(
        px - bar_w / 2, perm_mean_pct, width=bar_w,
        color=GREY_LIGHT, edgecolor=GREY_MID, linewidth=0.5, zorder=3,
        label="Permutation null (1,000 shuffles; cap = max)",
    )
    for i in range(len(patients)):
        ax_b.plot([px[i] - bar_w / 2, px[i] - bar_w / 2], [perm_mean_pct[i], perm_max_pct[i]], color=INK, lw=0.75, zorder=4)
        ax_b.plot([px[i] - bar_w / 2 - 0.08, px[i] - bar_w / 2 + 0.08], [perm_max_pct[i], perm_max_pct[i]], color=INK, lw=0.75, zorder=4)

    ax_b.bar(
        px + bar_w / 2, obs_pct, width=bar_w,
        color=COBALT, edgecolor=COBALT, linewidth=0.5, zorder=3,
        label="Observed CNV subclone clusters ($P = 0.001$ all)",
    )
    for i in range(len(patients)):
        ax_b.text(
            px[i] + bar_w / 2, obs_pct[i] + 1.8, f"{obs_pct[i]:.0f}%",
            ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=COBALT,
        )
        ax_b.text(px[i], 96.8, f"{eps2[i]:.2f}", ha="center", va="center", fontsize=5.15, color=SLATE)

    # Full self-explanatory strip header above the Kruskal-Wallis tumor-purity separation values (all >= 5.2 pt)
    t_hdr = ax_b.text(3.32, 106.5, r"Subclone tumor-purity separation (Kruskal–Wallis $\varepsilon$",
                      ha="center", va="center", fontsize=5.3, fontweight="bold", color=SLATE)
    ax_b.annotate("2", xy=(1, 0.56), xycoords=t_hdr, xytext=(0.3, 0), textcoords="offset points",
                  fontsize=5.1, fontweight="bold", color=SLATE, ha="left", va="bottom")
    ax_b.annotate(")", xy=(1, 0.50), xycoords=t_hdr, xytext=(3.6, 0), textcoords="offset points",
                  fontsize=5.3, fontweight="bold", color=SLATE, ha="left", va="center")
    ax_b.axhline(90.5, color=HAIRLINE, lw=0.5, ls=(0, (2, 2)), zorder=2)

    ax_b.set_xlim(-0.62, len(patients) - 0.38)
    ax_b.set_xticks(px)
    ax_b.set_xticklabels([f"{p}\n($k$ = {k})" for p, k in zip(patients, hgsoc["n_clusters"])], fontsize=5.4, color=INK)
    ax_b.set_ylim(0, 113)
    ax_b.set_yticks([0, 20, 40, 60, 80])
    ax_b.spines["left"].set_bounds(0, 80)
    ax_b.set_ylabel("Same-cluster 6-nearest neighbors (%)", fontsize=6.5)
    ax_b.set_xlabel("HGSOC patient ($k$, number of CNV clusters)", fontsize=6.5)

    ax_b.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1.02),
        ncol=1, frameon=False, fontsize=5.35, handlelength=1.0, handletextpad=0.4,
    )

    fw, fh = fig.get_size_inches() * 25.4
    fig.text(2.0 / fw, 1 - 4.5 / fh, "a", **{**PANEL_LABEL_FONT, "color": INK}, va="baseline", ha="left")
    fig.text(92.0 / fw, 1 - 4.5 / fh, "b", **{**PANEL_LABEL_FONT, "color": INK}, va="baseline", ha="left")

    save_fig(fig, FIG_DIR / "supp_fig3")
    plt.close(fig)

    pd.DataFrame(source_a_rows).to_csv(SOURCE_DIR / "SuppFig3a_oscc_triangulation.csv", index=False)
    hgsoc[[
        "patient", "n_clustered", "n_clusters", "kruskal_H", "kruskal_p",
        "epsilon2_tumor", "nn6_same_cluster", "nn6_perm_mean", "nn6_perm_max",
    ]].to_csv(SOURCE_DIR / "SuppFig3b_hgsoc_contiguity.csv", index=False)

if __name__ == "__main__":
    build_supp_fig3()
