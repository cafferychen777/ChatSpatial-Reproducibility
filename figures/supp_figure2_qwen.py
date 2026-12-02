#!/usr/bin/env python3
"""Supplementary Figure 2: Qwen3.8 27B completion sensitivity and per-section breakdown.

  a, Mean ARI on the 12 DLPFC sections under local open-weight Qwen3.8 27B comparing
     overall evaluation (scoring failed runs as 0) versus completed runs only.
  b, Per-section completed runs (out of 10) and section-level ARI across the 12 DLPFC
     sections under Qwen3.8 27B for ChatSpatial (agent and single call), STAgent and SpatialAgent.

Inputs: data/expBX/analysis/h2h_qwen38_audit2/ and h2h_qwen38/.
Writes supp_fig2.pdf / .png and source_data/SuppFig2*.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from figure_style import (
    COBALT,
    COBALT_MID,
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

SLATE = "#6B6B6B"


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_fig(fig: plt.Figure, stem: Path) -> None:
    for ext in ("pdf", "png"):
        out = stem.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300, facecolor="white")
        print(f"Saved: {out.name}")


def build_supp_fig2() -> None:
    apply_style()
    plt.rcParams["savefig.bbox"] = "standard"

    expbx_dir = ROOT / "experiments" / "refusals_and_head_to_head" / "results"
    qwen_live_dir = expbx_dir / "h2h_qwen38_audit2"
    qwen_base_dir = expbx_dir / "h2h_qwen38"
    h2h_dir = expbx_dir / "h2h_v159"

    with open(qwen_live_dir / "h2h_summary.json") as f:
        qwen_sum = json.load(f)
    with open(qwen_base_dir / "h2h_summary_audit2.json") as f:
        qwen_sum_single = json.load(f)

    qwen_runs_live = pd.read_csv(qwen_live_dir / "h2h_per_run.csv", dtype={"section": str})
    qwen_runs_single = pd.read_csv(qwen_base_dir / "h2h_per_run_audit2.csv", dtype={"section": str})
    qwen_runs_single = qwen_runs_single[qwen_runs_single["system"] == "chatspatial_single"].copy()
    seed_sec = pd.read_csv(h2h_dir / "h2h_seed_per_section_audit2.csv", dtype={"section": str})
    auds_ari = seed_sec[seed_sec["n_domains_passed"] == 7].set_index("section")["AUDS_single_mean"]
    qwen_runs_single["ari"] = qwen_runs_single["section"].map(auds_ari)

    qwen_runs = pd.concat(
        [qwen_runs_live[qwen_runs_live["system"] != "chatspatial_single"], qwen_runs_single],
        ignore_index=True,
    )
    qwen_sum["systems"]["chatspatial_single"] = qwen_sum_single["systems"]["chatspatial_single"]
    qwen_sum["systems"]["chatspatial_single"]["ari_mean"] = float(qwen_runs_single["ari"].mean())
    qwen_sum["systems"]["chatspatial_single"]["ari_itt_mean"] = float(qwen_runs_single["ari"].mean())

    fig = plt.figure(figsize=(DOUBLE_COL, 2.95))
    gs = gridspec.GridSpec(
        1, 2, figure=fig,
        width_ratios=[0.95, 1.25],
        wspace=0.28,
        left=0.095, right=0.985, top=0.81, bottom=0.20,
    )

    # ── Panel a: Overall (failed = 0) vs. Completed runs only ARI ──
    ax_a = fig.add_subplot(gs[0, 0])
    despine(ax_a)

    sys_order = [
        ("chatspatial", "ChatSpatial\nagent", COBALT),
        ("chatspatial_single", "ChatSpatial\nsingle call", COBALT_MID),
        ("stagent", "STAgent", RUST),
        ("spatialagent", "SpatialAgent", SLATE),
    ]

    rng = np.random.default_rng(42)
    x_pos = np.arange(len(sys_order))
    offset = 0.16
    bar_w = 0.28

    source_a_rows = []
    for xi, (sys_key, sys_label, col) in enumerate(sys_order):
        s_info = qwen_sum["systems"][sys_key]
        all_mean = float(s_info["ari_itt_mean"])
        comp_mean = float(s_info["ari_mean"])
        scorable_str = s_info["scorable"]

        sub = qwen_runs[qwen_runs["system"] == sys_key].copy()
        sub["ari_all"] = sub["ari"].fillna(0.0)
        sec_all = sub.groupby("section")["ari_all"].mean().values
        sec_comp = sub.dropna(subset=["ari"]).groupby("section")["ari"].mean().values

        boots_all = [rng.choice(sec_all, size=len(sec_all), replace=True).mean() for _ in range(4000)]
        all_lo, all_hi = np.percentile(boots_all, [2.5, 97.5])
        boots_comp = [rng.choice(sec_comp, size=len(sec_comp), replace=True).mean() for _ in range(4000)]
        comp_lo, comp_hi = np.percentile(boots_comp, [2.5, 97.5])

        ax_a.bar(
            xi - offset, all_mean, width=bar_w,
            color=col, edgecolor=col, linewidth=0.6, zorder=3,
        )
        ax_a.plot([xi - offset, xi - offset], [all_lo, all_hi], color=INK, lw=0.8, zorder=4)
        ax_a.text(
            xi - offset, all_hi + 0.012, f"{all_mean:.3f}",
            ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=col,
        )

        ax_a.bar(
            xi + offset, comp_mean, width=bar_w,
            color="white", edgecolor=col, linewidth=1.0, hatch="///", zorder=3,
        )
        ax_a.plot([xi + offset, xi + offset], [comp_lo, comp_hi], color=INK, lw=0.8, zorder=4)
        ax_a.text(
            xi + offset, comp_hi + 0.012, f"{comp_mean:.3f}",
            ha="center", va="bottom", fontsize=5.3, color=INK,
        )

        is_cs = sys_key.startswith("chatspatial")
        ax_a.text(
            xi, 0.490, scorable_str,
            ha="center", va="center", fontsize=5.4,
            fontweight="bold" if is_cs else "normal",
            color=col,
        )

        source_a_rows.append({
            "system": sys_label.replace("\n", " "),
            "completed_runs": scorable_str,
            "ari_overall": round(all_mean, 4),
            "ari_overall_ci_lo": round(float(all_lo), 4),
            "ari_overall_ci_hi": round(float(all_hi), 4),
            "ari_completed_only": round(comp_mean, 4),
            "ari_completed_ci_lo": round(float(comp_lo), 4),
            "ari_completed_ci_hi": round(float(comp_hi), 4),
        })

    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([s[1] for s in sys_order], fontsize=5.7)
    for tick, (_, _, col) in zip(ax_a.get_xticklabels(), sys_order):
        tick.set_color(col)
    ax_a.set_ylim(0, 0.52)
    ax_a.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_a.spines["left"].set_bounds(0, 0.5)
    ax_a.set_ylabel("Mean ARI against expert layers\n(Qwen3.8 27B, 12 DLPFC sections)", fontsize=6.4)

    handles_a = [
        Patch(facecolor=COBALT, edgecolor=COBALT, label="Overall (failed runs = 0)"),
        Patch(facecolor="white", edgecolor=INK, hatch="///", linewidth=0.8, label="Completed runs only"),
    ]
    ax_a.legend(
        handles=handles_a, loc="lower left", bbox_to_anchor=(-0.02, 1.02),
        ncol=2, frameon=False, fontsize=5.5, handlelength=1.1, handletextpad=0.4,
        columnspacing=0.9,
    )

    # ── Panel b: Per-section completed run counts (out of 10) across 12 DLPFC sections ──
    ax_b = fig.add_subplot(gs[0, 1])
    despine(ax_b)

    sections = sorted(qwen_runs["section"].unique())
    sx = np.arange(len(sections))
    bw = 0.20

    series_b = [
        ("chatspatial", "ChatSpatial agent", COBALT, -1.5 * bw),
        ("chatspatial_single", "ChatSpatial single call", COBALT_MID, -0.5 * bw),
        ("stagent", "STAgent", RUST, +0.5 * bw),
        ("spatialagent", "SpatialAgent", SLATE, +1.5 * bw),
    ]

    source_b_rows = []
    for sys_key, sys_lbl, col, dx in series_b:
        sub = qwen_runs[qwen_runs["system"] == sys_key]
        counts = [int(sub[sub["section"] == sec]["ari"].notna().sum()) for sec in sections]
        ax_b.bar(
            sx + dx, counts, width=bw * 0.92,
            color=col, edgecolor="white", linewidth=0.3, zorder=3,
            label=sys_lbl,
        )
        for sec, cnt in zip(sections, counts):
            sec_sub = sub[sub["section"] == sec]
            source_b_rows.append({
                "section": sec,
                "system": sys_key,
                "completed_runs": cnt,
                "total_runs": 10,
                "mean_ari_overall": round(float(sec_sub["ari"].fillna(0.0).mean()), 4),
                "mean_ari_completed": round(float(sec_sub["ari"].dropna().mean()), 4) if cnt > 0 else np.nan,
            })

    ax_b.axhline(10, color=HAIRLINE, lw=0.5, ls=(0, (2, 2)), zorder=2)
    ax_b.set_xticks(sx)
    ax_b.set_xticklabels(sections, fontsize=5.4, rotation=35, ha="right", color=INK)
    ax_b.set_ylim(0, 11.2)
    ax_b.set_yticks([0, 2, 4, 6, 8, 10])
    ax_b.spines["left"].set_bounds(0, 10)
    ax_b.set_ylabel("Completed runs per section (of 10)", fontsize=6.4)
    ax_b.set_xlabel("DLPFC Visium section (Qwen3.8 27B local execution)", fontsize=6.4)
    ax_b.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.02),
        ncol=2, frameon=False, fontsize=5.2, handlelength=0.9, handletextpad=0.35,
        columnspacing=0.8,
    )

    fw, fh = fig.get_size_inches() * 25.4
    fig.text(2.0 / fw, 1 - 4.5 / fh, "a", **{**PANEL_LABEL_FONT, "color": INK}, va="baseline", ha="left")
    fig.text(80.5 / fw, 1 - 4.5 / fh, "b", **{**PANEL_LABEL_FONT, "color": INK}, va="baseline", ha="left")

    save_fig(fig, FIG_DIR / "supp_fig2")
    plt.close(fig)

    pd.DataFrame(source_a_rows).to_csv(SOURCE_DIR / "SuppFig2a_qwen_sensitivity.csv", index=False)
    pd.DataFrame(source_b_rows).to_csv(SOURCE_DIR / "SuppFig2b_qwen_per_section.csv", index=False)


if __name__ == "__main__":
    build_supp_fig2()
