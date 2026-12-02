#!/usr/bin/env python3
"""Figure 2: Ground-truth DLPFC benchmark, spatial domain visualization, method selection and schema concordance.

Layout (180 mm double-column width x 196 mm height):
  Row 1:
    a, Per-section ARI against expert cortical layers on 12 DLPFC Visium sections
       under commercial Claude Sonnet 5.5 (left) and local open-weight Qwen3.8 27B (right).
    b, Mean ARI vs. cross-replicate ARI across systems and LLM backbones, showing
       the reproducibility and accuracy leap from code-generating agents to ChatSpatial.
  Row 2:
    c, Representative DLPFC section 151673 spatial domain partitions: manual ground
       truth (L1-L6 + WM) compared against three independent replicates of ChatSpatial,
       STAgent and SpatialAgent (cluster colors aligned to ground-truth layers via
       Hungarian matching).
  Row 3:
    d, Invocation-level spatial domain method selection across 120 open-ended agent
       runs and 120 single-tool-call runs for Claude Sonnet 5.5 and Qwen3.8 27B.
    e, Cross-LLM downstream biological output concordance under Full, Bare and Minimal
       schemas (Spatial domains ARI, SVG Jaccard@100, Deconvolution Pearson r).

Inputs: data/expBX/analysis/h2h_v159/ and h2h_qwen38/ (head-to-head per-run and cross-replicate ARI; the
151673 maps of panel c written by scripts/expBX/dlpfc151673_representative_domains.py) and data/ablation/.
Source data: source_data/Fig2ab_h2h_trials.csv, Fig2ab_h2h_sections.csv, Fig2b_h2h_summary.csv,
Fig2c_151673_spatial_domains.csv, Fig2d_method_selection.csv, Fig2e_ablation_e2e.csv and Fig2e_concordance.csv.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

from figure_style import (
     DOUBLE_COL,
    INK,
    PANEL_LABEL_FONT,
    apply_style,
    published_floats,
)

apply_style()
plt.rcParams["savefig.bbox"] = "standard"

# ── Typography & Palette ──────────────────────────────────────────
FS_AXIS = 6.5
FS_LABEL = 6.5
FS_TICK = 5.8
FS_ANNOT = 5.5
FS_SMALL = 5.2

INK_SOFT = "#5A5A5A"
HAIRLINE = "#D0D0D0"

COBALT = "#1F5A96"
COBALT_MID = "#6E97C4"
COBALT_LIGHT = "#C9DAEC"
RUST = "#B4513A"
SLATE = "#6B6B6B"
TEAL = "#5E9AAE"
GOLD = "#C2913A"
NAVY_METHOD = "#2E4A6B"
GREY_METHOD = "#8C9BA5"
GREY_LIGHT = "#D9D9D9"

plt.rcParams.update({
    "font.size": FS_AXIS,
    "axes.labelsize": FS_LABEL,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_ANNOT,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
})

SYSTEM_COLORS = {
    "chatspatial": COBALT,
    "chatspatial_single": COBALT_MID,
    "stagent": RUST,
    "spatialagent": SLATE,
}
SYSTEM_FILL = {
    "chatspatial": COBALT,
    "chatspatial_single": COBALT_MID,
    "stagent": RUST,
    "spatialagent": SLATE,
}
SYSTEM_MARKERS = {
    "chatspatial": "o",
    "chatspatial_single": "D",
    "stagent": "s",
    "spatialagent": "^",
}

ABL_CONDITIONS = ["full_schema", "bare_schema", "no_schema"]
ABL_COND_COLORS = {
    "full_schema": COBALT,
    "bare_schema": COBALT_MID,
    "no_schema": COBALT_LIGHT,
}
ABL_TASKS = ["spatial_domains", "svg_detection", "deconvolution"]
ABL_TASK_DISPLAY = {
    "spatial_domains": "Spatial domains",
    "svg_detection": "Spatially variable genes",
    "deconvolution": "Deconvolution",
}
ABL_CONC_METRIC_LABEL = {
    "spatial_domains": "ARI",
    "svg_detection": "Jaccard@100",
    "deconvolution": "Pearson $r$",
}

# Anatomical layer palette for Panel c (L1 -> L6 + WM, plus extra clusters k > 7)
LAYER_NAMES = ["L1", "L2", "L3", "L4", "L5", "L6", "WM"]
LAYER_COLORS = {
    0: "#E64B35",  # L1: coral red
    1: "#F39B7F",  # L2: warm orange-peach
    2: "#E69F00",  # L3: amber gold
    3: "#4DBBD5",  # L4: sky cyan
    4: "#00A087",  # L5: emerald green
    5: "#2B5B84",  # L6: deep navy blue
    6: "#3B2854",  # WM: dark violet-purple
    7: "#CC79A7",  # Extra cluster 8 (over-split k>7): magenta-rose
    8: "#CC79A7",  # Extra cluster 9 (over-split k>7): magenta-rose
    -1: "#EAEAEA", # Unannotated spot
}

# ── Paths ─────────────────────────────────────────────────────────
FIGURE_DIR = Path(__file__).resolve().parent
EXP_DIR = FIGURE_DIR.parent / "experiments"
SOURCE_DIR = FIGURE_DIR.parent / "source_data"
SOURCE_DIR.mkdir(exist_ok=True)

ABL_DATA_DIR = EXP_DIR / "round1" / "results" / "ablation"
H2H_DIR = EXP_DIR / "refusals_and_head_to_head" / "results" / "h2h_v159"
H2H_QWEN_DIR = EXP_DIR / "refusals_and_head_to_head" / "results" / "h2h_qwen38"
H2H_QWEN_LIVE_DIR = EXP_DIR / "refusals_and_head_to_head" / "results" / "h2h_qwen38_audit2"


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def bootstrap_ci(
    values, n_boot: int = 10_000, ci: float = 0.95, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n <= 1:
        m = float(arr[0]) if n == 1 else np.nan
        return m, np.nan, np.nan
    boot = np.array([rng.choice(arr, size=n, replace=True).mean() for _ in range(n_boot)])
    alpha = (1 - ci) / 2
    return float(arr.mean()), float(np.percentile(boot, 100 * alpha)), float(np.percentile(boot, 100 * (1 - alpha)))


# ── Layout helpers (millimetres from top-left) ────────────────────
def ax_mm(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    fw, fh = fig.get_size_inches() * 25.4
    return fig.add_axes([x / fw, 1 - (y + h) / fh, w / fw, h / fh])


def text_mm(fig: plt.Figure, x: float, y: float, s: str, **kw):
    fw, fh = fig.get_size_inches() * 25.4
    return fig.text(x / fw, 1 - y / fh, s, **kw)


def finish_axis(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", labelsize=FS_TICK, pad=1.5)
    ax.xaxis.label.set_size(FS_LABEL)
    ax.yaxis.label.set_size(FS_LABEL)


def panel_letters(fig: plt.Figure, items: list[tuple[plt.Axes, str, float]], y_mm: float) -> None:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fw_px = fig.bbox.width
    fw, fh = fig.get_size_inches() * 25.4
    for ax, letter, dx in items:
        x0 = ax.get_tightbbox(r).x0 / fw_px
        fig.text(
            max(x0 + dx / fw, 0.005),
            1 - y_mm / fh,
            letter,
            **{**PANEL_LABEL_FONT, "color": INK},
            va="baseline",
            ha="left",
        )


def build_figure2() -> None:
    H_MM = 175.0
    fig = plt.figure(figsize=(DOUBLE_COL, H_MM / 25.4))

    # Row vertical positions (mm from top)
    R1_Y, R1_H = 10.5, 49.5
    R2_Y, R2_H = 72.5, 29.5
    R3_Y, R3_H = 119.5, 43.5

    # ═════════════════════════════════════════════════════════════════
    # Load H2H benchmark data (Panels a, b, d) — v1.7.0 (30-seed SpaGCN EV + live Qwen audit2)
    # ═════════════════════════════════════════════════════════════════
    h2h_runs = pd.read_csv(H2H_DIR / "h2h_per_run_audit2.csv", dtype={"section": str})
    h2h_xrep = pd.read_csv(H2H_DIR / "h2h_cross_rep_audit2.csv", dtype={"section": str})
    h2h_ev = pd.read_csv(H2H_DIR / "h2h_per_run_labelfree.csv", dtype={"section": str})
    h2h_ev = h2h_ev[h2h_ev["mode"] == "off"].assign(
        system=lambda d: d["system"].map({"cs_agent_off": "chatspatial", "cs_single_off": "chatspatial_single"})
    )
    ev_map_ari = h2h_ev.set_index(["system", "section", "rep"])["ari"]
    ev_map_nmi = h2h_ev.set_index(["system", "section", "rep"])["nmi"]
    cs_mask = h2h_runs["system"].isin(["chatspatial", "chatspatial_single"])
    idx_cs = pd.MultiIndex.from_frame(h2h_runs.loc[cs_mask, ["system", "section", "rep"]])
    h2h_runs.loc[cs_mask, "ari"] = ev_map_ari.reindex(idx_cs).to_numpy()
    h2h_runs.loc[cs_mask, "nmi"] = ev_map_nmi.reindex(idx_cs).to_numpy()

    qwen_runs_live = pd.read_csv(H2H_QWEN_LIVE_DIR / "h2h_per_run.csv", dtype={"section": str})
    qwen_runs_single = pd.read_csv(H2H_QWEN_DIR / "h2h_per_run_audit2.csv", dtype={"section": str})
    qwen_runs_single = qwen_runs_single[qwen_runs_single["system"] == "chatspatial_single"].copy()
    seed_sec = pd.read_csv(H2H_DIR / "h2h_seed_per_section_audit2.csv", dtype={"section": str})
    auds_ari = seed_sec[seed_sec["n_domains_passed"] == 7].set_index("section")["AUDS_single_mean"]
    auds_nmi = (
        h2h_ev[(h2h_ev["system"] == "chatspatial_single") & (h2h_ev["method"] == "spagcn")]
        .groupby("section")["nmi"].first()
    )
    qwen_runs_single["ari"] = qwen_runs_single["section"].map(auds_ari)
    qwen_runs_single["nmi"] = qwen_runs_single["section"].map(auds_nmi)
    qwen_runs = pd.concat(
        [qwen_runs_live[qwen_runs_live["system"] != "chatspatial_single"], qwen_runs_single],
        ignore_index=True,
    )

    qwen_xrep_live = pd.read_csv(H2H_QWEN_LIVE_DIR / "h2h_cross_rep.csv", dtype={"section": str})
    qwen_xrep_single = pd.read_csv(H2H_QWEN_DIR / "h2h_cross_rep_audit2.csv", dtype={"section": str})
    qwen_xrep = pd.concat(
        [
            qwen_xrep_live[qwen_xrep_live["system"] != "chatspatial_single"],
            qwen_xrep_single[qwen_xrep_single["system"] == "chatspatial_single"],
        ],
        ignore_index=True,
    )
    with open(H2H_QWEN_LIVE_DIR / "h2h_summary.json") as f:
        qwen_sum = json.load(f)
    with open(H2H_QWEN_DIR / "h2h_summary_audit2.json") as f:
        qwen_sum_single = json.load(f)
    qwen_sum["systems"]["chatspatial_single"] = qwen_sum_single["systems"]["chatspatial_single"]
    qwen_sum["systems"]["chatspatial_single"]["ari_mean"] = float(qwen_runs_single["ari"].mean())
    qwen_sum["systems"]["chatspatial_single"]["ari_itt_mean"] = float(qwen_runs_single["ari"].mean())

    H2H_SYSTEMS = ["chatspatial", "chatspatial_single", "stagent", "spatialagent"]
    section_means = h2h_runs.groupby(["system", "section"]).ari.mean().reset_index()
    qwen_runs_itt = qwen_runs.assign(ari_itt=qwen_runs["ari"].fillna(0.0))
    qwen_section_means = (
        qwen_runs_itt.groupby(["system", "section"])
        .agg(
            ari=("ari_itt", "mean"),
            ari_completed=("ari", "mean"),
            n_scored=("ari", lambda s: int(s.notna().sum())),
        )
        .reset_index()
    )

    def summarize_h2h(sec_df: pd.DataFrame, xrep_df: pd.DataFrame, runs_df: pd.DataFrame, model_tag: str) -> pd.DataFrame:
        rng_b = np.random.default_rng(42)
        rows = []
        for sys in H2H_SYSTEMS:
            acc = sec_df[sec_df["system"] == sys].set_index("section")["ari"]
            rep = xrep_df[xrep_df["system"] == sys].set_index("section")["xrep_ari"]
            secs = acc.index.values
            boots_a, boots_r = [], []
            for _ in range(10_000):
                r = rng_b.choice(secs, len(secs), replace=True)
                boots_a.append(acc.loc[r].mean())
                boots_r.append(rep.loc[r].mean())
            a, c = acc.mean(), rep.mean()
            a_lo, a_hi = np.percentile(boots_a, [2.5, 97.5])
            c_lo, c_hi = np.percentile(boots_r, [2.5, 97.5])
            sub_r = runs_df[runs_df["system"] == sys]
            n_scorable = int(sub_r["ari"].notna().sum())
            n_total = int(len(sub_r))
            rows.append({
                "model": model_tag,
                "system": sys,
                "n_sections": len(secs),
                "n_scorable": n_scorable,
                "n_total": n_total,
                "mean_ari": a,
                "mean_ari_ci_lo": a_lo,
                "mean_ari_ci_hi": a_hi,
                "xrep_ari": c,
                "xrep_ari_ci_lo": c_lo,
                "xrep_ari_ci_hi": c_hi,
            })
        return pd.DataFrame(rows).set_index("system")

    b_summary = summarize_h2h(section_means, h2h_xrep, h2h_runs, "Claude Sonnet 5.5")
    b_summary_qwen = summarize_h2h(qwen_section_means, qwen_xrep, qwen_runs, "Qwen3.8 27B")

    # ═════════════════════════════════════════════════════════════════
    # Panel a: Per-section ARI & completion (Sonnet 5.5 vs Qwen3.8 27B)
    # ═════════════════════════════════════════════════════════════════
    ax_a1 = ax_mm(fig, 12.5, R1_Y, 47.0, R1_H)
    ax_a2 = ax_mm(fig, 62.5, R1_Y, 47.0, R1_H)
    ax_a = ax_a1

    A_TICK = {
        "chatspatial": "ChatSpatial\nagent",
        "chatspatial_single": "ChatSpatial\nsingle call",
        "stagent": "STAgent",
        "spatialagent": "SpatialAgent",
    }
    PT_X = -0.14
    MEAN_X = 0.16

    for sub_ax, sec_df, summ_df, title_str, is_left in [
        (ax_a1, section_means, b_summary, "Claude Sonnet 5.5 (commercial API)", True),
        (ax_a2, qwen_section_means, b_summary_qwen, "Qwen3.8 27B (local open-weight)", False),
    ]:
        sub_ax.text(
            0.5, 1.055, title_str, transform=sub_ax.transAxes,
            fontsize=6.1, fontweight="bold", color=INK, ha="center", va="bottom",
        )
        sub_ax.plot(
            [0.02, 0.98], [1.025, 1.025], transform=sub_ax.transAxes,
            color=INK, lw=0.6, clip_on=False,
        )
        for i, sys in enumerate(H2H_SYSTEMS):
            d = sec_df[sec_df["system"] == sys].sort_values("ari")
            v = d["ari"].values
            off = ((np.arange(len(v)) % 4) - 1.5) * 0.055
            xs = i + PT_X + off
            pt_fc = SYSTEM_COLORS[sys] if is_left else "#FFFFFF"
            sub_ax.scatter(
                xs, v, s=10 if sys == "chatspatial_single" else 11,
                marker=SYSTEM_MARKERS[sys], facecolor=pt_fc,
                edgecolor=SYSTEM_COLORS[sys],
                linewidth=0.65 if not is_left else 0.3,
                alpha=0.88, zorder=3,
            )
            m, lo, hi = summ_df.loc[sys, ["mean_ari", "mean_ari_ci_lo", "mean_ari_ci_hi"]]
            n_ok, n_tot = int(summ_df.loc[sys, "n_scorable"]), int(summ_df.loc[sys, "n_total"])
            xm = i + MEAN_X
            sub_ax.plot(
                [xm, xm], [lo, hi], color=SYSTEM_COLORS[sys], lw=1.0,
                solid_capstyle="butt", zorder=4,
            )
            sub_ax.plot(
                [xm], [m], marker=SYSTEM_MARKERS[sys],
                ms=4.6 if sys == "chatspatial_single" else 5.0,
                mfc=SYSTEM_COLORS[sys] if is_left else "#FFFFFF",
                mec=SYSTEM_COLORS[sys], mew=1.05, zorder=5,
            )
            txt_y = m + 0.016 if (not is_left and sys == "chatspatial_single") else m
            sub_ax.text(
                xm + 0.08, txt_y, f"{m:.3f}", fontsize=5.5, va="center",
                ha="left", color=SYSTEM_COLORS[sys],
                fontweight="bold" if sys in ("chatspatial", "chatspatial_single") else "normal",
            )
            badge_col = RUST if n_ok < 115 else (COBALT if sys == "chatspatial" else (COBALT_MID if sys == "chatspatial_single" else INK_SOFT))
            sub_ax.text(
                i, 0.595, f"{n_ok}/{n_tot}", fontsize=5.2,
                fontweight="bold" if n_ok < 115 or sys.startswith("chatspatial") else "normal",
                color=badge_col, ha="center", va="bottom",
            )
        sub_ax.set_xlim(-0.48, len(H2H_SYSTEMS) - 0.32)
        sub_ax.set_ylim(0.0, 0.66)
        sub_ax.set_yticks([0.0, 0.2, 0.4, 0.6])
        sub_ax.spines["left"].set_bounds(0.0, 0.6)
        sub_ax.set_xticks(range(len(H2H_SYSTEMS)))
        sub_ax.set_xticklabels([A_TICK[s] for s in H2H_SYSTEMS])
        for t, s in zip(sub_ax.get_xticklabels(), H2H_SYSTEMS):
            t.set_color(SYSTEM_COLORS[s])
            t.set_fontsize(5.5)
            if s in ("chatspatial", "chatspatial_single"):
                t.set_fontweight("bold")
        sub_ax.tick_params(axis="x", length=0, pad=2.5)
        finish_axis(sub_ax)
        sub_ax.tick_params(axis="x", labelsize=5.5)
        if is_left:
            sub_ax.set_ylabel("ARI against expert layers (per section)")
            sub_ax.text(
                -0.44, 0.642, "Completed (12 sections × 10 reps):",
                fontsize=5.02, color=INK_SOFT, style="italic", ha="left", va="bottom",
            )
            sub_ax.plot([0.62, 1.55], [0.3808, 0.3808], color=COBALT_MID, lw=0.65, ls=(0, (2.2, 1.6)), zorder=1)
        else:
            sub_ax.set_yticklabels([])
            sub_ax.spines["left"].set_color(HAIRLINE)
            sub_ax.text(
                -0.44, 0.642, "Completed (failed runs scored as 0):",
                fontsize=5.02, color=INK_SOFT, style="italic", ha="left", va="bottom",
            )
            sub_ax.plot([0.62, 1.55], [0.3791, 0.3791], color=COBALT_MID, lw=0.65, ls=(0, (2.2, 1.6)), zorder=1)
            sub_ax.plot([1.48, 1.88], [0.382, 0.435], color=COBALT_MID, lw=0.45, zorder=1)
            sub_ax.text(
                2.58, 0.438, "Single-call concordance\n(0.381 vs 0.379)",
                fontsize=5.02, color=COBALT, style="italic", ha="center", va="bottom",
                linespacing=1.1, zorder=2,
            )

    # ═════════════════════════════════════════════════════════════════
    # Panel b: Accuracy vs. Cross-replicate ARI (redesigned, zero crossing lines)
    # ═════════════════════════════════════════════════════════════════
    ax_b = ax_mm(fig, 123.5, R1_Y, 54.0, R1_H)

    # Subtle shaded zone for high cross-replicate reproducibility (>= 0.75)
    ax_b.axhspan(0.75, 1.00, color="#F0F5FA", alpha=0.75, zorder=0)
    ax_b.axhline(0.75, color=COBALT_LIGHT, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax_b.text(
        0.085, 0.765, "Cross-replicate ARI \u2265 0.75",
        fontsize=5.0, color=COBALT, style="italic", ha="left", va="bottom", zorder=2,
    )

    for sys in H2H_SYSTEMS:
        r_son = b_summary.loc[sys]
        r_qwn = b_summary_qwen.loc[sys]
        col = SYSTEM_COLORS[sys]
        ms_son = 4.8 if sys == "chatspatial_single" else 5.5
        ms_qwn = 4.5 if sys == "chatspatial_single" else 4.8
        # Slight horizontal separation on near-identical single-call x so both filled & open diamonds show clearly
        dx_son = 0.004 if sys == "chatspatial_single" else 0.0
        dx_qwn = -0.004 if sys == "chatspatial_single" else 0.0

        # Sonnet 5.5 CIs + filled marker
        ax_b.plot(
            [r_son.mean_ari_ci_lo, r_son.mean_ari_ci_hi], [r_son.xrep_ari] * 2,
            color=col, lw=0.85, solid_capstyle="butt", zorder=3,
        )
        ax_b.plot(
            [r_son.mean_ari + dx_son] * 2, [r_son.xrep_ari_ci_lo, r_son.xrep_ari_ci_hi],
            color=col, lw=0.85, solid_capstyle="butt", zorder=3,
        )
        ax_b.plot(
            r_son.mean_ari + dx_son, r_son.xrep_ari, marker=SYSTEM_MARKERS[sys], ms=ms_son,
            mfc=col, mec=col, mew=0.95, clip_on=False, zorder=6,
        )

        # Qwen3.8 27B CIs + open marker
        ax_b.plot(
            [r_qwn.mean_ari_ci_lo, r_qwn.mean_ari_ci_hi], [r_qwn.xrep_ari] * 2,
            color=col, lw=0.65, alpha=0.75, solid_capstyle="butt", zorder=3,
        )
        ax_b.plot(
            [r_qwn.mean_ari + dx_qwn] * 2, [r_qwn.xrep_ari_ci_lo, r_qwn.xrep_ari_ci_hi],
            color=col, lw=0.65, alpha=0.75, solid_capstyle="butt", zorder=3,
        )
        ax_b.plot(
            r_qwn.mean_ari + dx_qwn, r_qwn.xrep_ari, marker=SYSTEM_MARKERS[sys], ms=ms_qwn,
            mfc="#FFFFFF", mec=col, mew=1.1, ls="none", clip_on=False, zorder=5,
        )

    # Purely vertical reproducibility-gain arrows (both measuring vertical Cross-replicate ARI gain!)
    # 1. Sonnet 5.5: STAgent (0.445, 0.538) -> ChatSpatial agent (0.456, 0.766) (+0.23)
    ax_b.plot([0.445, 0.482], [0.538, 0.538], color=COBALT, lw=0.5, ls=":", zorder=2)
    ax_b.plot([0.456, 0.482], [0.766, 0.766], color=COBALT, lw=0.5, ls=":", zorder=2)
    arr_son = FancyArrowPatch(
        (0.482, 0.542), (0.482, 0.762),
        arrowstyle="-|>,head_length=3.0,head_width=1.8",
        color=COBALT, lw=0.85, zorder=4,
    )
    ax_b.add_patch(arr_son)
    ax_b.text(
        0.488, 0.652, "+0.23",
        fontsize=5.05, color=COBALT, fontweight="bold", ha="left", va="center", zorder=6,
    )

    # 2. Qwen3.8 27B: SpatialAgent Qwen (0.215, 0.361) -> ChatSpatial agent Qwen (0.330, 0.485) (+0.12 vertical)
    ax_b.plot([0.215, 0.330], [0.361, 0.361], color=COBALT, lw=0.55, ls=":", zorder=2)
    arr_qwn = FancyArrowPatch(
        (0.330, 0.365), (0.330, 0.472),
        arrowstyle="-|>,head_length=2.8,head_width=1.7",
        color=COBALT, lw=0.8, ls=(0, (2.2, 1.4)), zorder=4,
    )
    ax_b.add_patch(arr_qwn)
    ax_b.text(
        0.338, 0.418, "+0.12",
        fontsize=5.05, color=COBALT, fontweight="bold", ha="left", va="center", zorder=6,
    )

    # Clean, well-separated text labels (zero overlaps)
    ax_b.plot(
        [0.302, 0.365], [0.935, 0.992],
        color=COBALT_MID, lw=0.5, zorder=4,
    )
    ax_b.text(
        0.298, 0.945,
        "ChatSpatial single call\n(0.990 Sonnet / 1.000 Qwen)",
        fontsize=5.1, color=COBALT_MID, fontweight="bold", ha="right", va="top", zorder=6,
    )
    ax_b.text(
        0.432, 0.785,
        "ChatSpatial agent\n(0.766)",
        fontsize=5.2, color=COBALT, fontweight="bold", ha="right", va="bottom", zorder=6,
    )
    ax_b.text(
        0.318, 0.505,
        "ChatSpatial agent\nQwen (0.485)",
        fontsize=5.0, color=COBALT, ha="right", va="bottom", zorder=6,
    )
    ax_b.text(
        0.388, 0.635,
        "SpatialAgent (0.625)",
        fontsize=5.1, color=SLATE, ha="right", va="bottom", zorder=6,
    )
    ax_b.text(
        0.445, 0.495,
        "STAgent (0.538)",
        fontsize=5.1, color=RUST, ha="center", va="top", zorder=6,
    )
    ax_b.text(
        0.232, 0.330,
        "SpatialAgent Qwen (0.361)",
        fontsize=5.0, color=SLATE, ha="left", va="top", zorder=6,
    )
    ax_b.text(
        0.118, 0.245,
        "STAgent Qwen (0.264)",
        fontsize=5.0, color=RUST, ha="left", va="top", zorder=6,
    )

    # Backbone legend above Panel b
    ax_b.plot(
        [0.02], [1.055], marker="o", ms=4.4, mfc=INK, mec=INK, mew=0.8,
        transform=ax_b.transAxes, clip_on=False,
    )
    ax_b.text(
        0.055, 1.055, "Sonnet 5.5 (filled)", transform=ax_b.transAxes,
        fontsize=5.3, color=INK, va="center", ha="left", clip_on=False,
    )
    ax_b.plot(
        [0.48], [1.055], marker="o", ms=4.2, mfc="#FFFFFF", mec=INK, mew=1.0,
        transform=ax_b.transAxes, clip_on=False,
    )
    ax_b.text(
        0.515, 1.055, "Qwen3.8 27B (open)", transform=ax_b.transAxes,
        fontsize=5.3, color=INK, va="center", ha="left", clip_on=False,
    )

    ax_b.axhline(1.0, color=HAIRLINE, lw=0.4, ls=(0, (2, 2)), zorder=1)
    ax_b.set_xlim(0.07, 0.54)
    ax_b.set_ylim(0.18, 1.065)
    ax_b.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax_b.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.spines["left"].set_bounds(0.2, 1.0)
    ax_b.set_xlabel("Mean ARI against expert layers")
    ax_b.set_ylabel("Cross-replicate ARI")
    finish_axis(ax_b)

    # Save source data for Panels a and b
    trials_son = h2h_runs[h2h_runs["system"].isin(H2H_SYSTEMS)][
        ["system", "section", "rep", "finished", "timed_out", "verified", "method", "ari", "nmi", "n_scored"]
    ].assign(model="Claude Sonnet 5.5")
    trials_qwn = qwen_runs[qwen_runs["system"].isin(H2H_SYSTEMS)][
        ["system", "section", "rep", "finished", "timed_out", "verified", "method", "ari", "nmi", "n_scored"]
    ].assign(model="Qwen3.8 27B")
    published_floats(pd.concat([trials_son, trials_qwn], ignore_index=True).sort_values(
        ["model", "system", "section", "rep"]
    )).to_csv(SOURCE_DIR / "Fig2ab_h2h_trials.csv", index=False)

    sec_son = (
        section_means.merge(
            h2h_runs.groupby(["system", "section"]).ari.count().rename("n_scored_runs").reset_index(),
            on=["system", "section"],
        )
        .merge(h2h_xrep, on=["system", "section"], how="left")
        .rename(columns={"ari": "mean_ari", "n_pairs": "xrep_n_pairs"})
        .query("system in @H2H_SYSTEMS")
        .assign(model="Claude Sonnet 5.5")
    )
    sec_qwn = (
        qwen_section_means[["system", "section", "ari", "n_scored"]]
        .rename(columns={"ari": "mean_ari", "n_scored": "n_scored_runs"})
        .merge(qwen_xrep, on=["system", "section"], how="left")
        .rename(columns={"n_pairs": "xrep_n_pairs"})
        .query("system in @H2H_SYSTEMS")
        .assign(model="Qwen3.8 27B")
    )
    published_floats(pd.concat([sec_son, sec_qwn], ignore_index=True).sort_values(
        ["model", "system", "section"]
    )).to_csv(SOURCE_DIR / "Fig2ab_h2h_sections.csv", index=False)
    published_floats(pd.concat([b_summary.reset_index(), b_summary_qwen.reset_index()], ignore_index=True)).to_csv(
        SOURCE_DIR / "Fig2b_h2h_summary.csv", index=False
    )

    # ═════════════════════════════════════════════════════════════════
    # Row 2 — Panel c: DLPFC Section 151673 Spatial Domain Maps
    # ═════════════════════════════════════════════════════════════════
    maps_df = pd.read_csv(H2H_DIR / "fig2c_151673_spatial_maps_audit2.csv", index_col=0)
    with open(H2H_DIR / "fig2c_151673_metrics_audit2.json") as f:
        maps_meta = json.load(f)
    maps_df.to_csv(SOURCE_DIR / "Fig2c_151673_spatial_domains.csv")

    # Coordinate orientation: spatial_x horizontal, -spatial_y vertical (standard DLPFC orientation)
    sx = maps_df["spatial_x"].values
    sy = -maps_df["spatial_y"].values

    # 10 maps across 180 mm width (true slice aspect ratio ~1.22:1, so W=15.2 -> H=12.8 mm):
    MAP_Y = R2_Y + 5.4
    MAP_H = 12.8

    ax_gt = ax_mm(fig, 4.8, MAP_Y, 16.5, MAP_H)
    ax_c = ax_gt  # anchor for panel letter 'c'

    def plot_cortex_map(ax: plt.Axes, codes: np.ndarray, pt_size: float = 1.15) -> None:
        c_hex = [LAYER_COLORS.get(int(c), "#CCCCCC") for c in codes]
        ax.scatter(
            sx, sy, c=c_hex, s=pt_size, marker="o", edgecolors="none",
             rasterized=True, zorder=2,
        )
        ax.set_aspect("equal")
        ax.axis("off")

    plot_cortex_map(ax_gt, maps_df["gt_code"].values, pt_size=1.45)
    # Physical 1 mm scale bar (20.0 Visium array_col units = 10 horizontal 100-um pitches = 1.0 mm)
    sb_x1 = float(sx.max()) - 1.0
    sb_x0 = sb_x1 - 20.0
    sb_y = float(sy.min()) - 4.5
    ax_gt.plot([sb_x0, sb_x1], [sb_y, sb_y], color=INK, lw=1.1, solid_capstyle="butt", clip_on=False, zorder=5)
    ax_gt.text(
        (sb_x0 + sb_x1) / 2.0, sb_y - 2.2, "1 mm",
        fontsize=5.0, color=INK, ha="center", va="top", clip_on=False,
    )
    ax_gt.text(
        0.5, 1.04, "Ground truth\n(DLPFC 151673)",
        transform=ax_gt.transAxes, fontsize=5.5, fontweight="bold",
        color=INK, ha="center", va="bottom",
    )
    ax_gt.text(
        0.34, -0.05, "L1\u2013L6, WM",
        transform=ax_gt.transAxes, fontsize=5.0, color=INK_SOFT,
        ha="center", va="top",
    )

    groups_spec = [
        (
            "ChatSpatial (schema-enforced)",
            COBALT,
            26.5,
            [
                ("cs_rep1", "Rep 1 (STAGATE)", "k = 7 · ARI = 0.64"),
                ("cs_rep2", "Rep 2 (STAGATE)", "k = 7 · ARI = 0.64"),
                ("cs_rep3", "Rep 3 (GraphST)", "k = 7 · ARI = 0.38"),
            ],
            "Preserved laminar strips across replicates",
        ),
        (
            "STAgent (code-generating)",
            RUST,
            78.0,
            [
                ("st_rep1", "Rep 1 (GMM)", "k = 7 · ARI = 0.31"),
                ("st_rep2", "Rep 2 (Leiden, 0.6)", "k = 8 · ARI = 0.29"),
                ("st_rep3", "Rep 3 (KMeans)", "k = 7 · ARI = 0.19"),
            ],
            "Merged L2\u2013L4 / fragmented boundaries",
        ),
        (
            "SpatialAgent (code-generating)",
            SLATE,
            129.5,
            [
                ("sa_rep1", "Rep 1 (coord PCA)", "k = 7 · ARI = 0.32"),
                ("sa_rep2", "Rep 2 (Leiden, 0.8)", "k = 9 · ARI = 0.34"),
                ("sa_rep3", "Rep 3 (Leiden, 0.3)", "k = 5 · ARI = 0.32"),
            ],
            "Geometric distortion / over-split (k=9) or lost (k=5)",
        ),
    ]

    MAP_W = 15.2
    MAP_STEP = 16.0
    fw, fh = fig.get_size_inches() * 25.4

    for grp_title, grp_col, x_start, rep_list, footer_note in groups_spec:
        grp_w = 2 * MAP_STEP + MAP_W
        # Group header text + colored rule
        text_mm(
            fig, x_start + grp_w / 2.0, R2_Y + 0.4, grp_title,
            fontsize=6.0, fontweight="bold", color=grp_col, ha="center", va="bottom",
        )
        fig.add_artist(
            Rectangle(
                (x_start / fw, 1 - (R2_Y + 1.5) / fh),
                grp_w / fw, 0.45 / fh,
                transform=fig.transFigure, fc=grp_col, ec="none",
            )
        )
        for j, (col_key, rep_title, metric_str) in enumerate(rep_list):
            mx = x_start + j * MAP_STEP
            ax_m = ax_mm(fig, mx, MAP_Y, MAP_W, MAP_H)
            plot_cortex_map(ax_m, maps_df[col_key].values, pt_size=1.2)
            ax_m.text(
                0.5, 1.05, rep_title,
                transform=ax_m.transAxes, fontsize=5.0, fontweight="bold",
                color=INK, ha="center", va="bottom",
            )
            ax_m.text(
                0.5, -0.05, metric_str,
                transform=ax_m.transAxes, fontsize=5.0,
                color=grp_col if grp_col == COBALT else INK_SOFT,
                fontweight="bold" if grp_col == COBALT else "normal",
                ha="center", va="top",
            )
        # Single-line summary callout beneath k = 7 · ARI
        text_mm(
            fig, x_start + grp_w / 2.0, MAP_Y + MAP_H + 4.2, footer_note,
            fontsize=5.4, color=grp_col, ha="center", va="top",
            fontweight="bold" if grp_col == COBALT else "normal",
        )

    # Compact 2-row horizontal layer color legend directly beneath Ground Truth map (well-spaced columns)
    leg_items = [
        (0, "L1"), (1, "L2"), (2, "L3"), (3, "L4"), (4, "L5"),
        (5, "L6"), (6, "WM"), (7, "k>7"), (-1, "NA"),
    ]
    for k_i, (idx_code, l_name) in enumerate(leg_items):
        row_i = 0 if k_i < 5 else 1
        col_i = k_i if k_i < 5 else (k_i - 5)
        col_step = 5.3 if row_i == 0 else 6.6
        lx = 2.0 + col_i * col_step
        ly = MAP_Y + MAP_H + 4.0 + row_i * 2.8
        fig.add_artist(
            Rectangle(
                (lx / fw, 1 - (ly + 1.5) / fh),
                1.5 / fw, 1.45 / fh,
                transform=fig.transFigure, fc=LAYER_COLORS[idx_code],
                ec="#BDBDBD" if idx_code == -1 else "none",
                lw=0.35 if idx_code == -1 else 0,
            )
        )
        text_mm(
            fig, lx + 1.8, ly + 0.72, l_name,
            fontsize=5.02, color=INK, va="center", ha="left",
        )

    # ═════════════════════════════════════════════════════════════════
    # Row 3 Left — Panel d: Invocation-level method selection (120 runs)
    # ═════════════════════════════════════════════════════════════════
    ax_d = ax_mm(fig, 29.0, R3_Y, 63.0, R3_H)

    qwen_agent_mc = dict(qwen_sum["systems"]["chatspatial"]["method_counts"])
    # Merge 'default' (omitted method parameter -> schema default SpaGCN) into 'spagcn'
    qwen_agent_mc["spagcn"] = int(qwen_agent_mc.get("spagcn", 0)) + int(qwen_agent_mc.pop("default", 0))

    d_rows = [
        ("Claude Sonnet 5.5\n(ChatSpatial agent)", {"spagcn": 66, "stagate": 53, "graphst": 1}),
        ("Qwen3.8 27B\n(ChatSpatial agent)", qwen_agent_mc),
        ("Claude Sonnet 5.5\n(ChatSpatial single call)", {"spagcn": 119, "stagate": 1}),
        ("Qwen3.8 27B\n(ChatSpatial single call)", qwen_sum["systems"]["chatspatial_single"]["method_counts"]),
    ]
    method_order = [
        ("spagcn", "SpaGCN (default)", NAVY_METHOD),
        ("stagate", "STAGATE", TEAL),
        ("graphst", "GraphST", GOLD),
        ("banksy", "BANKSY", RUST),
        ("leiden", "Leiden", GREY_METHOD),
        ("none", "No domain call", GREY_LIGHT),
    ]

    y_pos = np.arange(len(d_rows))
    bar_h = 0.56
    source_d_rows = []
    for yi, (label, counts) in enumerate(d_rows):
        left = 0.0
        for m_key, m_disp, col in method_order:
            c = int(counts.get(m_key, 0))
            if c <= 0:
                continue
            pct = 100.0 * c / 120.0
            ax_d.barh(
                yi, pct, left=left, height=bar_h,
                color=col, edgecolor="white", linewidth=0.5, zorder=3,
            )
            if pct >= 4.5:
                txt_col = "white" if m_key in ("spagcn", "stagate", "banksy", "leiden") else INK
                ax_d.text(
                    left + pct / 2.0, yi, f"{c}",
                    ha="center", va="center", fontsize=5.3,
                    fontweight="bold" if m_key in ("spagcn", "stagate") else "normal",
                    color=txt_col, zorder=4,
                )
            left += pct
            source_d_rows.append({
                "condition": label.replace("\n", " "),
                "method": m_disp,
                "runs": c,
                "total_runs": 120,
                "percentage": round(pct, 2),
            })

    ax_d.axhline(1.5, color=HAIRLINE, lw=0.6, ls=(0, (3, 2)), zorder=2)
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([r[0] for r in d_rows], fontsize=5.6, color=INK)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 100)
    ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Share of 120 DLPFC runs (%; run count inside bar)")
    finish_axis(ax_d)
    ax_d.tick_params(axis="y", length=0, pad=2.5)

    handles_d = [
        Patch(facecolor=col, edgecolor="#BDBDBD" if m_key == "none" else "white",
              linewidth=0.4, label=m_disp)
        for m_key, m_disp, col in method_order
    ]
    ax_d.legend(
        handles=handles_d, loc="lower left", bbox_to_anchor=(-0.06, 1.015),
        ncol=3, frameon=False, fontsize=5.15, handlelength=0.9, handletextpad=0.35,
        columnspacing=0.65,
    )
    text_mm(
        fig, 29.0 + 31.5, R3_Y - 10.6, "DLPFC · 12 sections × 10 replicates",
        fontsize=5.5, fontweight="bold", color=INK, ha="center", va="bottom",
    )
    fig.add_artist(
        Rectangle((29.0 / fw, 1 - (R3_Y - 9.7) / fh), 63.0 / fw, 0.35 / fh,
                  transform=fig.transFigure, fc=INK, ec="none")
    )
    pd.DataFrame(source_d_rows).to_csv(SOURCE_DIR / "Fig2d_method_selection.csv", index=False)

    # ═════════════════════════════════════════════════════════════════
    # Row 3 Right — Panel e: Cross-LLM downstream output concordance
    # ═════════════════════════════════════════════════════════════════
    e2e_abl_df = pd.read_csv(ABL_DATA_DIR / "e2e" / "ablation_e2e_results_audit2.csv")
    conc_df = pd.read_csv(ABL_DATA_DIR / "analysis" / "ablation_metrics_bootstrap_audit2_fixiso.csv")
    e2e_abl_df.to_csv(SOURCE_DIR / "Fig2e_ablation_e2e.csv", index=False)
    conc_df.to_csv(SOURCE_DIR / "Fig2e_concordance.csv", index=False)

    abl_exec_n = {}
    for cond in ABL_CONDITIONS:
        for task in ABL_TASKS:
            sub = e2e_abl_df[(e2e_abl_df["condition"] == cond) & (e2e_abl_df["task_id"] == task)]
            total = sub["n_trials"].sum()
            successes = (sub["exec_success_rate"] * sub["n_trials"]).sum()
            abl_exec_n[(cond, task)] = (int(round(successes)), int(total))

    abl_conc_data = {}
    for cond in ABL_CONDITIONS:
        for task in ABL_TASKS:
            row = conc_df[
                (conc_df["condition"] == cond)
                & (conc_df["model"] == "all_models")
                & (conc_df["task"] == task)
            ]
            if len(row) == 0:
                abl_conc_data[(cond, task)] = (np.nan, np.nan, np.nan, 0)
                continue
            row = row.iloc[0]
            n = int(row["n_runs"])
            if task == "spatial_domains":
                abl_conc_data[(cond, task)] = (row["ari_mean"], row["ari_ci_lo"], row["ari_ci_hi"], n)
            elif task == "svg_detection":
                abl_conc_data[(cond, task)] = (row["jaccard_mean"], row["jaccard_ci_lo"], row["jaccard_ci_hi"], n)
            elif task == "deconvolution":
                abl_conc_data[(cond, task)] = (row["pearson_mean"], row["pearson_ci_lo"], row["pearson_ci_hi"], n)

    ax_e = ax_mm(fig, 110.0, R3_Y, 67.5, R3_H)
    BW = 0.22
    OFF3 = np.array([-(BW + 0.045), 0.0, BW + 0.045])
    x3 = np.arange(len(ABL_TASKS))

    for i, cond in enumerate(ABL_CONDITIONS):
        means, lo_e, hi_e, hatches = [], [], [], []
        for t in ABL_TASKS:
            m, lo, hi, _ = abl_conc_data[(cond, t)]
            means.append(m if not np.isnan(m) else 0)
            lo_e.append(m - lo if not np.isnan(lo) else 0)
            hi_e.append(hi - m if not np.isnan(hi) else 0)
            n_s, n_t = abl_exec_n.get((cond, t), (0, 30))
            hatches.append(n_s / n_t < 0.50 if n_t > 0 else False)
        for xx, hh, ht in zip(x3 + OFF3[i], means, hatches):
            ax_e.bar(
                xx, hh, BW, color=ABL_COND_COLORS[cond],
                edgecolor=COBALT_MID if ht else "none",
                linewidth=0.4 if ht else 0,
                hatch="//////" if ht else None, zorder=3,
            )
        ax_e.errorbar(
            x3 + OFF3[i], means, yerr=[lo_e, hi_e], fmt="none", ecolor=INK,
            elinewidth=0.6, capsize=0, zorder=4,
        )
        for j, t in enumerate(ABL_TASKS):
            n_s, n_t = abl_exec_n.get((cond, t), (0, 30))
            m, _, hi, _ = abl_conc_data[(cond, t)]
            top_y = (hi if not np.isnan(hi) else (m if not np.isnan(m) else 0.0)) + 0.025
            is_low_exec = (n_t > 0 and n_s / n_t < 0.50)
            lbl_cnt = f"{n_s}/{n_t}*" if is_low_exec else f"{n_s}/{n_t}"
            ax_e.text(
                x3[j] + OFF3[i], top_y, lbl_cnt, fontsize=5.5 if is_low_exec else 5.3,
                color=RUST if is_low_exec else INK_SOFT,
                fontweight="bold" if is_low_exec else "normal",
                ha="center", va="bottom",
            )

    ax_e.set_xticks(x3)
    ax_e.set_xticklabels([f"{ABL_TASK_DISPLAY[t]}\n({ABL_CONC_METRIC_LABEL[t]})" for t in ABL_TASKS])
    ax_e.set_xlim(-0.52, len(ABL_TASKS) - 0.48)
    ax_e.set_ylim(0, 1.21)
    ax_e.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_e.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    ax_e.spines["left"].set_bounds(0, 1.0)
    ax_e.set_ylabel("Cross-model concordance")
    finish_axis(ax_e)
    ax_e.tick_params(axis="x", length=0)
    ax_e.text(
        1.0, 1.135, "Minimal bars: surviving calls omitted method \u2192 default fallback",
        fontsize=5.02, color=INK_SOFT, style="italic", ha="center", va="bottom",
    )

    # Cohort & LLM context banner above Panel e (resolving DLPFC -> OSCC + 3 LLMs transition!)
    text_mm(
        fig, 110.0 + 33.75, R3_Y - 10.6,
        "OSCC Sample 1 · 3 LLMs (Gemini 2.5, Haiku 4.5, GPT-5.4; T = 1.0)",
        fontsize=5.35, fontweight="bold", color=INK, ha="center", va="bottom",
    )
    fig.add_artist(
        Rectangle((110.0 / fw, 1 - (R3_Y - 9.7) / fh), 67.5 / fw, 0.35 / fh,
                  transform=fig.transFigure, fc=INK, ec="none")
    )

    # Compact 2x2 schema legend above Panel e (defining Full / Bare / Minimal tiers)
    entries = [
        (ABL_COND_COLORS["full_schema"], "none", None, "Full (types + guidance)"),
        (ABL_COND_COLORS["bare_schema"], "none", None, "Bare (types + enums)"),
        (ABL_COND_COLORS["no_schema"], "none", None, "Minimal (names only)"),
        (COBALT_LIGHT, COBALT_MID, "//////", "*Completed < 50%"),
    ]
    coords = [
        (109.5, R3_Y - 6.8),
        (145.5, R3_Y - 6.8),
        (109.5, R3_Y - 3.0),
        (145.5, R3_Y - 3.0),
    ]
    for (fc, ec, ht, label), (kx, ky) in zip(entries, coords):
        fig.add_artist(
            Rectangle(
                (kx / fw, 1 - (ky + 1.0) / fh), 2.3 / fw, 1.9 / fh,
                transform=fig.transFigure, fc=fc, ec=ec, lw=0.4 if ht else 0, hatch=ht,
            )
        )
        text_mm(fig, kx + 2.9, ky, label, fontsize=5.15, color=INK, va="center", ha="left")

    # ── Panel letters (aligned left-column plumb line at x = 2.0 mm) ──
    for lx_mm, ly_mm, letter in [
        (2.0, 4.2, "a"),
        (114.0, 4.2, "b"),
        (2.0, R2_Y - 0.5, "c"),
        (2.0, R3_Y - 10.6, "d"),
        (100.5, R3_Y - 10.6, "e"),
    ]:
        fig.text(
            lx_mm / fw,
            1 - ly_mm / fh,
            letter,
            **{**PANEL_LABEL_FONT, "color": INK},
            va="baseline",
            ha="left",
        )

    sizes = [
        t.get_fontsize() for t in fig.findobj(plt.Text)
        if t.get_text().strip() and t.get_visible()
    ]
    print(f"figure2: min font {min(sizes):.2f} pt at {fig.get_size_inches()[0] * 25.4:.0f} mm")

    for ext in ("pdf", "png"):
        out = FIGURE_DIR / f"figure2.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
        print(f"Saved: {out.name}")
    plt.close(fig)


if __name__ == "__main__":
    build_figure2()
