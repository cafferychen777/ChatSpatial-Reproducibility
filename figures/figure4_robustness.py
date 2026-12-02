"""
Figure 4: schema-derived parameter spaces make robustness analysis and
cross-platform method comparison systematic (experiment A).

Inputs are small tables exported on arseven from the final ChatSpatial 1.5.5
stages (dlpfc155, noise155, platforms155) by scripts/expA/export_figA.py:
    paper/data/expA/strategy_scores_all.csv   ARI of each strategy per sample and method
    paper/data/expA/sensitivity_dlpfc.csv     min/median/max ARI over schema-valid configurations
    paper/data/expA/noise_retention.csv       paired ARI retention under data degradation
    paper/data/expA/platform_method_means.csv mean ARI per platform, strategy and method

Paper-wide style: Direction A ("Ink & Cobalt", figure_style.py). Methods take
METHOD_COLORS (spatial methods tinted, graph clustering in greys), strategies
STRATEGY_COLORS (schema defaults cobalt, publication settings grey), and the
platform heatmap CMAP_SEQUENTIAL. Series are labelled directly on the data.

Output: paper/figures/figure4.pdf/.png and source data in paper/source_data/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd

from figure_style import (
    CMAP_SEQUENTIAL,
    COBALT,
    COBALT_LIGHT,
    COBALT_MID,
    DOUBLE_COL,
    HAIRLINE,
    INK,
    INK_SOFT,
    METHOD_COLORS,
    NEUTRAL_LIGHT,
    PANEL_LABEL_FONT,
    RUST,
    STRATEGY_COLORS,
    apply_style,
)

ROOT = Path(__file__).resolve().parents[1]
EXPA = ROOT / "experiments" / "robustness" / "results"
FIG_DIR = ROOT / "figures"
SOURCE_DIR = ROOT / "source_data"

# Source-data order (unchanged) and plotting order (spatial methods, then graph clustering).
METHODS = [
    ("spagcn", "SpaGCN"),
    ("leiden", "Leiden"),
    ("louvain", "Louvain"),
    ("stagate", "STAGATE"),
    ("graphst", "GraphST"),
    ("banksy", "BANKSY"),
]
PLOT_METHODS = [
    ("spagcn", "SpaGCN"),
    ("stagate", "STAGATE"),
    ("graphst", "GraphST"),
    ("banksy", "BANKSY"),
    ("leiden", "Leiden"),
    ("louvain", "Louvain"),
]
METHOD_GROUPS = [(0, 3, "Spatial-embedding models"), (4, 5, "Neighborhood-graph\nclustering")]
# key, display name, marker, filled, marker size
STRATEGIES = [
    ("expert", "Publication settings", "s", True, 3.6),
    ("default", "Schema defaults", "o", True, 4.0),
    ("oracle", "Best configuration", "^", False, 4.3),
]
# condition, tick label, group
NOISE = [
    ("umi0.5", "50%", "thin"),
    ("umi0.25", "25%", "thin"),
    ("umi0.1", "10%", "thin"),
    ("drop0.1", "90%", "drop"),
    ("drop0.3", "70%", "drop"),
]
NOISE_GROUPS = [("thin", "Count thinning\n(counts kept)"), ("drop", "Spot subsampling\n(spots kept)")]
PLATFORMS = ["Visium", "STARmap", "MERFISH"]
SAMPLE_NAME = {"starmap": "STARmap", "abc_merfish": "MERFISH"}

# Figure geometry (inches); authored at 180 mm so it places at \textwidth.
W = DOUBLE_COL
H = 6.46


def add_axes(fig: plt.Figure, x0: float, y0: float, w: float, h: float) -> plt.Axes:
    """Axes placed in inches from the lower-left corner of the figure."""
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def legible(color: str) -> str:
    """Entity colour for text unless it is too light to read on white."""
    r, g, b = to_rgb(color)
    return INK_SOFT if (0.2126 * r + 0.7152 * g + 0.0722 * b) > 0.68 else color


def _luminance(rgb) -> float:
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def text_colour_for(rgb) -> str:
    """Ink or white, whichever has the higher WCAG contrast with the cell colour."""
    lum = _luminance(rgb)
    return "white" if (1.05 / (lum + 0.05)) > ((lum + 0.05) / 0.05) else INK


def strategy_marker(key: str) -> dict:
    name, marker, filled, ms = next((n, m, f, s) for k, n, m, f, s in STRATEGIES if k == key)
    color = STRATEGY_COLORS[name]
    if filled:
        return dict(marker=marker, ms=ms, mfc=color, mec="white", mew=0.35)
    return dict(marker=marker, ms=ms, mfc="none", mec=color, mew=0.7)


def group_brackets(ax, fig, spans, y_pt: float, text_pt: float, inset: float = 0.32) -> None:
    """Thin rule under each group of x ticks with the group name below it."""
    rule = mtransforms.offset_copy(ax.get_xaxis_transform(), fig=fig, y=y_pt, units="points")
    for x0, x1, name in spans:
        ax.plot([x0 - inset, x1 + inset], [0, 0], color=INK_SOFT, lw=0.5, transform=rule, clip_on=False,
                solid_capstyle="butt")
        ax.annotate(name, xy=((x0 + x1) / 2, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, text_pt), textcoords="offset points", ha="center", va="top",
                    fontsize=5.7, linespacing=1.05)


def main() -> None:
    apply_style()
    # Fixed 180 mm canvas: no tight-bbox cropping, so fonts print at their nominal size.
    mpl.rcParams["savefig.bbox"] = "standard"
    SOURCE_DIR.mkdir(exist_ok=True)

    scores = pd.read_csv(EXPA / "strategy_scores_all_v170.csv", dtype={"section": str})
    scores = scores[scores.dataset != "dlpfc_array"]
    sens = pd.read_csv(EXPA / "sensitivity_dlpfc_v170.csv", dtype={"section": str})
    sens = sens[sens.dataset == "dlpfc"].assign(range=lambda d: d["max"] - d["min"])
    noise = pd.read_csv(EXPA / "noise_retention_v170.csv")
    plat = pd.read_csv(EXPA / "platform_method_means_v170.csv")
    vardec = pd.read_csv(EXPA / "variance_decomposition_dlpfc_v170.csv")

    fig = plt.figure(figsize=(W, H))
    top_y0, top_h = 4.62, 1.36
    bot_y0, bot_h = 2.44, 1.32
    row3_y0, row3_h = 0.48, 1.20
    left_x0, left_w = 0.68, 2.34
    right_x0 = 3.58
    letters = []

    # ── a: ARI range across schema-valid configurations, per method and DLPFC section ──
    ax_a = ax = add_axes(fig, left_x0, top_y0, left_w, top_h)
    rows_a = []
    for key, name in METHODS:   # source data in the original order
        for _, r in sens[sens.method == key].iterrows():
            rows_a.append({"method": name, "section": r.section, "ari_min": r["min"],
                           "ari_median": r["median"], "ari_max": r["max"],
                           "ari_range": r["range"], "n_configurations": int(r["count"])})
    rng = np.random.default_rng(0)
    for i, (key, name) in enumerate(PLOT_METHODS):
        v = sens[sens.method == key]["range"].to_numpy()
        x = i + rng.uniform(-0.17, 0.17, len(v))
        ax.scatter(x, v, s=10, color=METHOD_COLORS[name], edgecolor="white", lw=0.3, zorder=3)
        med = float(np.median(v))
        ax.plot([i - 0.25, i + 0.25], [med, med], color=INK, lw=1.0, zorder=4, solid_capstyle="butt")
        ax.text(i + 0.29, med, f"{med:.2f}", ha="left", va="center", fontsize=5.5, color=INK_SOFT)
    ax.set_xticks(range(len(PLOT_METHODS)))
    ax.set_xticklabels([n for _, n in PLOT_METHODS], fontsize=6, color=INK)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(-0.5, len(PLOT_METHODS) - 0.35)
    group_brackets(ax, fig, METHOD_GROUPS, y_pt=-12.5, text_pt=-14.0)
    ax.set_ylabel("ARI range across\nschema-valid settings")
    ax.set_ylim(0, 0.8)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.text(0.03, 0.96, "Horizontal bar, median", transform=ax.transAxes,
            fontsize=5.2, color=INK_SOFT, style="italic", ha="left", va="top")
    letters.append((ax, "a", 1))
    pd.DataFrame(rows_a).to_csv(SOURCE_DIR / "Fig4a_sensitivity.csv", index=False)

    # ── b: mean ARI over methods per sample for each strategy (plus Visium mean & platform reversal) ──
    ax_b = ax = add_axes(fig, right_x0, top_y0, W - right_x0 - 0.06, top_h)
    piv = scores.pivot_table(index=["dataset", "section", "method"], columns="strategy", values="ari")
    by = piv.groupby(["dataset", "section"]).mean().reset_index()
    by["label"] = [SAMPLE_NAME.get(d, s) for d, s in zip(by.dataset, by.section)]
    dlpfc_by = by[by.dataset == "dlpfc"].sort_values("section")
    vis_mean = {
        "dataset": "dlpfc_mean",
        "section": "mean",
        "label": "Visium mean",
        "expert": float(dlpfc_by["expert"].mean()),
        "default": float(dlpfc_by["default"].mean()),
        "oracle": float(dlpfc_by["oracle"].mean()),
    }
    order = [s for s in dlpfc_by.label] + ["STARmap", "MERFISH"]
    by_full = pd.concat([
        by.set_index("label").loc[[s for s in dlpfc_by.label]].reset_index(),
        pd.DataFrame([vis_mean]),
        by.set_index("label").loc[["STARmap", "MERFISH"]].reset_index(),
    ], ignore_index=True)
    xb = np.r_[np.arange(12) * 1.05, [13.55], [15.20, 16.75]]
    dodge = np.linspace(-0.26, 0.26, len(STRATEGIES))
    for (key, _, _, _, _), dx in zip(STRATEGIES, dodge):
        ax.plot(xb + dx, by_full[key], linestyle="none", zorder=3, clip_on=False, **strategy_marker(key))
    # Highlight Visium mean column and single-cell platform reversal (Schema default > Publication setting)
    ax.axvline(12.55, color=INK_SOFT, lw=0.75, ls=(0, (3, 2)))
    ax.axvline(14.38, color=HAIRLINE, lw=0.7, ls=(0, (1.5, 1.5)))
    for idx_plat in (13, 14):
        v_def = float(by_full.loc[idx_plat, "default"])
        v_exp = float(by_full.loc[idx_plat, "expert"])
        diff = v_def - v_exp
        x_exp = xb[idx_plat] + dodge[0]
        x_def = xb[idx_plat] + dodge[1]
        ax.plot([x_exp, x_def], [v_exp, v_exp], color=COBALT, lw=0.6, ls=":", zorder=2)
        ax.plot([x_def, x_def], [v_exp, v_def], color=COBALT, lw=1.0, solid_capstyle="butt", zorder=2)
        ax.plot([x_def, x_def], [v_def + 0.012, v_def + 0.030], color=COBALT, lw=0.5, zorder=2)
        ax.text(x_def, v_def + 0.033, f"+{diff:.2f}", ha="center", va="bottom",
                fontsize=5.3, fontweight="bold", color=COBALT)
    ax.set_xticks(xb)
    xt_labels = list(by_full.label)
    ax.set_xticklabels(xt_labels, rotation=55, ha="right", rotation_mode="anchor", fontsize=5.4)
    for tick_i, t_lbl in enumerate(ax.get_xticklabels()):
        if xt_labels[tick_i] in ("Visium mean", "STARmap", "MERFISH"):
            t_lbl.set_fontweight("bold")
    ax.tick_params(axis="x", length=2, pad=1.5)
    ax.set_xlim(-0.6, xb[-1] + 0.55)
    ax.spines["bottom"].set_bounds(-0.4, xb[-1] + 0.4)
    ax.set_ylabel("Mean ARI over six methods")
    ax.set_ylim(0.2, 0.80)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.spines["left"].set_bounds(0.2, 0.8)
    # Marker key above the axes
    renderer = fig.canvas.get_renderer()
    kx0 = kx = ax.get_tightbbox(renderer).x0 / fig.dpi
    rows = [STRATEGIES]
    for i, row in enumerate(rows):
        kx, ky = kx0, top_y0 + top_h + 0.17 - 0.13 * i
        for key, name, _, _, _ in row:
            fig.add_artist(Line2D([(kx + 0.04) / W], [ky / H], transform=fig.transFigure, ls="none",
                                  **strategy_marker(key)))
            t = fig.text((kx + 0.11) / W, ky / H, name, fontsize=6, va="center", ha="left",
                         color=legible(STRATEGY_COLORS[name]) if key != "expert" else INK_SOFT)
            kx += 0.11 + t.get_window_extent(renderer).width / fig.dpi + 0.17
    letters.append((ax, "b", 1))
    by = by.set_index("label").loc[order].reset_index()
    by[["dataset", "section", "label", "expert", "default", "oracle"]].to_csv(
        SOURCE_DIR / "Fig4b_strategies.csv", index=False)

    # ── c: retention of ARI under data degradation across all three strategies ──
    ax_c = ax = add_axes(fig, left_x0, bot_y0, left_w, bot_h)
    xs = np.array([0.0, 1.0, 2.0, 3.75, 4.75])
    rows_c = []
    series = {}
    for key, name in (("default", "Schema defaults"), ("expert", "Publication settings"), ("oracle", "Best configuration")):
        vals = []
        for cond, _, _ in NOISE:
            r = noise[(noise.condition == cond) & (noise.strategy == key)].iloc[0]
            vals.append(r.retention)
            rows_c.append({"condition": cond, "strategy": name, "retention": r.retention,
                           "noisy_mean_ari": r.noisy_mean, "clean_mean_ari": r.clean_mean,
                           "n_method_section_cells": int(r.n_cells)})
        series[key] = np.array(vals)
    ax.axhline(1.0, color=HAIRLINE, lw=0.6, zorder=0)
    for key in ("oracle", "expert", "default"):
        sname = next(n for k, n, *_ in STRATEGIES if k == key)
        color = STRATEGY_COLORS[sname]
        v = series[key]
        lw_ = 1.15 if key == "default" else 0.75
        ls_ = "-" if key != "oracle" else "--"
        z_ = 4 if key == "default" else 2
        for idx in ([0, 1, 2], [3, 4]):
            ax.plot(xs[idx], v[idx], color=color, lw=lw_, ls=ls_, zorder=z_)
        ax.plot(xs, v, linestyle="none", zorder=z_ + 1,
                **{**strategy_marker(key), "ms": 4.0 if key == "default" else 3.3})
    # Direct labels at x = xs[2] (10% count thinning, where the 3 strategies separate cleanly: 0.71, 0.63, 0.46)
    ax.text(xs[2] + 0.14, series["default"][2] + 0.01, "Schema defaults", ha="left", va="center",
            fontsize=5.4, fontweight="bold", color=COBALT)
    ax.text(xs[2] + 0.14, series["expert"][2] - 0.01, "Publication", ha="left", va="center",
            fontsize=5.3, color=INK_SOFT)
    ax.text(xs[2] + 0.14, series["oracle"][2], "Pre-tuned best\n(frozen)", ha="left", va="center",
            fontsize=5.2, color=INK, linespacing=1.05)
    ax.set_xticks(xs)
    ax.set_xticklabels([n for _, n, _ in NOISE], fontsize=6)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(xs[0] - 0.45, xs[-1] + 0.45)
    spans = []
    for g, gname in NOISE_GROUPS:
        idx = [k for k, (_, _, grp) in enumerate(NOISE) if grp == g]
        spans.append((xs[idx].min(), xs[idx].max(), gname))
    group_brackets(ax, fig, spans, y_pt=-12.5, text_pt=-14.0, inset=0.3)
    ax.set_ylabel("ARI retained\n(degraded / original)")
    ax.set_ylim(0.40, 1.05)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.spines["left"].set_bounds(0.4, 1.0)
    letters.append((ax, "c", 2))
    pd.DataFrame(rows_c).to_csv(SOURCE_DIR / "Fig4c_noise.csv", index=False)

    # ── d: mean ARI of each method on each platform with the schema defaults; ranks annotated ──
    hx0, hw = right_x0 + 0.36, 2.36
    ax_d = ax = add_axes(fig, hx0, bot_y0 + 0.08, hw, bot_h - 0.08)
    cax = add_axes(fig, hx0 + hw + 0.09, bot_y0 + 0.08, 0.06, bot_h - 0.08)
    sub = plat[plat.strategy == "default"].pivot(index="platform", columns="method", values="ari")
    sub = sub.loc[PLATFORMS, [k for k, _ in PLOT_METHODS]]
    cmap, norm = CMAP_SEQUENTIAL, Normalize(vmin=0.2, vmax=0.6)
    im = ax.pcolormesh(np.arange(sub.shape[1] + 1) - 0.5, np.arange(sub.shape[0] + 1) - 0.5, sub.values,
                       cmap=cmap, norm=norm, edgecolors="white", linewidth=1.1)
    ax.set_ylim(sub.shape[0] - 0.5, -0.5)
    ranks = sub.rank(axis=1, ascending=False).astype(int)
    for i in range(sub.shape[0]):
        for k in range(sub.shape[1]):
            v = sub.values[i, k]
            tc = "white" if v >= 0.48 else INK
            ax.text(k, i - 0.10, f"{v:.2f}", ha="center", va="center", fontsize=6, color=tc,
                    fontweight="bold" if ranks.values[i, k] == 1 else "normal")
            ax.text(k, i + 0.21, f"#{ranks.values[i, k]}", ha="center", va="center", fontsize=5.2,
                    color=tc, fontweight="bold" if ranks.values[i, k] in (1, 2) else "normal")
            if ranks.values[i, k] == 1:   # clean inset white frame on dark-navy #1 cells (no inter-row collision)
                ax.add_patch(Rectangle((k - 0.42, i - 0.42), 0.84, 0.84, fill=False, ec="white", lw=1.1, zorder=3))
    ax.set_xticks(range(len(PLOT_METHODS)))
    ax.set_xticklabels([n for _, n in PLOT_METHODS], fontsize=5.8, color=INK)
    ax.set_yticks(range(len(PLATFORMS)))
    ax.set_yticklabels(PLATFORMS, fontsize=6)
    ax.tick_params(length=0, pad=2.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)   # keep the colour bar vector, like the heatmap
    cb.set_ticks([0.2, 0.4, 0.6])
    cb.ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=5.8)
    cb.set_label("Mean ARI\n(schema defaults)", labelpad=3, fontsize=5.6, linespacing=1.1)
    letters.append((ax, "d", 2))
    plat.rename(columns={"ari": "mean_ari"}).to_csv(SOURCE_DIR / "Fig4d_platforms.csv", index=False)

    # ── e: global & cross-platform ARI variance decomposition (eta^2, %) ──
    ex0, ew = 1.04, (left_x0 + left_w) - 1.04
    ax_e = ax = add_axes(fig, ex0, row3_y0, ew, row3_h)
    vd_map = {(r.level, r.factor): float(r.eta2) * 100.0 for _, r in vardec.iterrows()}
    bars_e = [
        (
            "DLPFC grid\n(32,688 configs)",
            [
                ("within_method_parameters", vd_map[("global_unweighted", "within_method_parameters")], COBALT,
                 f"Parameters  {vd_map[('global_unweighted', 'within_method_parameters')]:.1f}%", "white"),
                ("method", vd_map[("global_unweighted", "method")], COBALT_MID,
                 f"{vd_map[('global_unweighted', 'method')]:.1f}%", "white"),
                ("section", vd_map[("global_unweighted", "section")], COBALT_LIGHT,
                 f"{vd_map[('global_unweighted', 'section')]:.1f}%", INK),
                ("method_x_section", vd_map[("global_unweighted", "method_x_section")], NEUTRAL_LIGHT, "", INK),
            ],
        ),
        (
            "DLPFC equal-wt.\ngrid (12 × 6)",
            [
                ("within_method_parameters", vd_map[("global_equal_weighted", "within_method_parameters")], COBALT,
                 f"Parameters  {vd_map[('global_equal_weighted', 'within_method_parameters')]:.1f}%", "white"),
                ("method", vd_map[("global_equal_weighted", "method")], COBALT_MID,
                 f"{vd_map[('global_equal_weighted', 'method')]:.1f}%", "white"),
                ("section", vd_map[("global_equal_weighted", "section")], COBALT_LIGHT,
                 f"{vd_map[('global_equal_weighted', 'section')]:.1f}%", INK),
                ("method_x_section", vd_map[("global_equal_weighted", "method_x_section")], NEUTRAL_LIGHT, "", INK),
            ],
        ),
        (
            "Cross-platform\ndefaults (3 × 6)",
            [
                ("method_x_platform", vd_map[("cross_platform_default", "method_x_platform")], RUST,
                 f"Method × platform {vd_map[('cross_platform_default', 'method_x_platform')]:.1f}%", "white"),
                ("method", vd_map[("cross_platform_default", "method")], COBALT_MID,
                 f"{vd_map[('cross_platform_default', 'method')]:.1f}%", "white"),
                ("platform", vd_map[("cross_platform_default", "platform")], COBALT_LIGHT,
                 f"Plat. {vd_map[('cross_platform_default', 'platform')]:.1f}%", INK),
            ],
        ),
    ]
    ax.axhline(1.5, color=INK_SOFT, lw=0.55, ls=(0, (3, 2)), zorder=1)
    bar_h_e = 0.58
    for yi, (ylabel, segs) in enumerate(bars_e):
        left = 0.0
        for _, val, col, txt, tcol in segs:
            ax.barh(yi, val, left=left, height=bar_h_e, color=col, edgecolor="white", linewidth=0.6, zorder=2)
            if txt:
                fs = 5.1 if val < 26.0 else 5.3
                ax.text(left + val / 2.0, yi, txt, ha="center", va="center", fontsize=fs, color=tcol, zorder=3)
            left += val
    ax.set_yticks(range(len(bars_e)))
    ax.set_yticklabels([b[0] for b in bars_e], fontsize=5.6, linespacing=1.05)
    ax.tick_params(axis="y", length=0, pad=3.0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(bars_e) - 0.45, -0.55)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(r"Share of total ARI variance ($\eta^2$, %)", fontsize=7.3)

    # Compact swatch key above Panel e (all 5 variance components across DLPFC and Cross-platform!)
    renderer = fig.canvas.get_renderer()
    ekx = ax_e.get_position().x0 * W - 0.36
    eky = row3_y0 + row3_h + 0.12
    E_KEY = [
        ("Parameters", COBALT),
        ("Method", COBALT_MID),
        ("Section / Plat.", COBALT_LIGHT),
        ("Method × sec.", NEUTRAL_LIGHT),
        ("Method × plat.", RUST),
    ]
    for ename, ecol in E_KEY:
        fig.add_artist(Rectangle((ekx / W, (eky - 0.030) / H), 0.060 / W, 0.060 / H,
                                 transform=fig.transFigure, facecolor=ecol, edgecolor="none"))
        te = fig.text((ekx + 0.072) / W, eky / H, ename, fontsize=5.1, va="center", ha="left", color=INK_SOFT)
        ekx += 0.072 + te.get_window_extent(renderer).width / fig.dpi + 0.060
    letters.append((ax, "e", 3))

    # ── f: within-method parameter main-effect variance explained (eta^2, %) ──
    fx0 = right_x0 + 0.44
    fw = W - fx0 - 0.06
    ax_f = ax = add_axes(fig, fx0, row3_y0, fw, row3_h)
    FAMILIES = [
        ("res", r"Resolution ($\gamma$)", COBALT),
        ("k", r"Domain count ($k$)", COBALT_MID),
        ("spatial", r"Spatial ($\lambda, r, p, w$)", RUST),
        ("other", "Neighbors / backend / refine", "#C2C2C2"),
    ]
    def method_family_eta2(mkey: str) -> tuple[dict[str, float], str]:
        sub_m = vardec[vardec.level == f"method_{mkey}"].set_index("factor")["eta2"].to_dict()
        g = lambda f: float(sub_m.get(f, 0.0)) * 100.0
        if mkey == "spagcn":
            fams = {"res": 0.0, "k": g("n_domains"), "spatial": g("spagcn_p"), "other": g("spatial_refinement")}
            note = rf"$k$ {fams['k']:.1f}% · refine {fams['other']:.1f}% · $p$ {fams['spatial']:.1f}%"
        elif mkey == "stagate":
            fams = {"res": 0.0, "k": g("n_domains"), "spatial": g("stagate_rad_cutoff"), "other": g("spatial_refinement")}
            note = rf"radius $r$ {fams['spatial']:.1f}% · $k$ {fams['k']:.1f}%"
        elif mkey == "graphst":
            other = g("graphst_clustering_method") + g("graphst_refinement") + g("spatial_refinement")
            fams = {"res": 0.0, "k": g("n_domains"), "spatial": g("graphst_radius"), "other": other}
            note = rf"$k$ {fams['k']:.1f}% · backend {g('graphst_clustering_method'):.1f}%"
        elif mkey == "banksy":
            other = g("banksy_max_m") + g("banksy_pca_dims") + g("banksy_num_neighbours") + g("spatial_refinement")
            fams = {"res": g("banksy_cluster_resolution"), "k": 0.0, "spatial": g("banksy_lambda"), "other": other}
            note = rf"$\gamma$ {fams['res']:.1f}% · $\lambda$ {fams['spatial']:.1f}% · nbrs {g('banksy_num_neighbours'):.1f}%"
        elif mkey == "leiden":
            other = g("cluster_n_neighbors") + g("spatial_refinement")
            fams = {"res": g("resolution"), "k": 0.0, "spatial": g("cluster_spatial_weight"), "other": other}
            note = rf"$\gamma$ {fams['res']:.1f}% · $w$ {fams['spatial']:.1f}%"
        else:  # louvain
            other = g("cluster_n_neighbors") + g("spatial_refinement")
            fams = {"res": g("resolution"), "k": 0.0, "spatial": g("cluster_spatial_weight"), "other": other}
            note = rf"$\gamma$ {fams['res']:.1f}%"
        return fams, note

    bar_h_f = 0.60
    for yi, (mkey, mname) in enumerate(PLOT_METHODS):
        fams, note = method_family_eta2(mkey)
        left = 0.0
        for fkey, _, fcol in FAMILIES:
            val = fams[fkey]
            if val > 0:
                ax.barh(yi, val, left=left, height=bar_h_f, color=fcol, edgecolor="white", linewidth=0.5, zorder=2)
                left += val
        ax.text(left + 1.8, yi, note, ha="left", va="center", fontsize=5.2, color=INK_SOFT, zorder=3)
    ax.set_yticks(range(len(PLOT_METHODS)))
    ax.set_yticklabels([n for _, n in PLOT_METHODS], fontsize=5.8, color=INK)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(PLOT_METHODS) - 0.45, -0.55)
    ax.set_xlim(0, 126)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.spines["bottom"].set_bounds(0, 85)
    ax.set_xlabel(r"Main-effect parameter variance ($\eta^2$, %)", fontsize=7.3)

    # Compact 2x2 swatch key above Panel f (zero overflow risk)
    f_key_coords = [
        (fx0 - 0.04, row3_y0 + row3_h + 0.22),
        (fx0 + 1.38, row3_y0 + row3_h + 0.22),
        (fx0 - 0.04, row3_y0 + row3_h + 0.09),
        (fx0 + 1.38, row3_y0 + row3_h + 0.09),
    ]
    for (fkey, fname, fcol), (fkx, fky) in zip(FAMILIES, f_key_coords):
        fig.add_artist(Rectangle((fkx / W, (fky - 0.032) / H), 0.065 / W, 0.065 / H,
                                 transform=fig.transFigure, facecolor=fcol, edgecolor="none"))
        fig.text((fkx + 0.082) / W, fky / H, fname, fontsize=5.3, va="center", ha="left", color=INK_SOFT)

    letters.append((ax, "f", 3))
    vardec.to_csv(SOURCE_DIR / "Fig4ef_variance.csv", index=False)

    # ── panel letters: aligned left-column (0.10 in) and right-column (3.16 in) plumb lines ──
    row_line = {1: ky + 0.15, 2: bot_y0 + bot_h + 0.22, 3: row3_y0 + row3_h + 0.30}
    col_x = {"a": 0.10, "c": 0.10, "e": 0.10, "b": 3.14, "d": 3.14, "f": 3.14}
    for _, letter, row in letters:
        fig.text(col_x[letter] / W, row_line[row] / H, letter, va="top", ha="left", **PANEL_LABEL_FONT)

    fig.savefig(FIG_DIR / "figure4.pdf")
    fig.savefig(FIG_DIR / "figure4.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
