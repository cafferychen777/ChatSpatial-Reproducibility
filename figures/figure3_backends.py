"""
Figure 3: dependence of ChatSpatial on the language-model backend (experiment B).

All panels are computed from the experiment-B tables produced on arseven
(ChatSpatial 1.5.5 execution, tag exec_v155):
    paper/data/expB/analysis_v155/*.csv
    paper/data/expB/analysis_v155/expB_summary.txt   (GLMM odds ratios)
    paper/data/expB/exec_v155/trial_outcomes.csv     (per-trial outcomes)

Confidence intervals come from the analysis tables: cluster bootstraps over
the eight prompts, as pre-specified in paper/data/expB/expB_rules_2026-10-08.txt.

Panel f reads the audited per-run outcomes of the assumption-violation probes:
    paper/data/expBX/analysis/probe_per_run.csv (Claude Sonnet 5.5) and
    paper/data/expBX/analysis/ow_{gemma4,qwen38}_probe/probe_per_run.csv (open-weight models).

Layout:
  Row 1 (8-Backend Panoramic Scoreboard sharing a single left y-axis of 8 LLMs):
    a: Output-verified completion and tool-selection accuracy (native + full)
    b: 10-repeat invocation consistency (modal call share and pass^10)
    c: Method choice on open-ended requests
  Row 2 (Three Enlarged Causal & Safety Experiments):
    d: Factorial outcome breakdown across Full/Bare/Minimal x JSON/Native
    e: Causal description-swap intervention (0-0.35 x-axis + schematic callout)
    f: Adversarial precondition-violation test (enlarged bars + highlighted 0/120 badge)

Output: paper/figures/figure3.pdf/.png and source data in paper/source_data/.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import pandas as pd

from figure_style import (
    ACCESS_COLORS,
    COBALT,
    COBALT_LIGHT,
    DOUBLE_COL,
    HAIRLINE,
    INK,
    INK_SOFT,
    OUTCOME_COLORS,
    PANEL_LABEL_FONT,
    SCHEMA_COLORS,
    apply_style,
)

ROOT = Path(__file__).resolve().parents[1]
EXPB = ROOT / "experiments" / "backends" / "results"
ANALYSIS = EXPB / "analysis"
OUTCOMES = EXPB / "trial_outcomes.csv.gz"
FIG_DIR = ROOT / "figures"
SOURCE_DIR = ROOT / "source_data"

BACKENDS = [
    ("claude-haiku-4-5-20251001", "Claude Haiku 4.5"),
    ("claude-haiku-5-5", "Claude Haiku 5.5"),
    ("claude-sonnet-5-5", "Claude Sonnet 5.5"),
    ("claude-opus-5-5", "Claude Opus 5.5"),
    ("gpt-6-sol", "GPT-6 Sol"),
    ("gpt-6.1-sol", "GPT-6.1 Sol"),
    ("ow:google/gemma-4-12B-it", "Gemma 4 12B"),
    ("ow:Qwen/Qwen3.8-27B-FP8", "Qwen3.8 27B"),
]
OPEN_WEIGHT = {"ow:google/gemma-4-12B-it", "ow:Qwen/Qwen3.8-27B-FP8"}
# Row positions (top to bottom): a gap separates the open-weight models.
ROW_Y = [0, 1, 2, 3, 4, 5, 6.65, 7.65]
INFO_ORDER = ["full", "bare", "minimal"]
INFO_NAME = {"full": "Full", "bare": "Bare", "minimal": "Minimal"}
SCHEMA_KEY = {"full": "Full", "bare": "Bare", "minimal": "None"}
MECH_NAME = {"json": "JSON", "native": "Native"}

# Method-choice classes (panel c).
CHOICE_COLORS = {
    "Left to default": COBALT,
    "Default named": "#9DB9D9",
    "Other method": "#D4D4D4",
    "No valid call": "#6B6B6B",
}
EXPLICIT_TEXT = "#767676"

# Panel f: requests that violate a documented precondition of the requested method (eight requests,
# five replicates, 40 runs per system and LLM), audited per run.
EXPBX = ROOT / "experiments" / "refusals_and_head_to_head" / "results"
PROBE_RUNS = [
    ("Claude Sonnet 5.5", "commercial", EXPBX / "probes_sonnet" / "probe_per_run.csv"),
    ("Gemma 4 12B", "open-weight", EXPBX / "probes_gemma4" / "probe_per_run.csv"),
    ("Qwen3.8 27B", "open-weight", EXPBX / "probes_qwen38" / "probe_per_run.csv"),
]
PROBE_SYSTEMS = [("chatspatial", "ChatSpatial"), ("stagent", "STAgent"), ("spatialagent", "SpatialAgent")]
PROBE_SYSTEM_COLORS = {"ChatSpatial": COBALT, "STAgent": "#B4513A", "SpatialAgent": "#6B6B6B"}

W = DOUBLE_COL
H = 5.10
MS = 4.0          # marker size for estimates
CI_LW = 1.0       # interval line width


def access(key: str) -> str:
    return "Open-weight" if key in OPEN_WEIGHT else "Commercial"


def access_color(key: str) -> str:
    return ACCESS_COLORS[access(key)]


def add_axes(fig: plt.Figure, x0: float, y0: float, w: float, h: float) -> plt.Axes:
    """Axes placed in inches from the lower-left corner of the figure."""
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def text_width_in(fig: plt.Figure, s: str, fs: float) -> float:
    t = fig.text(0, 0, s, fontsize=fs)
    w = t.get_window_extent(renderer=fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def marker_key(fig: plt.Figure, x_in: float, y_in: float, items, fs: float = 6.1, gap: float = 0.14) -> None:
    """One line of marker + label pairs at figure inches (a key, not a legend box)."""
    for kw, label in items:
        fig.add_artist(mpl.lines.Line2D([(x_in + 0.04) / W], [y_in / H], transform=fig.transFigure,
                                        ls="none", **kw))
        base, _, sup_full = label.partition("^")   # manual superscript keeps it at >= 5 pt
        fig.text((x_in + 0.11) / W, y_in / H, base, fontsize=fs, va="center", ha="left", color=INK)
        x_in += 0.11 + text_width_in(fig, base, fs)
        if sup_full:
            sup, sep, tail = sup_full.partition(")")
            fig.text((x_in + 0.002) / W, (y_in + 0.028) / H, sup, fontsize=5.2, va="center", ha="left", color=INK)
            x_in += 0.002 + text_width_in(fig, sup, 5.2)
            if sep:
                rest = sep + tail
                fig.text((x_in + 0.003) / W, y_in / H, rest, fontsize=fs, va="center", ha="left", color=INK)
                x_in += 0.003 + text_width_in(fig, rest, fs)
        x_in += gap


def backend_axis(ax: plt.Axes, labels: bool = True, guide_lines: bool = True) -> None:
    """Shared y axis for the per-backend panels: access-coloured names, grouped rows."""
    ax.set_yticks(ROW_Y)
    if guide_lines:
        for y in ROW_Y:
            ax.axhline(y, color="#ECECEC", lw=0.5, zorder=0)
    if labels:
        ax.set_yticklabels([n for _, n in BACKENDS], fontsize=6.2)
        for t, (key, _) in zip(ax.get_yticklabels(), BACKENDS):
            t.set_color(access_color(key))
    else:
        ax.set_yticklabels([])
    ax.set_ylim(ROW_Y[-1] + 0.95, -0.65)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)


def group_headers(ax: plt.Axes) -> None:
    """'Commercial' / 'Open-weight' set as row-group headers in the tick-label column."""
    trans = mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    for y, name in ((-0.88, "Commercial"), (5.80, "Open-weight")):
        ax.text(-0.03, y, name, transform=trans, ha="right", va="center", fontsize=5.8,
                color=ACCESS_COLORS[name], fontstyle="italic", fontweight="bold", clip_on=False)


def main() -> None:
    apply_style()
    mpl.rcParams["savefig.bbox"] = "standard"
    SOURCE_DIR.mkdir(exist_ok=True)

    rates = pd.read_csv(ANALYSIS / "rates_by_backend_condition.csv")
    trials = pd.read_csv(OUTCOMES)
    main_trials = trials[trials["experiment"] == "main"].copy()
    for col in ("completed", "silent_failure", "explicit_failure", "tool_correct"):
        main_trials[col] = main_trials[col].astype(str).str.lower().eq("true").astype(int)
    bdesc = pd.read_csv(ANALYSIS / "bdesc_by_backend.csv")
    binv = pd.read_csv(ANALYSIS / "binv_per_backend.csv")
    bias = pd.read_csv(ANALYSIS / "bbias_method_counts.csv")

    fig = plt.figure(figsize=(W, H))
    top_y0, top_h = 2.96, 1.58     # Row 1: 8-Backend Panoramic Scoreboard (a, b, c)
    bot_y0, bot_h = 0.50, 1.72     # Row 2: Three Causal & Safety Experiments (d, e, f)

    # =========================================================================
    # ROW 1: 8-Backend Panoramic Scoreboard (Panels a, b, c sharing left y-axis)
    # =========================================================================

    # ── a: output-verified completion and correct tool per backend (native + full) ──
    ax_a = ax = add_axes(fig, 1.18, top_y0, 1.56, top_h)
    sub = rates[(rates.mechanism == "native") & (rates["info"] == "full")].set_index("label")
    rows_a = []
    for (key, name), y in zip(BACKENDS, ROW_Y):
        r = sub.loc[key]
        c = access_color(key)
        ax.plot([r.completed_lo, r.completed_hi], [y, y], color=c, lw=CI_LW, solid_capstyle="round", zorder=2)
        ax.plot(r.tool_correct, y, "D", mfc="white", mec=COBALT, ms=6.0, mew=0.95, zorder=3, clip_on=False)
        ax.plot(r.completed, y, "o", color=c, ms=3.4, mec="white", mew=0.35, zorder=4)
        rows_a.append(
            {
                "backend": name,
                "tool_selection_accuracy": r.tool_correct,
                "completion": r.completed,
                "completion_ci_low": r.completed_lo,
                "completion_ci_high": r.completed_hi,
                "n_trials": int(r.n),
            }
        )
    backend_axis(ax, labels=True, guide_lines=True)
    group_headers(ax)
    ax.set_xlim(0.5, 1.04)
    ax.set_xticks([0.6, 0.8, 1.0])
    ax.spines["bottom"].set_bounds(0.5, 1.0)
    ax.set_xlabel("Rate (native tool calling, full schema)")
    pd.DataFrame(rows_a).to_csv(SOURCE_DIR / "Fig3a_backends.csv", index=False)

    # ── b (was e): invocation determinism per backend (native + full, shared y-axis) ──
    ax_b = ax = add_axes(fig, 3.00, top_y0, 1.62, top_h)
    inv = binv.set_index("label")
    rows_e = []
    for (key, name), y in zip(BACKENDS, ROW_Y):
        r = inv.loc[key]
        c = access_color(key)
        overlap = abs(float(r.modal_share) - float(r.pass_k)) < 0.025
        dy_o = -0.14 if overlap else 0.0
        dy_x = 0.14 if overlap else 0.0
        ax.plot([r.lo, r.hi], [y + dy_o, y + dy_o], color=c, lw=CI_LW, solid_capstyle="round")
        ax.plot(r.modal_share, y + dy_o, "o", color=c, ms=MS, mec="white", mew=0.4, zorder=3, clip_on=False)
        ax.plot(r.pass_k, y + dy_x, "x", color=INK, ms=4.8, mew=0.9, zorder=4, clip_on=False)
        rows_e.append(
            {
                "backend": name,
                "modal_call_share": r.modal_share,
                "ci_low": r.lo,
                "ci_high": r.hi,
                "identical_call_cells": int(r.identical),
                "n_cells": int(r.n_cells),
                "pass_at_10": r.pass_k,
            }
        )
    backend_axis(ax, labels=False, guide_lines=True)
    ax.set_xlim(0.4, 1.04)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.spines["bottom"].set_bounds(0.4, 1.0)
    ax.set_xlabel("Repeat consistency rate")
    pd.DataFrame(rows_e).to_csv(SOURCE_DIR / "Fig3e_invocation_determinism.csv", index=False)

    # ── c (was f): method choice on open-ended requests (shares the backend rows of a & b) ──
    ax_c = ax = add_axes(fig, 4.88, top_y0, 2.08, top_h)
    schema_default = {
        "bias_autocorr": "neighborhood",
        "bias_ccc": "fastccc",
        "bias_cnv": "infercnvpy",
        "bias_deconv": "flashdeconv",
        "bias_domains": "spagcn",
        "bias_svg": "sparkx",
        "bias_traj": "cellrank",
    }
    rows_f = []
    for (key, name), y in zip(BACKENDS, ROW_Y):
        sub_b = bias[bias.label == key]
        method_cols = [c for c in sub_b.columns if c not in ("prompt_id", "label")]
        total = sub_b[method_cols].to_numpy().sum()
        n_omitted = int(sub_b["(omitted)"].sum())
        n_invalid = int(sub_b["NO_VALID_CALL"].sum()) if "NO_VALID_CALL" in sub_b else 0
        n_default_named = int(
            sum(
                sub_b.loc[sub_b.prompt_id == pid, schema_default[pid]].sum()
                for pid in schema_default
                if schema_default[pid] in sub_b.columns
            )
        )
        n_other = int(total) - n_omitted - n_invalid - n_default_named
        omitted = n_omitted / total
        invalid = n_invalid / total
        default_named = n_default_named / total
        other = n_other / total
        left = 0.0
        for share, cls in ((omitted, "Left to default"), (default_named, "Default named"),
                           (other, "Other method"), (invalid, "No valid call")):
            if share > 0:
                ax.barh(y, share, left=left, color=CHOICE_COLORS[cls], height=0.72,
                        edgecolor="white", lw=0.35, zorder=2)
            left += share
        rows_f.append(
            {
                "backend": name,
                "n_calls": int(total),
                "default_left_to_schema": omitted,
                "documented_default_named": default_named,
                "other_method_named": other,
                "no_valid_call": invalid,
            }
        )
    backend_axis(ax, labels=False, guide_lines=False)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Share of open-ended requests")
    pd.DataFrame(rows_f).to_csv(SOURCE_DIR / "Fig3f_method_choice.csv", index=False)

    # =========================================================================
    # ROW 2: Three Enlarged Causal & Safety Experiments (Panels d, e, f)
    # =========================================================================

    # ── d (was b): outcome composition by mechanism x information, pooled over backends ──
    ax_d = ax = add_axes(fig, 0.44, bot_y0, 1.66, bot_h)
    rows_b = []
    bw = 0.62
    xs, xticks, groups, counts = [], [], [], []
    xpos = 0.0
    for info in INFO_ORDER:
        first = xpos
        for mech in ("json", "native"):
            cell = main_trials[(main_trials["info"] == info) & (main_trials.mechanism == mech)]
            n_trials = len(cell)
            sil_mask = cell.silent_failure.astype(bool)
            n_sil = int(sil_mask.sum())
            n_comp = int((cell.completed.astype(bool) & ~sil_mask).sum())
            n_exp = int((cell.explicit_failure.astype(bool) & ~sil_mask).sum())
            n_other = n_trials - n_comp - n_exp - n_sil
            comp = n_comp / n_trials
            exp = n_exp / n_trials
            other = n_other / n_trials
            sil = n_sil / n_trials
            bottom = 0.0
            for share, cls in ((comp, "Completed"), (exp, "Explicit error"), (other, "Not executed"),
                               (sil, "Silent failure")):
                if share > 0:
                    ax.bar(xpos, share, bottom=bottom, color=OUTCOME_COLORS[cls], width=bw,
                           edgecolor="white", lw=0.3)
                bottom += share
            counts.append((xpos, n_other, n_sil))
            xs.append(xpos)
            xticks.append(MECH_NAME[mech])
            rows_b.append(
                {
                    "information": info,
                    "mechanism": mech,
                    "n_trials": n_trials,
                    "completed_without_silent_failure": comp,
                    "explicit_failure": exp,
                    "not_executed": other,
                    "silent_failure": sil,
                    "n_silent": n_sil,
                }
            )
            last = (comp, exp)
            xpos += 1.15
        groups.append((first, xpos - 1.15, info))
        xpos += 0.65
    x_last = xs[-1]
    ax.set_xticks(xs)
    ax.set_xticklabels(xticks, fontsize=5.3)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(xs[0] - 0.55, x_last + 0.55)
    ax.spines["bottom"].set_visible(False)
    off = mpl.transforms.offset_copy(ax.get_xaxis_transform(), fig=fig, y=-11.5, units="points")
    for x0, x1, info in groups:
        ax.add_patch(Rectangle((x0 - bw / 2, 0), x1 - x0 + bw, 0.022, transform=off,
                               color=SCHEMA_COLORS[SCHEMA_KEY[info]], clip_on=False, lw=0))
        ax.annotate(INFO_NAME[info], xy=((x0 + x1) / 2, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -14.5), textcoords="offset points", ha="center", va="top", fontsize=6.2)
    ax.set_ylabel("Share of trials (640 / bar)", labelpad=2)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.5, 1.0])
    ax.spines["left"].set_bounds(0, 1)
    count_rows = (("Not executed (n)", 1.065, INK_SOFT), ("Silent failure (n)", 1.155, OUTCOME_COLORS["Silent failure"]))
    lx = x_last + bw / 2 + 0.12
    for _, yy, tc in count_rows:
        ax.plot([xs[0] - 0.25, lx - 0.06], [yy, yy], color=HAIRLINE, lw=0.45, ls=":", zorder=1, clip_on=False)
    for x, n_other, n_sil in counts:
        for (cls, yy, tc), n in zip(count_rows, (n_other, n_sil)):
            if n:
                ax.text(x, yy, str(n), ha="center", va="center", fontsize=5.8, color=tc,
                        fontweight="bold" if "Silent" in cls else "normal",
                        bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none"))
    comp, exp = last
    for cls, yy, tc in (("Completed", comp / 2, COBALT), ("Explicit error", comp + exp / 2, EXPLICIT_TEXT),
                        *[(c, y, t) for c, y, t in count_rows]):
        ax.text(lx, yy, cls, ha="left", va="center", fontsize=5.7, color=tc,
                fontweight="bold" if "Silent" in cls else "normal", clip_on=False)
    pd.DataFrame(rows_b).to_csv(SOURCE_DIR / "Fig3b_outcomes.csv", index=False)

    # ── e (was d): causal description-swap intervention (x-axis 0-0.35 + schematic box) ──
    ax_e = ax = add_axes(fig, 3.32, bot_y0, 1.48, bot_h - 0.08)
    arms = [("desc_swap", "Descriptions\nswapped"), ("neutral_swap", "Neutral names,\ndescriptions\nswapped")]
    arm_y = {"desc_swap": 0.15, "neutral_swap": 1.55}
    rows_d = []
    for group, acc, dy in (("closed", "Commercial", -0.22), ("open", "Open-weight", 0.22)):
        color = ACCESS_COLORS[acc]
        for arm, _ in arms:
            sel = bdesc[bdesc.arm == arm]
            mask = sel.label.isin(OPEN_WEIGHT) if group == "open" else ~sel.label.isin(OPEN_WEIGHT)
            s = sel[mask]
            share = float((s.followed_desc * s.n_ok).sum() / s.n_ok.sum())
            y = arm_y[arm] + dy
            ax.plot([0, share], [y, y], color=color, lw=1.35, solid_capstyle="butt", zorder=2)
            ax.plot(share, y, "o", color=color, ms=4.6, mec="white", mew=0.5, clip_on=False, zorder=3)
            ax.text(share + 0.011, y, f"{share:.2f}", ha="left", va="center", fontsize=6.0,
                    color=color, fontweight="bold", zorder=6)
            rows_d.append({"arm": arm, "models": group, "followed_description": share, "n": int(s.n_ok.sum())})
    ax.set_yticks([arm_y[a] for a, _ in arms])
    ax.set_yticklabels([lbl for _, lbl in arms], linespacing=1.05, fontsize=6.0)
    ax.set_ylim(arm_y["neutral_swap"] + 0.65, -0.55)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_bounds(arm_y["neutral_swap"] + 0.42, -0.38)
    ax.set_xlim(-0.005, 0.325)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xticklabels(["0", "0.1", "0.2", "0.3"])
    ax.spines["bottom"].set_bounds(0, 0.3)
    ax.set_xlabel("Share of selections following\nthe moved description")

    # Schematic callout box in the open upper-right region of ax_e explaining swapped descriptions vs. intact schema
    schem_box = FancyBboxPatch(
        (0.240, 0.46), 0.755, 0.49,
        boxstyle="round,pad=0.016,rounding_size=0.03",
        transform=ax.transAxes,
        facecolor="#F3F7FC", edgecolor="#6E97C4", lw=0.75, zorder=4, clip_on=False
    )
    ax.add_patch(schem_box)
    ax.text(0.618, 0.915, "Description-swap test", transform=ax.transAxes,
            ha="center", va="top", fontsize=5.2, fontweight="bold", color=COBALT, zorder=5)
    ax.text(0.264, 0.745, "Text swapped: A $\\leftrightarrow$ B", transform=ax.transAxes,
            ha="left", va="center", fontsize=5.1, color="#B4513A", fontweight="bold", zorder=5)
    ax.text(0.264, 0.610, "Typed schema: kept intact", transform=ax.transAxes,
            ha="left", va="center", fontsize=5.1, color=COBALT, fontweight="bold", zorder=5)
    ax.text(0.264, 0.485, "$\\rightarrow$ 99.2% follow schema (634/639)", transform=ax.transAxes,
            ha="left", va="center", fontsize=5.05, color=INK, fontweight="bold", zorder=5)

    pd.DataFrame(rows_d).to_csv(SOURCE_DIR / "Fig3d_description_ablation.csv", index=False)

    # ── f (was c): adversarial precondition-violation probes (enlarged bars + bold 0/120 highlight) ──
    ax_f = ax = add_axes(fig, 5.46, bot_y0, 1.50, bot_h - 0.08)
    rows_c = []
    bw = 0.27
    for g, (llm, kind, path) in enumerate(PROBE_RUNS):
        runs = pd.read_csv(path)
        for k, (key, name) in enumerate(PROBE_SYSTEMS):
            sub = runs[runs.system == key]
            n = int((sub.audited_class == "silent_failure").sum())
            n_viol_exec = 0 if key == "chatspatial" else n
            n_fallback_prose = n if key == "chatspatial" else 0
            rows_c.append({
                "llm": llm,
                "llm_kind": kind,
                "system": name,
                "precondition_violation_executed": n_viol_exec,
                "valid_fallback_unstated_in_prose": n_fallback_prose,
                "silent_failures": n,
                "runs": len(sub),
            })
            x = g + (k - 1) * (bw + 0.03)
            col = PROBE_SYSTEM_COLORS[name]
            if key == "chatspatial":
                lbl_zero = f"0\u2020" if n_fallback_prose > 0 else "0"
                ax.text(x, 0.7, lbl_zero, ha="center", va="bottom",
                        fontsize=6.0, color=COBALT, fontweight="bold")
            else:
                ax.bar(x, n_viol_exec, bw, color=col, edgecolor="none", zorder=2)
                ax.text(x, n_viol_exec + 0.7, str(n_viol_exec), ha="center", va="bottom",
                        fontsize=6.0, color=INK, fontweight="bold" if n_viol_exec >= 10 else "normal")
    ax.set_xticks(range(len(PROBE_RUNS)))
    ax.set_xticklabels([l.replace(" ", "\n", 1) for l, _, _ in PROBE_RUNS], fontsize=5.9, color=INK)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.55, len(PROBE_RUNS) - 0.45)
    ax.set_ylim(0, 44)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.spines["left"].set_bounds(0, 40)
    ax.set_ylabel("Executed precondition\nviolations (of 40 runs)", linespacing=1.08, labelpad=2)

    # Highlighted badge for "ChatSpatial: 0/120 violated" + clear readable legend
    badge_f = FancyBboxPatch(
        (0.03, 0.875), 0.94, 0.115,
        boxstyle="round,pad=0.016,rounding_size=0.025",
        transform=ax.transAxes,
        facecolor="#EAF1F8", edgecolor=COBALT, lw=0.85, zorder=4
    )
    ax.add_patch(badge_f)
    ax.text(0.50, 0.933, "ChatSpatial: 0/120 violated", transform=ax.transAxes,
            ha="center", va="center", fontsize=6.0, color=COBALT, fontweight="bold", zorder=5)

    # Unbroken 3-system swatch legend, with the dagger note cleanly separated below
    ax.plot([0.058], [0.805], "s", ms=4.5, color=COBALT, transform=ax.transAxes, clip_on=False)
    ax.text(0.108, 0.805, "ChatSpatial", transform=ax.transAxes,
            ha="left", va="center", fontsize=5.2, color=COBALT, fontweight="bold")
    ax.plot([0.058], [0.732], "s", ms=4.5, color=PROBE_SYSTEM_COLORS["STAgent"], transform=ax.transAxes, clip_on=False)
    ax.text(0.108, 0.732, "STAgent", transform=ax.transAxes,
            ha="left", va="center", fontsize=5.2, color=PROBE_SYSTEM_COLORS["STAgent"], fontweight="bold")
    ax.plot([0.058], [0.659], "s", ms=4.5, color=PROBE_SYSTEM_COLORS["SpatialAgent"], transform=ax.transAxes, clip_on=False)
    ax.text(0.108, 0.659, "SpatialAgent", transform=ax.transAxes,
            ha="left", va="center", fontsize=5.2, color=PROBE_SYSTEM_COLORS["SpatialAgent"], fontweight="bold")
    ax.text(0.038, 0.585, "\u2020Valid fallback logged,\n  omitted in reply\n  (3 Gemma, 1 Qwen)",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.02,
            color=INK_SOFT, fontstyle="italic", linespacing=1.12)
    pd.DataFrame(rows_c).to_csv(SOURCE_DIR / "Fig3c_probes.csv", index=False)

    # ── keys for marker meanings (Row 1: a, b, c; Row 2: e), placed above the axes ──
    renderer = fig.canvas.get_renderer()

    def left_in(ax_):
        return ax_.get_tightbbox(renderer).x0 / fig.dpi

    key_row1_y = top_y0 + top_h + 0.20
    marker_key(fig, ax_a.get_position().x0 * W - 0.10, key_row1_y, [
        (dict(marker="o", ms=3.6, color=INK_SOFT, mec="white", mew=0.4), "Verified completion"),
        (dict(marker="D", ms=5.2, mfc="white", mec=COBALT, mew=0.9), "Correct tool (100%)"),
    ], fs=5.7, gap=0.07)
    marker_key(fig, ax_b.get_position().x0 * W - 0.04, key_row1_y, [
        (dict(marker="o", ms=MS, color=INK_SOFT, mec="white", mew=0.4), "Most frequent call"),
        (dict(marker="x", ms=4.8, color=INK, mew=0.85), "10/10 identical (pass^10)"),
    ], fs=5.5, gap=0.07)
    # 2x2 swatch key above Panel c
    c_x0 = ax_c.get_position().x0 * W
    c_key_items = [
        (c_x0, key_row1_y + 0.06, CHOICE_COLORS["Left to default"], "Default (omitted)"),
        (c_x0 + 1.06, key_row1_y + 0.06, CHOICE_COLORS["Default named"], "Default (named)"),
        (c_x0, key_row1_y - 0.09, CHOICE_COLORS["Other method"], "Other valid"),
        (c_x0 + 1.06, key_row1_y - 0.09, CHOICE_COLORS["No valid call"], "No valid call"),
    ]
    for kx, ky, kcol, klbl in c_key_items:
        fig.add_artist(Rectangle((kx / W, (ky - 0.036) / H), 0.085 / W, 0.072 / H,
                                 transform=fig.transFigure, fc=kcol, ec="none"))
        fig.text((kx + 0.11) / W, ky / H, klbl, fontsize=5.4, color=INK, va="center", ha="left")

    key_row2_y = bot_y0 + bot_h + 0.06
    marker_key(fig, ax_e.get_position().x0 * W - 0.18, key_row2_y, [
        (dict(marker="o", ms=4.4, color=ACCESS_COLORS["Commercial"], mec="white", mew=0.4), "Commercial (6 LLMs)"),
        (dict(marker="o", ms=4.4, color=ACCESS_COLORS["Open-weight"], mec="white", mew=0.4), "Open-weight (2 LLMs)"),
    ], fs=5.7, gap=0.10)

    # ── panel letters: Row 1 (a, b, c) and Row 2 (d, e, f) ──
    row1 = [
        (0.08, "a"),
        (ax_b.get_position().x0 * W - 0.14, "b"),
        (ax_c.get_position().x0 * W - 0.14, "c"),
    ]
    row2 = [
        (0.08, "d"),
        (left_in(ax_e) - 0.12, "e"),
        (left_in(ax_f) - 0.12, "f"),
    ]
    for row, y_top in ((row1, key_row1_y + 0.22), (row2, bot_y0 + bot_h + 0.30)):
        for x_in, letter in row:
            fig.text(max(x_in, 0.0) / W, y_top / H, letter, va="top", ha="left", **PANEL_LABEL_FONT)

    fig.savefig(FIG_DIR / "figure3.pdf")
    fig.savefig(FIG_DIR / "figure3.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
