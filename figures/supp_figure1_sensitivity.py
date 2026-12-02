#!/usr/bin/env python3
"""Supplementary Figure 1: prompt sensitivity, system context and lymph node end-to-end runs.

  a, Tool-selection accuracy per LLM across paraphrased requests (375 trials, top)
     and across schema conditions and agent system contexts (1,200 trials, bottom).
  b, Constrained parameter concordance within vs. across paraphrases (top) and
     cross-replicate tool consistency across schema and system contexts (bottom).
  c, End-to-end runs completed on a human lymph node Visium section (Claude Sonnet 4,
     5 replicates per system and task).
  d, Pairwise output concordance between completed replicates on the human lymph node
     section (ARI for spatial domains, Jaccard@100 for SVGs, Jaccard@50 for LR pairs).

Inputs: data/sensitivity/, data/cross_system/analysis/, data/ablation/invocation/ and data/e2e_benchmark/.
Writes supp_fig1.pdf / .png and source_data/SuppFig1*.csv.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_style import (
    COBALT,
    DOUBLE_COL,
    HAIRLINE,
    INK,
    INK_SOFT,
    MODEL_COLORS as STYLE_MODEL_COLORS,
    MODEL_MARKERS as STYLE_MODEL_MARKERS,
    PANEL_LABEL_FONT,
    SYSTEM_COLORS as STYLE_SYSTEM_COLORS,
    apply_style,
)

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
DATA_DIR = ROOT / "experiments" / "round1" / "results"
SOURCE_DIR = ROOT / "source_data"
SOURCE_DIR.mkdir(exist_ok=True)


FS_TICK = 5.8
FS_LABEL = 6.5


def save_fig(fig: plt.Figure, stem: Path) -> None:
    for ext in ("pdf", "png"):
        out = stem.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300, facecolor="white")
        print(f"Saved: {out.name}")


def bootstrap_ci(values, n_boot: int = 10_000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return (np.nan, np.nan, np.nan)
    arr = np.array(values, dtype=float)
    boots = np.array([arr[rng.choice(n, size=n, replace=True)].mean() for _ in range(n_boot)])
    return (float(arr.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def load_jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
        return records
    with open(path) as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def read_sensitivity_trials(path: Path) -> pd.DataFrame:
    """One row per prompt-sensitivity trial: prompt group, paraphrase, model, replicate, selected tool,
    parameters (JSON) and validation outcome."""
    rows = []
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            rows.append(
                {
                    "trial_key": record.get("trial_key"),
                    "group_id": record.get("group_id"),
                    "paraphrase_idx": record.get("paraphrase_idx"),
                    "model": record.get("model"),
                    "rep": record.get("rep"),
                    "parse_ok": record.get("parse_ok"),
                    "tool_name": record.get("tool_name_resolved"),
                    "tool_correct": record.get("tool_correct"),
                    "params": json.dumps(record.get("params"), sort_keys=True),
                    "pydantic_valid": record.get("pydantic_valid"),
                    "pydantic_error": record.get("pydantic_error"),
                }
            )
    return pd.DataFrame(rows)


def ax_mm(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    fw, fh = fig.get_size_inches() * 25.4
    return fig.add_axes([x / fw, 1 - (y + h) / fh, w / fw, h / fh])


def finish_axis(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", labelsize=FS_TICK, pad=1.5)
    ax.xaxis.label.set_size(FS_LABEL)
    ax.yaxis.label.set_size(FS_LABEL)


def panel_letters(fig: plt.Figure, items, y_mm: float) -> None:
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


def row_dots(
    ax: plt.Axes,
    blocks,
    series,
    get_ci,
    colors,
    markers,
    edges=None,
    offset_step: float = 0.24,
    ms: float = 3.0,
    open_series=(),
    header_gap: float = 0.35,
    show_labels: bool = True,
    guide_lines: bool = True,
):
    y = 0.0
    yt, yl, ycol, headers, data_ys = [], [], [], [], []
    n = len(series)
    offs = (np.arange(n) - (n - 1) / 2) * offset_step
    for b, (header, rows) in enumerate(blocks):
        if b > 0:
            y -= header_gap
        if header is not None:
            headers.append(y)
            yt.append(y)
            yl.append(header)
            ycol.append(None)
            y -= 1.0
        for key, label, lcol in rows:
            data_ys.append(y)
            if guide_lines:
                ax.axhline(y, color="#EFEFEF", lw=0.45, zorder=0)
            for s, off in zip(series, offs):
                m, lo, hi = get_ci(key, s)
                yy = y - off
                if not np.isnan(lo):
                    ax.plot(
                        [lo, hi], [yy, yy], color=colors[s], lw=0.7,
                        solid_capstyle="butt", zorder=3,
                    )
                filled = s not in open_series
                ec = (edges or colors)[s]
                ax.plot(
                    [m], [yy], marker=markers[s], ms=ms, ls="none",
                    mfc=colors[s] if filled else "white", mec=ec,
                    mew=0.5 if filled else 0.7, zorder=4,
                )
            yt.append(y)
            yl.append(label)
            ycol.append(lcol)
            y -= 1.0
    ax.set_yticks(yt)
    if show_labels:
        ax.set_yticklabels(yl)
        for t, c in zip(ax.get_yticklabels(), ycol):
            if c is None:
                t.set_color(INK)
                t.set_fontweight("bold")
            else:
                t.set_color(c)
    else:
        ax.set_yticklabels([])
    ax.set_ylim(y + 0.4, 0.6)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=2)
    return headers


# =============================================================================
# Supplementary Figure 1: Prompt sensitivity, system context & lymph node E2E
# =============================================================================
def build_supp_fig1() -> None:
    apply_style()
    plt.rcParams["savefig.bbox"] = "standard"

    MODEL_LABELS = {
        "gemini-2.5-flash": "Gemini 2.5 Flash",
        "claude-haiku-4-5-20251001": "Claude Haiku 4.5",
        "gpt-5.4": "GPT-5.4",
    }
    MODEL_COLORS = {m: STYLE_MODEL_COLORS[l] for m, l in MODEL_LABELS.items()}
    MODEL_MARKERS = {m: STYLE_MODEL_MARKERS[l] for m, l in MODEL_LABELS.items()}
    MODEL_EDGES = {
        m: ("#8F8F8F" if MODEL_COLORS[m].upper() == "#B5B5B5" else MODEL_COLORS[m])
        for m in MODEL_LABELS
    }
    MODELS = list(MODEL_LABELS.keys())

    SYS_NAME = {
        "chatspatial": "ChatSpatial agent",
        "chatspatial_single": "ChatSpatial single call",
        "stagent": "STAgent",
        "spatialagent": "SpatialAgent",
    }
    SYSTEM_COLORS = {k: STYLE_SYSTEM_COLORS[v] for k, v in SYS_NAME.items()}
    SYSTEM_LABELS = {"chatspatial": "ChatSpatial", "stagent": "STAgent", "spatialagent": "SpatialAgent"}

    CS_CONDITIONS = ["full_schema", "bare_schema", "no_schema", "stagent_context", "spatialagent_context"]
    CS_CONDITION_LABELS = {
        "full_schema": "ChatSpatial, full schema",
        "bare_schema": "ChatSpatial, bare schema",
        "no_schema": "ChatSpatial, minimal schema",
        "stagent_context": "STAgent context",
        "spatialagent_context": "SpatialAgent context",
    }
    CS_CONDITION_COLORS = {
        "full_schema": COBALT,
        "bare_schema": COBALT,
        "no_schema": COBALT,
        "stagent_context": SYSTEM_COLORS["stagent"],
        "spatialagent_context": SYSTEM_COLORS["spatialagent"],
    }

    SENS_GROUPS = ["spatial_domains", "deconvolution", "svg_detection", "cell_communication", "moran_i"]
    SENS_GROUP_DISPLAY = {
        "spatial_domains": "Spatial domains",
        "deconvolution": "Deconvolution",
        "svg_detection": "SVG detection",
        "cell_communication": "Cell communication",
        "moran_i": "Moran's $I$",
    }
    SENS_GROUP_CONSTRAINED = {
        "spatial_domains": ["method"],
        "deconvolution": ["method"],
        "svg_detection": ["method"],
        "cell_communication": ["method", "species"],
        "moran_i": ["analysis_type"],
    }
    ABLATION_TO_GROUP = {
        "spatial_domains": "spatial_domains",
        "deconvolution_rctd": "deconvolution",
        "svg_detection": "svg_detection",
        "cellchat": "cell_communication",
        "moran_i": "moran_i",
    }

    E2E_SYSTEMS = ["chatspatial", "stagent", "spatialagent"]
    E2E_TASKS = ["spatial_domains", "svg_detection", "cell_communication"]
    E2E_TASK_LABELS = {
        "spatial_domains": "Spatial domains",
        "svg_detection": "SVG detection",
        "cell_communication": "Cell communication",
    }
    E2E_CONC_METRIC_LABEL = {
        "spatial_domains": "ARI",
        "svg_detection": "Jaccard@100",
        "cell_communication": "Jaccard@50",
    }
    METRIC_OF_TASK = E2E_CONC_METRIC_LABEL

    # Load cross-system metrics
    cs_metrics = []
    cross_csv = DATA_DIR / "cross_system" / "analysis" / "cross_system_metrics.csv"
    with open(cross_csv) as f:
        for row in csv.DictReader(f):
            row["tool_correct_rate"] = float(row["tool_correct_rate"])
            row["tool_consistency"] = float(row["tool_consistency"])
            row["n_trials"] = int(row["n_trials"])
            cs_metrics.append(row)

    cs_accuracy, cs_consistency = {}, {}
    for cond in CS_CONDITIONS:
        for model in MODELS:
            rows = [r for r in cs_metrics if r["condition"] == cond and r["model"] == model]
            if rows:
                acc = [r["tool_correct_rate"] for r in rows]
                con = [r["tool_consistency"] for r in rows]
                cs_accuracy[(cond, model)] = tuple(v * 100 for v in bootstrap_ci(acc))
                cs_consistency[(cond, model)] = tuple(v * 100 for v in bootstrap_ci(con))
            else:
                cs_accuracy[(cond, model)] = (0, 0, 0)
                cs_consistency[(cond, model)] = (0, 0, 0)

    # Load sensitivity & invocation ablation
    sens_records = load_jsonl(DATA_DIR / "sensitivity" / "prompt_sensitivity_raw.jsonl")
    abl_records = load_jsonl(DATA_DIR / "ablation" / "invocation" / "ablation_invocation_raw.jsonl")

    sens_tool_accuracy = {}
    for gid in SENS_GROUPS:
        for model in MODELS:
            trials = [r for r in sens_records if r["group_id"] == gid and r["model"] == model]
            correct = [1.0 if t["tool_correct"] else 0.0 for t in trials]
            if correct:
                m, lo, hi = bootstrap_ci(correct)
                sens_tool_accuracy[(gid, model)] = (m * 100, lo * 100, hi * 100)
            else:
                sens_tool_accuracy[(gid, model)] = (0, 0, 0)

    def param_consistency_within(records, constrained_params):
        indexed = defaultdict(list)
        for r in records:
            indexed[(r.get("paraphrase_idx", 0), r["model"])].append(r)
        consistencies = []
        for (_, _), trials in indexed.items():
            for pname in constrained_params:
                vals = [
                    str(t["params"].get(pname))
                    for t in trials
                    if t.get("tool_correct") and t.get("parse_ok")
                ]
                if len(vals) >= 2:
                    mode_count = Counter(vals).most_common(1)[0][1]
                    consistencies.append(mode_count / len(vals))
        return consistencies

    def param_consistency_cross(records, constrained_params):
        indexed = defaultdict(lambda: defaultdict(list))
        for r in records:
            indexed[r["model"]][r["paraphrase_idx"]].append(r)
        consistencies = []
        for _, para_map in indexed.items():
            for pname in constrained_params:
                para_modes = []
                for pidx in sorted(para_map.keys()):
                    vals = [
                        str(t["params"].get(pname))
                        for t in para_map[pidx]
                        if t.get("tool_correct") and t.get("parse_ok")
                    ]
                    if vals:
                        para_modes.append(Counter(vals).most_common(1)[0][0])
                if len(para_modes) >= 2:
                    overall_mode = Counter(para_modes).most_common(1)[0][0]
                    consistencies.append(
                        sum(1 for m in para_modes if m == overall_mode) / len(para_modes)
                    )
        return consistencies

    sens_concordance = {}
    for gid in SENS_GROUPS:
        cp = SENS_GROUP_CONSTRAINED[gid]
        sens_group = [r for r in sens_records if r["group_id"] == gid]
        within_vals = param_consistency_within(sens_group, cp)
        abl_group = [
            r for r in abl_records
            if r.get("condition") == "full_schema"
            and ABLATION_TO_GROUP.get(r.get("prompt_id")) == gid
        ]
        abl_within = []
        abl_indexed = defaultdict(list)
        for r in abl_group:
            abl_indexed[r["model"]].append(r)
        for _, trials in abl_indexed.items():
            for pname in cp:
                vals = [
                    str(t["params"].get(pname))
                    for t in trials
                    if t.get("tool_correct") and t.get("parse_ok")
                ]
                if len(vals) >= 2:
                    mode_count = Counter(vals).most_common(1)[0][1]
                    abl_within.append(mode_count / len(vals))
        cross_vals = param_consistency_cross(sens_group, cp)
        all_within = abl_within + within_vals
        within_boot = bootstrap_ci(all_within) if all_within else (np.nan, np.nan, np.nan)
        cross_boot = bootstrap_ci(cross_vals) if cross_vals else (np.nan, np.nan, np.nan)
        sens_concordance[gid] = {
            "within": (within_boot[0] * 100, within_boot[1] * 100, within_boot[2] * 100),
            "cross": (cross_boot[0] * 100, cross_boot[1] * 100, cross_boot[2] * 100),
        }

    # Load E2E lymph node benchmark
    e2e_records = load_jsonl(DATA_DIR / "e2e_benchmark" / "e2e_benchmark_raw.jsonl")
    e2e_counts = {}
    for sys in E2E_SYSTEMS:
        for task in E2E_TASKS:
            trials = [r for r in e2e_records if r["system"] == sys and r["task_id"] == task]
            n_ok = sum(1 for t in trials if t["success"])
            e2e_counts[(sys, task)] = {"ok": n_ok, "fail": len(trials) - n_ok, "total": len(trials)}

    E2E_OUTPUTS_WITHOUT_PAIRS = {("stagent", "svg_detection"): 1, ("stagent", "cell_communication"): 0}
    _pairs = pd.read_csv(DATA_DIR / "e2e_benchmark" / "e2e_pairwise_concordance.csv")
    e2e_concordance, e2e_n_outputs, e2e_pair_rows = {}, {}, []
    for sys in E2E_SYSTEMS:
        for task in E2E_TASKS:
            sel = _pairs[(_pairs["system"] == sys) & (_pairs["task"] == task)]
            e2e_concordance[(sys, task)] = sel["value"].astype(float).tolist()
            reps = set(sel["rep_a"]) | set(sel["rep_b"])
            e2e_n_outputs[(sys, task)] = (
                len(reps) if reps else E2E_OUTPUTS_WITHOUT_PAIRS.get((sys, task), 0)
            )
            e2e_pair_rows += [
                (sys, task, METRIC_OF_TASK[task], int(r.rep_a), int(r.rep_b), float(r.value))
                for r in sel.itertuples()
            ]

    # ── Build 2-row Supplementary Figure 1 (180 mm x 138 mm) ──────────
    H_MM = 138.0
    fig = plt.figure(figsize=(DOUBLE_COL, H_MM / 25.4))
    HEADER_GAP = 1.85
    R1_Y, R1_H = 11.5, 56.8
    # Exact mm-per-row scale so Panel b's two sub-axes align 1-to-1 with Panel a's rows
    ROW_SCALE_MM = R1_H / (12.2 + HEADER_GAP)
    R2_Y, R2_H = 82.5, 44.0

    # Panel a: Tool selection accuracy across paraphrases & system contexts
    ax_a = ax_mm(fig, 34.0, R1_Y, 64.0, R1_H)
    a_blocks = [
        ("Paraphrases (full schema)", [(("sens", g), SENS_GROUP_DISPLAY[g], INK_SOFT) for g in SENS_GROUPS]),
        ("System context", [(("cs", c), CS_CONDITION_LABELS[c], CS_CONDITION_COLORS[c]) for c in CS_CONDITIONS]),
    ]
    row_dots(
        ax_a, a_blocks, MODELS,
        lambda key, model: (sens_tool_accuracy if key[0] == "sens" else cs_accuracy)[(key[1], model)],
        MODEL_COLORS, MODEL_MARKERS, MODEL_EDGES, offset_step=0.26, ms=3.0,
        header_gap=HEADER_GAP, show_labels=True, guide_lines=True,
    )
    ax_a.axvline(100, color=HAIRLINE, lw=0.4, zorder=1)
    ax_a.set_xlim(42, 104)
    ax_a.set_xticks([50, 75, 100])
    ax_a.spines["bottom"].set_bounds(45, 100)
    ax_a.set_xlabel("Tool selection accuracy (%)")
    finish_axis(ax_a)
    ax_a.tick_params(axis="y", length=0, labelsize=FS_TICK)

    # Model key above Panel a
    fx = -0.10
    for m in MODELS:
        ax_a.plot(
            [fx], [1.045], marker=MODEL_MARKERS[m], ms=3.3, ls="none",
            mfc=MODEL_COLORS[m], mec=MODEL_EDGES[m], mew=0.35,
            transform=ax_a.transAxes, clip_on=False,
        )
        t = ax_a.text(
            fx + 0.028, 1.045, MODEL_LABELS[m], fontsize=5.3, color=INK,
            va="center", ha="left", transform=ax_a.transAxes,
        )
        fig.canvas.draw()
        fx += 0.028 + t.get_window_extent().width / ax_a.bbox.width + 0.048

    # Panel b: Constrained parameter concordance (top) & Cross-replicate tool consistency (bottom)
    # Exact vertical alignment with Panel a's Block 0 (y = -1..-5) and Block 1 (y = -8.85..-12.85)
    b_x, b_w = 108.0, 67.0
    b_sub_h = 5.2 * ROW_SCALE_MM
    ax_b_top = ax_mm(fig, b_x, R1_Y + 1.0 * ROW_SCALE_MM, b_w, b_sub_h)
    ax_b_bot = ax_mm(fig, b_x, R1_Y + (7.0 + HEADER_GAP) * ROW_SCALE_MM, b_w, b_sub_h)
    PARA_SERIES = ["within", "cross"]
    PARA_COLORS = {"within": INK, "cross": INK}
    PARA_MARKERS = {"within": "o", "cross": "o"}
    PARA_LABELS = {"within": "Within paraphrase (3 LLMs)", "cross": "Across paraphrases"}

    row_dots(
        ax_b_top,
        [(None, [(g, SENS_GROUP_DISPLAY[g], INK_SOFT) for g in SENS_GROUPS])],
        PARA_SERIES,
        lambda g, s: sens_concordance[g][s],
        PARA_COLORS, PARA_MARKERS,
        offset_step=0.28, ms=3.1, open_series=("cross",),
        show_labels=False, guide_lines=True,
    )
    ax_b_top.axvline(100, color=HAIRLINE, lw=0.4, zorder=1)
    ax_b_top.set_xlim(58, 104)
    ax_b_top.set_xticks([60, 80, 100])
    ax_b_top.spines["bottom"].set_bounds(60, 100)
    ax_b_top.set_xlabel("Parameter concordance (%)", labelpad=1.5)
    finish_axis(ax_b_top)

    sx = 0.01
    for s in PARA_SERIES:
        ax_b_top.plot(
            [sx], [1.11], marker="o", ms=3.1, ls="none",
            mfc=INK if s == "within" else "white", mec=INK, mew=0.6,
            transform=ax_b_top.transAxes, clip_on=False,
        )
        t = ax_b_top.text(
            sx + 0.030, 1.11, PARA_LABELS[s], fontsize=5.3, color=INK,
            va="center", ha="left", transform=ax_b_top.transAxes,
        )
        fig.canvas.draw()
        sx += 0.030 + t.get_window_extent().width / ax_b_top.bbox.width + 0.055

    row_dots(
        ax_b_bot,
        [(None, [(c, CS_CONDITION_LABELS[c], CS_CONDITION_COLORS[c]) for c in CS_CONDITIONS])],
        MODELS,
        lambda c, m: cs_consistency[(c, m)],
        MODEL_COLORS, MODEL_MARKERS, MODEL_EDGES,
        offset_step=0.24, ms=3.0,
        show_labels=False, guide_lines=True,
    )
    ax_b_bot.axvline(100, color=HAIRLINE, lw=0.4, zorder=1)
    ax_b_bot.set_xlim(58, 104)
    ax_b_bot.set_xticks([60, 80, 100])
    ax_b_bot.spines["bottom"].set_bounds(60, 100)
    ax_b_bot.set_xlabel("Cross-replicate tool consistency (%)")
    finish_axis(ax_b_bot)

    # Compact 3-LLM key right above ax_b_bot
    mbx = 0.01
    for m in MODELS:
        ax_b_bot.plot(
            [mbx], [1.09], marker=MODEL_MARKERS[m], ms=3.1, ls="none",
            mfc=MODEL_COLORS[m], mec=MODEL_EDGES[m], mew=0.35,
            transform=ax_b_bot.transAxes, clip_on=False,
        )
        tb = ax_b_bot.text(
            mbx + 0.028, 1.09, MODEL_LABELS[m], fontsize=5.2, color=INK,
            va="center", ha="left", transform=ax_b_bot.transAxes,
        )
        fig.canvas.draw()
        mbx += 0.028 + tb.get_window_extent().width / ax_b_bot.bbox.width + 0.045

    # Row 2: Panels c and d (Human lymph node 3-task E2E runs completed & pairwise concordance)
    g_rows = []
    y = 0.0
    for b, task in enumerate(E2E_TASKS):
        if b > 0:
            y -= 0.45
        g_rows.append((y, "header", task, None))
        y -= 1.0
        for sys in E2E_SYSTEMS:
            g_rows.append((y, "sys", task, sys))
            y -= 1.0
    Y_MIN = y + 0.45

    ax_c = ax_mm(fig, 36.0, R2_Y, 50.0, R2_H)
    ax_d = ax_mm(fig, 108.0, R2_Y, 61.0, R2_H)

    for yy, kind, task, sys in g_rows:
        if kind == "header":
            continue
        cnt = e2e_counts[(sys, task)]
        n_scorable = e2e_n_outputs.get((sys, task), cnt["ok"])
        for k in range(cnt["total"]):
            has_out = k < n_scorable
            ran_no_out = (n_scorable <= k < cnt["ok"])
            if has_out:
                mfc, mec, mew = SYSTEM_COLORS[sys], SYSTEM_COLORS[sys], 0.6
            elif ran_no_out:
                mfc, mec, mew = "#F7EAE6", SYSTEM_COLORS[sys], 0.85
            else:
                mfc, mec, mew = "white", "#B8B8B8", 0.6
            ax_c.plot(
                [k], [yy], marker="o", ms=4.2, ls="none",
                mfc=mfc, mec=mec, mew=mew, zorder=3,
            )
            if ran_no_out:
                ax_c.plot([k], [yy], marker="x", ms=2.4, ls="none",
                          mec=SYSTEM_COLORS[sys], mew=0.55, zorder=4)
        lbl_c = f"{cnt['ok']}/{cnt['total']} (0 L\u2013R)" if (cnt["ok"] > 0 and n_scorable == 0) else f"{cnt['ok']}/{cnt['total']}"
        ax_c.text(
            cnt["total"] - 0.20, yy, lbl_c, fontsize=5.3 if n_scorable == 0 else 5.7,
            color=SYSTEM_COLORS[sys] if (cnt["ok"] > 0 and n_scorable == 0) else (INK if cnt["ok"] == cnt["total"] else INK_SOFT),
            fontweight="bold" if (cnt["ok"] == cnt["total"] and n_scorable > 0) else "normal",
            va="center", ha="left",
        )
    ax_c.set_yticks([r[0] for r in g_rows])
    ax_c.set_yticklabels([
        E2E_TASK_LABELS[r[2]] if r[1] == "header" else SYSTEM_LABELS[r[3]]
        for r in g_rows
    ])
    for t, r in zip(ax_c.get_yticklabels(), g_rows):
        if r[1] == "header":
            t.set_color(INK)
            t.set_fontweight("bold")
            t.set_fontsize(6.2)
        else:
            t.set_color(SYSTEM_COLORS[r[3]])
            t.set_fontsize(5.8)
    ax_c.set_ylim(Y_MIN, 0.6)
    ax_c.set_xlim(-0.5, 7.6)
    ax_c.set_xticks([])
    for sp_name in ("left", "bottom"):
        ax_c.spines[sp_name].set_visible(False)
    ax_c.tick_params(axis="y", length=0, pad=3, labelsize=5.8)
    ax_c.set_xlabel("Runs completed (lymph node, Claude Sonnet 4)", labelpad=6)
    ax_c.xaxis.label.set_size(6.2)

    for yy, kind, task, sys in g_rows:
        if kind == "header":
            ax_d.text(
                -0.01, yy, E2E_CONC_METRIC_LABEL[task], fontsize=5.8,
                fontweight="bold", color=INK_SOFT, va="center", ha="left",
            )
            continue
        pairs = np.asarray(e2e_concordance.get((sys, task), []), float)
        if len(pairs) == 0:
            k = e2e_n_outputs.get((sys, task), 0)
            msg = "1 output, no pairs" if k == 1 else ("no L\u2013R table saved (0/5 scorable)" if k == 0 else f"{k} outputs")
            ax_d.text(
                0.5, yy, msg, fontsize=5.6, color=INK_SOFT,
                va="center", ha="center", style="italic",
            )
            continue
        rng = np.random.default_rng(7 + E2E_TASKS.index(task) * 10 + E2E_SYSTEMS.index(sys))
        jit = rng.uniform(-0.24, 0.24, len(pairs))
        ax_d.scatter(
            pairs, yy + jit, s=10, color=SYSTEM_COLORS[sys],
            alpha=0.80, edgecolors="none", zorder=3,
        )
        mv = pairs.mean()
        ax_d.plot(
            [mv, mv], [yy - 0.36, yy + 0.36], color=INK, lw=1.2,
            solid_capstyle="butt", zorder=4,
        )
        ax_d.text(
            1.04, yy, f"{mv:.2f}", fontsize=5.8,
            fontweight="bold" if sys == "chatspatial" else "normal",
            color=COBALT if sys == "chatspatial" else INK,
            va="center", ha="left", clip_on=False,
        )
    ax_d.text(
        1.04, 0.6, "Mean", fontsize=5.6, fontweight="bold",
        color=INK_SOFT, va="bottom", ha="left", clip_on=False,
    )
    ax_d.set_ylim(Y_MIN, 0.6)
    ax_d.set_xlim(-0.03, 1.03)
    ax_d.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_d.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    ax_d.set_yticks([])
    ax_d.spines["left"].set_visible(False)
    ax_d.axvline(1.0, color=HAIRLINE, lw=0.4, zorder=1)
    ax_d.set_xlabel("Pairwise concordance between completed replicates")
    finish_axis(ax_d)

    sep_ys = [r[0] + 0.72 for r in g_rows if r[1] == "header"][1:]
    for sy in sep_ys:
        for ax in (ax_c, ax_d):
            ax.axhline(sy, color=HAIRLINE, lw=0.4, zorder=1)

    fw, fh = fig.get_size_inches() * 25.4
    for lx_mm, ly_mm, letter in [
        (2.0, 4.8, "a"),
        (101.5, 4.8, "b"),
        (2.0, R2_Y - 3.8, "c"),
        (101.5, R2_Y - 3.8, "d"),
    ]:
        fig.text(
            lx_mm / fw, 1 - ly_mm / fh, letter,
            **{**PANEL_LABEL_FONT, "color": INK},
            va="baseline", ha="left",
        )

    save_fig(fig, FIG_DIR / "supp_fig1")
    plt.close(fig)

    # Save source data for Supplementary Figure 1
    rows_a = []
    for gid in SENS_GROUPS:
        for model in MODELS:
            m, lo, hi = sens_tool_accuracy[(gid, model)]
            n = sum(1 for r in sens_records if r["group_id"] == gid and r["model"] == model)
            rows_a.append({
                "block": "Paraphrases (full schema)", "row": SENS_GROUP_DISPLAY[gid],
                "key": gid, "model": model, "accuracy_pct": m, "ci_lo_pct": lo,
                "ci_hi_pct": hi, "n_trials": n, "bootstrap_unit": "trial",
            })
    for cond in CS_CONDITIONS:
        for model in MODELS:
            m, lo, hi = cs_accuracy[(cond, model)]
            rows = [r for r in cs_metrics if r["condition"] == cond and r["model"] == model]
            rows_a.append({
                "block": "System context", "row": CS_CONDITION_LABELS[cond],
                "key": cond, "model": model, "accuracy_pct": m, "ci_lo_pct": lo,
                "ci_hi_pct": hi, "n_trials": sum(r["n_trials"] for r in rows),
                "bootstrap_unit": "prompt",
            })
    pd.DataFrame(rows_a).to_csv(SOURCE_DIR / "SuppFig1a_tool_selection.csv", index=False)
    pd.DataFrame([
        {
            "prompt_group": gid, "series": s,
            "concordance_pct": sens_concordance[gid][s][0],
            "ci_lo_pct": sens_concordance[gid][s][1],
            "ci_hi_pct": sens_concordance[gid][s][2],
        }
        for gid in SENS_GROUPS for s in PARA_SERIES
    ]).to_csv(SOURCE_DIR / "SuppFig1b_param_concordance.csv", index=False)
    pd.DataFrame([
        {
            "condition": cond, "model": model,
            "consistency_pct": cs_consistency[(cond, model)][0],
            "ci_lo_pct": cs_consistency[(cond, model)][1],
            "ci_hi_pct": cs_consistency[(cond, model)][2],
        }
        for cond in CS_CONDITIONS for model in MODELS
    ]).to_csv(SOURCE_DIR / "SuppFig1b_tool_consistency.csv", index=False)
    pd.DataFrame([
        {"system": sys, "task": task, "n_runs": e2e_counts[(sys, task)]["total"], "n_completed": e2e_counts[(sys, task)]["ok"]}
        for task in E2E_TASKS for sys in E2E_SYSTEMS
    ]).to_csv(SOURCE_DIR / "SuppFig1c_runs_completed.csv", index=False)
    pd.DataFrame(
        e2e_pair_rows, columns=["system", "task", "metric", "rep_a", "rep_b", "concordance"]
    ).to_csv(SOURCE_DIR / "SuppFig1d_pairwise_concordance.csv", index=False)
    # Trial-level records and summaries behind panels a-d
    read_sensitivity_trials(DATA_DIR / "sensitivity" / "prompt_sensitivity_raw.jsonl").to_csv(
        SOURCE_DIR / "SuppFig1ab_sens_trials.csv", index=False)
    pd.read_csv(DATA_DIR / "sensitivity" / "prompt_sensitivity_results.csv").to_csv(
        SOURCE_DIR / "SuppFig1ab_sens_summary.csv", index=False)
    pd.read_csv(cross_csv).to_csv(SOURCE_DIR / "SuppFig1ab_cross_system.csv", index=False)
    pd.read_csv(DATA_DIR / "e2e_benchmark" / "e2e_benchmark_results.csv").to_csv(
        SOURCE_DIR / "SuppFig1cd_e2e_summary.csv", index=False)

if __name__ == "__main__":
    build_supp_fig1()
