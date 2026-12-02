"""Figure 1 (Direction A, Ink & Cobalt), flagship Nature-style schematic.

Writes paper/figures/figure1.svg and exports it to figure1.pdf and figure1.png with rsvg-convert:
  rsvg-convert -f pdf -o figure1.pdf figure1.svg
  rsvg-convert -f png -d 300 -p 300 -o figure1.png figure1.svg
Source data of panels b and d: source_data/Fig1b_configurations.csv, Fig1b_parameters.csv and
Fig1d_categories.csv, counted from data/expA/configurations_dlpfc155.csv.gz,
data/schema_constraints/constraint_surface_chatspatial.csv and Supplementary Table 2. The numbers drawn in
panels b and d are checked against these tables.

Page 180 mm wide. viewBox has generous outer padding (~5 mm on all four sides).
Font sizes: 8 pt -> panel letters, 7 pt -> panel titles, 6.5 pt -> headers,
6 pt -> body, 5.5 pt -> smallest text, 5.0 pt -> micro pill labels.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pandas as pd

FIG_DIR = Path(__file__).resolve().parent
PAPER_DIR = FIG_DIR.parent
SOURCE_DIR = PAPER_DIR / "source_data"
OUT = FIG_DIR / "figure1.svg"

# ---- palette (figure_style.py, Direction A) ----
COBALT, COBALT_DARK, COBALT_MID, COBALT_LIGHT = "#1F5A96", "#154270", "#6E97C4", "#C9DAEC"
ACCENT_FILL = "#EAF1F8"            # SCHEMATIC["accent_fill"]
LANE_COBALT_BG = "#F3F7FC"         # soft architectural lane backdrop (lower lane)
LANE_COBALT_EDGE = "#D4E2F1"
LANE_RUST_BG = "#FDF6F4"           # soft architectural lane backdrop (upper lane)
LANE_RUST_EDGE = "#ECCEC6"
TRACK_FILL = "#EEF2F6"             # subtle bar track / pill background
CARD_BG = "#F8FAFC"                # soft neutral card fill
RUST = "#B4513A"
RUST_FILL = "#FDF6F4"
RUST_EDGE = "#D89A8B"
TEAL = "#5E9AAE"
GOLD = "#C2913A"
NAVY = "#2E4A6B"
INK, INK_SOFT = "#1A1A1A", "#444444"
HAIRLINE, NEUTRAL_LIGHT = "#C8C8C8", "#E4E4E4"
EDGE = "#A6A6A6"                   # neutral box outline
ICON = "#444444"                   # monoline icon stroke

PAD_X, PAD_Y = 56, 48              # generous outer margins (~5 mm) around all four sides
W, H = 1800, 1220
VW, VH = W + 2 * PAD_X, H + 2 * PAD_Y
PT = VW / (180 / 25.4 * 72)        # units per pt at 180 mm full print width
F_LET, F_TITLE, F_HEAD, F_BODY, F_SMALL, F_MICRO = (
    8.0 * PT, 7.0 * PT, 6.5 * PT, 6.0 * PT, 5.6 * PT, 5.2 * PT
)
SW_BOX, SW_ACC, SW_ICON, SW_ARROW, SW_THIN = 1.4, 1.8, 2.0, 1.8, 1.4
MONO = "Courier New, Courier, monospace"

METHOD_COLORS = {
    "SpaGCN": "#2E4A6B",
    "STAGATE": "#5E9AAE",
    "GraphST": "#C2913A",
    "BANKSY": RUST,
    "Leiden": "#7A8B99",
    "Louvain": "#4A5568",
}

parts: list[str] = []


def add(s: str) -> None:
    parts.append(s)


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=F_BODY, weight="normal", fill=INK, anchor="start", italic=False, mono=False):
    fam = f' font-family="{MONO}"' if mono else ""
    st = ' font-style="italic"' if italic else ""
    wt = f' font-weight="{weight}"' if weight != "normal" else ""
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:.2f}"{wt}{st}{fam} fill="{fill}" '
        f'text-anchor="{anchor}">{esc(s)}</text>')


def lines(x, y, ls, size=F_BODY, lh=None, **kw):
    lh = lh or size * 1.22
    for i, s in enumerate(ls):
        text(x, y + i * lh, s, size=size, **kw)


def rect(x, y, w, h, stroke=EDGE, fill="#FFFFFF", sw=SW_BOX, rx=8, shadow=False):
    if shadow:
        add(f'<rect x="{x + 2.0:.1f}" y="{y + 3.0:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="#0F2942" fill-opacity="0.065" stroke="none"/>')
    add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}"/>')


def top_band(x, y, w, h, fill, rx=8):
    """Rounded top header band inside a card of width w and corner radius rx."""
    add(f'<path d="M{x + 0.8:.1f} {y + h:.1f}V{y + rx:.1f}Q{x + 0.8:.1f} {y + 0.8:.1f} '
        f'{x + rx:.1f} {y + 0.8:.1f}H{x + w - rx:.1f}Q{x + w - 0.8:.1f} {y + 0.8:.1f} '
        f'{x + w - 0.8:.1f} {y + rx:.1f}V{y + h:.1f}Z" fill="{fill}" stroke="none"/>')


def pill(x, y, w, h, label, stroke=EDGE, fill="#FFFFFF", text_fill=INK, size=F_MICRO,
         mono=False, bold=False, sw=1.1, dot_color=None):
    rx = h / 2
    rect(x, y, w, h, stroke=stroke, fill=fill, sw=sw, rx=rx)
    if dot_color:
        circle(x + 9.5, y + h / 2, 3.3, stroke="none", fill=dot_color, sw=0)
        text(x + (w + 7) / 2, y + h / 2 + size * 0.34, label, size=size,
             weight="bold" if bold else "normal", fill=text_fill, anchor="middle", mono=mono)
    else:
        text(x + w / 2, y + h / 2 + size * 0.34, label, size=size,
             weight="bold" if bold else "normal", fill=text_fill, anchor="middle", mono=mono)


def path(d, stroke=ICON, sw=SW_ICON, fill="none", extra=""):
    add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" '
        f'stroke-linecap="round" stroke-linejoin="round"{extra}/>')


def arrow(d, color=INK_SOFT, sw=SW_ARROW, both=False):
    mk = {COBALT: "arrC", RUST: "arrR"}.get(color, "arrG")
    st = f' marker-start="url(#{mk})"' if both else ""
    add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="butt" '
        f'stroke-linejoin="round" marker-end="url(#{mk})"{st}/>')


def circle(cx, cy, r, stroke=ICON, fill="none", sw=SW_ICON):
    add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>')


def g_open(tx, ty, s=1.0, gid=None):
    i = f' id="{gid}"' if gid else ""
    add(f'<g{i} transform="translate({tx:.1f} {ty:.1f}) scale({s})">')


def g_close():
    add("</g>")


def badge(cx, cy, n, r=11.5):
    circle(cx, cy, r, stroke=COBALT, fill=COBALT, sw=0.8)
    text(cx, cy + 6.8, str(n), size=F_SMALL, weight="bold", fill="#FFFFFF", anchor="middle")


def check_badge(cx, cy, r=8.0):
    circle(cx, cy, r, stroke="none", fill=COBALT, sw=0)
    path(f"M{cx - 3.8:.1f} {cy + 0.2:.1f}l2.6 2.8 5.2-5.6", stroke="#FFFFFF", sw=1.6)


def panel_header(x, y, letter, title_lines, sub=None):
    """Letter + bold title. Every row-2 header occupies two text lines."""
    text(x, y, letter, size=F_LET, weight="bold")
    for i, s in enumerate(title_lines):
        text(x + 30, y + i * 30, s, size=F_TITLE, weight="bold")
    if sub:
        text(x + 30, y + len(title_lines) * 30, sub, size=F_BODY, fill=COBALT, weight="bold")


# ---------------------------------------------------------------- icons & vivid graphics
def ic_person(x, y, s=1.0, c=ICON):
    g_open(x, y, s)
    circle(20, 12, 7.5, stroke=c, fill="#FFFFFF", sw=SW_ICON / s)
    path("M5 38c0-9.5 6.8-16 15-16s15 6.5 15 16", stroke=c, fill="#FFFFFF", sw=SW_ICON / s)
    g_close()


def ic_chip(x, y, s=1.0, c=ICON):
    g_open(x, y, s)
    rect(8, 8, 24, 24, stroke=c, fill="#FFFFFF", sw=SW_ICON / s, rx=4)
    path("M15 2v6M20 2v6M25 2v6M15 32v6M20 32v6M25 32v6M2 15h6M2 20h6M2 25h6M32 15h6M32 20h6M32 25h6",
         stroke=c, sw=SW_ICON / s)
    path("M20 13.5c.7 4.3 1.9 5.6 6 6.5-4.1.9-5.3 2.2-6 6.5-.7-4.3-1.9-5.6-6-6.5 4.1-.9 5.3-2.2 6-6.5Z",
         stroke=c, fill=c, sw=SW_ICON / s * 0.5)
    g_close()


def ic_shield(x, y, s=1.0, c=COBALT):
    g_open(x, y, s)
    path("M20 3 34 8v11c0 9-6 15-14 18C12 34 6 28 6 19V8Z", stroke=c, fill=ACCENT_FILL, sw=SW_ICON / s)
    path("m13 20 5 5 9-10", stroke=c, sw=SW_ICON / s * 1.1)
    g_close()


def ic_clipboard(x, y, s=1.0, c=COBALT):
    g_open(x, y, s)
    path("M12 6H8v31h24V6h-4", stroke=c, fill=ACCENT_FILL, sw=SW_ICON / s)
    path("M14 3h12v6H14Z", stroke=c, fill="#FFFFFF", sw=SW_ICON / s)
    path("m13 18 3 3 5-6M24 18h5M13 29l3 3 5-6M24 29h5", stroke=c, sw=SW_ICON / s)
    g_close()


def ic_dual_runtime(x, y, s=1.0):
    """Dual-language (Py / R) runtime icon for C3."""
    g_open(x, y, s)
    # Left badge (Py)
    rect(-2, 4, 29, 25, stroke=COBALT, fill=ACCENT_FILL, sw=1.5 / s, rx=5)
    text(12.5, 21.5, "Py", size=4.6 * PT, weight="bold", fill=COBALT, anchor="middle")
    # Right badge (R)
    rect(33, 4, 29, 25, stroke=COBALT_MID, fill="#FFFFFF", sw=1.5 / s, rx=5)
    text(47.5, 21.5, "R", size=4.6 * PT, weight="bold", fill=NAVY, anchor="middle")
    # Connecting bridge + central state node
    path("M27 16.5H33", stroke=COBALT, sw=1.8 / s)
    circle(30, 16.5, 3.0, stroke="#FFFFFF", fill=COBALT, sw=1.0 / s)
    g_close()


def ic_doc(x, y, s=1.0, c=COBALT):
    g_open(x, y, s)
    path("M8 3h17l8 8v26H8Z", stroke=c, fill="#FFFFFF", sw=SW_ICON / s)
    path("M25 3v8h8M13 18h15M13 24h15M13 30h10", stroke=c, sw=SW_ICON / s)
    g_close()


def ic_container(x, y, s=1.0, c=ICON):
    g_open(x, y, s)
    path("M3 11h34v22H3Z", stroke=c, fill="#F5F7FA", sw=SW_ICON / s)
    path("M10 15v14M16 15v14M22 15v14M28 15v14M3 7h34", stroke=c, sw=SW_ICON / s)
    g_close()


def ic_code(x, y, s=1.0, c=RUST):
    g_open(x, y, s)
    path("M13 11 4 20l9 9M27 11l9 9-9 9M23 7l-6 26", stroke=c, sw=SW_ICON / s)
    g_close()


def ic_xcircle(x, y, s=1.0, c=RUST):
    g_open(x, y, s)
    circle(20, 20, 15, stroke=c, fill="#FFFFFF", sw=SW_ICON / s)
    path("M14 14l12 12M26 14 14 26", stroke=c, sw=SW_ICON / s)
    g_close()


# ---- High-definition hexagonal spatial transcriptomics tissue slice generator ----
def draw_hex_slice(cx: float, cy: float, pitch: float, mode: str, frame: bool = False) -> None:
    """Draw a realistic hexagonal-grid spatial transcriptomics tissue section centered at (cx, cy).

    mode:
      - 'input': unclustered spatial expression gradient inside a Visium capture frame with fiducial rings
      - 'laminar': 4-layer cortical domain parcellation (Navy -> Teal -> Gold -> Rust)
      - 'var0', 'var1', 'var2': discordant/noisy domain partitions for the unconstrained code lane
    """
    if frame:
        fw, fh = pitch * 9.8, pitch * 7.8
        rect(cx - fw / 2, cy - fh / 2, fw, fh, stroke=COBALT_LIGHT, fill="#FFFFFF", sw=1.1, rx=4)
        # 4 Visium-style corner fiducial rings
        for fx in (cx - fw / 2 + 4.5, cx + fw / 2 - 4.5):
            for fy in (cy - fh / 2 + 4.5, cy + fh / 2 - 4.5):
                circle(fx, fy, 2.0, stroke=RUST_EDGE, fill="none", sw=0.9)

    r_spot = pitch * 0.41
    dy = pitch * math.sqrt(3) / 2
    for row in range(-3, 4):
        for col in range(-4, 5):
            sx = col * pitch + (0.5 * pitch if (row % 2 != 0) else 0.0)
            sy = row * dy
            # Realistic kidney/cortical slice boundary with upper-right sulcal indentation
            nx, ny = sx / (pitch * 3.85), sy / (pitch * 2.85)
            d2 = nx * nx + ny * ny - 0.16 * nx * ny
            if nx > 0.15 and ny < -0.25:
                d2 += 0.28 * (nx - 0.15) * (-ny - 0.25)
            if d2 > 1.02:
                continue

            # Assign spot color by mode
            if mode == "input":
                # Smooth spatial expression gradient across the tissue
                val = ny * 0.55 - nx * 0.35
                if val < -0.25:
                    col_hex = "#3B6E9C"
                elif val < 0.15:
                    col_hex = "#7BA5CA"
                else:
                    col_hex = "#B8D0E6"
            elif mode == "laminar":
                # Curved cortical layers L1 -> L4
                layer_v = ny + 0.18 * (nx * nx) - 0.12 * nx
                if layer_v < -0.42:
                    col_hex = NAVY
                elif layer_v < 0.02:
                    col_hex = TEAL
                elif layer_v < 0.44:
                    col_hex = GOLD
                else:
                    col_hex = RUST
            elif mode == "var0":
                # Arbitrary vertical split
                col_hex = RUST if nx < -0.05 else ("#9E9E9E" if nx < 0.42 else GOLD)
            elif mode == "var1":
                # Salt-and-pepper noisy fragmentation
                hval = (row * 7 + col * 13) % 5
                col_hex = [RUST, "#B5B5B5", GOLD, "#D89A8B", NAVY][hval]
            else:  # var2
                # Diagonal over-merged split
                col_hex = "#8C8C8C" if (nx + ny) < 0.15 else RUST

            circle(cx + sx, cy + sy, r_spot, stroke="none", fill=col_hex, sw=0)


# ---- Source data of panels b and d ----
# Figure 1b: tool calls per section of each method in the robustness study (PREREGISTRATION, 1.5.5 addendum);
# each call is scored with six post-processing variants (unrefined, or refined at 0.1/0.3/0.5/0.7/0.9).
FIG1B_METHODS = [("spagcn", "SpaGCN"), ("stagate", "STAGATE"), ("graphst", "GraphST"),
                 ("banksy", "BANKSY"), ("leiden", "Leiden"), ("louvain", "Louvain")]


def fig1b_configurations() -> pd.DataFrame:
    """Schema-valid configurations per section of each method (grid and default calls x 6 variants),
    counted in the robustness-study configuration table and checked to be equal on all 12 sections."""
    df = pd.read_csv(PAPER_DIR / "experiments" / "robustness" / "results" / "configurations_dlpfc170.csv.gz",
                     usecols=["section", "method", "strategy", "rep", "call_id", "config"])
    df = df[(df["rep"] == "full") & (df["strategy"] != "expert")]
    calls = df.groupby(["method", "section"])["call_id"].nunique().unstack()
    confs = df.groupby(["method", "section"])["config"].nunique().unstack()
    rows = []
    for key, label in FIG1B_METHODS:
        if calls.loc[key].nunique() != 1 or confs.loc[key].nunique() != 1:
            raise ValueError(f"{label}: configuration count differs between sections")
        rows.append({"method": label, "calls_per_section": int(calls.loc[key].iloc[0]),
                     "postprocessing_variants": int(confs.loc[key].iloc[0] // calls.loc[key].iloc[0]),
                     "configurations_per_section": int(confs.loc[key].iloc[0]),
                     "n_sections": int(calls.shape[1])})
    out = pd.DataFrame(rows)
    if out["configurations_per_section"].sum() != 2724:
        raise ValueError("Figure 1b configurations do not sum to 2,724")
    return out


def fig1b_parameters() -> pd.DataFrame:
    """Parameters of the 21 tools of ChatSpatial by constraint type; last row, the totals
    (479 parameters: 398 constrained by enumerations, numeric bounds or defaults, 81 free text)."""
    df = pd.read_csv(PAPER_DIR / "experiments" / "schema_constraints" / "constraint_surface_chatspatial_1.7.0.csv")
    df = df.drop(columns=["determinism_score"])
    df.insert(df.columns.get_loc("free_text_params"), "constrained_params",
              df["enum_constrained_params"] + df["numeric_constrained_params"] + df["default_params"])
    total = df.drop(columns=["tool_name"]).sum()
    df = pd.concat([df, pd.DataFrame([{"tool_name": "All 21 tools", **total.to_dict()}])], ignore_index=True)
    if (int(total["total_params"]), int(total["constrained_params"]), int(total["free_text_params"])) != (479, 398, 81):
        raise ValueError("Figure 1b parameter split is not 479/398/81")
    return df


def fig1d_categories() -> pd.DataFrame:
    """Methods per analytical category, counted in Supplementary Table 2 (one row per selectable method)."""
    df = pd.read_csv(PAPER_DIR / "supplementary_tables" / "Supplementary_Table_2_Integrated_Methods.csv")
    out = (df.groupby("Analytical Category", sort=False).size().rename("n_methods").reset_index()
           .sort_values("n_methods", ascending=False, kind="stable").reset_index(drop=True))
    if len(out) != 13 or out["n_methods"].sum() != 67:
        raise ValueError("Figure 1d does not have 67 methods in 13 categories")
    return out


FIG1B_CONF = fig1b_configurations()
FIG1B_PARAMS = fig1b_parameters()
FIG1D_CATS = fig1d_categories()
SOURCE_DIR.mkdir(exist_ok=True)
FIG1B_CONF.to_csv(SOURCE_DIR / "Fig1b_configurations.csv", index=False)
FIG1B_PARAMS.to_csv(SOURCE_DIR / "Fig1b_parameters.csv", index=False)
FIG1D_CATS.to_csv(SOURCE_DIR / "Fig1d_categories.csv", index=False)


# =================================================================== document
add(f'<svg xmlns="http://www.w3.org/2000/svg" width="180mm" height="{VH * 180 / VW:.3f}mm" '
    f'viewBox="{-PAD_X} {-PAD_Y} {VW} {VH}" font-family="Arial, Helvetica, sans-serif">')
add('<title>ChatSpatial overview</title>')
add('<desc>From request to recorded result; typed schemas define an enumerable parameter space; '
    'one recorded workflow across Python and R; 67 methods in 13 categories.</desc>')
add('<defs>')
for mid_, colr in (("arrG", INK_SOFT), ("arrC", COBALT), ("arrR", RUST)):
    add(f'<marker id="{mid_}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="10" markerHeight="10" '
        f'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0 0.8 10 5 0 9.2Z" fill="{colr}"/></marker>')
add('</defs>')
add(f'<rect x="{-PAD_X}" y="{-PAD_Y}" width="{VW}" height="{VH}" fill="#FFFFFF"/>')


def mid(c):
    return (c[0] + c[1]) / 2


# =================================================================== panel a  (0-1800 x 0-520)
add('<g id="panel_a">')
text(0, 24, "a", size=F_LET, weight="bold")
text(30, 24, "From request to recorded result", size=F_TITLE, weight="bold")

# strict shared column grid across upper and lower lanes
C0 = (0, 220)        # user request + input tissue
C1 = (274, 642)      # LLM step
C2 = (694, 1006)     # validation / execution check
C3 = (1062, 1298)    # variable partitions / wrapper
C4 = (1348, 1580)    # unrecorded result / result + record
C5 = (1628, 1800)    # re-execution
UT, UH = 72, 84      # uniform upper-lane card top & height
A1 = UT + UH / 2     # upper (code-generation) lane axis = 114
BT, BH = 220, 156    # uniform lower-lane card top & height
A2 = BT + BH / 2     # lower (ChatSpatial) lane axis = 298

# ---- Architectural lane backdrops + explicit lane headers
rect(C1[0] - 12, UT - 10, C4[1] - C1[0] + 24, UH + 20, stroke=LANE_RUST_EDGE, fill=LANE_RUST_BG, sw=1.0, rx=12)
text(C1[0] - 4, UT - 16, "Unconstrained code generation", size=5.2 * PT, weight="bold", fill=RUST)
rect(C1[0] - 12, BT - 10, C5[1] - C1[0] + 24, BH + 20, stroke=LANE_COBALT_EDGE, fill=LANE_COBALT_BG, sw=1.0, rx=12)
text(C1[0] - 4, BT - 16, "ChatSpatial schema-enforced execution", size=5.2 * PT, weight="bold", fill=COBALT)

# ---- user request + Visium-style spatial tissue capture slide
ic_person(mid(C0) - 20, 156, 1.0)
BUB = (C0[0], BT, C0[1] - C0[0], BH)
rect(*BUB, stroke=EDGE, fill="#FFFFFF", rx=9, shadow=True)
path(f"M{mid(C0) - 8} {BT} {mid(C0)} {BT - 10} {mid(C0) + 8} {BT}", stroke=EDGE, sw=SW_BOX, fill="#FFFFFF")
add(f'<path d="M{mid(C0) - 6.5} {BT + 1}h13" stroke="#FFFFFF" stroke-width="2.6"/>')
lines(mid(C0), BT + 29, ["“Identify spatial", "domains in this", "section.”"], size=F_BODY, lh=22, anchor="middle")
add(f'<path d="M{C0[0] + 14} {BT + 86}H{C0[1] - 14}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')
# Hexagonal spatial tissue slide preview inside C0
draw_hex_slice(C0[0] + 42, BT + 122, pitch=5.2, mode="input", frame=True)
text(C0[0] + 75, BT + 117, "Input section", size=5.8 * PT, weight="bold", fill=COBALT)
text(C0[0] + 75, BT + 138, "spatial spots", size=5.8 * PT, fill=INK_SOFT)

# fork
FX = 244
arrow(f"M{C0[1]} {A2}H{C1[0] - 2}", color=COBALT)
arrow(f"M{FX} {A2}V{A1 + 12}Q{FX} {A1} {FX + 12} {A1}H{C1[0] - 2}", color=RUST, sw=SW_THIN)

# ---- upper lane: code generation (strictly column-aligned 1-to-1 contrast with C1, C2, C3, C4)
# C1 upper
rect(C1[0], UT, C1[1] - C1[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.3, rx=8)
ic_code(C1[0] + 14, UT + 11, 0.64)
text(C1[0] + 46, UT + 35, "LLM writes free-form code", size=F_BODY, fill=RUST, weight="bold")
text(C1[0] + 16, UT + 66, "package APIs · imports · syntax", size=5.9 * PT, fill=INK_SOFT)
arrow(f"M{C1[1]} {A1}H{C2[0] - 2}", color=RUST, sw=SW_THIN)

# C2 upper
rect(C2[0], UT, C2[1] - C2[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.3, rx=8)
ic_chip(C2[0] + 14, UT + 10, 0.74, c=RUST)
text(C2[0] + 48, UT + 35, "Unchecked execution", size=F_BODY, weight="bold", fill=RUST)
text(C2[0] + 16, UT + 66, "no schema or state checks", size=5.9 * PT, fill=INK_SOFT)
arrow(f"M{C2[1]} {A1}H{C3[0] - 2}", color=RUST, sw=SW_THIN)

# C3 upper: "Variable partitions" + 3 hexagonal slices with discordant domain splits!
rect(C3[0], UT, C3[1] - C3[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.3, rx=8)
text(mid(C3), UT + 26, "Variable partitions", size=F_BODY, weight="bold", fill=RUST, anchor="middle")
for k in range(3):
    draw_hex_slice(C3[0] + 48 + k * 70, UT + 59, pitch=4.6, mode=f"var{k}")
arrow(f"M{C3[1]} {A1}H{C4[0] - 2}", color=RUST, sw=SW_THIN)

# C4 upper
rect(C4[0], UT, C4[1] - C4[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.3, rx=8)
ic_xcircle(C4[0] + 14, UT + 10, 0.70)
text(C4[0] + 44, UT + 35, "Unverified run", size=F_BODY, fill=RUST, weight="bold")
text(mid(C4), UT + 66, "silent errors · no record", size=5.8 * PT, fill=INK_SOFT, anchor="middle")

# ---- lower lane: ChatSpatial (all boxes share height BH = 158 and top BT = 216)
# C1 lower: typed tool call with syntax-highlighted inner code window
rect(C1[0], BT, C1[1] - C1[0], BH, stroke=COBALT, fill="#FFFFFF", sw=SW_ACC, rx=9, shadow=True)
top_band(C1[0], BT, C1[1] - C1[0], 42, ACCENT_FILL, rx=9)
add(f'<path d="M{C1[0]} {BT + 42}H{C1[1]}" stroke="{COBALT_LIGHT}" stroke-width="1.1"/>')
ic_chip(C1[0] + 12, BT + 6, 0.74, c=COBALT)
text(C1[0] + 44, BT + 28, "LLM selects a typed tool call", size=F_BODY, weight="bold", fill=COBALT)
rect(C1[0] + 14, BT + 52, C1[1] - C1[0] - 28, 92, stroke=COBALT_LIGHT, fill=CARD_BG, sw=1.2, rx=6)
add(f'<text x="{C1[0] + 22:.1f}" y="{BT + 78:.1f}" font-size="{F_SMALL:.2f}" font-family="{MONO}" '
    f'font-weight="bold" fill="{COBALT}">identify_spatial_domains<tspan font-weight="normal" fill="{INK}">(</tspan></text>')
add(f'<text x="{C1[0] + 42:.1f}" y="{BT + 104:.1f}" font-size="{F_SMALL:.2f}" font-family="{MONO}" '
    f'fill="{INK_SOFT}">method=<tspan fill="{RUST}" font-weight="bold">&quot;spagcn&quot;</tspan>,</text>')
add(f'<text x="{C1[0] + 42:.1f}" y="{BT + 130:.1f}" font-size="{F_SMALL:.2f}" font-family="{MONO}" '
    f'fill="{INK_SOFT}">n_domains=<tspan fill="{COBALT}" font-weight="bold">7</tspan><tspan fill="{INK}">)</tspan></text>')
arrow(f"M{C1[1]} {A2}H{C2[0] - 2}", color=COBALT)

# C2 lower: tool layer with two stacked checks + verification checkmarks
rect(C2[0], BT, C2[1] - C2[0], BH, stroke=COBALT, fill="#FFFFFF", sw=SW_ACC, rx=9, shadow=True)
top_band(C2[0], BT, C2[1] - C2[0], 42, ACCENT_FILL, rx=9)
add(f'<path d="M{C2[0]} {BT + 42}H{C2[1]}" stroke="{COBALT_LIGHT}" stroke-width="1.1"/>')
text(C2[0] + 16, BT + 28, "ChatSpatial tool layer", size=F_BODY, weight="bold", fill=COBALT)
for i, (icon, lab) in enumerate(((ic_shield, "Schema validation"), (ic_clipboard, "Precondition checks"))):
    yy = BT + 52 + i * 49
    rect(C2[0] + 14, yy, C2[1] - C2[0] - 28, 42, stroke=COBALT_MID, fill=CARD_BG, sw=1.2, rx=6)
    icon(C2[0] + 20, yy + 6, 0.74, COBALT)
    text(C2[0] + 54, yy + 28, lab, size=F_BODY, fill=INK)
    check_badge(C2[1] - 28, yy + 21, r=7.5)

# pass -> wrapper -> record -> re-execution
arrow(f"M{C2[1]} {A2}H{C3[0] - 2}", color=COBALT)
text(mid((C2[1], C3[0])) - 2, A2 - 11, "pass", size=5.5 * PT, weight="bold", fill=COBALT, anchor="middle")

# C3 lower: Python/R wrapper with dual Py/R icon
rect(C3[0], BT, C3[1] - C3[0], BH, stroke=EDGE, fill="#FFFFFF", sw=SW_BOX, rx=9, shadow=True)
ic_dual_runtime(mid(C3) - 35, BT + 11, s=1.16)
text(mid(C3), BT + 73, "Python/R wrapper", size=F_BODY, weight="bold", fill=INK, anchor="middle")
add(f'<path d="M{C3[0] + 14} {BT + 85}H{C3[1] - 14}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.1"/>')
text(mid(C3), BT + 111, "expression-scale routing", size=5.5 * PT, fill=INK_SOFT, anchor="middle")
text(mid(C3), BT + 137, "validated output save", size=5.7 * PT, fill=INK_SOFT, anchor="middle")

arrow(f"M{C3[1]} {A2}H{C4[0] - 2}", color=COBALT)

# C4 lower: Result (vivid hexagonal laminar spatial domain map!) + run record
rect(C4[0], BT, C4[1] - C4[0], BH, stroke=COBALT, fill="#FFFFFF", sw=SW_ACC, rx=9, shadow=True)
top_band(C4[0], BT, C4[1] - C4[0], 85, ACCENT_FILL, rx=9)
draw_hex_slice(mid(C4) - 36, BT + 30, pitch=5.2, mode="laminar")
text(mid(C4) + 6, BT + 38, "+", size=F_HEAD, weight="bold", fill=COBALT, anchor="middle")
ic_doc(mid(C4) + 18, BT + 12, 0.84, COBALT)
text(mid(C4), BT + 73, "Result + run record", size=F_BODY, weight="bold", fill=COBALT, anchor="middle")
add(f'<path d="M{C4[0]} {BT + 85}H{C4[1]}" stroke="{COBALT_LIGHT}" stroke-width="1.1"/>')
text(mid(C4), BT + 111, "tool · parameters ·", size=5.9 * PT, fill=INK_SOFT, anchor="middle")
text(mid(C4), BT + 137, "data · versions", size=5.9 * PT, fill=INK_SOFT, anchor="middle")

arrow(f"M{C4[1]} {A2}H{C5[0] - 2}", color=COBALT)

# C5 lower: Re-execution without LLM
rect(C5[0], BT, C5[1] - C5[0], BH, stroke=EDGE, fill="#FFFFFF", sw=SW_BOX, rx=9, shadow=True)
ic_container(mid(C5) - 17, BT + 13, 0.86, ICON)
text(mid(C5), BT + 73, "Re-execution", size=F_BODY, weight="bold", fill=INK, anchor="middle")
add(f'<path d="M{C5[0] + 12} {BT + 85}H{C5[1] - 12}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.1"/>')
text(mid(C5), BT + 111, "from run record", size=5.9 * PT, fill=INK_SOFT, anchor="middle")
text(mid(C5), BT + 137, "without LLM", size=5.9 * PT, fill=INK_SOFT, anchor="middle")

# badges 1 and 2 (below the elements where the properties act)
BLY = 412
badge(C1[0] + 12, BLY - 7, 1)
lines(C1[0] + 32, BLY, ["Typed interface constrains", "method and parameters"], size=F_BODY, lh=25, fill=INK)
badge(C2[0] + 38, BLY - 7, 2)
lines(C2[0] + 58, BLY, ["Tool layer validates schema", "and data preconditions"], size=F_BODY, lh=25, fill=INK)

# recorded calls re-execute without any LLM (no badge: not one of the three properties)
ic_container(C4[0] + 12 - 13, BLY - 7 - 13, 0.65, COBALT)
lines(C4[0] + 32, BLY, ["Public container image; reproducibility", "verified on every release"],
      size=F_BODY, lh=25, fill=INK)

# fail branch: tool layer -> explicit refusal -> back to the request / LLM channel (cleanly clear of tissue icon)
RX_ = C2[0] + 26
RY = 478
arrow(f"M{RX_} {BT + BH}V{RY - 12}Q{RX_} {RY} {RX_ - 12} {RY}H{FX + 12}"
      f"Q{FX} {RY} {FX} {RY - 12}V{A2 + 6}", color=INK_SOFT, sw=SW_THIN)
text(RX_ - 10, BT + BH + 28, "fail", size=F_SMALL, fill=INK_SOFT, anchor="end")
LBX = 486
rect(LBX - 186, RY - 19, 396, 38, stroke=HAIRLINE, fill="#FFFFFF", sw=1.2, rx=19)
ic_xcircle(LBX - 168, RY - 13, 0.65, c=INK_SOFT)
text(LBX - 130, RY + 7, "Explicit refusal with reason", size=F_BODY, weight="bold", fill=INK)
add('</g>')

# subtle rules separating Row 1 (Panel a) and Row 2 columns (Panels b, c, d)
add(f'<path d="M0 526H{W}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.2"/>')
add(f'<path d="M658 554V{H}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.2"/>')
add(f'<path d="M1226 554V{H}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.2"/>')

# =================================================================== row 2 (y 562-1220)
RY0 = 562
TY = RY0 + 28          # first title baseline
CY0 = RY0 + 88         # content top, shared by b, c, d
CY1 = H                # content bottom

# ------------------------------------------------------------------- panel b (0-638)
add('<g id="panel_b">')
panel_header(0, TY, "b", ["Typed schemas define an", "enumerable parameter space"])
CARD = (0, CY0, 322, 380)
cx0, cy0, cw, ch = CARD
rect(cx0, cy0, cw, ch, stroke=COBALT, sw=SW_ACC, rx=8, shadow=True)
# Solid deep-cobalt header ribbon for visual anchor!
top_band(cx0, cy0, cw, 42, COBALT, rx=8)
text(cx0 + 14, cy0 + 28, "identify_spatial_domains", size=5.5 * PT, mono=True, weight="bold", fill="#FFFFFF")

# 1. method (visual enum pills: 7 methods, zero defensive parenthetical!)
fy = cy0 + 68
text(cx0 + 14, fy, "method", size=5.6 * PT, mono=True, weight="bold", fill=INK)
text(cx0 + cw - 14, fy, "enum · 7 methods", size=5.2 * PT, fill=INK_SOFT, anchor="end")
mpills_rows = [
    [("spagcn", "#2E4A6B"), ("stagate", "#5E9AAE"), ("graphst", "#C2913A")],
    [("banksy", RUST), ("leiden", "#7A8B99"), ("louvain", "#4A5568")],
]
for r_idx, row_p in enumerate(mpills_rows):
    px_ = cx0 + 11
    for mname, mcol in row_p:
        pw = 94
        pill(px_, fy + 10 + r_idx * 27, pw, 22, mname, stroke=COBALT_LIGHT, fill=CARD_BG, text_fill=INK,
             size=5.1 * PT, mono=False, dot_color=mcol)
        px_ += pw + 9
pill(cx0 + 11, fy + 10 + 2 * 27, 138, 22, "aestetik (H&E)", stroke=NEUTRAL_LIGHT, fill=CARD_BG, text_fill=INK_SOFT,
     size=5.05 * PT, mono=False, dot_color="#94A3B8")

# 2. n_domains (bounded integer slider!)
fy2 = fy + 114
add(f'<path d="M{cx0 + 14} {fy2 - 18}H{cx0 + cw - 14}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')
text(cx0 + 14, fy2, "n_domains", size=5.6 * PT, mono=True, weight="bold", fill=INK)
text(cx0 + cw - 14, fy2, "integer, 1 to 50", size=5.2 * PT, fill=INK_SOFT, anchor="end")
sx0, sx1, sy_ = cx0 + 34, cx0 + cw - 38, fy2 + 21
add(f'<rect x="{sx0}" y="{sy_ - 3.5}" width="{sx1 - sx0}" height="7" rx="3.5" fill="{TRACK_FILL}"/>')
add(f'<rect x="{sx0}" y="{sy_ - 3.5}" width="{(sx1 - sx0) * 0.14:.1f}" height="7" rx="3.5" fill="{COBALT_MID}"/>')
circle(sx0 + (sx1 - sx0) * 0.14, sy_, 5.8, stroke="#FFFFFF", fill=COBALT, sw=1.4)
text(cx0 + 14, sy_ + 5, "1", size=5.2 * PT, fill=INK_SOFT)
text(cx0 + cw - 14, sy_ + 5, "50", size=5.2 * PT, fill=INK_SOFT, anchor="end")

# 3. resolution (bounded float slider!)
fy3 = fy2 + 64
add(f'<path d="M{cx0 + 14} {fy3 - 20}H{cx0 + cw - 14}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')
text(cx0 + 14, fy3, "resolution", size=5.5 * PT, mono=True, weight="bold", fill=INK)
text(cx0 + cw - 14, fy3, "float, >0 to 5.0", size=5.2 * PT, fill=INK_SOFT, anchor="end")
sy2_ = fy3 + 21
add(f'<rect x="{sx0}" y="{sy2_ - 3.5}" width="{sx1 - sx0}" height="7" rx="3.5" fill="{TRACK_FILL}"/>')
add(f'<rect x="{sx0}" y="{sy2_ - 3.5}" width="{(sx1 - sx0) * 0.20:.1f}" height="7" rx="3.5" fill="{COBALT_MID}"/>')
circle(sx0 + (sx1 - sx0) * 0.20, sy2_, 5.8, stroke="#FFFFFF", fill=COBALT, sw=1.4)
text(cx0 + 11, sy2_ + 5, ">0", size=5.1 * PT, fill=INK_SOFT)
text(cx0 + cw - 14, sy2_ + 5, "5.0", size=5.2 * PT, fill=INK_SOFT, anchor="end")

# 4. refine_domains (boolean toggle pills!)
fy4 = fy3 + 64
add(f'<path d="M{cx0 + 14} {fy4 - 20}H{cx0 + cw - 14}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')
text(cx0 + 14, fy4 + 6, "refine_domains", size=5.4 * PT, mono=True, weight="bold", fill=INK)
pill(cx0 + cw - 122, fy4 - 10, 52, 23, "true", stroke=COBALT, fill=ACCENT_FILL, text_fill=COBALT,
     size=5.1 * PT, mono=False, bold=True)
pill(cx0 + cw - 64, fy4 - 10, 52, 23, "false", stroke=NEUTRAL_LIGHT, fill="#FFFFFF", text_fill=INK_SOFT,
     size=5.1 * PT, mono=False)

# Proportional Waffle Chart: horizontal 3x10 grid per method (1 dot ≈ 30 configurations, max 30 dots = 900)
N_CONF = {"SpaGCN": 210, "STAGATE": 210, "GraphST": 504, "BANKSY": 900, "Leiden": 450, "Louvain": 450}
assert sum(N_CONF.values()) == 2724
assert N_CONF == dict(zip(FIG1B_CONF["method"], FIG1B_CONF["configurations_per_section"]))
LX0, LX1 = 354, 638
PER_DOT, MAX_DOTS = 30, 30
rect(LX0, cy0, LX1 - LX0, ch, stroke=EDGE, fill="#FFFFFF", sw=SW_BOX, rx=8, shadow=True)
top_band(LX0, cy0, LX1 - LX0, 42, CARD_BG, rx=8)
add(f'<path d="M{LX0} {cy0 + 42}H{LX1}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.2"/>')
text(mid((LX0, LX1)), cy0 + 28, "Discretized benchmark grid", size=5.45 * PT, weight="bold", anchor="middle")
text(mid((LX0, LX1)), cy0 + 62, "1 dot \u2248 30 configurations", size=5.2 * PT, fill=INK_SOFT, anchor="middle")

ROW_Y0, ROW_STEP = cy0 + 91, 38.5
DOT_X0, DOT_DX, DOT_DY, DOT_R = LX0 + 114, 9.6, 7.2, 2.85
for m, (meth, n) in enumerate(N_CONF.items()):
    ry_ = ROW_Y0 + m * ROW_STEP
    text(LX0 + 12, ry_ + 5, meth, size=5.3 * PT, weight="bold", fill=INK)
    nd = round(n / PER_DOT)
    # Proportional waffle dots (10 columns x 3 rows, filled column-by-column left to right; 1 dot ≈ 30 configs)
    for d in range(nd):
        col_i, row_i = divmod(d, 3)
        dcx = DOT_X0 + col_i * DOT_DX
        dcy = ry_ + (row_i - 1) * DOT_DY
        add(f'<circle cx="{dcx:.1f}" cy="{dcy:.1f}" r="{DOT_R}" fill="{METHOD_COLORS[meth]}"/>')
    text(LX1 - 12, ry_ + 5, f"{n}", size=5.3 * PT, weight="bold", anchor="end", fill=INK_SOFT)

add(f'<path d="M{LX0 + 12} {cy0 + 314}H{LX1 - 12}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')
arrow(f"M{cx0 + cw} {cy0 + ch / 2}H{LX0 - 2}", color=COBALT)
text(mid((LX0, LX1)), cy0 + 340, "2,724 configurations", size=5.8 * PT, weight="bold", anchor="middle", fill=INK)
text(mid((LX0, LX1)), cy0 + 363, "6 coordinate-based methods", size=5.15 * PT, anchor="middle", fill=INK_SOFT)

# badge 3
B3Y = cy0 + ch + 40
badge(12, B3Y - 7, 3)
text(32, B3Y, "Enumerable schema enables systematic robustness testing", size=5.9 * PT)

# 479-parameter bar (398 constrained + 81 data identifiers)
PB_Y = CY1 - 32
text(0, PB_Y - 12, "479 parameters across 21 tools", size=6.0 * PT, weight="bold", fill=INK)
text(638, PB_Y - 12, "81 data identifiers (16.9%)", size=5.5 * PT, weight="bold", fill=INK_SOFT, anchor="end")
assert FIG1B_PARAMS.iloc[-1][["total_params", "constrained_params", "free_text_params"]].tolist() == [479, 398, 81]
frac = 398 / 479
BAR_W = 638
add(f'<rect x="0" y="{PB_Y}" width="{BAR_W}" height="30" rx="6" fill="#DCE5F0" stroke="#94A3B8" stroke-width="1.0"/>')
add(f'<rect x="0" y="{PB_Y}" width="{BAR_W * frac:.1f}" height="30" rx="6" fill="{COBALT}"/>')
add(f'<rect x="{BAR_W * frac - 6:.1f}" y="{PB_Y}" width="6" height="30" fill="{COBALT}"/>')
add(f'<path d="M{BAR_W * frac + 1:.1f} {PB_Y}v30" stroke="#FFFFFF" stroke-width="2.2"/>')
# Leader tick connecting "81 data identifiers (16.9%)" label to the right segment
right_mid_x = BAR_W * (frac + (1 - frac) / 2)
add(f'<path d="M{right_mid_x:.1f} {PB_Y - 8}V{PB_Y + 2}" stroke="{INK_SOFT}" stroke-width="1.3"/>')
text(14, PB_Y + 20.5, "398 constrained (83.1%)", size=5.7 * PT, fill="#FFFFFF", weight="bold")
text(right_mid_x, PB_Y + 20.5, "81 IDs", size=5.3 * PT, fill=INK, weight="bold", anchor="middle")
add('</g>')

# ------------------------------------------------------------------- panel c (672-1214)
add('<g id="panel_c">')
PC = (666, 1222)
panel_header(PC[0], TY, "c", ["One recorded workflow", "across Python and R"])
XC = mid(PC)
GAP_C = 28
# client + LLM
CL = (XC - 155, CY0, 310, 64)
rect(*CL, fill="#FFFFFF", rx=8, shadow=True)
ic_chip(CL[0] + 18, CL[1] + 12, 1.0)
text(CL[0] + 68, CL[1] + 28, "MCP client + LLM", size=F_BODY, weight="bold")
text(CL[0] + 68, CL[1] + 51, "Model-agnostic", size=5.8 * PT, italic=True, fill=INK_SOFT)
arrow(f"M{XC} {CL[1] + CL[3]}V{CL[1] + CL[3] + GAP_C - 2}", color=COBALT)
# server (solid deep-cobalt focal banner!)
SV = (PC[0], CL[1] + CL[3] + GAP_C, PC[1] - PC[0], 54)
rect(*SV, stroke=COBALT_DARK, fill=COBALT, sw=SW_ACC, rx=8, shadow=True)
text(XC, SV[1] + 35, "ChatSpatial server", size=F_HEAD, weight="bold", fill="#FFFFFF", anchor="middle")
# environments (equal vertical gaps above and below!)
EW = 250
PX = (PC[0], PC[0] + EW)
RX = (PC[1] - EW, PC[1])
RR = (PC[0], CY1 - 54, PC[1] - PC[0], 54)
EY = SV[1] + SV[3] + GAP_C
EH = RR[1] - GAP_C - EY
arrow(f"M{mid(PX)} {SV[1] + SV[3]}V{EY - 2}", color=COBALT)
arrow(f"M{mid(RX)} {SV[1] + SV[3]}V{EY - 2}", color=COBALT)


def env_card(col, title, state_obj, routes, pkgs):
    x0, x1 = col
    w = x1 - x0
    rect(x0, EY, w, EH, rx=8, shadow=True)
    top_band(x0, EY, w, 38, CARD_BG, rx=8)
    text(mid(col), EY + 26, title, size=F_BODY, weight="bold", anchor="middle")
    add(f'<path d="M{x0} {EY + 38}H{x1}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.2"/>')
    # Multi-scale expression-routing box (bridged by rpy2)
    rect(x0 + 5, EY + 43, w - 10, 106, stroke=COBALT, fill=ACCENT_FILL, sw=1.4, rx=6)
    text(mid(col), EY + 63, state_obj, size=5.1 * PT, weight="bold", fill=COBALT, anchor="middle")
    add(f'<path d="M{x0 + 11} {EY + 71}H{x1 - 11}" stroke="{COBALT_LIGHT}" stroke-width="1.0"/>')
    for r_i, (lhs, rhs) in enumerate(routes):
        ry_ = EY + 91 + r_i * 23.5
        text(x0 + 10, ry_, f"{lhs} →", size=5.02 * PT, weight="bold", fill=NAVY)
        text(x1 - 10, ry_, rhs, size=5.02 * PT, weight="bold", fill=INK, anchor="end")
    # 6 package pills (3 rows x 2 columns) below expression-routing box
    pw = (w - 22) / 2
    for idx, pkg in enumerate(pkgs):
        r_, c_ = divmod(idx, 2)
        px_ = x0 + 7 + c_ * (pw + 8)
        py_ = EY + 156 + r_ * 33
        pill(px_, py_, pw, 25, pkg, stroke=NEUTRAL_LIGHT, fill=CARD_BG, text_fill=INK, size=5.3 * PT, bold=True)


env_card(PX, "Python runtime", "AnnData · Multi-scale",
         [("counts", "Deconv · SVG"), ("log1p", "Markers · CCC"), ("resid.", "PCA · Moran's I")],
         ["Scanpy", "Squidpy", "STAGATE", "GraphST", "scVelo", "CellRank"])
env_card(RX, "R runtime", "Seurat / SCE · Assays",
         [("counts", "RCTD · CARD"), ("log1p", "CellChat · Seurat"), ("resid.", "Seurat PCA")],
         ["Seurat", "CellChat", "CARD", "RCTD", "SPARK-X", "sctransform"])

# rpy2: two-way link directly between AnnData and Seurat/SCE state boxes!
BRY = EY + 95
arrow(f"M{PX[1] + 2} {BRY}H{RX[0] - 2}", color=COBALT, both=True)
pill(XC - 22, BRY - 30, 44, 21, "rpy2", stroke=COBALT_LIGHT, fill="#FFFFFF",
     text_fill=COBALT, size=5.1 * PT, mono=True, bold=True)

# run record strip; each environment records its own calls
arrow(f"M{mid(PX)} {EY + EH}V{RR[1] - 2}", color=COBALT)
arrow(f"M{mid(RX)} {EY + EH}V{RR[1] - 2}", color=COBALT)
rect(*RR, stroke=COBALT, fill=ACCENT_FILL, sw=SW_ACC, rx=8, shadow=True)
ic_doc(RR[0] + 24, RR[1] + 9, 0.88, COBALT)
text(RR[0] + 62, RR[1] + 35, "Run record", size=F_BODY, weight="bold", fill=COBALT)
text(RR[0] + 188, RR[1] + 35, "·  logs all calls in Python and R", size=5.8 * PT, fill=INK_SOFT, weight="bold")
add('</g>')

# ------------------------------------------------------------------- panel d (1250-1800)
add('<g id="panel_d">')
PD = (1250, 1800)
panel_header(PD[0], TY, "d", ["67 methods in 13 categories", "exposed via 21 typed tools"])
cats = [
    ("Spatial statistics", 13), ("Deconvolution", 8), ("Cell type annotation", 8),
    ("Spatial domain identification", 7), ("Differential expression", 6), ("Enrichment analysis", 5),
    ("Multi-sample integration", 4), ("Cell–cell communication", 4),
    ("Spatially variable genes", 3), ("Trajectory inference", 3), ("Spatial registration", 2),
    ("CNV analysis", 2), ("RNA velocity", 2),
]
assert sum(n for _, n in cats) == 67 and len(cats) == 13
assert ({lab.lower().replace("–", "-"): n for lab, n in cats}
        == {lab.lower(): n for lab, n in zip(FIG1D_CATS["Analytical Category"], FIG1D_CATS["n_methods"])})
R0, R1 = CY0 + 12, CY1 - 12           # first / last row centre
PITCH = (R1 - R0) / (len(cats) - 1)
BAR_X, BAR_MAX, BAR_H = PD[0] + 292, 210, 18
for k, (lab, n) in enumerate(cats):
    yc = R0 + k * PITCH
    text(BAR_X - 12, yc + 6.8, lab, size=F_BODY, anchor="end")
    bw = BAR_MAX * n / 13
    # Clean horizontal bar without full-width "progress bar" track, count directly adjacent
    add(f'<rect x="{BAR_X}" y="{yc - BAR_H / 2:.1f}" width="{bw:.1f}" height="{BAR_H}" rx="4" fill="{COBALT}"/>')
    text(BAR_X + bw + 10, yc + 6.8, str(n), size=F_SMALL, weight="bold", fill=INK)
add('</g>')

add("</svg>")
OUT.write_text("\n".join(parts) + "\n")
print("wrote", OUT)
subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(FIG_DIR / "figure1.pdf"), str(OUT)], check=True)
subprocess.run(["rsvg-convert", "-f", "png", "-d", "300", "-p", "300", "-o", str(FIG_DIR / "figure1.png"), str(OUT)],
               check=True)
print("wrote figure1.pdf, figure1.png")
