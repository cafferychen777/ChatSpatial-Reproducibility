"""Figure 1 (Direction A, Ink & Cobalt), visual Nature-style architectural schematic.

Writes paper/figures/figure1.svg and exports it to figure1.pdf and figure1.png with rsvg-convert:
  rsvg-convert -f pdf -o figure1.pdf figure1.svg
  rsvg-convert -f png -d 300 -p 300 -o figure1.png figure1.svg

Source data of panels b and d: source_data/Fig1b_configurations.csv, Fig1b_parameters.csv and
Fig1d_categories.csv, counted from data/expA/configurations_dlpfc170.csv.gz,
data/schema_constraints/constraint_surface_chatspatial.csv and Supplementary Table 2.

Design philosophy ("Show, Don't Tell"):
- Replace multi-line prose inside boxes with custom scientific illustrations, miniature matrix graphics,
  UI-style typed parameter controls, and 13 bespoke spatial-biology category icons + 67 discrete unit tiles.
- Every <text> element is >= 5.15 pt at 180 mm print width (zero < 5.0 pt spans).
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

# ---- Palette (figure_style.py, Direction A: Ink & Cobalt + Okabe-Ito accents) ----
COBALT, COBALT_DARK, COBALT_MID, COBALT_LIGHT = "#1F5A96", "#154270", "#6E97C4", "#C9DAEC"
ACCENT_FILL = "#EAF1F8"
LANE_COBALT_BG, LANE_COBALT_EDGE = "#F3F7FC", "#D4E2F1"
LANE_RUST_BG, LANE_RUST_EDGE = "#FDF6F4", "#E8C7BE"
TRACK_FILL = "#E8EEF5"
CARD_BG = "#F7FAFD"
RUST, RUST_FILL, RUST_EDGE = "#B4513A", "#FDF6F4", "#D89A8B"
TEAL, TEAL_LIGHT = "#2A8C82", "#D6EFEA"
SKY = "#5E9AAE"
GOLD, GOLD_LIGHT = "#C2913A", "#F6E9CE"
NAVY = "#2E4A6B"
PLUM = "#8E4B76"
INK, INK_SOFT = "#1A1A1A", "#4A4A4A"
HAIRLINE, NEUTRAL_LIGHT = "#C8C8C8", "#E3E7EC"
EDGE = "#A4AEB8"
ICON = "#3A4654"

PAD_X, PAD_Y = 50, 44
W, H = 1800, 1170
VW, VH = W + 2 * PAD_X, H + 2 * PAD_Y
PT = VW / (180 / 25.4 * 72)        # SVG units per pt at 180 mm full print width (~3.724)
F_LET, F_TITLE, F_HEAD, F_BODY, F_SMALL, F_MICRO = (
    8.0 * PT, 7.0 * PT, 6.2 * PT, 5.75 * PT, 5.4 * PT, 5.18 * PT
)
SW_BOX, SW_ACC, SW_ICON, SW_ARROW, SW_THIN = 1.4, 1.85, 1.85, 1.85, 1.45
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
    lh = lh or size * 1.2
    for i, s in enumerate(ls):
        text(x, y + i * lh, s, size=size, **kw)


def rect(x, y, w, h, stroke=EDGE, fill="#FFFFFF", sw=SW_BOX, rx=8, shadow=False, dash=""):
    if shadow:
        add(f'<rect x="{x + 2.0:.1f}" y="{y + 3.0:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="#0F2942" fill-opacity="0.06" stroke="none"/>')
    da = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}"{da}/>')


def top_band(x, y, w, h, fill, rx=8):
    add(f'<path d="M{x + 0.8:.1f} {y + h:.1f}V{y + rx:.1f}Q{x + 0.8:.1f} {y + 0.8:.1f} '
        f'{x + rx:.1f} {y + 0.8:.1f}H{x + w - rx:.1f}Q{x + w - 0.8:.1f} {y + 0.8:.1f} '
        f'{x + w - 0.8:.1f} {y + rx:.1f}V{y + h:.1f}Z" fill="{fill}" stroke="none"/>')


def pill(x, y, w, h, label, stroke=EDGE, fill="#FFFFFF", text_fill=INK, size=F_MICRO,
         mono=False, bold=False, sw=1.15, dot_color=None):
    rx = h / 2
    rect(x, y, w, h, stroke=stroke, fill=fill, sw=sw, rx=rx)
    if dot_color:
        circle(x + 9.5, y + h / 2, 3.4, stroke="none", fill=dot_color, sw=0)
        text(x + (w + 7) / 2, y + h / 2 + size * 0.34, label, size=size,
             weight="bold" if bold else "normal", fill=text_fill, anchor="middle", mono=mono)
    else:
        text(x + w / 2, y + h / 2 + size * 0.34, label, size=size,
             weight="bold" if bold else "normal", fill=text_fill, anchor="middle", mono=mono)


def path(d, stroke=ICON, sw=SW_ICON, fill="none", extra=""):
    add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" '
        f'stroke-linecap="round" stroke-linejoin="round"{extra}/>')


def arrow(d, color=INK_SOFT, sw=SW_ARROW, both=False, dash=""):
    mk = {COBALT: "arrC", RUST: "arrR", TEAL: "arrT"}.get(color, "arrG")
    st = f' marker-start="url(#{mk})"' if both else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="butt" '
        f'stroke-linejoin="round" marker-end="url(#{mk})"{st}{da}/>')


def circle(cx, cy, r, stroke=ICON, fill="none", sw=SW_ICON):
    add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>')


def g_open(tx, ty, s=1.0, gid=None):
    i = f' id="{gid}"' if gid else ""
    add(f'<g{i} transform="translate({tx:.1f} {ty:.1f}) scale({s})">')


def g_close():
    add("</g>")


def badge(cx, cy, n, r=10.5):
    """Rounded-square architectural property badge [1], [2], [3]."""
    rect(cx - r, cy - r, 2 * r, 2 * r, stroke="#FFFFFF", fill=COBALT_DARK, sw=1.1, rx=5)
    text(cx, cy + 6.4, str(n), size=F_SMALL, weight="bold", fill="#FFFFFF", anchor="middle")


def check_badge(cx, cy, r=8.2, fill=COBALT):
    circle(cx, cy, r, stroke="none", fill=fill, sw=0)
    path(f"M{cx - 3.8:.1f} {cy + 0.2:.1f}l2.6 2.8 5.2-5.6", stroke="#FFFFFF", sw=1.7)


def x_badge(cx, cy, r=8.2, fill=RUST):
    circle(cx, cy, r, stroke="none", fill=fill, sw=0)
    path(f"M{cx - 3.3:.1f} {cy - 3.3:.1f}l6.6 6.6M{cx + 3.3:.1f} {cy - 3.3:.1f}l-6.6 6.6", stroke="#FFFFFF", sw=1.7)


def warn_triangle(cx, cy, sz=11.0, c=RUST):
    h = sz * 1.55
    path(f"M{cx:.1f} {cy - h * 0.55:.1f} L{cx + sz * 0.9:.1f} {cy + h * 0.45:.1f} "
         f"L{cx - sz * 0.9:.1f} {cy + h * 0.45:.1f} Z", stroke=c, fill="#FFF4F1", sw=1.5)
    path(f"M{cx:.1f} {cy - h * 0.16:.1f}V{cy + h * 0.14:.1f}", stroke=c, sw=1.8)
    circle(cx, cy + h * 0.30, 1.1, stroke="none", fill=c, sw=0)


def panel_header(x, y, letter, title):
    text(x, y, letter, size=F_LET, weight="bold")
    text(x + 28, y, title, size=F_TITLE, weight="bold")


# =================================================================== Custom Illustrations & Icons

def ic_person_bubble(x, y, s=1.0, c=ICON):
    g_open(x, y, s)
    circle(16, 10, 6.5, stroke=c, fill="#FFFFFF", sw=1.8 / s)
    path("M4 31c0-7.8 5.4-13 12-13s12 5.2 12 13", stroke=c, fill="#FFFFFF", sw=1.8 / s)
    g_close()


def ic_chip(x, y, s=1.0, c=COBALT, crossed=False):
    g_open(x, y, s)
    rect(7, 7, 22, 22, stroke=c, fill="#FFFFFF", sw=1.8 / s, rx=4)
    path("M13 2v5M18 2v5M23 2v5M13 29v5M18 29v5M23 29v5M2 13h5M2 18h5M2 23h5M29 13h5M29 18h5M29 23h5",
         stroke=c, sw=1.6 / s)
    path("M18 12.2c.6 3.7 1.7 4.8 5.2 5.8-3.5 1-4.6 2.1-5.2 5.8-.6-3.7-1.7-4.8-5.2-5.8 3.5-1 4.6-2.1 5.2-5.8Z",
         stroke=c, fill=c, sw=0.7 / s)
    if crossed:
        circle(18, 18, 17.5, stroke=RUST, fill="none", sw=2.1 / s)
        path("M5.5 30.5 30.5 5.5", stroke=RUST, sw=2.4 / s)
    g_close()


def ic_shield_lock(x, y, s=1.0, c=COBALT):
    g_open(x, y, s)
    path("M18 2 31 7v10c0 8.5-5.6 14.2-13 17-7.4-2.8-13-8.5-13-17V7Z", stroke=c, fill=ACCENT_FILL, sw=1.8 / s)
    rect(12.5, 16, 11, 8.5, stroke=c, fill="#FFFFFF", sw=1.5 / s, rx=2)
    path("M14.8 16v-2.8a3.2 3.2 0 0 1 6.4 0V16", stroke=c, sw=1.5 / s)
    g_close()


def ic_matrix_check(x, y, s=1.0, c=COBALT):
    """Layered spatial matrix precondition icon."""
    g_open(x, y, s)
    rect(8, 4, 20, 20, stroke=COBALT_MID, fill="#FFFFFF", sw=1.3 / s, rx=3)
    rect(4, 8, 20, 20, stroke=c, fill=ACCENT_FILL, sw=1.6 / s, rx=3)
    for rx_ in (8.5, 14, 19.5):
        for ry_ in (12.5, 18, 23.5):
            circle(rx_, ry_, 1.5, stroke="none", fill=c, sw=0)
    g_close()


def ic_iso_cube(cx, cy, r=18.0, top_c=ACCENT_FILL, left_c=COBALT_LIGHT, right_c="#FFFFFF", stroke=COBALT, ribs=True):
    """Isometric 3D software container cube centered at (cx, cy)."""
    dx = r * 0.866
    dy = r * 0.5
    add(f'<polygon points="{cx:.1f},{cy - r:.1f} {cx + dx:.1f},{cy - dy:.1f} '
        f'{cx:.1f},{cy:.1f} {cx - dx:.1f},{cy - dy:.1f}" fill="{top_c}" stroke="{stroke}" stroke-width="1.4" stroke-linejoin="round"/>')
    add(f'<polygon points="{cx - dx:.1f},{cy - dy:.1f} {cx:.1f},{cy:.1f} '
        f'{cx:.1f},{cy + r:.1f} {cx - dx:.1f},{cy + dy:.1f}" fill="{left_c}" stroke="{stroke}" stroke-width="1.4" stroke-linejoin="round"/>')
    add(f'<polygon points="{cx:.1f},{cy:.1f} {cx + dx:.1f},{cy - dy:.1f} '
        f'{cx + dx:.1f},{cy + dy:.1f} {cx:.1f},{cy + r:.1f}" fill="{right_c}" stroke="{stroke}" stroke-width="1.4" stroke-linejoin="round"/>')
    if ribs:
        for frac_ in (0.35, 0.68):
            rx_ = cx + dx * frac_
            ry_top = cy - dy * frac_ + 3.5
            ry_bot = cy + r - dy * frac_ - 3.5
            path(f"M{rx_:.1f} {ry_top:.1f}V{ry_bot:.1f}", stroke=stroke, sw=1.1)


def ic_annotated_matrix(cx, cy, accent=COBALT, bg=ACCENT_FILL):
    """Canonical AnnData / Seurat annotated data-matrix icon (central X + top var bar + left obs bar)."""
    x0, y0 = cx - 14, cy - 14
    # Top feature metadata strip (var)
    rect(x0 + 7, y0, 20, 5, stroke=accent, fill=bg, sw=1.2, rx=1.5)
    # Left cell/spot metadata strip (obs)
    rect(x0, y0 + 7, 5, 20, stroke=accent, fill=bg, sw=1.2, rx=1.5)
    # Main expression matrix X (with 2x2 internal grid lines)
    rect(x0 + 7, y0 + 7, 20, 20, stroke=accent, fill="#FFFFFF", sw=1.35, rx=2.5)
    path(f"M{x0 + 17:.1f} {y0 + 7:.1f}v20M{x0 + 7:.1f} {y0 + 17:.1f}h20", stroke=COBALT_LIGHT, sw=1.0)
    add(f'<rect x="{x0 + 8.5:.1f}" y="{y0 + 8.5:.1f}" width="7" height="7" rx="1" fill="{bg}"/>')
    add(f'<rect x="{x0 + 18.5:.1f}" y="{y0 + 18.5:.1f}" width="7" height="7" rx="1" fill="{bg}"/>')


def ic_stacked_layers(cx, cy, w=34, h=11, stroke=COBALT):
    """Three stacked isometric matrix planes (counts / log1p / resid.)."""
    fills = [GOLD_LIGHT, TEAL_LIGHT, ACCENT_FILL]
    edges = [GOLD, TEAL, COBALT]
    offsets = [12, 0, -12]
    for off, fl, ed in zip(offsets, fills, edges):
        yy = cy + off
        hw, hh = w / 2, h / 2
        add(f'<polygon points="{cx:.1f},{yy - hh:.1f} {cx + hw:.1f},{yy:.1f} '
            f'{cx:.1f},{yy + hh:.1f} {cx - hw:.1f},{yy:.1f}" fill="{fl}" stroke="{ed}" stroke-width="1.4" stroke-linejoin="round"/>')


def draw_hex_slice(cx: float, cy: float, pitch: float, mode: str, frame: bool = False) -> None:
    """Realistic hexagonal-grid spatial transcriptomics tissue slice."""
    if frame:
        fw, fh = pitch * 10.2, pitch * 8.0
        rect(cx - fw / 2, cy - fh / 2, fw, fh, stroke=COBALT_LIGHT, fill="#FBFDFF", sw=1.3, rx=5)
        for fx in (cx - fw / 2 + 5.5, cx + fw / 2 - 5.5):
            for fy in (cy - fh / 2 + 5.5, cy + fh / 2 - 5.5):
                circle(fx, fy, 2.5, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.1)

    r_spot = pitch * 0.42
    dy = pitch * math.sqrt(3) / 2
    for row in range(-3, 4):
        for col in range(-4, 5):
            sx = col * pitch + (0.5 * pitch if (row % 2 != 0) else 0.0)
            sy = row * dy
            nx, ny = sx / (pitch * 3.85), sy / (pitch * 2.85)
            d2 = nx * nx + ny * ny - 0.16 * nx * ny
            if nx > 0.15 and ny < -0.25:
                d2 += 0.28 * (nx - 0.15) * (-ny - 0.25)
            if d2 > 1.02:
                continue

            if mode == "input":
                val = ny * 0.55 - nx * 0.35
                col_hex = "#2D5F91" if val < -0.28 else ("#6899C6" if val < 0.14 else "#B5CEE5")
            elif mode == "laminar":
                layer_v = ny + 0.18 * (nx * nx) - 0.12 * nx
                if layer_v < -0.48:
                    col_hex = NAVY
                elif layer_v < -0.14:
                    col_hex = TEAL
                elif layer_v < 0.18:
                    col_hex = SKY
                elif layer_v < 0.50:
                    col_hex = GOLD
                else:
                    col_hex = RUST
            elif mode == "var0":
                col_hex = RUST if nx < -0.05 else ("#9E9E9E" if nx < 0.42 else GOLD)
            elif mode == "var1":
                hval = (row * 7 + col * 13) % 5
                col_hex = [RUST, "#B5B5B5", GOLD, "#D89A8B", NAVY][hval]
            else:
                col_hex = "#8C8C8C" if (nx + ny) < 0.15 else RUST

            circle(cx + sx, cy + sy, r_spot, stroke="none", fill=col_hex, sw=0)


def draw_freeform_script_graphic(x: float, y: float, w: float, h: float) -> None:
    """Visual miniature of fragile LLM-generated free-form script with syntax/API error squiggle."""
    rect(x, y, w, h, stroke=RUST_EDGE, fill="#FFFDFC", sw=1.2, rx=5)
    # Editor window dots
    for k, dc in enumerate(("#E08B7E", "#E6C07B", "#C5CCD3")):
        circle(x + 9 + k * 8, y + 8, 2.2, stroke="none", fill=dc, sw=0)
    add(f'<path d="M{x} {y + 15}H{x + w}" stroke="#F1DCD6" stroke-width="1.0"/>')
    # Code token bars (4 visual lines of code)
    ly0 = y + 23
    # Line 1: import statement
    add(f'<rect x="{x + 10}" y="{ly0}" width="32" height="5" rx="2.5" fill="{RUST}"/>')
    add(f'<rect x="{x + 47}" y="{ly0}" width="64" height="5" rx="2.5" fill="#9AA5B1"/>')
    # Line 2: function call
    add(f'<rect x="{x + 10}" y="{ly0 + 12}" width="54" height="5" rx="2.5" fill="#64748B"/>')
    add(f'<rect x="{x + 69}" y="{ly0 + 12}" width="86" height="5" rx="2.5" fill="#CBD5E1"/>')
    # Line 3: buggy parameter / API line + red wavy squiggle!
    add(f'<rect x="{x + 20}" y="{ly0 + 24}" width="44" height="5" rx="2.5" fill="#94A3B8"/>')
    add(f'<rect x="{x + 69}" y="{ly0 + 24}" width="76" height="5" rx="2.5" fill="#E8A598"/>')
    wy = ly0 + 33
    path(f"M{x + 68} {wy} l4 -2.6 4 2.6 4 -2.6 4 2.6 4 -2.6 4 2.6 4 -2.6 4 2.6 4 -2.6 4 2.6 "
         f"4 -2.6 4 2.6 4 -2.6 4 2.6 4 -2.6 4 2.6 4 -2.6 4 2.6", stroke=RUST, sw=1.4)
    # Line 4: trailing line
    add(f'<rect x="{x + 20}" y="{ly0 + 39}" width="58" height="5" rx="2.5" fill="#CBD5E1"/>')
    # Warning triangle badge on right
    warn_triangle(x + w - 22, y + 39, sz=10.5, c=RUST)


def draw_unguarded_gate_graphic(x: float, y: float, w: float, h: float) -> None:
    """Unlocked open padlock inside dashed open gate frame, letting unchecked calls pass straight through."""
    cy = y + h / 2 + 4
    gx = x + w * 0.46
    # Dashed open gate frame
    rect(gx - 24, y + 5, 48, h - 8, stroke=RUST_EDGE, fill="#FFF9F7", sw=1.4, rx=6, dash="4,3")
    # Unlocked open padlock centered in gate (shackle swung open!)
    lx, ly = gx - 8, cy - 2
    rect(lx, ly, 16, 13, stroke=RUST, fill="#FFFFFF", sw=1.5, rx=2.5)
    path(f"M{lx + 3.5:.1f} {ly:.1f}v-6a4.8 4.8 0 0 1 9.6 0", stroke=RUST, sw=1.6)
    circle(lx + 8, ly + 6.5, 1.5, stroke="none", fill=RUST, sw=0)
    # Dashed arrow passing right through the unguarded gate to warning sign
    arrow(f"M{x + 8:.1f} {cy + 4:.1f}H{lx - 4:.1f}", color=RUST, sw=1.7, dash="4,3")
    arrow(f"M{lx + 20:.1f} {cy + 4:.1f}H{x + w - 26:.1f}", color=RUST, sw=1.7, dash="4,3")
    warn_triangle(x + w - 12, cy + 4, sz=9.5, c=RUST)


def draw_scale_clash_graphic(x: float, y: float, w: float, h: float) -> None:
    """Wrong matrix scale colliding with downstream model + broken runtime link."""
    cy = y + h / 2 + 2
    mx, my = x + 8, cy - 18
    rect(mx, my, 36, 36, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.2, rx=4)
    cell_cols = [COBALT_MID, "#FFFFFF", RUST, "#FFFFFF", COBALT, RUST_EDGE, RUST, "#FFFFFF", COBALT_MID]
    for idx, cc in enumerate(cell_cols):
        rr, cl = divmod(idx, 3)
        add(f'<rect x="{mx + 3.5 + cl * 10:.1f}" y="{my + 3.5 + rr * 10:.1f}" width="8" height="8" rx="1.5" fill="{cc}"/>')
    arrow(f"M{mx + 42:.1f} {cy:.1f}H{mx + 74:.1f}", color=RUST, sw=1.7)
    bx, by = mx + 80, cy - 18
    rect(bx, by, 42, 36, stroke=RUST_EDGE, fill="#FFF8F6", sw=1.2, rx=4)
    for bi, bh_ in enumerate((13, 23, 9, 18)):
        add(f'<rect x="{bx + 5.5 + bi * 8.2:.1f}" y="{by + 30 - bh_:.1f}" width="5.8" height="{bh_}" rx="1" fill="#CFA399"/>')
    x_badge(bx + 42, by + 5, r=7.2, fill=RUST)


def draw_no_replay_graphic(cx: float, cy: float) -> None:
    """Dashed ghosted 3D container cube + X badge (cannot replay without LLM)."""
    r = 20.0
    dx = r * 0.866
    dy = r * 0.5
    ox = cx - 8
    for pts in (
        f"{ox:.1f},{cy - r:.1f} {ox + dx:.1f},{cy - dy:.1f} {ox:.1f},{cy:.1f} {ox - dx:.1f},{cy - dy:.1f}",
        f"{ox - dx:.1f},{cy - dy:.1f} {ox:.1f},{cy:.1f} {ox:.1f},{cy + r:.1f} {ox - dx:.1f},{cy + dy:.1f}",
        f"{ox:.1f},{cy:.1f} {ox + dx:.1f},{cy - dy:.1f} {ox + dx:.1f},{cy + dy:.1f} {ox:.1f},{cy + r:.1f}",
    ):
        add(f'<polygon points="{pts}" fill="#FFFDFC" stroke="{RUST_EDGE}" stroke-width="1.4" '
            f'stroke-dasharray="3.5,2.5" stroke-linejoin="round"/>')
    x_badge(ox + dx + 4, cy + dy + 2, r=8.0, fill=RUST)


def draw_no_record_graphic(cx: float, cy: float) -> None:
    """Dashed ghosted empty document + X badge + broken gear."""
    # Ghosted missing log document
    dx, dy = cx - 44, cy - 24
    add(f'<path d="M{dx} {dy}h28l10 10v36h-38Z" fill="#FFFDFC" stroke="{RUST_EDGE}" '
        f'stroke-width="1.5" stroke-dasharray="4,3" stroke-linejoin="round"/>')
    path(f"M{dx + 28} {dy}v10h10", stroke=RUST_EDGE, sw=1.3)
    # Faded empty lines
    path(f"M{dx + 8} {dy + 20}h20M{dx + 8} {dy + 28}h14", stroke="#E5C8C0", sw=1.5)
    x_badge(dx + 36, dy + 38, r=8.0, fill=RUST)
    # Right: crashed terminal / broken circle
    gx, gy = cx + 28, cy + 1
    circle(gx, gy, 17, stroke=RUST_EDGE, fill="#FFF6F4", sw=1.5)
    path(f"M{gx - 5} {gy - 9}l3 7-6 3 4 8", stroke=RUST, sw=1.9)


def draw_run_log_card(x: float, y: float, w: float, h: float) -> None:
    """Visual structured JSON / provenance run-log miniature with key-value bars and verified badge."""
    rect(x, y, w, h, stroke=COBALT, fill="#FFFFFF", sw=1.5, rx=6)
    top_band(x, y, w, 18, ACCENT_FILL, rx=6)
    add(f'<path d="M{x} {y + 18}H{x + w}" stroke="{COBALT_LIGHT}" stroke-width="1.0"/>')
    # Tiny "{ }" JSON braces as vector strokes + bars
    for k, (kw, vw, vc) in enumerate(((20, 38, COBALT), (24, 30, TEAL), (18, 34, GOLD), (22, 26, NAVY))):
        ry = y + 26 + k * 13
        circle(x + 9, ry + 2.5, 2.2, stroke="none", fill=vc, sw=0)
        add(f'<rect x="{x + 15}" y="{ry}" width="{kw}" height="5" rx="2.5" fill="#94A3B8"/>')
        add(f'<rect x="{x + 19 + kw}" y="{ry}" width="{vw}" height="5" rx="2.5" fill="{vc}" fill-opacity="0.78"/>')
    check_badge(x + w - 9, y + h - 9, r=7.8, fill=COBALT)


# ---- Scale-routing mini-illustrations for Panel c ----
def draw_scale_counts_graphic(x: float, y: float, w: float, h: float) -> None:
    """Discrete integer count matrix illustration (4x3 sparse shaded cells)."""
    cols = 4
    rows = 3
    cw_ = (w - 18) / cols
    ch_ = (h - 10) / rows
    shades = [
        "#FFFFFF", COBALT_LIGHT, "#FFFFFF", COBALT,
        COBALT_MID, "#FFFFFF", "#DCE8F5", "#FFFFFF",
        "#FFFFFF", COBALT, "#FFFFFF", COBALT_LIGHT,
    ]
    for idx, sh in enumerate(shades):
        r_, c_ = divmod(idx, cols)
        cx_ = x + 9 + c_ * cw_
        cy_ = y + 5 + r_ * ch_
        rect(cx_, cy_, cw_ - 3, ch_ - 3, stroke=COBALT_LIGHT, fill=sh, sw=0.9, rx=2.5)
        # Draw discrete count dots inside non-zero cells!
        n_dots = {1: 1, 3: 3, 4: 2, 6: 1, 9: 3, 11: 1}.get(idx, 0)
        mcx, mcy = cx_ + (cw_ - 3) / 2, cy_ + (ch_ - 3) / 2
        if n_dots == 1:
            circle(mcx, mcy, 1.8, stroke="none", fill=COBALT_DARK, sw=0)
        elif n_dots == 2:
            circle(mcx - 3.2, mcy, 1.7, stroke="none", fill= "#FFFFFF" if sh == COBALT else COBALT_DARK, sw=0)
            circle(mcx + 3.2, mcy, 1.7, stroke="none", fill= "#FFFFFF" if sh == COBALT else COBALT_DARK, sw=0)
        elif n_dots == 3:
            fc = "#FFFFFF" if sh == COBALT else COBALT_DARK
            circle(mcx - 3.6, mcy + 2.0, 1.6, stroke="none", fill=fc, sw=0)
            circle(mcx + 3.6, mcy + 2.0, 1.6, stroke="none", fill=fc, sw=0)
            circle(mcx, mcy - 2.4, 1.6, stroke="none", fill=fc, sw=0)


def draw_scale_log1p_graphic(x: float, y: float, w: float, h: float) -> None:
    """Smooth non-negative right-skewed log1p density curve + gradient bar."""
    bx0, bx1 = x + 12, x + w - 12
    by1 = y + h - 13
    # Smooth skew-normal-like area curve starting cleanly at 0 on left
    d_fill = (f"M{bx0:.1f} {by1:.1f} "
              f"C{bx0 + 10:.1f} {by1 - 40:.1f}, {bx0 + 34:.1f} {by1 - 44:.1f}, {bx0 + 58:.1f} {by1 - 24:.1f} "
              f"C{bx0 + 82:.1f} {by1 - 7:.1f}, {bx1 - 20:.1f} {by1 - 2:.1f}, {bx1:.1f} {by1:.1f} Z")
    add(f'<path d="{d_fill}" fill="{TEAL_LIGHT}" stroke="none"/>')
    d_line = (f"M{bx0:.1f} {by1:.1f} "
              f"C{bx0 + 10:.1f} {by1 - 40:.1f}, {bx0 + 34:.1f} {by1 - 44:.1f}, {bx0 + 58:.1f} {by1 - 24:.1f} "
              f"C{bx0 + 82:.1f} {by1 - 7:.1f}, {bx1 - 20:.1f} {by1 - 2:.1f}, {bx1:.1f} {by1:.1f}")
    path(d_line, stroke=TEAL, sw=2.0)
    # Non-negative axis starting at vertical 0 stop + '+' glyph
    path(f"M{bx0:.1f} {by1 - 40:.1f}V{by1 + 2:.1f}H{bx1:.1f}", stroke=INK_SOFT, sw=1.2)
    path(f"M{bx1 - 14:.1f} {by1 - 16:.1f}h7M{bx1 - 10.5:.1f} {by1 - 19.5:.1f}v7", stroke=TEAL, sw=1.6)
    # Gradient strip underneath
    for s_i in range(6):
        op = 0.16 + s_i * 0.16
        sw_ = (bx1 - bx0) / 6
        add(f'<rect x="{bx0 + s_i * sw_:.1f}" y="{by1 + 4:.1f}" width="{sw_ - 1:.1f}" height="5" '
            f'fill="{TEAL}" fill-opacity="{op:.2f}"/>')


def draw_scale_resid_graphic(x: float, y: float, w: float, h: float) -> None:
    """Zero-centered diverging Pearson residual distribution (cool negative <- 0 -> warm positive)."""
    bx0, bx1 = x + 12, x + w - 12
    bxm = (bx0 + bx1) / 2
    by1 = y + h - 13
    # Left negative lobe (cool blue)
    d_left = (f"M{bx0:.1f} {by1:.1f} "
              f"C{bx0 + 22:.1f} {by1 - 2:.1f}, {bxm - 22:.1f} {by1 - 40:.1f}, {bxm:.1f} {by1 - 40:.1f} "
              f"V{by1:.1f} Z")
    add(f'<path d="{d_left}" fill="{ACCENT_FILL}" stroke="none"/>')
    # Right positive lobe (warm rust)
    d_right = (f"M{bxm:.1f} {by1 - 40:.1f} "
               f"C{bxm + 22:.1f} {by1 - 40:.1f}, {bx1 - 22:.1f} {by1 - 2:.1f}, {bx1:.1f} {by1:.1f} "
               f"H{bxm:.1f} Z")
    add(f'<path d="{d_right}" fill="#FBE9E4" stroke="none"/>')
    # Bell outline
    path(f"M{bx0:.1f} {by1:.1f} C{bx0 + 22:.1f} {by1 - 2:.1f}, {bxm - 22:.1f} {by1 - 40:.1f}, {bxm:.1f} {by1 - 40:.1f}",
         stroke=COBALT, sw=1.9)
    path(f"M{bxm:.1f} {by1 - 40:.1f} C{bxm + 22:.1f} {by1 - 40:.1f}, {bx1 - 22:.1f} {by1 - 2:.1f}, {bx1:.1f} {by1:.1f}",
         stroke=RUST, sw=1.9)
    # Zero center dashed line + baseline
    path(f"M{bxm:.1f} {by1 - 43:.1f}V{by1 + 2:.1f}", stroke=INK_SOFT, sw=1.2, extra=' stroke-dasharray="2.5,2.5"')
    path(f"M{bx0:.1f} {by1:.1f}H{bx1:.1f}", stroke=INK_SOFT, sw=1.2)
    # Diverging strip below + vector '-' and '+' polarity glyphs inside lobes
    path(f"M{bxm - 25:.1f} {by1 - 12:.1f}h7", stroke=COBALT, sw=1.6)
    path(f"M{bxm + 18:.1f} {by1 - 12:.1f}h7M{bxm + 21.5:.1f} {by1 - 15.5:.1f}v7", stroke=RUST, sw=1.6)
    div_cols = [COBALT, COBALT_MID, COBALT_LIGHT, "#F3D3CA", "#DF9785", RUST]
    sw_ = (bx1 - bx0) / 6
    for s_i, dc in enumerate(div_cols):
        add(f'<rect x="{bx0 + s_i * sw_:.1f}" y="{by1 + 4:.1f}" width="{sw_ - 1:.1f}" height="5" fill="{dc}"/>')


# ---- 13 Bespoke Spatial-Biology Category Micro-Icons (24x24 box centered at cx, cy) ----
def draw_cat_icon(kind: str, cx: float, cy: float) -> None:
    """Crisp 24x24 vector spatial-biology icon centered at (cx, cy)."""
    rect(cx - 12, cy - 12, 24, 24, stroke=COBALT_LIGHT, fill=CARD_BG, sw=1.0, rx=5)
    if kind == "stats":
        # Spatial hotspot neighborhood rings + central hotspot
        circle(cx, cy, 8.0, stroke=COBALT_MID, fill="none", sw=1.1)
        circle(cx, cy, 3.2, stroke="none", fill=RUST, sw=0)
        for ang in (0, 120, 240):
            rad = math.radians(ang)
            circle(cx + 6.8 * math.cos(rad), cy + 6.8 * math.sin(rad), 1.7, stroke="none", fill=COBALT, sw=0)
    elif kind == "deconv":
        # Spot multi-cell pie chart (3 sectors)
        r = 8.2
        circle(cx, cy, r, stroke=COBALT, fill=ACCENT_FILL, sw=1.2)
        add(f'<path d="M{cx:.1f} {cy:.1f}V{cy - r:.1f}A{r} {r} 0 0 1 {cx + r * 0.86:.1f} {cy + r * 0.5:.1f}Z" fill="{COBALT}"/>')
        add(f'<path d="M{cx:.1f} {cy:.1f}L{cx + r * 0.86:.1f} {cy + r * 0.5:.1f}A{r} {r} 0 0 1 {cx - r * 0.86:.1f} {cy + r * 0.5:.1f}Z" fill="{TEAL}"/>')
    elif kind == "annot":
        # Three distinct typed cells (Cobalt, Teal, Gold) with crisp identity borders
        circle(cx - 4.2, cy - 3.2, 4.2, stroke="#FFFFFF", fill=COBALT, sw=0.9)
        circle(cx + 4.4, cy - 2.2, 3.8, stroke="#FFFFFF", fill=TEAL, sw=0.9)
        circle(cx - 0.2, cy + 4.8, 4.0, stroke="#FFFFFF", fill=GOLD, sw=0.9)
    elif kind == "domains":
        # Curved cortical tissue ribbons
        path(f"M{cx - 8} {cy - 5}Q{cx} {cy - 9} {cx + 8} {cy - 4}", stroke=NAVY, sw=2.6)
        path(f"M{cx - 8} {cy + 0.5}Q{cx} {cy - 3.5} {cx + 8} {cy + 1.5}", stroke=TEAL, sw=2.6)
        path(f"M{cx - 8} {cy + 6}Q{cx} {cy + 2} {cx + 8} {cy + 7}", stroke=GOLD, sw=2.6)
    elif kind == "deg":
        # Diverging up/down differential expression bars
        path(f"M{cx - 8} {cy + 1}H{cx + 8}", stroke=EDGE, sw=1.1)
        add(f'<rect x="{cx - 7}" y="{cy - 8}" width="3.5" height="9" rx="1" fill="{RUST}"/>')
        add(f'<rect x="{cx - 1.8}" y="{cy - 5}" width="3.5" height="6" rx="1" fill="{RUST_EDGE}"/>')
        add(f'<rect x="{cx + 3.5}" y="{cy + 1}" width="3.5" height="7.5" rx="1" fill="{COBALT}"/>')
    elif kind == "enrich":
        # Connected pathway gene-set network triangle
        pts = [(cx, cy - 6.8), (cx - 6.8, cy + 5.2), (cx + 6.8, cy + 5.2)]
        path(f"M{pts[0][0]:.1f} {pts[0][1]:.1f}L{pts[1][0]:.1f} {pts[1][1]:.1f}L{pts[2][0]:.1f} {pts[2][1]:.1f}Z",
             stroke=COBALT_MID, sw=1.3)
        for px_, py_, pc in ((pts[0][0], pts[0][1], COBALT), (pts[1][0], pts[1][1], TEAL), (pts[2][0], pts[2][1], GOLD)):
            circle(px_, py_, 2.8, stroke="#FFFFFF", fill=pc, sw=0.9)
    elif kind == "integ":
        # Two overlapping aligned tissue squares
        rect(cx - 7.5, cy - 7.5, 10.5, 10.5, stroke=COBALT, fill=ACCENT_FILL, sw=1.3, rx=2)
        rect(cx - 3.0, cy - 3.0, 10.5, 10.5, stroke=TEAL, fill=TEAL_LIGHT, sw=1.3, rx=2)
    elif kind == "ccc":
        # Ligand dot -> docking into crescent receptor cup
        circle(cx - 6.5, cy, 2.7, stroke="none", fill=GOLD, sw=0)
        path(f"M{cx - 3.2:.1f} {cy:.1f}H{cx + 2.0:.1f}", stroke=COBALT, sw=1.5)
        path(f"M{cx + 7.2:.1f} {cy - 6.2:.1f}A6.2 6.2 0 1 0 {cx + 7.2:.1f} {cy + 6.2:.1f}", stroke=COBALT, sw=2.0)
    elif kind == "svg":
        # Spatial expression gradient across 2x2 spot array
        for idx, fc in enumerate(("#DCE8F5", COBALT_MID, COBALT_LIGHT, COBALT)):
            rr, cc = divmod(idx, 2)
            circle(cx - 4.2 + cc * 8.4, cy - 4.2 + rr * 8.4, 3.1, stroke="none", fill=fc, sw=0)
    elif kind == "traj":
        # Bifurcating developmental lineage tree
        path(f"M{cx - 8} {cy + 5}Q{cx - 2} {cy + 5} {cx} {cy}T{cx + 7} {cy - 6}", stroke=COBALT, sw=1.7)
        path(f"M{cx - 1} {cy + 1}Q{cx + 2} {cy + 5} {cx + 7} {cy + 6}", stroke=TEAL, sw=1.7)
        circle(cx - 8, cy + 5, 2.2, stroke="none", fill=NAVY, sw=0)
        circle(cx + 7, cy - 6, 2.1, stroke="none", fill=COBALT, sw=0)
        circle(cx + 7, cy + 6, 2.1, stroke="none", fill=TEAL, sw=0)
    elif kind == "reg":
        # Stacked registered slices with vertical alignment axis
        add(f'<polygon points="{cx:.1f},{cy - 8:.1f} {cx + 8:.1f},{cy - 4:.1f} {cx:.1f},{cy:.1f} {cx - 8:.1f},{cy - 4:.1f}" '
            f'fill="{ACCENT_FILL}" stroke="{COBALT}" stroke-width="1.2"/>')
        add(f'<polygon points="{cx:.1f},{cy:.1f} {cx + 8:.1f},{cy + 4:.1f} {cx:.1f},{cy + 8:.1f} {cx - 8:.1f},{cy + 4:.1f}" '
            f'fill="{TEAL_LIGHT}" stroke="{TEAL}" stroke-width="1.2"/>')
        path(f"M{cx:.1f} {cy - 9:.1f}V{cy + 9:.1f}", stroke=RUST, sw=1.2, extra=' stroke-dasharray="2,2"')
    elif kind == "cnv":
        # Chromosome copy-number gain/loss bar
        rect(cx - 4.5, cy - 8.5, 9, 17, stroke=COBALT, fill="#FFFFFF", sw=1.3, rx=4.5)
        add(f'<rect x="{cx - 3.5}" y="{cy - 5.5}" width="7" height="3.2" fill="{RUST}"/>')
        add(f'<rect x="{cx - 3.5}" y="{cy + 2.2}" width="7" height="3.2" fill="{COBALT}"/>')
        path(f"M{cx - 4.5} {cy - 0.5}H{cx + 4.5}", stroke=INK_SOFT, sw=1.1)
    elif kind == "velo":
        # Directional RNA velocity vector field arrows
        for ox, oy in ((-5, 4), (1, -2)):
            path(f"M{cx + ox - 3} {cy + oy + 3}L{cx + ox + 4} {cy + oy - 4}", stroke=COBALT, sw=1.7)
            path(f"M{cx + ox + 0.5} {cy + oy - 4}H{cx + ox + 4}V{cy + oy - 0.5}", stroke=COBALT, sw=1.5)


# =================================================================== Source Data Verification
FIG1B_METHODS = [("spagcn", "SpaGCN"), ("stagate", "STAGATE"), ("graphst", "GraphST"),
                 ("banksy", "BANKSY"), ("leiden", "Leiden"), ("louvain", "Louvain")]


def fig1b_configurations() -> pd.DataFrame:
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


# =================================================================== SVG Document
add(f'<svg xmlns="http://www.w3.org/2000/svg" width="180mm" height="{VH * 180 / VW:.3f}mm" '
    f'viewBox="{-PAD_X} {-PAD_Y} {VW} {VH}" font-family="Arial, Helvetica, sans-serif">')
add('<title>ChatSpatial architecture overview</title>')
add('<defs>')
for mid_, colr in (("arrG", INK_SOFT), ("arrC", COBALT), ("arrR", RUST), ("arrT", TEAL)):
    add(f'<marker id="{mid_}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9.5" markerHeight="9.5" '
        f'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0 1.0 10 5 0 9.0Z" fill="{colr}"/></marker>')
add('</defs>')
add(f'<rect x="{-PAD_X}" y="{-PAD_Y}" width="{VW}" height="{VH}" fill="#FFFFFF"/>')


def mid(c):
    return (c[0] + c[1]) / 2


# =================================================================== PANEL A (y = 0..484)
add('<g id="panel_a">')
panel_header(0, 22, "a", "From request to reproducible result")

# Strict 5-column 1-to-1 stage alignment across Upper and Lower lanes!
C0 = (0, 214)         # Shared input (prompt + Visium tissue capture slide)
U1 = (266, 560)       # Col 1: Interface (Free-form script vs Typed tool call)
U2 = (596, 880)       # Col 2: Gate (No runtime checks vs Validation gate)
L3 = (936, 1204)      # Col 3: Runtime (Scale / API clash vs Python / R wrapper)
L4 = (1240, 1532)     # Col 4: Output (Variable · unlogged vs Result + run log)
L5 = (1568, 1800)     # Col 5: Replay (No container replay vs Container replay)

UT, UH = 64, 114      # Upper lane (y = 64..178), center A1 = 121
A1 = UT + UH / 2
BT, BH = 218, 172     # Lower lane (y = 218..390), center A2 = 304
A2 = BT + BH / 2

# Architectural lane backdrops + crisp lane tags (both lanes span full 5 stages!)
rect(U1[0] - 12, UT - 10, L5[1] - U1[0] + 24, UH + 20, stroke=LANE_RUST_EDGE, fill=LANE_RUST_BG, sw=1.1, rx=12)
text(U1[0] - 4, UT - 16, "Unconstrained code generation", size=F_MICRO, weight="bold", fill=RUST)

rect(U1[0] - 12, BT - 10, L5[1] - U1[0] + 24, BH + 20, stroke=LANE_COBALT_EDGE, fill=LANE_COBALT_BG, sw=1.1, rx=12)
text(U1[0] - 4, BT - 16, "ChatSpatial schema-enforced execution", size=F_MICRO, weight="bold", fill=COBALT)

# ---- C0: Shared Input Card (Prompt + Large Visium Tissue Slide, centered between both lanes)
C0_Y, C0_H = 88, 266
C0_MID_Y = C0_Y + C0_H / 2
rect(C0[0], C0_Y, C0[1] - C0[0], C0_H, stroke=EDGE, fill="#FFFFFF", rx=10, shadow=True)
ic_person_bubble(C0[0] + 12, C0_Y + 15, s=0.88)
lines(C0[0] + 46, C0_Y + 30, ["“Identify spatial", "domains”"], size=F_SMALL, weight="bold", lh=22, fill=INK)
add(f'<path d="M{C0[0] + 14} {C0_Y + 68}H{C0[1] - 14}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.1"/>')
draw_hex_slice(mid(C0), C0_Y + 148, pitch=7.5, mode="input", frame=True)
text(mid(C0), C0_Y + 244, "Input tissue", size=F_SMALL, weight="bold", fill=COBALT, anchor="middle")

# Symmetrical T-fork from C0 into Upper and Lower lanes
FX = 238
path(f"M{C0[1]} {C0_MID_Y}H{FX}", stroke=INK_SOFT, sw=SW_ARROW)
circle(FX, C0_MID_Y, 3.2, stroke="none", fill=INK_SOFT, sw=0)
arrow(f"M{FX} {C0_MID_Y}V{A1 + 12}Q{FX} {A1} {FX + 12} {A1}H{U1[0] - 2}", color=RUST, sw=SW_THIN)
arrow(f"M{FX} {C0_MID_Y}V{A2 - 12}Q{FX} {A2} {FX + 12} {A2}H{U1[0] - 2}", color=COBALT, sw=SW_ARROW)

# ---- UPPER LANE: 5-Stage Visual Contrast ----
# Col 1 (U1): Free-form script
rect(U1[0], UT, U1[1] - U1[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.35, rx=8)
text(mid(U1), UT + 22, "Free-form script", size=F_SMALL, weight="bold", fill=RUST, anchor="middle")
draw_freeform_script_graphic(U1[0] + 18, UT + 30, U1[1] - U1[0] - 36, 74)
arrow(f"M{U1[1]} {A1}H{U2[0] - 2}", color=RUST, sw=SW_THIN)

# Col 2 (U2): No runtime gate
rect(U2[0], UT, U2[1] - U2[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.35, rx=8)
text(mid(U2), UT + 22, "No runtime gate", size=F_SMALL, weight="bold", fill=RUST, anchor="middle")
draw_unguarded_gate_graphic(U2[0] + 24, UT + 30, U2[1] - U2[0] - 48, 74)
arrow(f"M{U2[1]} {A1}H{L3[0] - 2}", color=RUST, sw=SW_THIN)

# Col 3 (L3 x-range): Silent scale / API clash
rect(L3[0], UT, L3[1] - L3[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.35, rx=8)
text(mid(L3), UT + 22, "Silent scale bugs", size=F_SMALL, weight="bold", fill=RUST, anchor="middle")
draw_scale_clash_graphic(L3[0] + 54, UT + 30, L3[1] - L3[0] - 88, 74)
arrow(f"M{L3[1]} {A1}H{L4[0] - 2}", color=RUST, sw=SW_THIN)

# Col 4 (L4 x-range): Variable partitions + missing log
rect(L4[0], UT, L4[1] - L4[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.35, rx=8)
text(mid(L4), UT + 22, "Variable · unlogged", size=F_SMALL, weight="bold", fill=RUST, anchor="middle")
draw_hex_slice(L4[0] + 54, UT + 69, pitch=5.2, mode="var0")
text(L4[0] + 101, UT + 75, "\u2260", size=F_HEAD, weight="bold", fill=RUST, anchor="middle")
draw_hex_slice(L4[0] + 148, UT + 69, pitch=5.2, mode="var1")
# Ghosted missing log on right of Col 4
dx_g, dy_g = L4[0] + 216, UT + 44
add(f'<path d="M{dx_g} {dy_g}h26l9 9v34h-35Z" fill="#FFFDFC" stroke="{RUST_EDGE}" '
    f'stroke-width="1.4" stroke-dasharray="3.5,2.5" stroke-linejoin="round"/>')
path(f"M{dx_g + 26} {dy_g}v9h9M{dx_g + 7} {dy_g + 18}h18M{dx_g + 7} {dy_g + 26}h12", stroke="#E5C8C0", sw=1.3)
x_badge(dx_g + 34, dy_g + 36, r=7.2, fill=RUST)
arrow(f"M{L4[1]} {A1}H{L5[0] - 2}", color=RUST, sw=SW_THIN)

# Col 5 (L5 x-range): Cannot replay without LLM
rect(L5[0], UT, L5[1] - L5[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.35, rx=8, dash="5,3")
text(mid(L5), UT + 22, "No replay", size=F_SMALL, weight="bold", fill=RUST, anchor="middle")
draw_no_replay_graphic(mid(L5), UT + 68)

# ---- LOWER LANE: ChatSpatial Visual Pipeline ----
# L1: (1) Typed tool call — rendered as structured UI form widgets (dropdown + bounded stepper)!
rect(U1[0], BT, U1[1] - U1[0], BH, stroke=COBALT, fill="#FFFFFF", sw=SW_ACC, rx=9, shadow=True)
top_band(U1[0], BT, U1[1] - U1[0], 38, ACCENT_FILL, rx=9)
add(f'<path d="M{U1[0]} {BT + 38}H{U1[1]}" stroke="{COBALT_LIGHT}" stroke-width="1.1"/>')
badge(U1[0] + 21, BT + 19, 1, r=10.5)
text(U1[0] + 38, BT + 26, "Typed tool call", size=F_BODY, weight="bold", fill=COBALT)
ic_chip(U1[1] - 42, BT + 3, s=0.88, c=COBALT)

# Inner schema slot card
rect(U1[0] + 12, BT + 48, U1[1] - U1[0] - 24, 112, stroke=COBALT_LIGHT, fill=CARD_BG, sw=1.15, rx=6)
text(mid(U1), BT + 69, "identify_spatial_domains", size=F_MICRO, mono=True, weight="bold", fill=COBALT, anchor="middle")
add(f'<path d="M{U1[0] + 20} {BT + 77}H{U1[1] - 20}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')

# Slot 1: method dropdown selector [ • spagcn  ▾ ]
s1y = BT + 86
text(U1[0] + 20, s1y + 18, "method", size=F_MICRO, mono=True, weight="bold", fill=INK_SOFT)
dd_x, dd_w = U1[0] + 120, 150
rect(dd_x, s1y + 1, dd_w, 26, stroke=COBALT, fill="#FFFFFF", sw=1.25, rx=13)
circle(dd_x + 13, s1y + 14, 4.0, stroke="none", fill=NAVY, sw=0)
text(dd_x + 24, s1y + 19, "spagcn", size=F_MICRO, weight="bold", fill=INK)
path(f"M{dd_x + dd_w - 19} {s1y + 11.5}l4.2 5 4.2-5", stroke=COBALT, sw=1.6)

# Slot 2: n_domains bounded stepper [ - |  7  | + ]
s2y = BT + 122
text(U1[0] + 20, s2y + 18, "n_domains", size=F_MICRO, mono=True, weight="bold", fill=INK_SOFT)
st_x, st_w = U1[0] + 142, 128
rect(st_x, s2y + 1, st_w, 26, stroke=COBALT_MID, fill="#FFFFFF", sw=1.25, rx=6)
add(f'<path d="M{st_x + 34} {s2y + 1}v26M{st_x + st_w - 34} {s2y + 1}v26" stroke="{NEUTRAL_LIGHT}" stroke-width="1.1"/>')
path(f"M{st_x + 12} {s2y + 14}h10", stroke=INK_SOFT, sw=1.7)
text(st_x + st_w / 2, s2y + 19.5, "7", size=F_SMALL, weight="bold", fill=COBALT, anchor="middle")
path(f"M{st_x + st_w - 22} {s2y + 14}h10M{st_x + st_w - 17} {s2y + 9}v10", stroke=COBALT, sw=1.7)

arrow(f"M{U1[1]} {A2}H{U2[0] - 2}", color=COBALT)

# L2: (2) Validation gate
rect(U2[0], BT, U2[1] - U2[0], BH, stroke=COBALT, fill="#FFFFFF", sw=SW_ACC, rx=9, shadow=True)
top_band(U2[0], BT, U2[1] - U2[0], 38, ACCENT_FILL, rx=9)
add(f'<path d="M{U2[0]} {BT + 38}H{U2[1]}" stroke="{COBALT_LIGHT}" stroke-width="1.1"/>')
badge(U2[0] + 21, BT + 19, 2, r=10.5)
text(U2[0] + 38, BT + 26, "Validation gate", size=F_BODY, weight="bold", fill=COBALT)

for i, (ic_fn, lab) in enumerate(((ic_shield_lock, "Schema bounds"), (ic_matrix_check, "Preconditions"))):
    gy = BT + 50 + i * 56
    rect(U2[0] + 12, gy, U2[1] - U2[0] - 24, 46, stroke=COBALT_MID, fill=CARD_BG, sw=1.2, rx=7)
    ic_fn(U2[0] + 18, gy + 5, s=0.95, c=COBALT)
    text(U2[0] + 58, gy + 29, lab, size=F_SMALL, weight="bold", fill=INK)
    check_badge(U2[1] - 28, gy + 23, r=8.0)

# Pass arrow -> L3
arrow(f"M{U2[1]} {A2}H{L3[0] - 2}", color=COBALT)
text(mid((U2[1], L3[0])) - 1, A2 - 10, "pass", size=F_MICRO, weight="bold", fill=COBALT, anchor="middle")

# Fail loop: L2 bottom -> Diagnostic refusal pill -> back up to L1 (LLM)
FAIL_X0 = mid(U2)
FAIL_X1 = mid(U1)
FAIL_Y = 446
arrow(f"M{FAIL_X0} {BT + BH}V{FAIL_Y - 12}Q{FAIL_X0} {FAIL_Y} {FAIL_X0 - 12} {FAIL_Y}"
      f"H{FAIL_X1 + 12}Q{FAIL_X1} {FAIL_Y} {FAIL_X1} {FAIL_Y - 12}V{BT + BH + 3}",
      color=INK_SOFT, sw=SW_THIN)
text(FAIL_X0 + 10, BT + BH + 25, "fail", size=F_MICRO, weight="bold", fill=RUST)
RP_W = 228
RP_X = (FAIL_X0 + FAIL_X1) / 2 - RP_W / 2
rect(RP_X, FAIL_Y - 18, RP_W, 36, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.3, rx=18, shadow=True)
x_badge(RP_X + 19, FAIL_Y, r=8.2, fill=RUST)
text(RP_X + RP_W / 2 + 10, FAIL_Y + 6.5, "Diagnostic refusal", size=F_SMALL, weight="bold", fill=INK, anchor="middle")

# L3: Py / R wrapper (3-layer scale stack -> Py/R runtimes, matching Panel c causality!)
rect(L3[0], BT, L3[1] - L3[0], BH, stroke=EDGE, fill="#FFFFFF", sw=SW_BOX, rx=9, shadow=True)
top_band(L3[0], BT, L3[1] - L3[0], 38, CARD_BG, rx=9)
add(f'<path d="M{L3[0]} {BT + 38}H{L3[1]}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.1"/>')
text(mid(L3), BT + 26, "Python / R wrapper", size=F_BODY, weight="bold", fill=INK, anchor="middle")

ic_stacked_layers(L3[0] + 56, BT + 82, w=70, h=22)
arrow(f"M{L3[0] + 98} {BT + 82}H{L3[0] + 128}", color=COBALT, sw=1.6)
bx_py = L3[0] + 136
rect(bx_py, BT + 65, 48, 34, stroke=COBALT, fill=ACCENT_FILL, sw=1.5, rx=7)
text(bx_py + 24, BT + 88, "Py", size=F_SMALL, weight="bold", fill=COBALT, anchor="middle")
rect(bx_py + 58, BT + 65, 48, 34, stroke=TEAL, fill=TEAL_LIGHT, sw=1.5, rx=7)
text(bx_py + 82, BT + 88, "R", size=F_SMALL, weight="bold", fill=TEAL, anchor="middle")
path(f"M{bx_py + 48} {BT + 82}h10", stroke=COBALT, sw=1.8)
text(mid(L3), BT + 152, "Scale routing · isolated R", size=F_MICRO, weight="bold", fill=INK_SOFT, anchor="middle")

arrow(f"M{L3[1]} {A2}H{L4[0] - 2}", color=COBALT)

# L4: Validated result (Large 5-layer cortical map + Structured Run Log visual card)
rect(L4[0], BT, L4[1] - L4[0], BH, stroke=COBALT, fill="#FFFFFF", sw=SW_ACC, rx=9, shadow=True)
top_band(L4[0], BT, L4[1] - L4[0], 38, ACCENT_FILL, rx=9)
add(f'<path d="M{L4[0]} {BT + 38}H{L4[1]}" stroke="{COBALT_LIGHT}" stroke-width="1.1"/>')
text(mid(L4), BT + 26, "Result + run log", size=F_BODY, weight="bold", fill=COBALT, anchor="middle")

draw_hex_slice(L4[0] + 74, BT + 98, pitch=6.8, mode="laminar")
text(L4[0] + 148, BT + 104, "+", size=F_HEAD, weight="bold", fill=COBALT, anchor="middle")
draw_run_log_card(L4[0] + 168, BT + 54, 106, 84)
text(L4[0] + 74, BT + 158, "Domains", size=F_MICRO, weight="bold", fill=INK_SOFT, anchor="middle")
text(L4[0] + 221, BT + 158, "JSON log", size=F_MICRO, weight="bold", fill=INK_SOFT, anchor="middle")

arrow(f"M{L4[1]} {A2}H{L5[0] - 2}", color=COBALT)

# L5: Container replay without LLM (3D container cube + clean slate '0 LLM' pill -> identical cortical map)
rect(L5[0], BT, L5[1] - L5[0], BH, stroke=EDGE, fill="#FFFFFF", sw=SW_BOX, rx=9, shadow=True)
top_band(L5[0], BT, L5[1] - L5[0], 38, CARD_BG, rx=9)
add(f'<path d="M{L5[0]} {BT + 38}H{L5[1]}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.1"/>')
text(mid(L5), BT + 26, "Container replay", size=F_BODY, weight="bold", fill=INK, anchor="middle")

ic_iso_cube(L5[0] + 38, BT + 98, r=21.0, ribs=True)
# Clean cobalt/slate 'LLM-free' pill above replay arrow (zero red inside success lane!)
pill(L5[0] + 60, BT + 54, 98, 22, "LLM-free", stroke=COBALT_MID, fill=ACCENT_FILL,
     text_fill=COBALT_DARK, size=F_MICRO, bold=True)
arrow(f"M{L5[0] + 72} {BT + 100}H{L5[0] + 126}", color=COBALT, sw=1.7)
draw_hex_slice(L5[0] + 174, BT + 98, pitch=5.2, mode="laminar")
text(mid(L5), BT + 158, "Exact match", size=F_MICRO, weight="bold", fill=COBALT, anchor="middle")
add('</g>')

# Row and column dividers
add(f'<path d="M0 492H{W}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.3"/>')
add(f'<path d="M636 520V{H}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.3"/>')
add(f'<path d="M1238 520V{H}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.3"/>')


# =================================================================== ROW 2 (y = 520..1170)
TY = 548
CY0 = 576
CY1 = H

# ------------------------------------------------------------------- PANEL B (x = 0..618)
add('<g id="panel_b">')
panel_header(0, TY, "b", "Typed schema & benchmark grid")

cx0, cy0, cw, ch = 0, CY0, 314, 488
rect(cx0, cy0, cw, ch, stroke=COBALT, sw=SW_ACC, rx=8, shadow=True)
top_band(cx0, cy0, cw, 40, COBALT, rx=8)
text(mid((cx0, cx0 + cw)), cy0 + 27, "identify_spatial_domains", size=F_SMALL, mono=True, weight="bold",
     fill="#FFFFFF", anchor="middle")

# 1. method (7 visual enum pills; concise type badge on right)
fy = cy0 + 66
text(cx0 + 14, fy, "method", size=F_SMALL, mono=True, weight="bold", fill=INK)
pill(cx0 + cw - 110, fy - 16, 96, 22, "enum [7]", stroke=COBALT_LIGHT, fill=ACCENT_FILL, text_fill=COBALT,
     size=F_MICRO, bold=True)
mpills_rows = [
    [("spagcn", "#2E4A6B"), ("stagate", "#5E9AAE"), ("graphst", "#C2913A")],
    [("banksy", RUST), ("leiden", "#7A8B99"), ("louvain", "#4A5568")],
]
for r_idx, row_p in enumerate(mpills_rows):
    px_ = cx0 + 10
    for mname, mcol in row_p:
        pw = 94
        pill(px_, fy + 12 + r_idx * 30, pw, 24, mname, stroke=COBALT_LIGHT, fill=CARD_BG, text_fill=INK,
             size=F_MICRO, dot_color=mcol)
        px_ += pw + 6
# 7th method: aestetik with mini H&E histology slide icon
he_x, he_y = cx0 + 10, fy + 12 + 2 * 30
rect(he_x, he_y, 172, 24, stroke=NEUTRAL_LIGHT, fill=CARD_BG, sw=1.1, rx=12)
rect(he_x + 9, he_y + 5, 16, 14, stroke="#C08497", fill="#FCEEF3", sw=1.0, rx=2)
circle(he_x + 17, he_y + 12, 4.0, stroke="none", fill=PLUM, sw=0)
text(he_x + 98, he_y + 18, "aestetik · H&E", size=F_MICRO, fill=INK_SOFT, anchor="middle")

# 2. n_domains (bounded integer slider + value callout)
fy2 = fy + 132
add(f'<path d="M{cx0 + 14} {fy2 - 22}H{cx0 + cw - 14}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')
text(cx0 + 14, fy2, "n_domains", size=F_SMALL, mono=True, weight="bold", fill=INK)
pill(cx0 + cw - 62, fy2 - 16, 48, 21, "int", stroke=NEUTRAL_LIGHT, fill=CARD_BG, text_fill=INK_SOFT, size=F_MICRO, bold=True)
sx0, sx1, sy_ = cx0 + 34, cx0 + cw - 40, fy2 + 28
add(f'<rect x="{sx0}" y="{sy_ - 4}" width="{sx1 - sx0}" height="8" rx="4" fill="{TRACK_FILL}"/>')
tx_nd = sx0 + (sx1 - sx0) * 0.16
add(f'<rect x="{sx0}" y="{sy_ - 4}" width="{tx_nd - sx0:.1f}" height="8" rx="4" fill="{COBALT}"/>')
circle(tx_nd, sy_, 6.8, stroke="#FFFFFF", fill=COBALT, sw=1.6)
text(tx_nd, sy_ + 22, "7", size=F_MICRO, weight="bold", fill=COBALT, anchor="middle")
text(cx0 + 14, sy_ + 6, "1", size=F_MICRO, fill=INK_SOFT)
text(cx0 + cw - 14, sy_ + 6, "50", size=F_MICRO, fill=INK_SOFT, anchor="end")

# 3. resolution (bounded float slider + value callout)
fy3 = fy2 + 86
add(f'<path d="M{cx0 + 14} {fy3 - 20}H{cx0 + cw - 14}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')
text(cx0 + 14, fy3, "resolution", size=F_SMALL, mono=True, weight="bold", fill=INK)
pill(cx0 + cw - 68, fy3 - 16, 54, 21, "float", stroke=NEUTRAL_LIGHT, fill=CARD_BG, text_fill=INK_SOFT, size=F_MICRO, bold=True)
sy2_ = fy3 + 28
add(f'<rect x="{sx0}" y="{sy2_ - 4}" width="{sx1 - sx0}" height="8" rx="4" fill="{TRACK_FILL}"/>')
tx_rs = sx0 + (sx1 - sx0) * 0.22
add(f'<rect x="{sx0}" y="{sy2_ - 4}" width="{tx_rs - sx0:.1f}" height="8" rx="4" fill="{COBALT}"/>')
circle(tx_rs, sy2_, 6.8, stroke="#FFFFFF", fill=COBALT, sw=1.6)
text(tx_rs, sy2_ + 22, "0.8", size=F_MICRO, weight="bold", fill=COBALT, anchor="middle")
text(cx0 + 11, sy2_ + 6, ">0", size=F_MICRO, fill=INK_SOFT)
text(cx0 + cw - 14, sy2_ + 6, "5.0", size=F_MICRO, fill=INK_SOFT, anchor="end")

# 4. refine_domains (graphical UI toggle switch!)
fy4 = fy3 + 88
add(f'<path d="M{cx0 + 14} {fy4 - 20}H{cx0 + cw - 14}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')
text(cx0 + 14, fy4 + 4, "refine_domains", size=F_MICRO, mono=True, weight="bold", fill=INK)
pill(cx0 + cw - 68, fy4 - 12, 54, 21, "bool", stroke=NEUTRAL_LIGHT, fill=CARD_BG, text_fill=INK_SOFT, size=F_MICRO, bold=True)
# Toggle switch track + knob
tg_x, tg_y = cx0 + 14, fy4 + 18
add(f'<rect x="{tg_x}" y="{tg_y}" width="46" height="24" rx="12" fill="{COBALT}"/>')
circle(tg_x + 34, tg_y + 12, 9.0, stroke="none", fill="#FFFFFF", sw=0)
text(tg_x + 56, tg_y + 18, "true", size=F_SMALL, weight="bold", fill=COBALT)
text(tg_x + 106, tg_y + 18, "/ false", size=F_MICRO, fill=INK_SOFT)

# Right Card: (3) Discretized Benchmark Waffle Grid
N_CONF = {"SpaGCN": 210, "STAGATE": 210, "GraphST": 504, "BANKSY": 900, "Leiden": 450, "Louvain": 450}
assert sum(N_CONF.values()) == 2724
assert N_CONF == dict(zip(FIG1B_CONF["method"], FIG1B_CONF["configurations_per_section"]))

LX0, LX1 = 338, 618
PER_DOT = 30
rect(LX0, cy0, LX1 - LX0, ch, stroke=EDGE, fill="#FFFFFF", sw=SW_BOX, rx=8, shadow=True)
top_band(LX0, cy0, LX1 - LX0, 40, ACCENT_FILL, rx=8)
add(f'<path d="M{LX0} {cy0 + 40}H{LX1}" stroke="{COBALT_LIGHT}" stroke-width="1.1"/>')
badge(LX0 + 21, cy0 + 20, 3, r=10.5)
text(LX0 + 38, cy0 + 27, "Benchmark grid", size=F_BODY, weight="bold", fill=COBALT)

circle(LX0 + 62, cy0 + 60, 3.2, stroke="none", fill=COBALT, sw=0)
text(LX0 + 72, cy0 + 65, "\u2248 30 configurations", size=F_MICRO, fill=INK_SOFT)

ROW_Y0, ROW_STEP = cy0 + 104, 49.0
DOT_X0, DOT_DX, DOT_DY, DOT_R = LX0 + 120, 9.4, 8.0, 2.95
for m, (meth, n) in enumerate(N_CONF.items()):
    ry_ = ROW_Y0 + m * ROW_STEP
    text(LX0 + 12, ry_ + 6, meth, size=F_SMALL, weight="bold", fill=INK)
    nd = round(n / PER_DOT)
    for d in range(nd):
        col_i, row_i = divmod(d, 3)
        dcx = DOT_X0 + col_i * DOT_DX
        dcy = ry_ + (row_i - 1) * DOT_DY
        add(f'<circle cx="{dcx:.1f}" cy="{dcy:.1f}" r="{DOT_R}" fill="{METHOD_COLORS[meth]}"/>')
    text(LX1 - 11, ry_ + 6, f"{n}", size=F_SMALL, weight="bold", anchor="end", fill=INK_SOFT)

add(f'<path d="M{LX0 + 12} {cy0 + 392}H{LX1 - 12}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.1"/>')
arrow(f"M{cx0 + cw} {cy0 + ch / 2}H{LX0 - 2}", color=COBALT)
text(mid((LX0, LX1)), cy0 + 424, "2,724 / section", size=F_HEAD, weight="bold", anchor="middle", fill=INK)
text(mid((LX0, LX1)), cy0 + 454, "6 coordinate-based methods", size=F_MICRO, anchor="middle", fill=INK_SOFT)

# Bottom 479-parameter split bar (with padlock icon + both % shares)
PB_Y = CY1 - 38
text(0, PB_Y - 12, "479 parameters (21 tools)", size=F_BODY, weight="bold", fill=INK)
text(618, PB_Y - 12, "81 data IDs (16.9%)", size=F_MICRO, weight="bold", fill=INK_SOFT, anchor="end")
assert FIG1B_PARAMS.iloc[-1][["total_params", "constrained_params", "free_text_params"]].tolist() == [479, 398, 81]
frac = 398 / 479
BAR_W = 618
add(f'<rect x="0" y="{PB_Y}" width="{BAR_W}" height="34" rx="7" fill="#DCE5F0" stroke="#94A3B8" stroke-width="1.0"/>')
add(f'<rect x="0" y="{PB_Y}" width="{BAR_W * frac:.1f}" height="34" rx="7" fill="{COBALT}"/>')
add(f'<rect x="{BAR_W * frac - 7:.1f}" y="{PB_Y}" width="7" height="34" fill="{COBALT}"/>')
add(f'<path d="M{BAR_W * frac + 1:.1f} {PB_Y}v34" stroke="#FFFFFF" stroke-width="2.2"/>')
# Padlock icon inside cobalt segment
lk_x, lk_y = 14, PB_Y + 9
rect(lk_x, lk_y + 7, 12, 9.5, stroke="#FFFFFF", fill="none", sw=1.5, rx=2)
path(f"M{lk_x + 2.5} {lk_y + 7}v-3a3.5 3.5 0 0 1 7 0v3", stroke="#FFFFFF", sw=1.5)
text(lk_x + 20, PB_Y + 23.5, "398 constrained (83.1%)", size=F_SMALL, fill="#FFFFFF", weight="bold")
right_mid_x = BAR_W * (frac + (1 - frac) / 2)
add(f'<path d="M{right_mid_x:.1f} {PB_Y - 8}V{PB_Y + 2}" stroke="{INK_SOFT}" stroke-width="1.2"/>')
text(right_mid_x, PB_Y + 23.5, "81", size=F_SMALL, fill=INK, weight="bold", anchor="middle")
add('</g>')


# ------------------------------------------------------------------- PANEL C (x = 660..1216)
add('<g id="panel_c">')
PC = (660, 1216)
XC = mid(PC)
panel_header(PC[0], TY, "c", "Cross-language scale routing")

# 1. Compact Client -> Server hub
CL = (XC - 148, CY0, 296, 44)
rect(*CL, stroke=EDGE, fill="#FFFFFF", rx=8, shadow=True)
ic_chip(CL[0] + 12, CL[1] + 4, s=0.95, c=ICON)
text(CL[0] + 54, CL[1] + 28.5, "Any MCP client + LLM", size=F_BODY, weight="bold", fill=INK)
arrow(f"M{XC} {CL[1] + CL[3]}V{CL[1] + CL[3] + 20}", color=COBALT)

SV = (PC[0], CL[1] + CL[3] + 22, PC[1] - PC[0], 46)
rect(*SV, stroke=COBALT_DARK, fill=COBALT, sw=SW_ACC, rx=8, shadow=True)
text(XC, SV[1] + 30, "ChatSpatial server", size=F_HEAD, weight="bold", fill="#FFFFFF", anchor="middle")

# 2. Visual Multi-Scale Expression Router (3 side-by-side matrix illustrations!)
SR_Y, SR_H = SV[1] + SV[3] + 22, 184
arrow(f"M{XC} {SV[1] + SV[3]}V{SR_Y - 2}", color=COBALT)
rect(PC[0], SR_Y, PC[1] - PC[0], SR_H, stroke=COBALT, fill=LANE_COBALT_BG, sw=1.5, rx=9, shadow=True)
text(XC, SR_Y + 24, "Multi-scale expression router", size=F_SMALL, weight="bold", fill=COBALT, anchor="middle")

MC_W, MC_GAP = 168, 13
MC_Y, MC_H = SR_Y + 34, 138
scales_spec = [
    ("counts", draw_scale_counts_graphic, "Deconv · SVG", COBALT),
    ("log1p", draw_scale_log1p_graphic, "Markers · L–R", TEAL),
    ("resid.", draw_scale_resid_graphic, "PCA · Moran's I", RUST),
]
for idx, (sname, draw_fn, target_lbl, scol) in enumerate(scales_spec):
    mx = PC[0] + 13 + idx * (MC_W + MC_GAP)
    rect(mx, MC_Y, MC_W, MC_H, stroke=COBALT_LIGHT, fill="#FFFFFF", sw=1.15, rx=7)
    text(mx + MC_W / 2, MC_Y + 21, sname, size=F_SMALL, mono=True, weight="bold", fill=scol, anchor="middle")
    draw_fn(mx + 6, MC_Y + 27, MC_W - 12, 76)
    add(f'<path d="M{mx + 10} {MC_Y + 111}H{mx + MC_W - 10}" stroke="{NEUTRAL_LIGHT}" stroke-width="0.9"/>')
    text(mx + MC_W / 2, MC_Y + 130, target_lbl, size=F_MICRO, weight="bold", fill=INK_SOFT, anchor="middle")

# 3. Dual Runtimes: Python (AnnData) <-> rpy2 <-> Isolated R (Seurat / SCE)
EW = 236
PX = (PC[0], PC[0] + EW)
RX = (PC[1] - EW, PC[1])
EY = SR_Y + SR_H + 24
RR_H = 48
RR = (PC[0], CY1 - RR_H, PC[1] - PC[0], RR_H)
EH = RR[1] - 22 - EY

arrow(f"M{mid(PX)} {SR_Y + SR_H}V{EY - 2}", color=COBALT)
arrow(f"M{mid(RX)} {SR_Y + SR_H}V{EY - 2}", color=COBALT)


def draw_runtime_card(col, title, sub_obj, pkgs, accent_col, accent_bg, isolated=False):
    x0, x1 = col
    w = x1 - x0
    rect(x0, EY, w, EH, stroke=accent_col if isolated else EDGE, fill="#FFFFFF",
         sw=1.5 if isolated else SW_BOX, rx=8, shadow=True, dash="5,3" if isolated else "")
    top_band(x0, EY, w, 52, accent_bg, rx=8)
    add(f'<path d="M{x0} {EY + 52}H{x1}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.1"/>')
    ic_annotated_matrix(x0 + 26, EY + 26, accent=accent_col, bg="#FFFFFF")
    text(x0 + 48, EY + 24, title, size=F_SMALL, weight="bold", fill=INK)
    text(x0 + 48, EY + 44, sub_obj, size=F_MICRO, mono=True, weight="bold", fill=accent_col)

    pw = (w - 22) / 2
    for idx, pkg in enumerate(pkgs):
        r_, c_ = divmod(idx, 2)
        px_ = x0 + 7 + c_ * (pw + 8)
        py_ = EY + 66 + r_ * 39
        pill(px_, py_, pw, 29, pkg, stroke=NEUTRAL_LIGHT, fill=CARD_BG, text_fill=INK, size=F_MICRO, bold=False)


draw_runtime_card(
    PX, "Python", "AnnData",
    ["Scanpy", "Squidpy", "STAGATE", "GraphST", "scVelo", "CellRank"],
    COBALT, ACCENT_FILL, isolated=False
)
draw_runtime_card(
    RX, "Isolated R", "Seurat / SCE",
    ["Seurat", "CellChat", "RCTD", "CARD", "SPARK-X", "Numbat"],
    TEAL, TEAL_LIGHT, isolated=True
)

# Bidirectional rpy2 bridge between Python and R
BRY = EY + EH / 2 + 12
arrow(f"M{PX[1] + 3} {BRY}H{RX[0] - 3}", color=COBALT, both=True)
pill(XC - 29, BRY - 31, 58, 22, "rpy2", stroke=COBALT, fill="#FFFFFF",
     text_fill=COBALT, size=F_MICRO, mono=True, bold=True)

# 4. Unified Run Record
arrow(f"M{mid(PX)} {EY + EH}V{RR[1] - 2}", color=COBALT)
arrow(f"M{mid(RX)} {EY + EH}V{RR[1] - 2}", color=COBALT)
rect(*RR, stroke=COBALT, fill=ACCENT_FILL, sw=SW_ACC, rx=8, shadow=True)
check_badge(RR[0] + 24, RR[1] + RR_H / 2, r=9.0, fill=COBALT)
text(RR[0] + 44, RR[1] + 31, "Run record", size=F_BODY, weight="bold", fill=COBALT)
text(RR[1] - 16, RR[1] + 31, "Python + R calls · versions", size=F_MICRO, weight="bold", fill=INK_SOFT, anchor="end")
add('</g>')


# ------------------------------------------------------------------- PANEL D (x = 1260..1800)
add('<g id="panel_d">')
PD = (1260, 1800)
panel_header(PD[0], TY, "d", "67 methods across 13 categories")

# Sub-legend strip: unit tile = 1 method + 21 MCP tools pill
add(f'<rect x="{PD[0]}" y="{CY0 + 3}" width="14" height="16" rx="3.5" fill="{COBALT}"/>')
text(PD[0] + 21, CY0 + 17.5, "= 1 method", size=F_MICRO, weight="bold", fill=INK_SOFT)
pill(PD[1] - 202, CY0 - 1, 202, 24, "21 typed MCP tools", stroke=COBALT_LIGHT, fill=ACCENT_FILL,
     text_fill=COBALT, size=F_MICRO, bold=True)

# (Source-data full category name, concise display label, icon key, method count)
cats_spec = [
    ("Spatial statistics", "Spatial statistics", "stats", 13),
    ("Deconvolution", "Deconvolution", "deconv", 8),
    ("Cell type annotation", "Cell annotation", "annot", 8),
    ("Spatial domain identification", "Spatial domains", "domains", 7),
    ("Differential expression", "Diff. expression", "deg", 6),
    ("Enrichment analysis", "Enrichment", "enrich", 5),
    ("Multi-sample integration", "Integration", "integ", 4),
    ("Cell-cell communication", "Cell signaling", "ccc", 4),
    ("Spatially variable genes", "Spatial genes", "svg", 3),
    ("Trajectory inference", "Trajectory", "traj", 3),
    ("Spatial registration", "Registration", "reg", 2),
    ("CNV analysis", "CNV analysis", "cnv", 2),
    ("RNA velocity", "RNA velocity", "velo", 2),
]
assert sum(n for *_, n in cats_spec) == 67 and len(cats_spec) == 13
assert ({full_lab.lower(): n for full_lab, _, _, n in cats_spec}
        == {lab.lower(): n for lab, n in zip(FIG1D_CATS["Analytical Category"], FIG1D_CATS["n_methods"])})

R0, R1 = CY0 + 52, CY1 - 14
PITCH = (R1 - R0) / (len(cats_spec) - 1)
TILE_X = PD[0] + 228
TILE_W, TILE_H, TILE_STEP = 15.5, 19.0, 19.6

for k, (_, short_lab, ic_key, n) in enumerate(cats_spec):
    yc = R0 + k * PITCH
    # Subtle zebra row guide for effortless eye tracking
    if k % 2 == 0:
        add(f'<rect x="{PD[0] - 4}" y="{yc - 16:.1f}" width="{PD[1] - PD[0] + 8}" height="32" rx="6" fill="#F8FAFC"/>')
    draw_cat_icon(ic_key, PD[0] + 12, yc)
    text(PD[0] + 32, yc + 6.5, short_lab, size=F_SMALL, weight="bold" if k < 4 else "normal", fill=INK)

    # Discrete unit blocks: 1 rounded tile = 1 integrated method
    for t_i in range(n):
        tx_ = TILE_X + t_i * TILE_STEP
        fill_c = COBALT if k < 4 else (SKY if k < 8 else COBALT_MID)
        add(f'<rect x="{tx_:.1f}" y="{yc - TILE_H / 2:.1f}" width="{TILE_W}" height="{TILE_H}" rx="3.5" fill="{fill_c}"/>')

    text(TILE_X + n * TILE_STEP + 6, yc + 6.5, str(n), size=F_SMALL, weight="bold", fill=INK)
add('</g>')

add("</svg>")
OUT.write_text("\n".join(parts) + "\n")
print("wrote", OUT)
subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(FIG_DIR / "figure1.pdf"), str(OUT)], check=True)
subprocess.run(["rsvg-convert", "-f", "png", "-d", "300", "-p", "300", "-o", str(FIG_DIR / "figure1.png"), str(OUT)],
               check=True)
print("wrote figure1.pdf, figure1.png")
