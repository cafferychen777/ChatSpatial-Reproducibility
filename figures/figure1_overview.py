"""Figure 1 (Direction A, Ink & Cobalt), visual Nature-style architectural schematic.

Writes paper/figures/figure1.svg and exports it to figure1.pdf and figure1.png with rsvg-convert:
  rsvg-convert -f pdf -o figure1.pdf figure1.svg
  rsvg-convert -f png -d 300 -p 300 -o figure1.png figure1.svg

Source data of panels b and d: source_data/Fig1b_configurations.csv, Fig1b_parameters.csv and
Fig1d_categories.csv, counted from data/expA/configurations_dlpfc170.csv.gz,
data/schema_constraints/constraint_surface_chatspatial.csv and Supplementary Table 2.

Craft & Iconography Specifications:
- Unified monoline stroke hierarchy, concentric corner radii (outer_rx = inner_rx + pad),
  seamless card header rendering (fill -> header -> divider -> outer stroke on top).
- Strict semantic color discipline: warm rust (#B4513A) reserved for unconstrained failure modes in Panel a;
  Panel c/d system & biological icons use a cohesive 3-tone Cobalt-Teal-Sky palette.
- Every <text> element is >= 5.15 pt at 180 mm print width (zero < 5.0 pt spans, zero overlaps).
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

# ---- Palette (figure_style.py, Direction A: Ink & Cobalt + disciplined accents) ----
COBALT, COBALT_DARK, COBALT_MID, COBALT_LIGHT = "#1F5A96", "#154270", "#5B87B5", "#C9DAEC"
ACCENT_FILL = "#EAF1F8"
LANE_COBALT_BG, LANE_COBALT_EDGE = "#F3F7FC", "#CFDFEF"
LANE_RUST_BG, LANE_RUST_EDGE = "#FDF6F4", "#E8C7BE"
TRACK_FILL = "#E6EDF5"
CARD_BG = "#F7FAFD"
RUST, RUST_FILL, RUST_EDGE = "#B4513A", "#FDF6F4", "#D89A8B"
TEAL, TEAL_LIGHT = "#2A8C82", "#D6EFEA"
SKY, SKY_LIGHT = "#4E8CA8", "#DCEBF2"
GOLD, GOLD_LIGHT = "#C2913A", "#F6E9CE"
NAVY = "#2E4A6B"
PLUM = "#8E4B76"
INK, INK_SOFT, SLATE = "#1A1A1A", "#4A525D", "#5A6675"
HAIRLINE, NEUTRAL_LIGHT = "#C8D0D8", "#E3E8EE"
EDGE = "#9BA6B2"
ICON = "#3A4654"

PAD_X, PAD_Y = 50, 44
W, H = 1800, 1176
VW, VH = W + 2 * PAD_X, H + 2 * PAD_Y
PT = VW / (180 / 25.4 * 72)        # SVG units per pt at 180 mm full print width (~3.724)
F_LET, F_TITLE, F_HEAD, F_BODY, F_SMALL, F_MICRO = (
    8.0 * PT, 7.0 * PT, 6.2 * PT, 5.75 * PT, 5.4 * PT, 5.16 * PT
)
SW_BOX, SW_CARD, SW_ACC, SW_ICON, SW_ARROW, SW_THIN = 1.4, 1.55, 1.95, 1.75, 1.85, 1.45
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
        add(f'<rect x="{x + 1.8:.1f}" y="{y + 2.6:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="#0F2942" fill-opacity="0.055" stroke="none"/>')
    da = f' stroke-dasharray="{dash}"' if dash else ""
    st_attr = 'stroke="none"' if (stroke == "none" or sw == 0) else f'stroke="{stroke}" stroke-width="{sw}"'
    add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
        f'{st_attr}{da}/>')


def card_with_header(x, y, w, h, hh, header_fill, stroke=COBALT_MID, body_fill="#FFFFFF",
                     div_stroke=COBALT_LIGHT, sw=SW_CARD, rx=9, shadow=True, dash=""):
    """Seamless rounded card: shadow -> body fill -> top header fill -> divider -> crisp outer stroke ON TOP."""
    if shadow:
        add(f'<rect x="{x + 1.8:.1f}" y="{y + 2.6:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="#0F2942" fill-opacity="0.055" stroke="none"/>')
    add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{body_fill}" stroke="none"/>')
    add(f'<path d="M{x:.1f} {y + hh:.1f}V{y + rx:.1f}Q{x:.1f} {y:.1f} {x + rx:.1f} {y:.1f}'
        f'H{x + w - rx:.1f}Q{x + w:.1f} {y:.1f} {x + w:.1f} {y + rx:.1f}V{y + hh:.1f}Z" '
        f'fill="{header_fill}" stroke="none"/>')
    add(f'<path d="M{x:.1f} {y + hh:.1f}H{x + w:.1f}" stroke="{div_stroke}" stroke-width="1.1"/>')
    da = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="none" '
        f'stroke="{stroke}" stroke-width="{sw}"{da}/>')


def pill(x, y, w, h, label, stroke=EDGE, fill="#FFFFFF", text_fill=INK, size=F_MICRO,
         mono=False, bold=False, sw=1.15, dot_color=None):
    rx = h / 2
    rect(x, y, w, h, stroke=stroke, fill=fill, sw=sw, rx=rx)
    if dot_color:
        circle(x + 10.0, y + h / 2, 3.3, stroke="none", fill=dot_color, sw=0)
        text(x + (w + 8) / 2, y + h / 2 + size * 0.34, label, size=size,
             weight="bold" if bold else "normal", fill=text_fill, anchor="middle", mono=mono)
    else:
        text(x + w / 2, y + h / 2 + size * 0.34, label, size=size,
             weight="bold" if bold else "normal", fill=text_fill, anchor="middle", mono=mono)


def path(d, stroke=ICON, sw=SW_ICON, fill="none", extra=""):
    add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" '
        f'stroke-linecap="round" stroke-linejoin="round"{extra}/>')


def arrow(d, color=SLATE, sw=SW_ARROW, both=False, dash=""):
    mk = {COBALT: "arrC", RUST: "arrR", TEAL: "arrT"}.get(color, "arrG")
    st = f' marker-start="url(#{mk})"' if both else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="butt" '
        f'stroke-linejoin="round" marker-end="url(#{mk})"{st}{da}/>')


def circle(cx, cy, r, stroke=ICON, fill="none", sw=SW_ICON):
    st_attr = 'stroke="none"' if (stroke == "none" or sw == 0) else f'stroke="{stroke}" stroke-width="{sw:.2f}"'
    add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" {st_attr}/>')


def g_open(tx, ty, s=1.0, gid=None):
    i = f' id="{gid}"' if gid else ""
    add(f'<g{i} transform="translate({tx:.1f} {ty:.1f}) scale({s})">')


def g_close():
    add("</g>")


def check_badge(cx, cy, r=8.2, fill=COBALT, halo=False):
    circle(cx, cy, r, stroke="#FFFFFF" if halo else "none", fill=fill, sw=1.9 if halo else 0)
    path(f"M{cx - 3.7:.1f} {cy + 0.2:.1f}l2.5 2.7 5.0-5.4", stroke="#FFFFFF", sw=1.7)


def x_badge(cx, cy, r=8.0, fill=RUST, halo=True):
    circle(cx, cy, r, stroke="#FFFFFF" if halo else "none", fill=fill, sw=1.9 if halo else 0)
    path(f"M{cx - 3.1:.1f} {cy - 3.1:.1f}l6.2 6.2M{cx + 3.1:.1f} {cy - 3.1:.1f}l-6.2 6.2",
         stroke="#FFFFFF", sw=1.65)


def warn_triangle(cx, cy, sz=10.5, c=RUST):
    h = sz * 1.52
    path(f"M{cx:.1f} {cy - h * 0.55:.1f} L{cx + sz * 0.88:.1f} {cy + h * 0.45:.1f} "
         f"L{cx - sz * 0.88:.1f} {cy + h * 0.45:.1f} Z", stroke=c, fill="#FFF5F2", sw=1.5)
    path(f"M{cx:.1f} {cy - h * 0.12:.1f}V{cy + h * 0.14:.1f}", stroke=c, sw=1.7)
    circle(cx, cy + h * 0.30, 1.05, stroke="none", fill=c, sw=0)


def panel_header(x, y, letter, title):
    text(x, y, letter, size=F_LET, weight="bold")
    text(x + 28, y, title, size=F_TITLE, weight="bold")


# =================================================================== Refined System Icons & Mini-Illustrations

def ic_user_avatar(cx, cy, r=15.0):
    """Apple SF-style circular user prompt avatar with balanced head/shoulder spacing."""
    circle(cx, cy, r, stroke=COBALT_LIGHT, fill=ACCENT_FILL, sw=1.35)
    circle(cx, cy - 3.6, 4.4, stroke=COBALT, fill="#FFFFFF", sw=1.55)
    path(f"M{cx - 8.8:.1f} {cy + 9.8:.1f}c1.4-5.2 4.6-7.6 8.8-7.6s7.4 2.4 8.8 7.6",
         stroke=COBALT, fill="#FFFFFF", sw=1.55)


def ic_schema_contract(cx, cy):
    """Crisp typed-contract badge '{:}' for Typed tool call header."""
    rect(cx - 13, cy - 11, 26, 22, stroke=COBALT_MID, fill="#FFFFFF", sw=1.25, rx=5)
    # Left curly brace '{'
    path(f"M{cx - 4.2:.1f} {cy - 6.2:.1f}c-2.2 0-2.6 1.2-2.6 2.8v1.4c0 1.2-.9 2.0-2.0 2.0"
         f" 1.1 0 2.0 .8 2.0 2.0v1.4c0 1.6 .4 2.8 2.6 2.8", stroke=COBALT, sw=1.45)
    # Right curly brace '}'
    path(f"M{cx + 4.2:.1f} {cy - 6.2:.1f}c2.2 0 2.6 1.2 2.6 2.8v1.4c0 1.2 .9 2.0 2.0 2.0"
         f"-1.1 0-2.0 .8-2.0 2.0v1.4c0 1.6-.4 2.8-2.6 2.8", stroke=COBALT, sw=1.45)
    # Colon ':' in middle
    circle(cx, cy - 2.3, 1.2, stroke="none", fill=TEAL, sw=0)
    circle(cx, cy + 2.5, 1.2, stroke="none", fill=TEAL, sw=0)


def ic_chip(cx, cy, c=ICON):
    """Compact LLM chip icon with trimmed pins for generous pill clearance."""
    rect(cx - 9.5, cy - 9.5, 19, 19, stroke=c, fill="#FFFFFF", sw=1.55, rx=3.5)
    for off in (-5.0, 0.0, 5.0):
        path(f"M{cx + off:.1f} {cy - 13.2:.1f}v3.7M{cx + off:.1f} {cy + 9.5:.1f}v3.7"
             f"M{cx - 13.2:.1f} {cy + off:.1f}h3.7M{cx + 9.5:.1f} {cy + off:.1f}h3.7",
             stroke=c, sw=1.4)
    path(f"M{cx:.1f} {cy - 5.0:.1f}c.5 3.1 1.4 4.0 4.6 5.0-3.2 1.0-4.1 1.9-4.6 5.0"
         f"-.5-3.1-1.4-4.0-4.6-5.0 3.2-1.0 4.1-1.9 4.6-5.0Z", stroke=c, fill=c, sw=0.5)


def ic_shield_keyhole(cx, cy, c=COBALT):
    """Clean shield with optical-centered solid keyhole (eliminating inner double-box clutter)."""
    path(f"M{cx:.1f} {cy - 13.5:.1f} L{cx + 11.5:.1f} {cy - 9.0:.1f} v8.8"
         f" c0 7.4-4.9 12.4-11.5 14.8-6.6-2.4-11.5-7.4-11.5-14.8 v-8.8 Z",
         stroke=c, fill=ACCENT_FILL, sw=1.65)
    circle(cx, cy - 2.2, 2.7, stroke="none", fill=c, sw=0)
    add(f'<polygon points="{cx - 1.5:.1f},{cy - 0.5:.1f} {cx + 1.5:.1f},{cy - 0.5:.1f} '
        f'{cx + 2.4:.1f},{cy + 5.6:.1f} {cx - 2.4:.1f},{cy + 5.6:.1f}" fill="{c}"/>')


def ic_precheck_list(cx, cy, c=COBALT):
    """Clean single-frame precondition checklist icon (eliminating 1.5 px double-frame ghost)."""
    rect(cx - 11.5, cy - 12.0, 23.0, 24.0, stroke=c, fill=ACCENT_FILL, sw=1.65, rx=4.5)
    for dy_ in (-4.5, 4.5):
        path(f"M{cx - 7.2:.1f} {cy + dy_:.1f}l2.0 2.1 3.8-4.2", stroke=c, sw=1.55)
        path(f"M{cx + 1.2:.1f} {cy + dy_:.1f}h6.2", stroke=c, sw=1.55)


def ic_iso_cube(cx, cy, r=20.5, top_c=ACCENT_FILL, left_c=COBALT_LIGHT, right_c="#FFFFFF",
                stroke=COBALT, dashed=False):
    """True 30-degree isometric software container cube with parallel-sloped container ribs."""
    dx = r * 0.866
    dy = r * 0.5
    da = ' stroke-dasharray="3.6,2.6"' if dashed else ""
    add(f'<polygon points="{cx:.1f},{cy - r:.1f} {cx + dx:.1f},{cy - dy:.1f} '
        f'{cx:.1f},{cy:.1f} {cx - dx:.1f},{cy - dy:.1f}" fill="{top_c}" stroke="{stroke}" '
        f'stroke-width="1.45"{da} stroke-linejoin="round"/>')
    add(f'<polygon points="{cx - dx:.1f},{cy - dy:.1f} {cx:.1f},{cy:.1f} '
        f'{cx:.1f},{cy + r:.1f} {cx - dx:.1f},{cy + dy:.1f}" fill="{left_c}" stroke="{stroke}" '
        f'stroke-width="1.45"{da} stroke-linejoin="round"/>')
    add(f'<polygon points="{cx:.1f},{cy:.1f} {cx + dx:.1f},{cy - dy:.1f} '
        f'{cx + dx:.1f},{cy + dy:.1f} {cx:.1f},{cy + r:.1f}" fill="{right_c}" stroke="{stroke}" '
        f'stroke-width="1.45"{da} stroke-linejoin="round"/>')
    if not dashed:
        # Exact parallel +30 deg isometric vertical ribs on right face!
        inset = 0.20 * r
        for t in (0.35, 0.68):
            rx_ = cx + dx * t
            y_top = (cy - dy * t) + inset
            y_bot = (cy + r - dy * t) - inset
            path(f"M{rx_:.1f} {y_top:.1f}V{y_bot:.1f}", stroke=COBALT_MID, sw=1.25)


def ic_annotated_matrix(cx, cy, accent=COBALT, soft_fill=ACCENT_FILL):
    """Crisp 3-block orthogonal AnnData / Seurat silhouette (obs + var + X, zero outer wrapper clutter)."""
    x0, y0 = cx - 13.0, cy - 13.0
    # Top var bar
    rect(x0 + 7.5, y0, 18.5, 4.8, stroke=accent, fill=accent, sw=0.8, rx=1.6)
    # Left obs bar
    rect(x0, y0 + 7.5, 4.8, 18.5, stroke=accent, fill=accent, sw=0.8, rx=1.6)
    # Main X matrix block separated by clean 2.7 px white gutter
    rect(x0 + 7.5, y0 + 7.5, 18.5, 18.5, stroke=accent, fill=soft_fill, sw=1.45, rx=2.6)


def ic_stacked_layers(cx, cy, w=68, h=20):
    """Three stacked isometric matrix planes (counts / log1p / resid.)."""
    specs = [(11, GOLD_LIGHT, GOLD), (0, TEAL_LIGHT, TEAL), (-11, ACCENT_FILL, COBALT)]
    hw, hh = w / 2, h / 2
    for off, fl, ed in specs:
        yy = cy + off
        add(f'<polygon points="{cx:.1f},{yy - hh:.1f} {cx + hw:.1f},{yy:.1f} '
            f'{cx:.1f},{yy + hh:.1f} {cx - hw:.1f},{yy:.1f}" fill="{fl}" stroke="{ed}" '
            f'stroke-width="1.4" stroke-linejoin="round"/>')


def draw_hex_slice(cx: float, cy: float, pitch: float, mode: str, frame: bool = False) -> None:
    """Realistic hexagonal-grid spatial transcriptomics tissue slice."""
    if frame:
        fw, fh = pitch * 10.2, pitch * 8.0
        rect(cx - fw / 2, cy - fh / 2, fw, fh, stroke=COBALT_LIGHT, fill="#FBFDFF", sw=1.35, rx=5)
        for fx in (cx - fw / 2 + 5.8, cx + fw / 2 - 5.8):
            for fy in (cy - fh / 2 + 5.8, cy + fh / 2 - 5.8):
                circle(fx, fy, 2.6, stroke=EDGE, fill="#FFFFFF", sw=1.3)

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
    """Fragile free-form script window with wavy syntax error underline (no duplicate corner triangle)."""
    rect(x, y, w, h, stroke=RUST_EDGE, fill="#FFFDFC", sw=1.25, rx=6)
    for k, dc in enumerate(("#E08B7E", "#E6C07B", "#C5CCD3")):
        circle(x + 10 + k * 8, y + 8.5, 2.2, stroke="none", fill=dc, sw=0)
    add(f'<path d="M{x} {y + 16}H{x + w}" stroke="#F1DCD6" stroke-width="1.0"/>')
    ly0 = y + 24
    add(f'<rect x="{x + 12}" y="{ly0}" width="38" height="5" rx="2.5" fill="{RUST}"/>')
    add(f'<rect x="{x + 56}" y="{ly0}" width="84" height="5" rx="2.5" fill="#9AA5B1"/>')
    add(f'<rect x="{x + 12}" y="{ly0 + 12}" width="64" height="5" rx="2.5" fill="#64748B"/>')
    add(f'<rect x="{x + 82}" y="{ly0 + 12}" width="112" height="5" rx="2.5" fill="#CBD5E1"/>')
    add(f'<rect x="{x + 24}" y="{ly0 + 24}" width="52" height="5" rx="2.5" fill="#94A3B8"/>')
    add(f'<rect x="{x + 82}" y="{ly0 + 24}" width="96" height="5" rx="2.5" fill="#E8A598"/>')
    wy = ly0 + 33
    path(f"M{x + 82} {wy} l4 -2.5 4 2.5 4 -2.5 4 2.5 4 -2.5 4 2.5 4 -2.5 4 2.5 4 -2.5 4 2.5 "
         f"4 -2.5 4 2.5 4 -2.5 4 2.5 4 -2.5 4 2.5 4 -2.5 4 2.5 4 -2.5 4 2.5 4 -2.5 4 2.5",
         stroke=RUST, sw=1.4)
    add(f'<rect x="{x + 24}" y="{ly0 + 39}" width="72" height="5" rx="2.5" fill="#CBD5E1"/>')


def draw_unguarded_gate_graphic(x: float, y: float, w: float, h: float) -> None:
    """Open dashed archway with unlocked padlock suspended ABOVE so a single continuous arrow passes unimpeded."""
    gx = x + w * 0.46
    # Dashed open gate frame
    rect(gx - 26, y + 4, 52, h - 6, stroke=RUST_EDGE, fill="#FFF9F7", sw=1.4, rx=7, dash="4,3")
    # Unlocked padlock suspended in upper half of gate (y + 11..y + 34)
    lx, ly = gx - 8, y + 20
    rect(lx, ly, 15, 11.5, stroke=RUST, fill="#FFFFFF", sw=1.45, rx=2.2)
    path(f"M{lx + 3.2:.1f} {ly:.1f}v-5.2a4.5 4.5 0 0 1 9.0 0", stroke=RUST, sw=1.5)
    circle(lx + 7.5, ly + 5.8, 1.3, stroke="none", fill=RUST, sw=0)
    # Single continuous unbroken dashed arrow shooting unimpeded below the open padlock!
    ay = y + h - 18
    arrow(f"M{x + 8:.1f} {ay:.1f}H{x + w - 26:.1f}", color=RUST, sw=1.75, dash="5,3")
    warn_triangle(x + w - 11, ay, sz=9.5, c=RUST)


def draw_scale_clash_graphic(x: float, y: float, w: float, h: float) -> None:
    """Wrong matrix scale colliding with downstream count model + haloed corner X badge."""
    cy = y + h / 2 + 2
    mx, my = x + 6, cy - 18
    rect(mx, my, 36, 36, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.25, rx=4)
    cell_cols = [COBALT_MID, "#FFFFFF", RUST, "#FFFFFF", COBALT, RUST_EDGE, RUST, "#FFFFFF", COBALT_MID]
    for idx, cc in enumerate(cell_cols):
        rr, cl = divmod(idx, 3)
        add(f'<rect x="{mx + 3.5 + cl * 10:.1f}" y="{my + 3.5 + rr * 10:.1f}" width="8" height="8" rx="1.5" fill="{cc}"/>')
    arrow(f"M{mx + 43:.1f} {cy:.1f}H{mx + 75:.1f}", color=RUST, sw=1.7)
    bx, by = mx + 81, cy - 18
    rect(bx, by, 42, 36, stroke=RUST_EDGE, fill="#FFF8F6", sw=1.25, rx=4)
    for bi, bh_ in enumerate((13, 23, 9, 18)):
        add(f'<rect x="{bx + 5.5 + bi * 8.2:.1f}" y="{by + 30 - bh_:.1f}" width="5.8" height="{bh_}" rx="1" fill="#CFA399"/>')
    x_badge(bx + 41, by + 4, r=7.5, fill=RUST, halo=True)


def draw_run_log_card(x: float, y: float, w: float, h: float) -> None:
    """Structured JSON run-log card with curly braces, key-value indent bars, and corner-straddling check halo."""
    card_with_header(x, y, w, h, 16, ACCENT_FILL, stroke=COBALT, div_stroke=COBALT_LIGHT, sw=1.45, rx=6, shadow=False)
    # Subtle JSON '{' and '}' strokes + indented key:value token bars
    path(f"M{x + 10:.1f} {y + 23:.1f}c-2 0-2.5 1-2.5 2.5v18c0 1.5-.8 2.2-1.8 2.2 1 0 1.8 .7 1.8 2.2v18c0 1.5 .5 2.5 2.5 2.5",
         stroke=COBALT_MID, sw=1.25)
    for k, (kw, vw, vc) in enumerate(((19, 36, COBALT), (23, 28, TEAL), (17, 32, SKY), (21, 24, NAVY))):
        ry = y + 25 + k * 12.2
        add(f'<rect x="{x + 15}" y="{ry:.1f}" width="{kw}" height="4.8" rx="2.4" fill="#94A3B8"/>')
        circle(x + 17.5 + kw, ry + 2.4, 1.1, stroke="none", fill=SLATE, sw=0)
        add(f'<rect x="{x + 21 + kw}" y="{ry:.1f}" width="{vw}" height="4.8" rx="2.4" fill="{vc}" fill-opacity="0.82"/>')
    # Corner-straddling verified badge with crisp white knockout halo!
    check_badge(x + w - 3, y + h - 3, r=8.2, fill=COBALT, halo=True)


# ---- Scale-routing mini-illustrations for Panel c ----
def draw_scale_counts_graphic(x: float, y: float, w: float, h: float) -> None:
    """Balanced 3x3 near-square discrete integer count matrix with 1/2/3 count dots."""
    side = min(w - 28, h - 8)
    gx0 = x + (w - side * 1.18) / 2
    gy0 = y + (h - side) / 2 + 1
    cw_ = (side * 1.18) / 3
    ch_ = side / 3
    shades = [
        "#FFFFFF", COBALT_LIGHT, COBALT,
        COBALT_MID, "#FFFFFF", "#DCE8F5",
        "#FFFFFF", COBALT, COBALT_LIGHT,
    ]
    dots_map = {1: 1, 2: 3, 3: 2, 5: 1, 7: 3, 8: 1}
    for idx, sh in enumerate(shades):
        r_, c_ = divmod(idx, 3)
        cx_ = gx0 + c_ * cw_
        cy_ = gy0 + r_ * ch_
        rect(cx_, cy_, cw_ - 3.2, ch_ - 3.2, stroke=COBALT_LIGHT, fill=sh, sw=0.95, rx=3)
        n_dots = dots_map.get(idx, 0)
        mcx, mcy = cx_ + (cw_ - 3.2) / 2, cy_ + (ch_ - 3.2) / 2
        fc = "#FFFFFF" if sh == COBALT else COBALT_DARK
        if n_dots == 1:
            circle(mcx, mcy, 1.9, stroke="none", fill=fc, sw=0)
        elif n_dots == 2:
            circle(mcx - 3.4, mcy, 1.8, stroke="none", fill=fc, sw=0)
            circle(mcx + 3.4, mcy, 1.8, stroke="none", fill=fc, sw=0)
        elif n_dots == 3:
            circle(mcx - 3.6, mcy + 2.2, 1.7, stroke="none", fill=fc, sw=0)
            circle(mcx + 3.6, mcy + 2.2, 1.7, stroke="none", fill=fc, sw=0)
            circle(mcx, mcy - 2.4, 1.7, stroke="none", fill=fc, sw=0)


def draw_scale_log1p_graphic(x: float, y: float, w: float, h: float) -> None:
    """Smooth non-negative right-skewed log1p density curve + separated gradient bar."""
    bx0, bx1 = x + 12, x + w - 12
    by1 = y + h - 15
    d_fill = (f"M{bx0:.1f} {by1:.1f} "
              f"C{bx0 + 10:.1f} {by1 - 39:.1f}, {bx0 + 34:.1f} {by1 - 43:.1f}, {bx0 + 58:.1f} {by1 - 23:.1f} "
              f"C{bx0 + 82:.1f} {by1 - 7:.1f}, {bx1 - 18:.1f} {by1 - 2:.1f}, {bx1:.1f} {by1:.1f} Z")
    add(f'<path d="{d_fill}" fill="{TEAL_LIGHT}" stroke="none"/>')
    d_line = (f"M{bx0:.1f} {by1:.1f} "
              f"C{bx0 + 10:.1f} {by1 - 39:.1f}, {bx0 + 34:.1f} {by1 - 43:.1f}, {bx0 + 58:.1f} {by1 - 23:.1f} "
              f"C{bx0 + 82:.1f} {by1 - 7:.1f}, {bx1 - 18:.1f} {by1 - 2:.1f}, {bx1:.1f} {by1:.1f}")
    path(d_line, stroke=TEAL, sw=1.95)
    path(f"M{bx0:.1f} {by1 - 39:.1f}V{by1:.1f}H{bx1:.1f}", stroke=SLATE, sw=1.2)
    # '+' polarity glyph inside curve lobe aligned with resid. polarity glyphs
    path(f"M{bx0 + 28:.1f} {by1 - 13:.1f}h6.6M{bx0 + 31.3:.1f} {by1 - 16.3:.1f}v6.6", stroke=TEAL, sw=1.55)
    for s_i in range(6):
        op = 0.16 + s_i * 0.16
        sw_ = (bx1 - bx0) / 6
        add(f'<rect x="{bx0 + s_i * sw_:.1f}" y="{by1 + 5:.1f}" width="{sw_ - 1.2:.1f}" height="5" rx="1" '
            f'fill="{TEAL}" fill-opacity="{op:.2f}"/>')


def draw_scale_resid_graphic(x: float, y: float, w: float, h: float) -> None:
    """Zero-centered diverging Pearson residual distribution."""
    bx0, bx1 = x + 12, x + w - 12
    bxm = (bx0 + bx1) / 2
    by1 = y + h - 15
    d_left = (f"M{bx0:.1f} {by1:.1f} "
              f"C{bx0 + 22:.1f} {by1 - 2:.1f}, {bxm - 22:.1f} {by1 - 39:.1f}, {bxm:.1f} {by1 - 39:.1f} "
              f"V{by1:.1f} Z")
    add(f'<path d="{d_left}" fill="{ACCENT_FILL}" stroke="none"/>')
    d_right = (f"M{bxm:.1f} {by1 - 39:.1f} "
               f"C{bxm + 22:.1f} {by1 - 39:.1f}, {bx1 - 22:.1f} {by1 - 2:.1f}, {bx1:.1f} {by1:.1f} "
               f"H{bxm:.1f} Z")
    add(f'<path d="{d_right}" fill="#FBE9E4" stroke="none"/>')
    path(f"M{bx0:.1f} {by1:.1f} C{bx0 + 22:.1f} {by1 - 2:.1f}, {bxm - 22:.1f} {by1 - 39:.1f}, {bxm:.1f} {by1 - 39:.1f}",
         stroke=COBALT, sw=1.9)
    path(f"M{bxm:.1f} {by1 - 39:.1f} C{bxm + 22:.1f} {by1 - 39:.1f}, {bx1 - 22:.1f} {by1 - 2:.1f}, {bx1:.1f} {by1:.1f}",
         stroke=RUST, sw=1.9)
    path(f"M{bxm:.1f} {by1 - 42:.1f}V{by1:.1f}", stroke=SLATE, sw=1.2, extra=' stroke-dasharray="2.5,2.5"')
    path(f"M{bx0:.1f} {by1:.1f}H{bx1:.1f}", stroke=SLATE, sw=1.2)
    path(f"M{bxm - 23:.1f} {by1 - 13:.1f}h6.6", stroke=COBALT, sw=1.55)
    path(f"M{bxm + 16.4:.1f} {by1 - 13:.1f}h6.6M{bxm + 19.7:.1f} {by1 - 16.3:.1f}v6.6", stroke=RUST, sw=1.55)
    div_cols = [COBALT, COBALT_MID, COBALT_LIGHT, "#F3D3CA", "#DF9785", RUST]
    sw_ = (bx1 - bx0) / 6
    for s_i, dc in enumerate(div_cols):
        add(f'<rect x="{bx0 + s_i * sw_:.1f}" y="{by1 + 5:.1f}" width="{sw_ - 1.2:.1f}" height="5" rx="1" fill="{dc}"/>')


# ---- 13 Master-Crafted Spatial-Biology Category Icons (Cohesive 3-Tone Cobalt-Teal-Sky System) ----
def draw_cat_icon(kind: str, cx: float, cy: float, idx: int) -> None:
    """22x22 rounded icon tile with balanced optical weight (~1.3 pt strokes, 20-32% tint fill, zero error red)."""
    rect(cx - 11.0, cy - 11.0, 22.0, 22.0, stroke=COBALT_LIGHT, fill="#FFFFFF", sw=1.05, rx=5.0)
    if kind == "stats":
        # Spatial neighborhood distance-decay rings + local hotspot cluster
        circle(cx - 0.8, cy + 0.8, 7.6, stroke=COBALT_LIGHT, fill="none", sw=1.15)
        circle(cx - 0.8, cy + 0.8, 4.6, stroke=SKY, fill=ACCENT_FILL, sw=1.2)
        circle(cx - 0.8, cy + 0.8, 2.2, stroke="none", fill=COBALT, sw=0)
        circle(cx + 4.4, cy - 3.8, 1.6, stroke="none", fill=TEAL, sw=0)
        circle(cx + 5.8, cy + 0.4, 1.5, stroke="none", fill=TEAL, sw=0)
    elif kind == "deconv":
        # 3-sector Donut chart with crisp white radial cuts & center hole (light, balanced optical weight!)
        r = 7.6
        add(f'<path d="M{cx:.1f} {cy:.1f}V{cy - r:.1f}A{r} {r} 0 0 1 {cx + r * 0.866:.1f} {cy + r * 0.5:.1f}Z" fill="{COBALT}"/>')
        add(f'<path d="M{cx:.1f} {cy:.1f}L{cx + r * 0.866:.1f} {cy + r * 0.5:.1f}A{r} {r} 0 0 1 {cx - r * 0.866:.1f} {cy + r * 0.5:.1f}Z" fill="{TEAL}"/>')
        add(f'<path d="M{cx:.1f} {cy:.1f}L{cx - r * 0.866:.1f} {cy + r * 0.5:.1f}A{r} {r} 0 0 1 {cx:.1f} {cy - r:.1f}Z" fill="#7FB0D4"/>')
        path(f"M{cx:.1f} {cy:.1f}V{cy - r - 0.5:.1f}"
             f"M{cx:.1f} {cy:.1f}L{cx + r * 0.92:.1f} {cy + r * 0.53:.1f}"
             f"M{cx:.1f} {cy:.1f}L{cx - r * 0.92:.1f} {cy + r * 0.53:.1f}", stroke="#FFFFFF", sw=1.45)
        circle(cx, cy, 3.3, stroke="none", fill="#FFFFFF", sw=0)
    elif kind == "annot":
        # Nucleated cell + identity classification tag badge at top-right
        circle(cx - 2.2, cy + 2.0, 5.4, stroke=COBALT, fill=ACCENT_FILL, sw=1.35)
        circle(cx - 2.2, cy + 2.0, 2.0, stroke="none", fill=COBALT, sw=0)
        rect(cx + 0.8, cy - 7.6, 7.6, 5.4, stroke=TEAL, fill="#FFFFFF", sw=1.25, rx=1.6)
        path(f"M{cx + 2.8:.1f} {cy - 4.9:.1f}h3.6", stroke=TEAL, sw=1.3)
    elif kind == "domains":
        # Clipped rounded tissue square divided into 3 contiguous curved cortical bands (zero Wi-Fi look!)
        cid = f"clip_dom_{idx}"
        add(f'<defs><clipPath id="{cid}"><rect x="{cx - 7.4:.1f}" y="{cy - 7.4:.1f}" '
            f'width="14.8" height="14.8" rx="3.2"/></clipPath></defs>')
        add(f'<g clip-path="url(#{cid})">')
        add(f'<rect x="{cx - 8:.1f}" y="{cy - 8:.1f}" width="16" height="16" fill="#8AB8D8"/>')
        add(f'<path d="M{cx - 9:.1f} {cy - 2.0:.1f}Q{cx:.1f} {cy - 4.6:.1f} {cx + 9:.1f} {cy - 1.2:.1f}'
            f'V{cy + 9:.1f}H{cx - 9:.1f}Z" fill="{TEAL}"/>')
        add(f'<path d="M{cx - 9:.1f} {cy + 3.4:.1f}Q{cx:.1f} {cy + 0.8:.1f} {cx + 9:.1f} {cy + 4.2:.1f}'
            f'V{cy + 9:.1f}H{cx - 9:.1f}Z" fill="{COBALT}"/>')
        path(f"M{cx - 9:.1f} {cy - 2.0:.1f}Q{cx:.1f} {cy - 4.6:.1f} {cx + 9:.1f} {cy - 1.2:.1f}",
             stroke="#FFFFFF", sw=1.35)
        path(f"M{cx - 9:.1f} {cy + 3.4:.1f}Q{cx:.1f} {cy + 0.8:.1f} {cx + 9:.1f} {cy + 4.2:.1f}",
             stroke="#FFFFFF", sw=1.35)
        add('</g>')
        rect(cx - 7.4, cy - 7.4, 14.8, 14.8, stroke=COBALT, fill="none", sw=1.15, rx=3.2)
    elif kind == "deg":
        # Balanced 4-bar up/down diverging differential expression profile
        add(f'<rect x="{cx - 6.8:.1f}" y="{cy - 6.8:.1f}" width="2.8" height="6.8" rx="0.9" fill="{COBALT}"/>')
        add(f'<rect x="{cx - 3.0:.1f}" y="{cy - 4.2:.1f}" width="2.8" height="4.2" rx="0.9" fill="#6E9EC2"/>')
        add(f'<rect x="{cx + 0.8:.1f}" y="{cy:.1f}" width="2.8" height="4.0" rx="0.9" fill="#67B5AC"/>')
        add(f'<rect x="{cx + 4.6:.1f}" y="{cy:.1f}" width="2.8" height="6.6" rx="0.9" fill="{TEAL}"/>')
        path(f"M{cx - 7.8:.1f} {cy:.1f}H{cx + 8.0:.1f}", stroke=SLATE, sw=1.15)
    elif kind == "enrich":
        # Classic GSEA running-sum enrichment peak + bottom gene-hit barcode ticks
        by = cy + 3.0
        d_gsea = f"M{cx - 7.4:.1f} {by:.1f} L{cx - 2.4:.1f} {cy - 6.6:.1f} Q{cx + 2.4:.1f} {cy - 1.6:.1f} {cx + 7.4:.1f} {by:.1f}"
        add(f'<path d="{d_gsea} Z" fill="{ACCENT_FILL}" stroke="none"/>')
        path(d_gsea, stroke=COBALT, sw=1.5)
        path(f"M{cx - 7.6:.1f} {by:.1f}H{cx + 7.6:.1f}", stroke=SLATE, sw=1.05)
        for bx_ in (-5.6, -3.6, -1.8, 0.6, 4.2):
            path(f"M{cx + bx_:.1f} {by + 2.0:.1f}v2.8", stroke=TEAL, sw=1.25)
    elif kind == "integ":
        # Venn-merge overlapping circles with solid Cobalt lens intersection
        r = 5.2
        dx = 2.6
        circle(cx - dx, cy, r, stroke=COBALT, fill=ACCENT_FILL, sw=1.3)
        circle(cx + dx, cy, r, stroke=TEAL, fill=TEAL_LIGHT, sw=1.3)
        # Exact lens intersection between (cx-dx, cy) and (cx+dx, cy)
        ly = math.sqrt(r * r - dx * dx)
        add(f'<path d="M{cx:.1f} {cy - ly:.1f}A{r} {r} 0 0 1 {cx:.1f} {cy + ly:.1f}'
            f'A{r} {r} 0 0 1 {cx:.1f} {cy - ly:.1f}Z" fill="{COBALT}"/>')
    elif kind == "ccc":
        # Ligand sphere on left + LEFT-OPENING receptor binding cup (•  ⊃—) + right transmembrane stem!
        circle(cx - 5.8, cy, 2.3, stroke="none", fill=TEAL, sw=0)
        # Arc from (cx - 1.6, cy - 4.8) to (cx - 1.6, cy + 4.8) sweeping CLOCKWISE through right apex (cx + 3.2, cy)!
        path(f"M{cx - 1.6:.1f} {cy - 4.8:.1f}A4.8 4.8 0 0 1 {cx - 1.6:.1f} {cy + 4.8:.1f}",
             stroke=COBALT, sw=1.85)
        path(f"M{cx + 3.2:.1f} {cy:.1f}H{cx + 7.6:.1f}", stroke=COBALT, sw=1.65)
    elif kind == "svg":
        # Full 3x3 spatial expression hotspot gradient grid
        cols_3x3 = [
            "#CFE0F0", "#6B9EC6", COBALT,
            "#CFE0F0", "#6B9EC6", COBALT,
            "#CFE0F0", "#CFE0F0", "#6B9EC6",
        ]
        for s_i, fc in enumerate(cols_3x3):
            rr, cc = divmod(s_i, 3)
            circle(cx - 5.2 + cc * 5.2, cy - 5.2 + rr * 5.2, 1.85, stroke="none", fill=fc, sw=0)
    elif kind == "traj":
        # Smooth cubic Bezier developmental bifurcation
        path(f"M{cx - 6.6:.1f} {cy:.1f}H{cx - 2.0:.1f}"
             f"C{cx + 0.8:.1f} {cy:.1f}, {cx + 1.8:.1f} {cy - 5.2:.1f}, {cx + 5.8:.1f} {cy - 5.2:.1f}",
             stroke=COBALT, sw=1.55)
        path(f"M{cx - 2.0:.1f} {cy:.1f}"
             f"C{cx + 0.8:.1f} {cy:.1f}, {cx + 1.8:.1f} {cy + 5.2:.1f}, {cx + 5.8:.1f} {cy + 5.2:.1f}",
             stroke=TEAL, sw=1.55)
        circle(cx - 6.6, cy, 2.0, stroke="none", fill=SKY, sw=0)
        circle(cx + 5.8, cy - 5.2, 2.1, stroke="none", fill=COBALT, sw=0)
        circle(cx + 5.8, cy + 5.2, 2.1, stroke="none", fill=TEAL, sw=0)
    elif kind == "reg":
        # Occluded stacked isometric slices + outer vertical alignment guides (zero center tangle!)
        # Lower slice
        add(f'<polygon points="{cx:.1f},{cy - 0.5:.1f} {cx + 7.2:.1f},{cy + 3.3:.1f} '
            f'{cx:.1f},{cy + 7.1:.1f} {cx - 7.2:.1f},{cy + 3.3:.1f}" '
            f'fill="{TEAL_LIGHT}" stroke="{TEAL}" stroke-width="1.3" stroke-linejoin="round"/>')
        # Opaque upper slice occluding rear half of lower slice
        add(f'<polygon points="{cx:.1f},{cy - 7.1:.1f} {cx + 7.2:.1f},{cy - 3.3:.1f} '
            f'{cx:.1f},{cy + 0.5:.1f} {cx - 7.2:.1f},{cy - 3.3:.1f}" '
            f'fill="#EAF2FA" stroke="{COBALT}" stroke-width="1.35" stroke-linejoin="round"/>')
        # Outer left & right alignment pins
        path(f"M{cx - 7.2:.1f} {cy - 3.3:.1f}V{cy + 3.3:.1f}"
             f"M{cx + 7.2:.1f} {cy - 3.3:.1f}V{cy + 3.3:.1f}",
             stroke=COBALT_MID, sw=1.15, extra=' stroke-dasharray="1.8,1.8"')
    elif kind == "cnv":
        # Constricted-centromere chromosome karyotype silhouette (p-arm + pinched waist + q-arm)
        cid = f"clip_cnv_{idx}"
        chr_d = (f"M{cx - 3.6:.1f} {cy - 5.2:.1f}A3.6 3.0 0 0 1 {cx + 3.6:.1f} {cy - 5.2:.1f}"
                 f"V{cy - 2.4:.1f}L{cx + 1.6:.1f} {cy - 0.8:.1f}L{cx + 3.6:.1f} {cy + 0.8:.1f}"
                 f"V{cy + 5.4:.1f}A3.6 3.0 0 0 1 {cx - 3.6:.1f} {cy + 5.4:.1f}"
                 f"V{cy + 0.8:.1f}L{cx - 1.6:.1f} {cy - 0.8:.1f}L{cx - 3.6:.1f} {cy - 2.4:.1f}Z")
        add(f'<defs><clipPath id="{cid}"><path d="{chr_d}"/></clipPath></defs>')
        add(f'<path d="{chr_d}" fill="#FFFFFF"/>')
        add(f'<g clip-path="url(#{cid})">')
        add(f'<rect x="{cx - 4.5:.1f}" y="{cy - 5.6:.1f}" width="9" height="2.4" fill="#8AB8D8"/>')
        add(f'<rect x="{cx - 4.5:.1f}" y="{cy + 1.6:.1f}" width="9" height="2.3" fill="{COBALT}"/>')
        add(f'<rect x="{cx - 4.5:.1f}" y="{cy + 5.0:.1f}" width="9" height="2.2" fill="{TEAL}"/>')
        add('</g>')
        path(chr_d, stroke=COBALT, sw=1.35)
    elif kind == "velo":
        # 3 staggered parallel curved scVelo vector-field arrows
        streams = [
            (cx - 6.6, cy + 5.6, cx - 1.0, cy + 1.8, SKY),
            (cx - 5.0, cy - 0.2, cx + 1.8, cy - 5.2, COBALT),
            (cx + 0.2, cy + 6.0, cx + 6.6, cy + 0.4, TEAL),
        ]
        for x1, y1, x2, y2, sc in streams:
            mx_ = (x1 + x2) / 2 - 0.8
            my_ = (y1 + y2) / 2 - 1.2
            path(f"M{x1:.1f} {y1:.1f}Q{mx_:.1f} {my_:.1f} {x2:.1f} {y2:.1f}", stroke=sc, sw=1.45)
            path(f"M{x2 - 3.2:.1f} {y2 + 0.2:.1f}L{x2:.1f} {y2:.1f}L{x2 - 0.5:.1f} {y2 + 3.1:.1f}",
                 stroke=sc, sw=1.35)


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
for mid_, colr in (("arrG", SLATE), ("arrC", COBALT), ("arrR", RUST), ("arrT", TEAL)):
    add(f'<marker id="{mid_}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9.0" markerHeight="9.0" '
        f'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0 1.2 10 5 0 8.8Z" fill="{colr}"/></marker>')
add('</defs>')
add(f'<rect x="{-PAD_X}" y="{-PAD_Y}" width="{VW}" height="{VH}" fill="#FFFFFF"/>')


def mid(c):
    return (c[0] + c[1]) / 2


# =================================================================== PANEL A (y = 0..490)
add('<g id="panel_a">')
panel_header(0, 22, "a", "From request to reproducible result")

# Strict 5-column 1-to-1 stage alignment across Upper and Lower lanes
C0 = (0, 204)         # Shared input (prompt + Visium tissue capture slide)
U1 = (264, 566)       # Col 1: Interface (w = 302 — generous room for identify_spatial_domains!)
U2 = (602, 878)       # Col 2: Gate (w = 276)
L3 = (936, 1204)      # Col 3: Runtime (58 px gap after U2 for 'pass'!)
L4 = (1240, 1530)     # Col 4: Output (w = 290)
L5 = (1566, 1800)     # Col 5: Replay (w = 234)

UT, UH = 66, 114      # Upper lane (y = 66..180), center A1 = 123
A1 = UT + UH / 2
BT, BH = 224, 170     # Lower lane (y = 224..394), center A2 = 309
A2 = BT + BH / 2

# Concentric lane backdrops: equal 13 px padding on all 4 sides, rx = card_rx (9) + 11 = 20!
LPAD = 13
rect(U1[0] - LPAD, UT - LPAD, L5[1] - U1[0] + 2 * LPAD, UH + 2 * LPAD,
     stroke=LANE_RUST_EDGE, fill=LANE_RUST_BG, sw=1.15, rx=20)
text(U1[0] - 2, UT - 19, "Unconstrained code generation", size=F_MICRO, weight="bold", fill=RUST)

rect(U1[0] - LPAD, BT - LPAD, L5[1] - U1[0] + 2 * LPAD, BH + 2 * LPAD,
     stroke=LANE_COBALT_EDGE, fill=LANE_COBALT_BG, sw=1.15, rx=20)
text(U1[0] - 2, BT - 19, "ChatSpatial schema-enforced execution", size=F_MICRO, weight="bold", fill=COBALT)

# ---- C0: Shared Input Card (centered on midpoint between A1=123 and A2=309 -> y_mid=216!)
C0_MID_Y = (A1 + A2) / 2
C0_H = 262
C0_Y = C0_MID_Y - C0_H / 2
rect(C0[0], C0_Y, C0[1] - C0[0], C0_H, stroke=EDGE, fill="#FFFFFF", sw=SW_BOX, rx=10, shadow=True)
ic_user_avatar(C0[0] + 28, C0_Y + 34, r=14.5)
lines(C0[0] + 50, C0_Y + 30, ["“Identify spatial", "domains”"], size=F_SMALL, weight="bold", lh=21.5, fill=INK)
add(f'<path d="M{C0[0] + 14} {C0_Y + 66}H{C0[1] - 14}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.1"/>')
draw_hex_slice(mid(C0), C0_Y + 146, pitch=7.4, mode="input", frame=True)
text(mid(C0), C0_Y + 240, "Input tissue", size=F_SMALL, weight="bold", fill=COBALT, anchor="middle")

# Symmetrical slate T-fork from C0 cleanly co-linear with A1 and A2!
FX = 226
path(f"M{C0[1]} {C0_MID_Y}H{FX}", stroke=SLATE, sw=SW_ARROW)
circle(FX, C0_MID_Y, 3.2, stroke="#FFFFFF", fill=SLATE, sw=1.0)
arrow(f"M{FX} {C0_MID_Y - 3}V{A1 + 12}Q{FX} {A1} {FX + 12} {A1}H{U1[0] - 2}", color=RUST, sw=SW_THIN)
arrow(f"M{FX} {C0_MID_Y + 3}V{A2 - 12}Q{FX} {A2} {FX + 12} {A2}H{U1[0] - 2}", color=COBALT, sw=SW_ARROW)

# ---- UPPER LANE: 5-Stage Visual Failure Contrast ----
# Col 1 (U1): Free-form script
rect(U1[0], UT, U1[1] - U1[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.35, rx=9)
text(mid(U1), UT + 22, "Free-form script", size=F_SMALL, weight="bold", fill=RUST, anchor="middle")
draw_freeform_script_graphic(U1[0] + 18, UT + 30, U1[1] - U1[0] - 36, 74)
arrow(f"M{U1[1]} {A1}H{U2[0] - 2}", color=RUST, sw=SW_THIN)

# Col 2 (U2): No runtime gate (open padlock above unimpeded arrow)
rect(U2[0], UT, U2[1] - U2[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.35, rx=9)
text(mid(U2), UT + 22, "No runtime gate", size=F_SMALL, weight="bold", fill=RUST, anchor="middle")
draw_unguarded_gate_graphic(U2[0] + 20, UT + 30, U2[1] - U2[0] - 40, 74)
arrow(f"M{U2[1]} {A1}H{L3[0] - 2}", color=RUST, sw=SW_THIN)

# Col 3 (L3): Silent scale bugs
rect(L3[0], UT, L3[1] - L3[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.35, rx=9)
text(mid(L3), UT + 22, "Silent scale bugs", size=F_SMALL, weight="bold", fill=RUST, anchor="middle")
draw_scale_clash_graphic(L3[0] + 66, UT + 30, L3[1] - L3[0] - 104, 74)
arrow(f"M{L3[1]} {A1}H{L4[0] - 2}", color=RUST, sw=SW_THIN)

# Col 4 (L4): Variable partitions + missing log
rect(L4[0], UT, L4[1] - L4[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.35, rx=9)
text(mid(L4), UT + 22, "Variable · unlogged", size=F_SMALL, weight="bold", fill=RUST, anchor="middle")
draw_hex_slice(L4[0] + 54, UT + 69, pitch=5.2, mode="var0")
text(L4[0] + 101, UT + 75, "\u2260", size=F_HEAD, weight="bold", fill=RUST, anchor="middle")
draw_hex_slice(L4[0] + 148, UT + 69, pitch=5.2, mode="var1")
dx_g, dy_g = L4[0] + 216, UT + 44
add(f'<path d="M{dx_g} {dy_g}h26l9 9v34h-35Z" fill="#FFFDFC" stroke="{RUST_EDGE}" '
    f'stroke-width="1.4" stroke-dasharray="3.5,2.5" stroke-linejoin="round"/>')
path(f"M{dx_g + 26} {dy_g}v9h9M{dx_g + 7} {dy_g + 18}h18M{dx_g + 7} {dy_g + 26}h12", stroke="#E5C8C0", sw=1.3)
x_badge(dx_g + 34, dy_g + 36, r=7.5, fill=RUST, halo=True)
arrow(f"M{L4[1]} {A1}H{L5[0] - 2}", color=RUST, sw=SW_THIN)

# Col 5 (L5): No replay (matching r=20.5 isometric cube + haloed X badge!)
rect(L5[0], UT, L5[1] - L5[0], UH, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.35, rx=9, dash="5,3")
text(mid(L5), UT + 22, "No replay", size=F_SMALL, weight="bold", fill=RUST, anchor="middle")
ic_iso_cube(mid(L5) - 6, UT + 68, r=20.5, top_c="#FFFDFC", left_c="#FFF6F4", right_c="#FFFDFC",
            stroke=RUST_EDGE, dashed=True)
x_badge(mid(L5) + 15, UT + 80, r=7.8, fill=RUST, halo=True)

# ---- LOWER LANE: Cohesive 5-Stage ChatSpatial Visual Pipeline ----
# L1: Typed tool call (with '{:}' contract badge & generous aligned inner controls)
card_with_header(U1[0], BT, U1[1] - U1[0], BH, 38, ACCENT_FILL, stroke=COBALT_MID, sw=SW_CARD, rx=9)
text(U1[0] + 16, BT + 25.5, "Typed tool call", size=F_BODY, weight="bold", fill=COBALT_DARK)
ic_schema_contract(U1[1] - 24, BT + 19)

# Inner schema slot card with aligned left/right rails
in_x0, in_x1 = U1[0] + 10, U1[1] - 10
rect(in_x0, BT + 47, in_x1 - in_x0, 112, stroke=COBALT_LIGHT, fill=CARD_BG, sw=1.15, rx=6)
text(mid(U1), BT + 68, "identify_spatial_domains", size=F_MICRO, mono=True, weight="bold", fill=COBALT, anchor="middle")
add(f'<path d="M{in_x0 + 10} {BT + 76}H{in_x1 - 10}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')

# Shared left label rail & shared right widget edge!
lbl_x = in_x0 + 12
wid_r = in_x1 - 12

s1y = BT + 85
text(lbl_x, s1y + 18, "method", size=F_MICRO, mono=True, weight="bold", fill=INK_SOFT)
dd_w = 142
dd_x = wid_r - dd_w
rect(dd_x, s1y + 1, dd_w, 26, stroke=COBALT, fill="#FFFFFF", sw=1.25, rx=13)
circle(dd_x + 13, s1y + 14, 3.8, stroke="none", fill=NAVY, sw=0)
text(dd_x + 24, s1y + 19, "spagcn", size=F_MICRO, weight="bold", fill=INK)
path(f"M{dd_x + dd_w - 18} {s1y + 11.5}l4.0 4.8 4.0-4.8", stroke=COBALT, sw=1.55)

s2y = BT + 121
text(lbl_x, s2y + 18, "n_domains", size=F_MICRO, mono=True, weight="bold", fill=INK_SOFT)
st_w = 132
st_x = wid_r - st_w
rect(st_x, s2y + 1, st_w, 26, stroke=COBALT_MID, fill="#FFFFFF", sw=1.25, rx=6)
add(f'<path d="M{st_x + 34} {s2y + 1}v26M{st_x + st_w - 34} {s2y + 1}v26" stroke="{NEUTRAL_LIGHT}" stroke-width="1.1"/>')
path(f"M{st_x + 12} {s2y + 14}h10", stroke=INK_SOFT, sw=1.65)
text(st_x + st_w / 2, s2y + 19.5, "7", size=F_SMALL, weight="bold", fill=COBALT, anchor="middle")
path(f"M{st_x + st_w - 22} {s2y + 14}h10M{st_x + st_w - 17} {s2y + 9}v10", stroke=COBALT, sw=1.65)

arrow(f"M{U1[1]} {A2}H{U2[0] - 2}", color=COBALT)

# L2: Validation gate (emphasized primary gate border sw=SW_ACC)
card_with_header(U2[0], BT, U2[1] - U2[0], BH, 38, ACCENT_FILL, stroke=COBALT, sw=SW_ACC, rx=9)
text(mid(U2), BT + 25.5, "Validation gate", size=F_BODY, weight="bold", fill=COBALT_DARK, anchor="middle")

for i, (ic_fn, lab) in enumerate(((ic_shield_keyhole, "Schema bounds"), (ic_precheck_list, "Preconditions"))):
    gy = BT + 50 + i * 55
    rect(U2[0] + 12, gy, U2[1] - U2[0] - 24, 45, stroke=COBALT_LIGHT, fill=CARD_BG, sw=1.2, rx=7)
    ic_fn(U2[0] + 33, gy + 22.5, c=COBALT)
    text(U2[0] + 54, gy + 28.5, lab, size=F_SMALL, weight="bold", fill=INK)
    check_badge(U2[1] - 27, gy + 22.5, r=7.8)

# Pass arrow -> L3 (generous 58 px gap)
arrow(f"M{U2[1]} {A2}H{L3[0] - 2}", color=COBALT)
text(mid((U2[1], L3[0])) - 1, A2 - 11, "pass", size=F_MICRO, weight="bold", fill=COBALT, anchor="middle")

# Fail loop: L2 bottom -> Diagnostic refusal pill -> back up to L1 card bottom
FAIL_X0 = mid(U2)
FAIL_X1 = mid(U1)
FAIL_Y = 454
arrow(f"M{FAIL_X0} {BT + BH}V{FAIL_Y - 12}Q{FAIL_X0} {FAIL_Y} {FAIL_X0 - 12} {FAIL_Y}"
      f"H{FAIL_X1 + 12}Q{FAIL_X1} {FAIL_Y} {FAIL_X1} {FAIL_Y - 12}V{BT + BH + 3}",
      color=SLATE, sw=SW_THIN)
text(FAIL_X0 + 10, BT + BH + 27, "fail", size=F_MICRO, weight="bold", fill=RUST)
RP_W = 228
RP_X = (FAIL_X0 + FAIL_X1) / 2 - RP_W / 2
rect(RP_X, FAIL_Y - 18, RP_W, 36, stroke=RUST_EDGE, fill="#FFFFFF", sw=1.35, rx=18, shadow=True)
x_badge(RP_X + 19, FAIL_Y, r=8.0, fill=RUST, halo=False)
text(RP_X + RP_W / 2 + 10, FAIL_Y + 6.5, "Diagnostic refusal", size=F_SMALL, weight="bold", fill=INK, anchor="middle")

# L3: Python / R wrapper (unified Cobalt card skin + clean segmented [ Py | R ] badge!)
card_with_header(L3[0], BT, L3[1] - L3[0], BH, 38, ACCENT_FILL, stroke=COBALT_MID, sw=SW_CARD, rx=9)
text(mid(L3), BT + 25.5, "Python / R wrapper", size=F_BODY, weight="bold", fill=COBALT_DARK, anchor="middle")

ic_stacked_layers(L3[0] + 56, BT + 84, w=68, h=20)
arrow(f"M{L3[0] + 98} {BT + 84}H{L3[0] + 132}", color=COBALT, sw=1.65)
# Unified split runtime pill [ Py | R ]
bx_py, by_py, bw_half, bh_py = L3[0] + 140, BT + 67, 52, 34
add(f'<path d="M{bx_py + bw_half:.1f} {by_py:.1f}H{bx_py + 8:.1f}Q{bx_py:.1f} {by_py:.1f} '
    f'{bx_py:.1f} {by_py + 8:.1f}V{by_py + bh_py - 8:.1f}Q{bx_py:.1f} {by_py + bh_py:.1f} '
    f'{bx_py + 8:.1f} {by_py + bh_py:.1f}H{bx_py + bw_half:.1f}Z" fill="{ACCENT_FILL}" stroke="none"/>')
add(f'<path d="M{bx_py + bw_half:.1f} {by_py:.1f}H{bx_py + 2 * bw_half - 8:.1f}Q{bx_py + 2 * bw_half:.1f} {by_py:.1f} '
    f'{bx_py + 2 * bw_half:.1f} {by_py + 8:.1f}V{by_py + bh_py - 8:.1f}Q{bx_py + 2 * bw_half:.1f} {by_py + bh_py:.1f} '
    f'{bx_py + 2 * bw_half - 8:.1f} {by_py + bh_py:.1f}H{bx_py + bw_half:.1f}Z" fill="{TEAL_LIGHT}" stroke="none"/>')
add(f'<path d="M{bx_py + bw_half:.1f} {by_py:.1f}v{bh_py}" stroke="{COBALT_MID}" stroke-width="1.3"/>')
rect(bx_py, by_py, 2 * bw_half, bh_py, stroke=COBALT_MID, fill="none", sw=1.45, rx=8)
text(bx_py + bw_half * 0.5, by_py + 23, "Py", size=F_SMALL, weight="bold", fill=COBALT, anchor="middle")
text(bx_py + bw_half * 1.5, by_py + 23, "R", size=F_SMALL, weight="bold", fill=TEAL, anchor="middle")
text(mid(L3), BT + 152, "Scale routing · isolated R", size=F_MICRO, weight="bold", fill=INK_SOFT, anchor="middle")

arrow(f"M{L3[1]} {A2}H{L4[0] - 2}", color=COBALT)

# L4: Result + run log
card_with_header(L4[0], BT, L4[1] - L4[0], BH, 38, ACCENT_FILL, stroke=COBALT_MID, sw=SW_CARD, rx=9)
text(mid(L4), BT + 25.5, "Result + run log", size=F_BODY, weight="bold", fill=COBALT_DARK, anchor="middle")

draw_hex_slice(L4[0] + 72, BT + 96, pitch=6.7, mode="laminar")
text(L4[0] + 146, BT + 102, "+", size=F_HEAD, weight="bold", fill=COBALT, anchor="middle")
draw_run_log_card(L4[0] + 166, BT + 54, 106, 80)
text(L4[0] + 72, BT + 156, "Domains", size=F_MICRO, weight="bold", fill=INK_SOFT, anchor="middle")
text(L4[0] + 219, BT + 156, "JSON log", size=F_MICRO, weight="bold", fill=INK_SOFT, anchor="middle")

arrow(f"M{L4[1]} {A2}H{L5[0] - 2}", color=COBALT)

# L5: Container replay (unified Cobalt card skin + true isometric ribs)
card_with_header(L5[0], BT, L5[1] - L5[0], BH, 38, ACCENT_FILL, stroke=COBALT_MID, sw=SW_CARD, rx=9)
text(mid(L5), BT + 25.5, "Container replay", size=F_BODY, weight="bold", fill=COBALT_DARK, anchor="middle")

ic_iso_cube(L5[0] + 40, BT + 96, r=20.5, dashed=False)
pill(L5[0] + 66, BT + 52, 98, 22, "LLM-free", stroke=COBALT_MID, fill="#FFFFFF",
     text_fill=COBALT_DARK, size=F_MICRO, bold=True)
arrow(f"M{L5[0] + 74} {BT + 99}H{L5[0] + 132}", color=COBALT, sw=1.7)
draw_hex_slice(L5[0] + 180, BT + 96, pitch=5.1, mode="laminar")
text(mid(L5), BT + 156, "Exact match", size=F_MICRO, weight="bold", fill=COBALT, anchor="middle")
add('</g>')

# Row and column dividers
add(f'<path d="M0 498H{W}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.3"/>')
add(f'<path d="M638 524V{H}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.3"/>')
add(f'<path d="M1238 524V{H}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.3"/>')


# =================================================================== ROW 2 (y = 524..1176)
TY = 552
CY0 = 580
CY1 = H

# ------------------------------------------------------------------- PANEL B (x = 0..618)
add('<g id="panel_b">')
panel_header(0, TY, "b", "Typed schema & benchmark grid")

cx0, cy0, cw, ch = 0, CY0, 310, 488
card_with_header(cx0, cy0, cw, ch, 40, COBALT, stroke=COBALT, div_stroke=COBALT_DARK, sw=SW_ACC, rx=8)
text(mid((cx0, cx0 + cw)), cy0 + 27, "identify_spatial_domains", size=F_SMALL, mono=True, weight="bold",
     fill="#FFFFFF", anchor="middle")

# 1. method: strict equal-width 3x2 grid + optical-aligned concentric H&E icon
fy = cy0 + 66
text(cx0 + 12, fy, "method", size=F_SMALL, mono=True, weight="bold", fill=INK)
pill(cx0 + cw - 108, fy - 16, 96, 22, "enum [7]", stroke=COBALT_LIGHT, fill=ACCENT_FILL, text_fill=COBALT,
     size=F_MICRO, bold=True)
mpills_rows = [
    [("spagcn", "#2E4A6B"), ("stagate", "#5E9AAE"), ("graphst", "#C2913A")],
    [("banksy", RUST), ("leiden", "#7A8B99"), ("louvain", "#4A5568")],
]
pw_b, pgap_b = 92, 6
px_start = cx0 + (cw - (3 * pw_b + 2 * pgap_b)) / 2
for r_idx, row_p in enumerate(mpills_rows):
    for c_idx, (mname, mcol) in enumerate(row_p):
        px_ = px_start + c_idx * (pw_b + pgap_b)
        pill(px_, fy + 12 + r_idx * 30, pw_b, 24, mname, stroke=COBALT_LIGHT, fill=CARD_BG, text_fill=INK,
             size=F_MICRO, dot_color=mcol)
# 7th method: aestetik with concentric H&E cell icon aligned with dot column (px_start + 10.0)
he_x, he_y = px_start, fy + 12 + 2 * 30
rect(he_x, he_y, 166, 24, stroke=NEUTRAL_LIGHT, fill=CARD_BG, sw=1.1, rx=12)
circle(he_x + 11.5, he_y + 12, 4.6, stroke="#D89BAE", fill="#FCEEF3", sw=1.1)
circle(he_x + 11.5, he_y + 12, 2.0, stroke="none", fill=PLUM, sw=0)
text(he_x + 91, he_y + 18, "aestetik · H&E", size=F_MICRO, fill=INK_SOFT, anchor="middle")

# 2. n_domains (generous slider end & value spacing)
fy2 = fy + 132
add(f'<path d="M{cx0 + 12} {fy2 - 22}H{cx0 + cw - 12}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')
text(cx0 + 12, fy2, "n_domains", size=F_SMALL, mono=True, weight="bold", fill=INK)
pill(cx0 + cw - 60, fy2 - 16, 48, 21, "int", stroke=NEUTRAL_LIGHT, fill=CARD_BG, text_fill=INK_SOFT, size=F_MICRO, bold=True)
sx0, sx1, sy_ = cx0 + 42, cx0 + cw - 46, fy2 + 27
add(f'<rect x="{sx0}" y="{sy_ - 4}" width="{sx1 - sx0}" height="8" rx="4" fill="{TRACK_FILL}"/>')
tx_nd = sx0 + (sx1 - sx0) * 0.16
add(f'<rect x="{sx0}" y="{sy_ - 4}" width="{tx_nd - sx0:.1f}" height="8" rx="4" fill="{COBALT}"/>')
circle(tx_nd, sy_, 6.6, stroke="#FFFFFF", fill=COBALT, sw=1.6)
text(tx_nd, sy_ + 25.5, "7", size=F_MICRO, weight="bold", fill=COBALT, anchor="middle")
text(cx0 + 12, sy_ + 6, "1", size=F_MICRO, fill=INK_SOFT)
text(cx0 + cw - 12, sy_ + 6, "50", size=F_MICRO, fill=INK_SOFT, anchor="end")

# 3. resolution
fy3 = fy2 + 87
add(f'<path d="M{cx0 + 12} {fy3 - 20}H{cx0 + cw - 12}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')
text(cx0 + 12, fy3, "resolution", size=F_SMALL, mono=True, weight="bold", fill=INK)
pill(cx0 + cw - 66, fy3 - 16, 54, 21, "float", stroke=NEUTRAL_LIGHT, fill=CARD_BG, text_fill=INK_SOFT, size=F_MICRO, bold=True)
sy2_ = fy3 + 27
add(f'<rect x="{sx0}" y="{sy2_ - 4}" width="{sx1 - sx0}" height="8" rx="4" fill="{TRACK_FILL}"/>')
tx_rs = sx0 + (sx1 - sx0) * 0.22
add(f'<rect x="{sx0}" y="{sy2_ - 4}" width="{tx_rs - sx0:.1f}" height="8" rx="4" fill="{COBALT}"/>')
circle(tx_rs, sy2_, 6.6, stroke="#FFFFFF", fill=COBALT, sw=1.6)
text(tx_rs, sy2_ + 25.5, "0.8", size=F_MICRO, weight="bold", fill=COBALT, anchor="middle")
text(cx0 + 12, sy2_ + 6, ">0", size=F_MICRO, fill=INK_SOFT)
text(cx0 + cw - 12, sy2_ + 6, "5.0", size=F_MICRO, fill=INK_SOFT, anchor="end")

# 4. refine_domains (active toggle switch with knob on right)
fy4 = fy3 + 89
add(f'<path d="M{cx0 + 12} {fy4 - 20}H{cx0 + cw - 12}" stroke="{NEUTRAL_LIGHT}" stroke-width="1.0"/>')
text(cx0 + 12, fy4 + 4, "refine_domains", size=F_MICRO, mono=True, weight="bold", fill=INK)
pill(cx0 + cw - 66, fy4 - 12, 54, 21, "bool", stroke=NEUTRAL_LIGHT, fill=CARD_BG, text_fill=INK_SOFT, size=F_MICRO, bold=True)
tg_x, tg_y = cx0 + 12, fy4 + 18
add(f'<rect x="{tg_x}" y="{tg_y}" width="46" height="24" rx="12" fill="{COBALT}"/>')
circle(tg_x + 34, tg_y + 12, 9.0, stroke="none", fill="#FFFFFF", sw=0)
text(tg_x + 56, tg_y + 18, "true", size=F_SMALL, weight="bold", fill=COBALT)
text(tg_x + 106, tg_y + 18, "/ false", size=F_MICRO, fill=INK_SOFT)

# Right Card: Discretized Benchmark Waffle Grid (32 px gap from left card -> crisp arrow shaft!)
N_CONF = {"SpaGCN": 210, "STAGATE": 210, "GraphST": 504, "BANKSY": 900, "Leiden": 450, "Louvain": 450}
assert sum(N_CONF.values()) == 2724
assert N_CONF == dict(zip(FIG1B_CONF["method"], FIG1B_CONF["configurations_per_section"]))

LX0, LX1 = 342, 618
PER_DOT = 30
card_with_header(LX0, cy0, LX1 - LX0, ch, 40, ACCENT_FILL, stroke=COBALT_MID, sw=SW_CARD, rx=8)
text(mid((LX0, LX1)), cy0 + 27, "Benchmark grid", size=F_BODY, weight="bold", fill=COBALT_DARK, anchor="middle")

# Explicit unit-chart legend pill (eliminating bullet-point ambiguity!)
pill(mid((LX0, LX1)) - 93, cy0 + 49, 186, 23, "\u2248 30 configs / dot", stroke=COBALT_LIGHT,
     fill=CARD_BG, text_fill=INK_SOFT, size=F_MICRO, dot_color=COBALT)

ROW_Y0, ROW_STEP = cy0 + 106, 48.5
DOT_X0, DOT_DX, DOT_DY, DOT_R = LX0 + 118, 9.2, 8.0, 2.9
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
arrow(f"M{cx0 + cw + 2} {cy0 + ch / 2}H{LX0 - 3}", color=COBALT)
text(mid((LX0, LX1)), cy0 + 424, "2,724 / section", size=F_HEAD, weight="bold", anchor="middle", fill=INK)
text(mid((LX0, LX1)), cy0 + 454, "6 coordinate-based methods", size=F_MICRO, anchor="middle", fill=INK_SOFT)

# Bottom 479-parameter split bar (solid white lock body + cobalt keyhole!)
PB_Y = CY1 - 36
text(0, PB_Y - 12, "479 parameters (21 tools)", size=F_BODY, weight="bold", fill=INK)
text(618, PB_Y - 12, "81 data IDs (16.9%)", size=F_MICRO, weight="bold", fill=INK_SOFT, anchor="end")
assert FIG1B_PARAMS.iloc[-1][["total_params", "constrained_params", "free_text_params"]].tolist() == [479, 398, 81]
frac = 398 / 479
BAR_W = 618
add(f'<rect x="0" y="{PB_Y}" width="{BAR_W}" height="34" rx="7" fill="#DCE5F0" stroke="#94A3B8" stroke-width="1.0"/>')
add(f'<rect x="0" y="{PB_Y}" width="{BAR_W * frac:.1f}" height="34" rx="7" fill="{COBALT}"/>')
add(f'<rect x="{BAR_W * frac - 7:.1f}" y="{PB_Y}" width="7" height="34" fill="{COBALT}"/>')
add(f'<path d="M{BAR_W * frac + 1:.1f} {PB_Y}v34" stroke="#FFFFFF" stroke-width="2.2"/>')
# Solid white padlock with cobalt keyhole dot
lk_x, lk_y = 14, PB_Y + 8
path(f"M{lk_x + 2.6:.1f} {lk_y + 7.5:.1f}v-3.2a3.6 3.6 0 0 1 7.2 0v3.2", stroke="#FFFFFF", sw=1.6)
rect(lk_x, lk_y + 7.5, 12.4, 10.0, stroke="none", fill="#FFFFFF", sw=0, rx=2.2)
circle(lk_x + 6.2, lk_y + 12.5, 1.5, stroke="none", fill=COBALT, sw=0)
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

# Equal 22 px vertical tier spacing across all 4 arrows!
VGAP = 22

# 1. Compact Client -> Server hub
CL = (XC - 152, CY0, 304, 44)
rect(*CL, stroke=EDGE, fill="#FFFFFF", sw=SW_BOX, rx=8, shadow=True)
ic_chip(CL[0] + 26, CL[1] + 22, c=ICON)
text(CL[0] + 50, CL[1] + 28.5, "Any MCP client + LLM", size=F_BODY, weight="bold", fill=INK)
arrow(f"M{XC} {CL[1] + CL[3]}V{CL[1] + CL[3] + VGAP - 2}", color=COBALT)

SV = (PC[0], CL[1] + CL[3] + VGAP, PC[1] - PC[0], 44)
rect(*SV, stroke=COBALT_DARK, fill=COBALT, sw=SW_ACC, rx=8, shadow=True)
text(XC, SV[1] + 29, "ChatSpatial server", size=F_HEAD, weight="bold", fill="#FFFFFF", anchor="middle")

# 2. Visual Multi-Scale Expression Router
SR_Y, SR_H = SV[1] + SV[3] + VGAP, 184
arrow(f"M{XC} {SV[1] + SV[3]}V{SR_Y - 2}", color=COBALT)
rect(PC[0], SR_Y, PC[1] - PC[0], SR_H, stroke=COBALT_MID, fill=LANE_COBALT_BG, sw=SW_CARD, rx=11, shadow=True)
text(XC, SR_Y + 24, "Multi-scale expression router", size=F_SMALL, weight="bold", fill=COBALT_DARK, anchor="middle")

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
EY = SR_Y + SR_H + VGAP
RR_H = 46
RR = (PC[0], CY1 - RR_H, PC[1] - PC[0], RR_H)
EH = RR[1] - VGAP - EY

arrow(f"M{mid(PX)} {SR_Y + SR_H}V{EY - 2}", color=COBALT)
arrow(f"M{mid(RX)} {SR_Y + SR_H}V{EY - 2}", color=COBALT)


def draw_runtime_card(col, title, sub_obj, pkgs, accent_col, accent_bg, isolated=False):
    x0, x1 = col
    w = x1 - x0
    card_with_header(x0, EY, w, EH, 52, accent_bg,
                     stroke=accent_col if isolated else COBALT_MID,
                     div_stroke=NEUTRAL_LIGHT,
                     sw=SW_CARD, rx=8, dash="5,3" if isolated else "")
    ic_annotated_matrix(x0 + 26, EY + 26, accent=accent_col, soft_fill="#FFFFFF")
    text(x0 + 48, EY + 24, title, size=F_SMALL, weight="bold", fill=INK)
    text(x0 + 48, EY + 44, sub_obj, size=F_MICRO, mono=True, weight="bold", fill=accent_col)

    pw = (w - 22) / 2
    for idx, pkg in enumerate(pkgs):
        r_, c_ = divmod(idx, 2)
        px_ = x0 + 7 + c_ * (pw + 8)
        py_ = EY + 65 + r_ * 38.5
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
rect(*RR, stroke=COBALT, fill=ACCENT_FILL, sw=SW_CARD, rx=8, shadow=True)
check_badge(RR[0] + 24, RR[1] + RR_H / 2, r=8.8, fill=COBALT)
text(RR[0] + 44, RR[1] + 30, "Run record", size=F_BODY, weight="bold", fill=COBALT_DARK)
text(RR[1] - 16, RR[1] + 30, "Python + R calls · versions", size=F_MICRO, weight="bold", fill=INK_SOFT, anchor="end")
add('</g>')


# ------------------------------------------------------------------- PANEL D (x = 1262..1800)
add('<g id="panel_d">')
PD = (1262, 1800)
panel_header(PD[0], TY, "d", "67 methods across 13 categories")

# Sub-legend strip: unit tile = 1 method + 21 MCP tools pill
add(f'<rect x="{PD[0]}" y="{CY0 + 3}" width="14" height="16" rx="3.5" fill="{COBALT}"/>')
text(PD[0] + 21, CY0 + 17.5, "= 1 method", size=F_MICRO, weight="bold", fill=INK_SOFT)
pill(PD[1] - 202, CY0 - 1, 202, 24, "21 typed MCP tools", stroke=COBALT_LIGHT, fill=ACCENT_FILL,
     text_fill=COBALT, size=F_MICRO, bold=True)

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

R0, R1 = CY0 + 52, CY1 - 15
PITCH = (R1 - R0) / (len(cats_spec) - 1)
TILE_X = PD[0] + 226
TILE_W, TILE_H, TILE_STEP = 15.4, 18.8, 19.5

for k, (_, short_lab, ic_key, n) in enumerate(cats_spec):
    yc = R0 + k * PITCH
    # Concentric zebra row stripe: icon box is 22x22 (rx=5), row is 34px tall with 6px left/top/bottom padding (rx=10)!
    if k % 2 == 0:
        add(f'<rect x="{PD[0] - 6:.1f}" y="{yc - 17:.1f}" width="{PD[1] - PD[0] + 6:.1f}" height="34" '
            f'rx="10" fill="#F4F7FB"/>')
    draw_cat_icon(ic_key, PD[0] + 11, yc, k)
    # Uniform regular typography weight across all 13 category labels!
    text(PD[0] + 31, yc + 6.5, short_lab, size=F_SMALL, weight="normal", fill=INK)

    for t_i in range(n):
        tx_ = TILE_X + t_i * TILE_STEP
        fill_c = COBALT if k < 4 else (SKY if k < 8 else "#7BA5CA")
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
