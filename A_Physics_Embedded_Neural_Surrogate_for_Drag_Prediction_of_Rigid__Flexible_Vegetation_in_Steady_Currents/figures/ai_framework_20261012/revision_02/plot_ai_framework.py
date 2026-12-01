#!/usr/bin/env python3
"""Draw the principal modular RBF method; no data, model, or fitting is executed.

Requires matplotlib and numpy. All coordinates below are millimetres measured
from the top-left corner. The fixed canvas is the final manuscript inclusion
size. Use a fresh --output directory for every revision; assets are never replaced.

Example:
  /Users/zyp/miniforge3/bin/python scripts/plot_ai_framework.py \
      --output figures/ai_framework_20261012/revision_01
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib import _mathtext
from matplotlib.mathtext import MathTextParser

# Keep mathematical subscripts legible at final publication size. Matplotlib's
# default 0.70 factor would turn 8.5 pt formulas into 5.95 pt subscripts. This
# isolated plotting process uses 0.95, audited below on actual vector glyphs.
_mathtext.SHRINK_FACTOR = 0.95
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.path import Path as MplPath
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 183.462, 124.0
BLUE, PURPLE, TEAL = "#2a78d6", "#4a3aa7", "#1baf7a"
INK, SECONDARY, RULE = "#172639", "#42546a", "#b6c4d4"
DARK_TEAL = "#236850"
MIN_FONT = 8.0

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "mathtext.fontset": "dejavusans", "text.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.transparent": False,
    "path.simplify": False,
})


def tint(color, amount=0.06):
    return colors.to_hex((1 - amount) + amount * np.array(colors.to_rgb(color)))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def palette_audit():
    """The skill's Machado-2009/OKLab checks plus actual text/fill contrast."""
    def lin(hex_color):
        rgb = np.array(colors.to_rgb(hex_color))
        return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)

    def contrast(a, b):
        la, lb = sorted((float(lin(c) @ [0.2126, 0.7152, 0.0722]) for c in (a, b)))
        return (lb + .05) / (la + .05)

    def lab(rgb):
        lms = np.cbrt(np.array([
            [.4122214708, .5363325363, .0514459929],
            [.2119034982, .6806995451, .1073969566],
            [.0883024619, .2817188376, .6299787005],
        ]) @ rgb)
        return np.array([
            [.2104542553, .7936177850, -.0040720468],
            [1.9779984951, -2.4285922050, .4505937099],
            [.0259040371, .7827717662, -.8086757660],
        ]) @ lms

    transforms = {
        "normal": np.eye(3),
        "protan": np.array([[.152286, 1.052583, -.204868],
                            [.114503, .786281, .099216],
                            [-.003882, -.048116, 1.051998]]),
        "deutan": np.array([[.367322, .860646, -.227968],
                            [.280085, .672501, .047413],
                            [-.011820, .042940, .968881]]),
        "tritan": np.array([[1.255528, -.076749, -.178779],
                            [-.078411, .930809, .147602],
                            [.004733, .691367, .303900]]),
    }
    accents = [BLUE, PURPLE, TEAL]
    pairs = {}
    for mode, transform in transforms.items():
        pairs[mode] = min(
            float(np.linalg.norm(lab(np.clip(transform @ lin(a), 0, 1)) -
                                 lab(np.clip(transform @ lin(b), 0, 1))) * 100)
            for a, b in itertools.combinations(accents, 2)
        )
    entries = {}
    for c in accents:
        l, a, b = lab(lin(c))
        entries[c] = {"oklch_L": float(l), "oklch_C": float(np.hypot(a, b)),
                      "contrast_on_white": contrast(c, "#ffffff")}
    return {
        "role": "directly labelled process stages, not competing quantitative series",
        "accent_checks": entries,
        "minimum_all_pairs_deltaE_oklab_x100": pairs,
        "minimum_text_contrast": min(contrast(ink, fill)
                                     for ink in (INK, SECONDARY)
                                     for fill in ("#ffffff", tint(BLUE), tint(PURPLE), tint(TEAL),
                                                  tint(BLUE, .10), tint(PURPLE, .10))),
        "dark_teal_outline_contrast_on_white": contrast(DARK_TEAL, "#ffffff"),
        "contrast_warning": "Teal accent on white is below 3:1; never used for text. "
                            "Physics has dark labels, dark outlines, plus/square/diamond icons, "
                            "and explicit stage numbering. Tinted surfaces are not quantitative marks.",
        "surface": "#ffffff", "dark_mode": "not applicable to the white publication page",
    }


class Diagram:
    def __init__(self):
        self.fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), dpi=180)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, WIDTH)
        self.ax.set_ylim(HEIGHT, 0)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.texts = []
        self.cards = {}

    def text(self, x, y, value, size=8.5, weight="normal", ha="left", color=INK,
             region=None, zorder=8, **kwargs):
        assert size >= MIN_FONT
        t = self.ax.text(x, y, value, fontsize=size, fontweight=weight, color=color,
                         ha=ha, va="center", zorder=zorder, **kwargs)
        self.texts.append((t, region))
        return t

    def line(self, points, color=RULE, lw=.6, dashed=False, zorder=3):
        pts = np.asarray(points)
        self.ax.add_line(Line2D(pts[:, 0], pts[:, 1], lw=lw, color=color,
                               linestyle=(0, (3, 2.5)) if dashed else "solid",
                               solid_capstyle="round", solid_joinstyle="round", zorder=zorder))

    def arrow(self, points, color=SECONDARY, lw=.9, dashed=False, zorder=4):
        p = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
        self.ax.add_patch(FancyArrowPatch(path=p, arrowstyle="-|>", mutation_scale=6.5,
                                         linewidth=lw, edgecolor=color, facecolor=color,
                                         linestyle=(0, (3, 2.5)) if dashed else "solid",
                                         zorder=zorder, capstyle="round", joinstyle="round"))

    def box(self, x, y, w, h, face="white", edge=RULE, radius=1.4, lw=.6, zorder=2):
        p = FancyBboxPatch((x, y), w, h,
                          boxstyle=f"round,pad=0,rounding_size={radius}",
                          facecolor=face, edgecolor=edge, linewidth=lw, zorder=zorder)
        self.ax.add_patch(p)
        return p

    def card(self, name, x, y, w, h, accent, shadow=False):
        if shadow:
            self.box(x + .45, y + .6, w, h, face="#f0f3f7", edge="none", radius=2, zorder=1)
        self.box(x, y, w, h, face=tint(accent), edge=tint(accent, .38), radius=2)
        self.line([(x + 3, y + .2), (x + 10, y + .2)], color=accent, lw=1.6)
        self.cards[name] = (x, y, w, h)

    def circle(self, x, y, r, face, edge="none", lw=.6, zorder=5):
        self.ax.add_patch(Circle((x, y), r, facecolor=face, edgecolor=edge,
                                 linewidth=lw, zorder=zorder))

    def document_icon(self, x, y, accent):
        self.box(x + .8, y - .7, 4.4, 6.0, face="white", edge=tint(accent, .45), radius=.5)
        self.box(x, y, 4.4, 6.0, face="white", edge=SECONDARY, radius=.5, zorder=4)
        for yy, length in [(1.8, 2.5), (3.0, 2.0), (4.2, 2.5)]:
            self.line([(x + .9, y + yy), (x + .9 + length, y + yy)], color=accent, lw=.65, zorder=5)

    def lock_icon(self, x, y):
        # The white clearance interrupts the connector so it cannot cross the icon.
        self.box(x - 2.4, y - 3.0, 4.8, 6.0, edge="none", radius=.6, zorder=6)
        self.ax.add_patch(Arc((x, y - .5), 2.4, 3.0, theta1=180, theta2=360,
                              color=SECONDARY, lw=.75, zorder=7))
        self.box(x - 1.9, y - .2, 3.8, 2.8, face=tint(PURPLE), edge=SECONDARY,
                 radius=.5, zorder=7)
        self.circle(x, y + 1, .25, SECONDARY, zorder=8)

    def stage(self, letter, label, y, right=None):
        self.box(4, y - 1.9, 4.4, 3.8, face="#edf1f6", edge="none", radius=.9)
        self.text(6.2, y, letter, size=9, weight="bold", ha="center")
        self.text(10.5, y, label, size=9, weight="bold")
        if right:
            self.text(179.462, y, right, size=8, color=SECONDARY, ha="right")

    def rbf_icon(self):
        # Flat offset sheets represent multiple angle-specific interpolators. The
        # points are arbitrary schematic basis centres, not fitted observations.
        for dx, dy in [(2.8, -2.6), (1.4, -1.3), (0, 0)]:
            self.box(40.5 + dx, 73 + dy, 20.0, 11.4, face=tint(BLUE, .035),
                     edge=tint(BLUE, .42), radius=.65, zorder=3)
        self.line([(42.4, 82.8), (58.8, 82.8)], color=RULE, lw=.4)
        self.line([(42.4, 82.8), (42.4, 74.5)], color=RULE, lw=.4)
        centres = [(44.2, 79.1), (47.0, 75.2), (49.2, 80.8), (53.6, 76.8), (57.0, 81.0)]
        for x, y in centres:
            self.circle(x, y, .65, BLUE, edge="white", lw=.45)
        origin = (49.2, 80.8)
        for radius in [1.6, 2.9]:
            self.circle(*origin, radius, "none", edge=tint(BLUE, .38), lw=.4, zorder=4)
        query = (56.6, 76.1)
        self.line([origin, query], color=BLUE, lw=.65, zorder=5)
        self.ax.add_patch(Polygon([(query[0], query[1] - .8), (query[0] + .8, query[1]),
                                   (query[0], query[1] + .8), (query[0] - .8, query[1])],
                                  facecolor="white", edgecolor=INK, lw=.55, zorder=6))
        self.text(53.4, 79.8, "$d$", size=8, ha="center")
        self.text(62.3, 82.1, "…", size=9, ha="center", color=SECONDARY)
        # Analytic cubic radial response, with no numerical ticks or empirical data.
        self.text(75.2, 70.7, r"$\phi(d)=d^3$", size=8.5, ha="center")
        self.line([(68, 83.9), (81.6, 83.9)], color=SECONDARY, lw=.5)
        self.line([(68, 83.9), (68, 74.1)], color=SECONDARY, lw=.5)
        d = np.linspace(0, 1, 81)
        self.line(np.column_stack((68 + 12.8 * d, 83.9 - 9.2 * d ** 3)), color=BLUE, lw=1.0)

    def physical_icon(self):
        # Symbolic geometry only: no angle values or measured deformation are drawn.
        self.box(7.0, 60.5, 20.0, 16.4, face="white", edge=tint(BLUE, .15), radius=1.0)
        for yy in (64.4, 68.5, 72.6):
            self.arrow([(8.1, yy), (12.0, yy)], color=tint(BLUE, .85), lw=.65)
        self.line([(18.0, 74.4), (18.0, 62.8)], color=SECONDARY, lw=1.0, zorder=5)
        self.line([(15.7, 74.8), (21.2, 74.8)], color=SECONDARY, lw=.75, zorder=5)
        for xx, yy in [(22.8, 63.2), (22.0, 67.0), (22.8, 70.8)]:
            self.line([(18.0, yy + 1.2), (xx, yy)], color=BLUE, lw=1.2, zorder=5)
        self.text(17, 81.0, "Geometry", size=8.5, ha="center", region="inputs")
        self.text(17, 85.0, "17 inputs", size=8, color=SECONDARY, ha="center", region="inputs")

    def draw(self):
        self.stage("A", "Source learning", 4.4, "Principal modular surrogate · schematic")
        self.card("teacher", 4, 9, 82, 20, BLUE)
        self.card("source", 93, 9, 86.462, 20, PURPLE)
        self.document_icon(7.5, 16.0, BLUE)
        self.document_icon(96.5, 16.0, PURPLE)
        self.text(15, 14.1, "Source + synthetic solver labels", size=9.5, weight="bold", region="teacher")
        self.text(15, 19.6, "Column forces + tip angles", region="teacher")
        self.text(15, 25.0, "Teacher: source OOF vs MATLAB totals", size=8, color=SECONDARY, region="teacher")
        self.text(104, 14.1, "Source MATLAB totals → measurements", size=9.5, weight="bold", region="source")
        self.text(104, 19.6, "Fit 8 gain coefficients", region="source")
        self.text(104, 25.0, "Select α on source OOF experimental loss", size=8, color=SECONDARY, region="source")
        self.arrow([(61.5, 29.1), (61.5, 39)], color=BLUE, dashed=True)
        self.arrow([(160.7, 29.1), (160.7, 39)], color=PURPLE, dashed=True)

        self.stage("B", "Frozen inference", 34.0)
        self.card("inputs", 4, 39, 26, 49, BLUE, shadow=True)
        self.card("rbf", 37, 39, 49, 49, BLUE, shadow=True)
        self.card("physics", 93, 39, 42, 49, TEAL, shadow=True)
        self.card("correction", 142, 39, 37.462, 49, PURPLE, shadow=True)
        self.text(7, 44.4, "01", size=9, weight="bold", region="inputs")
        self.text(13.2, 44.0, "Physical", size=9.5, weight="bold", region="inputs")
        self.text(13.2, 48.4, "inputs", size=9.5, weight="bold", region="inputs")
        self.text(17, 55.5, r"$U,E,h,\theta,\ldots$", size=9.5, ha="center", region="inputs")
        self.physical_icon()
        self.arrow([(30, 56.5), (37, 56.5)], color=BLUE)

        self.text(40, 44.4, "02", size=9, weight="bold", region="rbf")
        self.text(46.2, 44.4, "Angle-specific RBFs", size=9.5, weight="bold", region="rbf")
        self.text(61.5, 50.0, r"$\mathbf{z}=(\log_{10}Ca/3,\,\xi_E)$", size=8.5, ha="center", region="rbf")
        for y, label, symbol in [(56.5, "Force ratio", r"$\widehat r_c$"),
                                 (63.5, "Tip angle", r"$\widehat\theta_{\mathrm{tip},c}$")]:
            self.box(40, y - 2.6, 43, 5.2, face="white", edge=tint(BLUE, .21), radius=1.0)
            self.text(42, y, label, size=8.5, region="rbf")
            self.text(80.3, y, symbol, size=9, ha="right", region="rbf")
            self.arrow([(86, y), (93, y)], color=BLUE)
        self.rbf_icon()

        self.text(96, 44.4, "03", size=9, weight="bold", region="physics")
        self.text(102.2, 44.4, "Fixed physics", size=9.5, weight="bold", region="physics")
        for y, label, shape in [(56.5, "Restore force scale", "square"),
                                 (63.5, "Column shielding", "diamond"),
                                 (70.5, "Add stem drag", "plus")]:
            self.box(95.5, y - 2.8, 36.7, 5.6, face="white", edge=tint(TEAL, .24), radius=.9)
            x = 98.1
            if shape == "square":
                self.box(x - .9, y - .9, 1.8, 1.8, face=tint(TEAL, .5), edge=DARK_TEAL, radius=.1, lw=.55)
            elif shape == "diamond":
                self.ax.add_patch(Polygon([(x, y - 1.1), (x + 1.1, y), (x, y + 1.1), (x - 1.1, y)],
                                          facecolor=tint(TEAL, .5), edgecolor=DARK_TEAL, lw=.55, zorder=4))
            else:
                self.line([(x - .95, y), (x + .95, y)], color=DARK_TEAL, lw=.8)
                self.line([(x, y - .95), (x, y + .95)], color=DARK_TEAL, lw=.8)
            self.text(101.2, y, label, size=8, region="physics")
        self.text(114, 81.2, r"$A=F_{\mathrm{stem}}+\sum_{c=1}^{3}S_cQ\widehat r_c$", size=8.5, ha="center", region="physics")
        self.arrow([(135, 77.0), (142, 77.0)], color=DARK_TEAL)

        self.text(145, 44.4, "04", size=9, weight="bold", region="correction")
        self.text(151.2, 44.0, "Source", size=9.5, weight="bold", region="correction")
        self.text(151.2, 48.4, "correction", size=9.5, weight="bold", region="correction")
        self.text(160.73, 54.4, "Stiffness-dependent gain", size=8, ha="center", region="correction")
        self.text(160.73, 60.5, r"$G_g=(1-\xi_E)a_g+\xi_E b_g$", size=8.5, ha="center", region="correction")
        self.text(160.73, 68.1, r"$p=[1-\alpha+\alpha G_g]A$", size=8.5, ha="center", region="correction")
        self.box(145, 73.2, 31.462, 7.8, face=tint(PURPLE, .10), edge=tint(PURPLE, .32), radius=1.3)
        self.text(160.73, 77.1, r"Total drag  $p$", size=9.5, ha="center", weight="bold", region="correction")
        self.text(160.73, 84.3, "Transfer: α = 0.91", size=8, ha="center", region="correction")

        # Physical-parameter bypass: never passes through the RBF block.
        self.line([(17, 88), (17, 94), (151, 94)], color=SECONDARY, lw=.75)
        self.arrow([(112, 94), (112, 88.1)], lw=.75)
        self.arrow([(151, 94), (151, 88.1)], lw=.75)
        self.circle(112, 94, .55, SECONDARY)
        self.text(65.5, 91.5, "Scale + geometry", size=8, color=SECONDARY, ha="center")
        self.text(137.5, 91.5, r"$\xi_E,\,g$", size=8.5, color=SECONDARY, ha="center")
        self.arrow([(164.5, 88), (164.5, 103)], color=PURPLE)
        self.lock_icon(164.5, 96.0)

        self.stage("C", "Optional target calibration", 98.7)
        self.card("anchors", 4, 103, 82, 15, PURPLE)
        self.card("calibration", 93, 103, 86.462, 15, PURPLE)
        for y in [106.5, 109.2, 111.9, 114.6]:
            self.circle(8.2, y, .65, "white", edge=PURPLE, lw=.7)
            self.circle(11.5, y, .65, "white", edge=PURPLE, lw=.7)
        self.text(17, 108.0, "8 target force measurements", size=9.5, weight="bold", region="anchors")
        self.text(17, 114.0, "2 anchors per geometry", size=8.5, region="anchors")
        self.arrow([(86, 110.5), (93, 110.5)], color=PURPLE, dashed=True)
        self.text(97, 108.0, "Optional calibration · frozen model", size=9.5, weight="bold", region="calibration")
        self.text(97, 114.0, "4 nonnegative output scales", size=8.5, region="calibration")
        self.text(175.5, 114.0, r"$\widehat F_{\mathrm{few}}=\gamma_g p$", size=9, ha="right", region="calibration")

        self.arrow([(4, 121.8), (12, 121.8)], lw=.8)
        self.text(14, 121.8, "Solid: inference", size=8, color=SECONDARY)
        self.arrow([(46, 121.8), (54, 121.8)], dashed=True, lw=.8)
        self.text(56, 121.8, "Dashed: fitting / selection", size=8, color=SECONDARY)
        self.text(179.462, 121.8, "No target solver labels", size=8, color=SECONDARY, ha="right")
        return self

    def inspect_text(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        inv = self.ax.transData.inverted()
        result, warnings = [], []
        for t, region in self.texts:
            bbox = t.get_window_extent(renderer)
            q = inv.transform([[bbox.x0, bbox.y0], [bbox.x1, bbox.y1]])
            left, right = sorted(q[:, 0])
            top, bottom = sorted(q[:, 1])
            row = {"text": t.get_text(), "font_size_pt": t.get_fontsize(),
                   "bbox_mm": [float(left), float(top), float(right), float(bottom)],
                   "region": region}
            result.append(row)
            if left < 0 or right > WIDTH or top < 0 or bottom > HEIGHT:
                warnings.append({"type": "outside_canvas", "text": t.get_text(), "bbox_mm": row["bbox_mm"]})
            if region:
                x, y, w, h = self.cards[region]
                if left < x + .8 or right > x + w - .8 or top < y + .5 or bottom > y + h - .5:
                    warnings.append({"type": "card_padding", "text": t.get_text(), "region": region,
                                     "bbox_mm": row["bbox_mm"]})
        for a, b in itertools.combinations(result, 2):
            l1, t1, r1, b1 = a["bbox_mm"]
            l2, t2, r2, b2 = b["bbox_mm"]
            if min(r1, r2) - max(l1, l2) > .15 and min(b1, b2) - max(t1, t2) > .15:
                warnings.append({"type": "text_overlap", "texts": [a["text"], b["text"]]})
        parser = MathTextParser("path")
        math_glyphs = []
        accents = []
        for text, _ in self.texts:
            if "$" not in text.get_text():
                continue
            parsed = parser.parse(text.get_text(), dpi=72, prop=text.get_fontproperties())
            for glyph in parsed.glyphs:
                # First three fields are stable across Matplotlib versions;
                # later fields differ. U+0302 is the fitted combining hat outline.
                row = {"unicode": int(glyph[2]), "font_size_pt": float(glyph[1])}
                (accents if glyph[2] == 0x0302 else math_glyphs).append(row)
        math_min = min(g["font_size_pt"] for g in math_glyphs)
        if math_min < MIN_FONT:
            warnings.append({"type": "undersized_math_glyph", "minimum_pt": math_min})
        return {"minimum_base_font_pt": min(t.get_fontsize() for t, _ in self.texts),
                "minimum_math_character_font_pt": math_min,
                "math_subscript_scale": _mathtext.SHRINK_FACTOR,
                "accent_outline_minimum_pt": min(g["font_size_pt"] for g in accents),
                "note": "All text and mathematical characters, including subscripts, are at least 8 pt. "
                        "Fitted combining hat outlines are decorations, not text; their font scaling is excluded.",
                "warnings": warnings, "text_items": result}


def insertion_snippet(relative_pdf):
    return r"""% Principal modular figure replacement only; retain the existing figure label.
% Native artwork: 183.462 x 124 mm. Include at text width, never shrink below it.
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{""" + relative_pdf + r"""}
\caption{Principal modular RBF surrogate, shown schematically in three stages.
(A) Source and synthetic solver labels train angle-specific SciPy
\texttt{RBFInterpolator} models. The selected cubic basis is $\phi(d)=d^3$;
the basis centres and stacked sheets are illustrative, not fitted states or
neural layers. Teacher selection compares source out-of-fold (OOF) assembled
forces with stored MATLAB totals. Eight source gain coefficients map MATLAB
total forces to measured total forces by
$\min_{\{a_g,b_g\}}\sum_{i\in\mathcal T}
[G_{g_i}(E_i)F_i^{\mathrm{MATLAB}}-F_i^{\mathrm{exp}}]^2$,
without regularization or nonnegativity constraints.
The blend $\alpha$ is selected on source OOF experimental loss.
(B) The frozen runtime path uses physical inputs and the fitted artifact.
The selected interpolators learn logarithmic unshielded column-force ratios
and tip angles divided by $360^\circ$; the displayed channels are decoded
$\widehat r_c$ and $\widehat\theta_{\mathrm{tip},c}$.
Here $\xi_E=\log_{10}(E/E_{\min})/\log_{10}(E_{\max}/E_{\min})$,
$Q=\tfrac12\rho C_{D,l}^{0}hLN_cU^2$,
$F_{\mathrm{stem}}=\tfrac12\rho C_{D,s}^{0}DHU^2$,
$S_1=S_3=1$, and
$S_2=0.4+0.6\,\operatorname{clip}
(|\widehat\theta_{\mathrm{tip},2}-\widehat\theta_{\mathrm{tip},1}|/120^\circ,0,1)$.
Thus $A=\widehat F_{\mathrm{assembly}}$ and
$p=\widehat F_{\mathrm{modular}}=[1-\alpha+\alpha G_g]A$,
where $G_g=(1-\xi_E)a_g+\xi_Eb_g$.
The original initial- and tip-angle conventions are retained.
The parameter bypass supplies dimensional and geometry quantities directly
to the fixed physics and $(\xi_E,g)$ to the correction.
The annotation $\alpha=0.91$ is the no-anchor transfer setting; conventional
splits select their own $\alpha$.
(C) After freezing the source model, eight experimental target anchors,
two per geometry, optionally determine four output scales,
$\gamma_g=\max(\sum_{i\in\mathcal A_g}p_i y_i/
\sum_{i\in\mathcal A_g}p_i^2,0)$, and
$\widehat F_{\mathrm{few}}=\gamma_g p$.
This step neither refits the source model nor uses target solver labels.
Solid arrows indicate inference; dashed arrows indicate fitting or selection.
The diagram presents an algorithm, not new empirical results.}
\label{fig:modular_architecture}
\end{figure*}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures/ai_framework_20261012")
    args = parser.parse_args()
    out = args.output.resolve()
    owned = (ROOT / "figures/ai_framework_20261012").resolve()
    if out != owned and owned not in out.parents:
        parser.error("Output must be inside the owned figures/ai_framework_20261012 directory.")
    if out.exists() and any(out.iterdir()):
        parser.error("Output is not empty. Use a fresh revision directory; never replace existing assets.")
    out.mkdir(parents=True, exist_ok=True)

    diagram = Diagram().draw()
    layout = diagram.inspect_text()
    pdf = out / "principal_modular_ai_framework.pdf"
    png = out / "principal_modular_ai_framework.png"
    svg = out / "principal_modular_ai_framework.svg"
    preview = out / "principal_modular_ai_framework_preview.png"
    common = {"Creator": "plot_ai_framework.py; matplotlib", "Title": "Principal modular RBF surrogate",
              "Subject": "Honest schematic of source learning, frozen inference, and optional target calibration"}
    diagram.fig.savefig(pdf, format="pdf", metadata=common)
    diagram.fig.savefig(png, dpi=600, metadata={"Title": common["Title"], "Description": common["Subject"]})
    diagram.fig.savefig(svg, format="svg", metadata={"Title": common["Title"], "Description": common["Subject"]})
    diagram.fig.savefig(preview, dpi=220)
    plt.close(diagram.fig)

    insert = out / "insertion_snippet.tex"
    insert.write_text(insertion_snippet(pdf.relative_to(ROOT).as_posix()), encoding="utf-8")
    (out / "layout_audit.json").write_text(json.dumps(layout, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Preserve the exact editable generator alongside the rendered version.
    shutil.copy2(__file__, out / "plot_ai_framework.py")
    tools = {}
    for executable, arguments in [("pdffonts", [str(pdf)]), ("pdfinfo", [str(pdf)]),
                                  ("pdftotext", ["-layout", str(pdf), "-"])]:
        tool = shutil.which(executable)
        if tool:
            run = subprocess.run([tool, *arguments], capture_output=True, text=True, check=True)
            tools[executable] = run.stdout
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "title": common["Title"], "type": "scientific algorithm schematic; no numerical experiment",
        "width_mm": WIDTH, "height_mm": HEIGHT, "dpi_png": 600,
        "font_family": "DejaVu Sans", "minimum_base_font_pt": layout["minimum_base_font_pt"],
        "minimum_math_character_font_pt": layout["minimum_math_character_font_pt"],
        "math_subscript_scale": layout["math_subscript_scale"],
        "accent_outline_minimum_pt": layout["accent_outline_minimum_pt"],
        "font_note": layout["note"], "vector_formats": ["pdf", "svg"],
        "pdf_fonttype": 42, "background": "white", "palette": palette_audit(),
        "matplotlib_version": matplotlib.__version__, "numpy_version": np.__version__,
        "python": sys.executable, "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256(__file__), "output_directory": str(out),
        "source_definitions": [{"path": str(ROOT / name), "sha256": sha256(ROOT / name)}
                               for name in ["manuscript.tex", "PUBLICATION_REVIEW_CRITERIA.md", "PUBLICATION_STYLE.md"]],
        "manuscript_scope": "Principal method sections and fig:modular_architecture only; no manuscript edits.",
        "scientific_fidelity": [
            "Angle-specific SciPy RBFInterpolator; selected cubic radial basis, not a neural network.",
            "Selected inputs are log10(Ca)/3 and normalized log stiffness xi_E.",
            "Force and angle channels display decoded values, after log-force and normalized-angle learning.",
            "Fixed dimensional force scale, fixed column shielding, and stem force assembly.",
            "Eight unconstrained unregularized source gain coefficients map MATLAB totals to measurements.",
            "Teacher uses source OOF MATLAB loss; alpha uses source OOF experimental loss.",
            "Alpha=.91 is specifically the no-anchor transfer setting.",
            "Eight target experimental anchors calibrate four nonnegative output scales after freezing.",
            "No target solver labels; original angle conventions retained.",
        ],
        "schematic_limitations": [
            "Basis-centre positions and symbolic plant geometry are illustrative and are not observations.",
            "The cubic response is an analytic basis icon, not a measured or fitted response curve.",
            "Offset flat sheets denote angle-specific interpolators, not neural layers or a quantitative 3D surface.",
            "Accent hues encode labelled stages; numerical-paper method-series colors are not reassigned.",
            "No model artifact was loaded, and no training, fitting, inference, or scientific result was produced.",
        ],
        "layout_warnings": layout["warnings"], "external_pdf_checks": tools,
        "human_visual_inspection": "Pending actual image opening after generation; recorded separately by the calling agent.",
        "reproduction_command": f"{sys.executable} {Path(__file__).resolve()} --output {owned / 'fresh_revision'}",
        "assets": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
                   for p in sorted(out.iterdir()) if p.is_file()},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "pdf": str(pdf), "png": str(png),
                      "preview": str(preview), "layout_warnings": layout["warnings"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
