#!/usr/bin/env python3
"""Draw the publication framework using only fixed text and vector geometry.

No data, model artifact, solver, fitting, or prediction is loaded or executed.
Coordinates are millimetres from the upper-left corner of a fixed print canvas.
An existing output directory is always refused, even if it is empty.

Example (choose a fresh revision directory):
  /Users/zyp/miniforge3/bin/python scripts/plot_framework.py \
      --output figures/framework_20261012_restrained/revision_01
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.path import Path as MplPath
import numpy as np
from PIL import Image

SCRIPT = Path(__file__).resolve()
ROOT = next(parent for parent in SCRIPT.parents if (parent / "manuscript.tex").is_file())
OWNED = ROOT / "figures/framework_20261012_restrained"
WIDTH_MM, HEIGHT_MM = 183.462, 90.0
INK, SECONDARY, RULE = "#222222", "#444444", "#8a8a8a"
MIN_TEXT_PT, MATH_PT = 8.0, 11.5
POPPLER = Path("/opt/homebrew/bin")

plt.rcParams.update({
    "font.family": "STIXGeneral", "font.size": 8.7,
    "mathtext.fontset": "stix", "text.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.transparent": False,
    "path.simplify": False,
})

CAPTION = r"""Physics-structured modular RBF surrogate. Source and synthetic solver labels train angle-specific responses; source out-of-fold (OOF) error against MATLAB totals selects the teacher. Eight unconstrained gain coefficients map source MATLAB totals to measured forces, and source OOF experimental loss selects the blend $\alpha$. The decoded outputs are normalized unshielded column force $\widehat r_c$ and tip angle $\widehat\theta_{\mathrm{tip},c}$; $\xi_E$ denotes normalized logarithmic stiffness. Fixed column-force scaling $Q$, shielding $S_c$, and stem drag assemble $A$. The source gain is $G_g=(1-\xi_E)a_g+\xi_Eb_g$, and $p$ is the corrected total force. Direct input connections supply scale and geometry to assembly and $(\xi_E,g)$ to the gain. Optional calibration freezes the source model and fits four nonnegative output scales to eight target measurements, two per geometry. Solid arrows denote inference; dashed arrows denote fitting or selection. Target solver labels are excluded, and original angle conventions are retained."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contrast(foreground: str, background: str = "#ffffff") -> float:
    def luminance(value):
        rgb = np.asarray(colors.to_rgb(value))
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        return float(linear @ [0.2126, 0.7152, 0.0722])
    low, high = sorted([luminance(foreground), luminance(background)])
    return (high + .05) / (low + .05)


def segment_rect_distance(start, end, bbox) -> float:
    """Exact axis-aligned connector-to-label distance in millimetres."""
    left, top, right, bottom = bbox
    x0, y0 = start
    x1, y1 = end
    assert x0 == x1 or y0 == y1, "Only orthogonal connectors are drawn."
    seg_left, seg_right = sorted([x0, x1])
    seg_top, seg_bottom = sorted([y0, y1])
    dx = max(left - seg_right, seg_left - right, 0)
    dy = max(top - seg_bottom, seg_top - bottom, 0)
    return float(np.hypot(dx, dy))


class Framework:
    def __init__(self):
        self.fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), dpi=220)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, WIDTH_MM)
        self.ax.set_ylim(HEIGHT_MM, 0)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.texts = []
        self.connectors = []
        self.rules = []
        self.regions = {
            "inputs": (4, 30, 35, 59),
            "rbf": (42, 30, 85, 59),
            "physics": (91, 30, 132, 59.8),
            "correction": (139, 30, 177, 59),
        }

    def text(self, name, x, y, value, *, size=8.7, weight="normal", ha="center",
             color=INK, region=None):
        assert size >= MIN_TEXT_PT
        item = self.ax.text(x, y, value, fontsize=size, fontweight=weight,
                            color=color, ha=ha, va="center", zorder=5)
        self.texts.append((name, item, region))
        return item

    def rule(self, start, end):
        self.ax.add_line(Line2D([start[0], end[0]], [start[1], end[1]],
                               color=RULE, linewidth=.45, solid_capstyle="butt", zorder=1))
        self.rules.append([start, end])

    def connector(self, name, points, *, dashed=False, arrow=True, linewidth=.65):
        line_color = SECONDARY if dashed else INK
        if arrow:
            path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
            self.ax.add_patch(FancyArrowPatch(
                path=path, arrowstyle="-|>", mutation_scale=6.0,
                linewidth=linewidth, edgecolor=line_color, facecolor=line_color,
                linestyle=(0, (3.2, 2.5)) if dashed else "solid",
                capstyle="butt", joinstyle="miter", zorder=2))
        else:
            x, y = zip(*points)
            self.ax.add_line(Line2D(x, y, linewidth=linewidth, color=line_color,
                                   solid_capstyle="butt", solid_joinstyle="miter", zorder=2))
        self.connectors.append({"name": name, "points_mm": points,
                                "role": "fitting_or_selection" if dashed else "inference",
                                "arrow": arrow})

    def draw(self):
        # Two fitting annotations. Each arrow terminates above its own stage.
        self.text("solver_labels", 63.5, 5.8, "Source + synthetic solver labels", size=9.2, weight="bold")
        self.text("teacher_selection_1", 63.5, 10.8, "Fit responses; source OOF MATLAB", color=SECONDARY)
        self.text("teacher_selection_2", 63.5, 15.4, "error selects teacher", color=SECONDARY)
        self.text("gain_labels", 148.0, 5.8, "Source MATLAB totals + measurements", size=9.2, weight="bold")
        self.text("gain_fit", 148.0, 10.8, "Fit 8 unconstrained gain coefficients", color=SECONDARY)
        self.text("blend_selection", 148.0, 15.4, "Select α on source OOF experiment loss", color=SECONDARY)
        self.connector("fit_and_select_rbf", [(63.5, 18.7), (63.5, 28.8)], dashed=True)
        self.connector("fit_gain_select_blend", [(158, 18.7), (158, 28.8)], dashed=True)

        # Four aligned, open stages. The short rules provide alignment, not boxes.
        headings = [
            ("inputs", 19.5, "Physical inputs", 4, 35),
            ("rbf", 63.5, "Angle-specific RBFs", 42, 85),
            ("physics", 111.5, "Fixed physics", 91, 132),
            ("correction", 158, "Source correction", 139, 177),
        ]
        for name, x, title, left, right in headings:
            self.text(name + "_heading", x, 32.5, title, size=10.5, weight="bold", region=name)
            self.rule((left, 36.2), (right, 36.2))

        self.text("physical_quantities", 19.5, 41.6, "Flow, stiffness, geometry", size=8.5, region="inputs")
        self.text("initial_angles", 19.5, 47.4, "Initial leaf angles", region="inputs")
        self.text("physical_symbols", 19.5, 55, r"$U,E,h,\theta_c,\ldots$", size=MATH_PT, region="inputs")

        self.text("selected_coordinates", 63.5, 41.6,
                  r"$\mathbf{z}=(\log_{10}Ca/3,\,\xi_E)$", size=MATH_PT, region="rbf")
        self.text("decoded_response_names", 63.5, 47.4, "Normalized force · tip angle", region="rbf")
        self.text("decoded_responses", 63.5, 55,
                  r"$\widehat r_c,\;\widehat\theta_{\mathrm{tip},c}$", size=MATH_PT, region="rbf")

        self.text("scale_and_shielding", 111.5, 41.6, "Force scale · shielding", region="physics")
        self.text("stem_drag", 111.5, 47.4, "Rigid-stem drag", region="physics")
        self.text("assembly", 111.5, 55,
                  r"$A=F_{\mathrm{stem}}+\sum_c S_cQ\widehat r_c$", size=MATH_PT, region="physics")

        self.text("source_gain", 158, 41.6, "Stiffness-dependent gain", region="correction")
        self.text("total_force", 158, 47.4, "Total force", region="correction")
        self.text("prediction", 158, 55, r"$p=[1-\alpha+\alpha G_g]A$", size=MATH_PT, region="correction")

        self.connector("physical_to_rbf", [(35.4, 55), (41.6, 55)])
        self.connector("responses_to_physics", [(85.4, 55), (90.6, 55)])
        self.connector("assembly_to_correction", [(132.4, 55), (138.6, 55)])

        # One physical-input bypass, with separately labelled destinations.
        self.connector("physical_input_bypass", [(19.5, 58.6), (19.5, 64.5), (148, 64.5)], arrow=False)
        self.connector("geometry_to_assembly", [(111.5, 64.5), (111.5, 60.2)])
        self.connector("stiffness_geometry_to_gain", [(148, 64.5), (148, 60.2)])
        self.ax.add_patch(Circle((111.5, 64.5), .32, facecolor=INK, edgecolor="none", zorder=3))
        self.text("assembly_bypass_label", 67, 61.4, "Scale and geometry", color=SECONDARY)
        self.text("gain_bypass_label", 135.5, 61.4, r"$\xi_E,\,g$", size=MATH_PT, color=SECONDARY)

        # Optional calibration is a separate lower branch; the source path is fixed.
        self.text("optional_calibration", 4, 75.4, "Optional target calibration", size=10.0, weight="bold", ha="left")
        self.text("frozen_source_model", 4, 82.2, "Source model frozen", ha="left", color=SECONDARY)
        self.text("target_anchors", 80, 75.4, "8 target measurements", size=9.2)
        self.text("anchor_allocation", 80, 82.2, "2 per geometry", color=SECONDARY)
        self.text("target_gains", 144.5, 75.4, "4 nonnegative gains", size=9.2)
        self.text("calibrated_prediction", 144.5, 82.2,
                  r"$\widehat F_{\mathrm{few}}=\gamma_g p$", size=MATH_PT)
        self.connector("fit_target_gains", [(101, 77.7), (122.5, 77.7)], dashed=True)
        self.connector("frozen_prediction_to_calibration",
                       [(175.8, 55), (179.5, 55), (179.5, 82.2), (156.8, 82.2)])
        self.text("frozen_prediction_label", 176.8, 70.6, r"$p$", size=MATH_PT)
        return self

    def inspect(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        inv = self.ax.transData.inverted()
        items, warnings = [], []
        for name, text, region in self.texts:
            bbox = text.get_window_extent(renderer)
            corners = inv.transform([[bbox.x0, bbox.y0], [bbox.x1, bbox.y1]])
            left, right = sorted(corners[:, 0])
            top, bottom = sorted(corners[:, 1])
            bounds = [float(left), float(top), float(right), float(bottom)]
            items.append({"name": name, "text": text.get_text(), "font_size_pt": text.get_fontsize(),
                          "bbox_mm": bounds, "region": region})
            if left < 0 or right > WIDTH_MM or top < 0 or bottom > HEIGHT_MM:
                warnings.append({"type": "outside_canvas", "name": name})
            if region:
                x0, y0, x1, y1 = self.regions[region]
                if left < x0 or right > x1 or top < y0 or bottom > y1:
                    warnings.append({"type": "outside_stage", "name": name, "bbox_mm": bounds})
        for a, b in itertools.combinations(items, 2):
            l1, t1, r1, b1 = a["bbox_mm"]
            l2, t2, r2, b2 = b["bbox_mm"]
            if min(r1, r2) > max(l1, l2) and min(b1, b2) > max(t1, t2):
                warnings.append({"type": "text_overlap", "names": [a["name"], b["name"]]})

        clearances = []
        for connector in self.connectors:
            for start, end in zip(connector["points_mm"], connector["points_mm"][1:]):
                for item in items:
                    distance = segment_rect_distance(start, end, item["bbox_mm"])
                    clearances.append({"connector": connector["name"], "label": item["name"],
                                       "distance_mm": distance})
                    if distance < .4:
                        warnings.append({"type": "connector_near_text", **clearances[-1]})
        for start, end in self.rules:
            for item in items:
                if segment_rect_distance(start, end, item["bbox_mm"]) < .4:
                    warnings.append({"type": "rule_near_text", "name": item["name"]})

        parser = MathTextParser("path")
        characters, accents = [], []
        for name, text, _ in self.texts:
            if "$" not in text.get_text():
                continue
            parsed = parser.parse(text.get_text(), dpi=72, prop=text.get_fontproperties())
            for glyph in parsed.glyphs:
                row = {"label": name, "unicode": int(glyph[2]), "size_pt": float(glyph[1])}
                (accents if glyph[2] == 0x0302 else characters).append(row)
        minimum_math = min(glyph["size_pt"] for glyph in characters)
        if minimum_math < MIN_TEXT_PT - 1e-8:
            warnings.append({"type": "math_character_below_8pt", "size_pt": minimum_math})
        english_text = " ".join(re.sub(r"\$[^$]*\$", "", text.get_text()) for _, text, _ in self.texts)
        return {
            "canvas_mm": [WIDTH_MM, HEIGHT_MM],
            "minimum_base_font_pt": min(text.get_fontsize() for _, text, _ in self.texts),
            "minimum_math_character_font_pt": minimum_math,
            "math_sizing": "Standard STIX/mathtext subscript scaling; no shrink-factor override.",
            "combining_accents_excluded_from_character_size_check": len(accents),
            "english_word_count": len(re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)?", english_text)),
            "minimum_connector_to_text_distance_mm": min(x["distance_mm"] for x in clearances),
            "closest_connector_label_pairs": sorted(clearances, key=lambda x: x["distance_mm"])[:12],
            "connector_text_clearance_threshold_mm": .4,
            "warnings": warnings, "text_items": items, "connectors": self.connectors,
            "junctions": [{"at_mm": [111.5, 64.5], "purpose": "Physical-input branch to assembly"}],
        }


def tool(name: str) -> str:
    candidate = POPPLER / name
    resolved = str(candidate) if candidate.is_file() else shutil.which(name)
    if not resolved:
        raise RuntimeError(f"Required PDF verification tool not found: {name}")
    return resolved


def run_tool(name, arguments):
    result = subprocess.run([tool(name), *map(str, arguments)], check=True, capture_output=True, text=True)
    return result.stdout


def write_json(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, ensure_ascii=False)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if OWNED.resolve() not in out.parents:
        parser.error(f"Output must be a fresh directory under {OWNED}.")
    if out.exists():
        parser.error("Output directory already exists; choose a fresh revision. No asset was changed.")
    # Check required external tools before creating output.
    for name in ("pdffonts", "pdfinfo", "pdftotext", "pdfimages", "pdftoppm"):
        tool(name)
    diagram = Framework().draw()
    layout = diagram.inspect()
    if layout["warnings"]:
        print(json.dumps(layout["warnings"], indent=2))
        raise SystemExit("Layout check failed before export.")
    out.mkdir(parents=True, exist_ok=False)

    title = "Physics-structured modular RBF surrogate"
    subject = "Source fitting, fixed physical force assembly, and optional target calibration"
    diagram.fig.savefig(out / "framework.pdf", format="pdf",
                        metadata={"Title": title, "Subject": subject, "Creator": "plot_framework.py; Matplotlib"})
    diagram.fig.savefig(out / "framework.png", dpi=600,
                        metadata={"Title": title, "Description": subject})
    diagram.fig.savefig(out / "framework.svg", format="svg",
                        metadata={"Title": title, "Description": subject})
    diagram.fig.savefig(out / "framework_preview.png", dpi=220)
    plt.close(diagram.fig)
    shutil.copy2(SCRIPT, out / "plot_framework.py")
    (out / "proposed_caption.txt").write_text(CAPTION + "\n", encoding="utf-8")
    write_json(out / "layout_checks.json", layout)

    contrast_checks = {
        "surface": "#ffffff", "palette_type": "Monochrome; no categorical color encoding or accent.",
        "text": {value: contrast(value) for value in [INK, SECONDARY]},
        "minimum_text_contrast": min(contrast(INK), contrast(SECONDARY)),
        "text_contrast_threshold": 4.5,
        "connector_contrast": {value: contrast(value) for value in [INK, SECONDARY]},
        "light_rule_contrast": contrast(RULE), "graphical_contrast_threshold": 3.0,
        "pass": min(contrast(INK), contrast(SECONDARY)) >= 4.5 and contrast(RULE) >= 3,
        "meaning_without_color": "Stage labels, explicit equations, solid inference arrows, dashed fitting arrows.",
        "categorical_CVD_check": "Not applicable: no hue encodes a series or process category.",
    }
    write_json(out / "contrast_checks.json", contrast_checks)

    pdf = out / "framework.pdf"
    pdf_checks = {name: run_tool(name, arguments) for name, arguments in [
        ("pdfinfo", [pdf]), ("pdffonts", [pdf]),
        ("pdftotext", ["-layout", pdf, "-"]), ("pdfimages", ["-list", pdf]),
    ]}
    render_command = [tool("pdftoppm"), "-r", "220", "-png", "-singlefile", str(pdf), str(out / "framework_pdf_render")]
    subprocess.run(render_command, check=True, capture_output=True, text=True)
    pdf_checks["independent_render_command"] = shlex.join(render_command)
    pdf_checks["independent_render_path"] = str(out / "framework_pdf_render.png")
    write_json(out / "pdf_checks.json", pdf_checks)

    svg = ET.parse(out / "framework.svg")
    svg_text_nodes = len(svg.findall(".//{http://www.w3.org/2000/svg}text"))
    svg_images = len(svg.findall(".//{http://www.w3.org/2000/svg}image"))
    assets = {}
    for path in sorted(out.iterdir()):
        entry = {"sha256": sha256(path), "bytes": path.stat().st_size}
        if path.suffix == ".png":
            with Image.open(path) as image:
                entry["pixels"] = list(image.size)
                entry["dpi"] = list(image.info.get("dpi", []))
        assets[path.name] = entry
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "title": title,
        "width_mm": WIDTH_MM, "height_mm": HEIGHT_MM, "fixed_canvas_no_bbox_tight": True,
        "png_dpi": 600, "font_family": "STIXGeneral", "math_fontset": "stix",
        "minimum_base_font_pt": layout["minimum_base_font_pt"],
        "minimum_math_character_font_pt": layout["minimum_math_character_font_pt"],
        "english_word_count": layout["english_word_count"],
        "svg_text_nodes": svg_text_nodes, "svg_embedded_images": svg_images,
        "editable_svg_text": True,
        "svg_font_note": "Text remains editable; STIXGeneral and Matplotlib's STIX math fonts must be available to an SVG editor.",
        "pdf_fonttype": 42, "background": "white", "contrast": contrast_checks,
        "generation_command": shlex.join([sys.executable, str(SCRIPT), "--output", str(out)]),
        "reproduction_note": "Use the same command with a new output directory; existing directories are refused.",
        "python": sys.executable, "matplotlib_version": matplotlib.__version__,
        "numpy_version": np.__version__, "script_path": str(SCRIPT), "script_sha256": sha256(SCRIPT),
        "output_directory": str(out),
        "layout_warnings": layout["warnings"],
        "minimum_connector_to_text_distance_mm": layout["minimum_connector_to_text_distance_mm"],
        "scientific_scope": [
            "Angle-specific radial basis interpolation with selected log10(Ca)/3 and xi_E coordinates.",
            "Decoded normalized unshielded column forces and tip angles enter fixed scaling, shielding, and stem assembly.",
            "Source OOF MATLAB error selects the teacher; source OOF experimental loss selects alpha.",
            "Eight unconstrained source gain coefficients map stored MATLAB totals to source measured forces.",
            "Physical inputs also enter force assembly and the stiffness/geometry-dependent source gain directly.",
            "Optional calibration freezes the source model; eight measurements (two per geometry) fit four nonnegative gains.",
            "No target solver labels; original angles and all numerical results remain untouched.",
        ],
        "execution_scope": "Only fixed drawing geometry and publication checks; no fitting, solver calls, data edits, or model inference.",
        "visual_review": "Inspect framework_pdf_render.png independently after generation; report findings separately.",
        "assets": assets,
    }
    write_json(out / "metadata.json", metadata)
    print(json.dumps({"output": str(out), "pdf": str(pdf), "independent_render": str(out / "framework_pdf_render.png"),
                      "canvas_mm": [WIDTH_MM, HEIGHT_MM], "words": layout["english_word_count"],
                      "minimum_math_pt": layout["minimum_math_character_font_pt"],
                      "minimum_connector_clearance_mm": layout["minimum_connector_to_text_distance_mm"],
                      "layout_warnings": layout["warnings"]}, indent=2))


if __name__ == "__main__":
    main()
