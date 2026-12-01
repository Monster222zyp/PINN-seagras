#!/usr/bin/env python3
"""Render publication figures from saved regime JSON/CSV, without model imports.

Requires Python >=3.10, numpy, matplotlib, and Pillow. --output must not exist.
All source files are read only; their byte-for-byte copies and SHA-256 hashes
travel with the plots. No training, inference, calibration, or selection occurs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import platform
import shlex
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
from PIL import Image

PAPER = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PAPER.parent / "myproject/experiment_results/no_anchor_20261008/regime_comparison_v2"
DEFAULT_OUTPUT = PAPER / "figures/publication_20261012"
SOURCE_FILES = ("results.json", "predictions.csv", "six_group_test_metrics.csv", "six_group_test_summary.json")
SEEDS = (1, 7, 42, 123, 200)
GROUPS = tuple((material, width) for material in ("PVC", "Rguijiao", "guijiao") for width in (20, 10))
GEOMETRY = {0: (20, 0), 1: (20, 180), 2: (10, 0), 3: (10, 180)}
STYLE = {
    "matlab": {"color": "#2a78d6", "marker": "o", "linestyle": "--", "label": "MATLAB"},
    "modular": {"color": "#eb6834", "marker": "s", "linestyle": "-", "label": "Modular (no anchor)"},
    "few_anchor": {"color": "#873b9c", "marker": "^", "linestyle": "-.", "label": "Eight-anchor"},
}
HEIGHTS = {"target_curves": 130.0, "test_errors": 78.0, "normal_six_groups": 98.0}
WIDTH_MM = 183.462
DPI = 600
INK = "#222222"
GROUP_Y = (0.0, 1.0, 2.25, 3.25, 4.5, 5.5)
METHOD_Y = {"matlab": -0.145, "modular": 0.145}
SEED_Y = dict(zip(SEEDS, (-0.095, -0.0475, 0.0, 0.0475, 0.095)))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def metrics(rows, method):
    observed = np.array([float(row["F_exp"]) for row in rows])
    predicted = np.array([float(row[method]) for row in rows])
    require(len(observed) > 1 and np.isfinite(observed).all() and np.isfinite(predicted).all(), "Invalid metric inputs")
    error = predicted - observed
    return {"n": len(rows), "r2": float(1 - np.sum(error ** 2) / np.sum((observed - observed.mean()) ** 2)),
            "rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error)))}


def check_metrics(actual, saved, differences):
    require(actual["n"] == int(saved["n"]), "Metric sample count disagrees")
    for key in ("r2", "rmse", "mae"):
        delta = abs(actual[key] - float(saved[key]))
        differences.append(delta)
        require(delta < 1e-12, f"Saved {key} disagrees with pointwise data: {delta}")


def load_and_verify(source):
    raw = {name: (source / name).read_bytes() for name in SOURCE_FILES}
    report = json.loads(raw["results.json"])
    records = list(csv.DictReader(io.StringIO(raw["predictions.csv"].decode())))
    group_saved = list(csv.DictReader(io.StringIO(raw["six_group_test_metrics.csv"].decode())))
    summary_saved = json.loads(raw["six_group_test_summary.json"])
    target = [row for row in records if row["regime"] == "transfer"]
    normal = [row for row in records if row["regime"] == "normal"]
    require(len(records) == 316 and len(target) == 76 and len(normal) == 240, "Unexpected saved row counts")
    require({int(row["seed"]) for row in normal} == set(SEEDS), "Unexpected seeds")
    require(all(row["split"] == "test" for row in normal), "Conventional CSV contains non-test rows")
    require(len({int(row["row_id"]) for row in target}) == 76, "Repeated target row")
    require(len({(row["seed"], row["row_id"]) for row in normal}) == 240, "Repeated row within a split")
    differences = []
    target_points = []
    for geometry, (width, orientation) in GEOMETRY.items():
        rows = sorted((row for row in target if int(row["geometry"]) == geometry), key=lambda row: float(row["U"]))
        require(len(rows) == 19 and all(row["material"] == "Rguijiao" for row in rows), "Unexpected target curve")
        require(sum(row["split"] == "test" for row in rows) == 17, "Expected 17 common-test observations per curve")
        anchors = [float(row["U"]) for row in rows if row["split"] == "anchor"]
        require(anchors == [0.475, 0.5], "Anchor designation differs from approved specification")
        require(np.allclose([float(row["U"]) for row in rows], np.linspace(0.05, 0.5, 19), rtol=0, atol=1e-14), "Unexpected velocity grid")
        for row in rows:
            target_points.append({**row, "width_mm": width, "orientation_label": orientation})
    transfer_dots = []
    for subset, rows, methods in (
        ("common68", [row for row in target if row["split"] == "test"], tuple(STYLE)),
        ("target76", target, ("matlab", "modular")),
    ):
        for method in methods:
            saved_key = "no_anchor" if method == "modular" else method
            saved = report["transfer"][subset][saved_key]
            computed = metrics(rows, method)
            check_metrics(computed, saved["overall"], differences)
            for geometry in GEOMETRY:
                check_metrics(metrics([row for row in rows if int(row["geometry"]) == geometry], method), saved["curves"][str(geometry)], differences)
            transfer_dots.append({"regime": subset, "seed": "", "method": method, **computed})
    normal_entries = {int(entry["seed"]): entry for entry in report["normal"]}
    require(set(normal_entries) == set(SEEDS), "Unexpected result seeds")
    conventional_dots = []
    for seed in SEEDS:
        rows = [row for row in normal if int(row["seed"]) == seed]
        require(len(rows) == 48, "Expected 48 test rows per split")
        for method in ("matlab", "modular"):
            require(normal_entries[seed]["train"][method]["overall"]["n"] == 180, "Expected 180 training records")
            computed = metrics(rows, method)
            check_metrics(computed, normal_entries[seed]["test"][method]["overall"], differences)
            conventional_dots.append({"regime": "normal", "seed": seed, "method": method, **computed})
    saved_index = {(int(row["seed"]), row["material"], int(row["width_mm"]), row["method"]): row for row in group_saved}
    require(len(group_saved) == len(saved_index) == 60, "Expected 60 saved per-seed group metrics")
    summary_index = {(row["material"], row["width_mm"], row["method"]): row for row in summary_saved}
    require(len(summary_saved) == len(summary_index) == 12, "Expected 12 saved group summaries")
    group_metrics, intervals = [], []
    for group_index, (material, width) in enumerate(GROUPS):
        for method in ("matlab", "modular"):
            per_seed = []
            for seed in SEEDS:
                rows = [row for row in normal if int(row["seed"]) == seed and row["material"] == material and GEOMETRY[int(row["geometry"])][0] == width]
                require(len(rows) == 8, "Expected eight test rows per material-width group")
                for orientation in (0, 180):
                    require(sum(GEOMETRY[int(row["geometry"])][1] == orientation for row in rows) == 4, "Expected four test rows per orientation")
                computed = metrics(rows, method)
                check_metrics(computed, saved_index[seed, material, width, method], differences)
                per_seed.append(computed)
                group_metrics.append({"seed": seed, "material": material, "width_mm": width, "method": method, **computed,
                                      "y": GROUP_Y[group_index] + METHOD_Y[method] + SEED_Y[seed]})
            for metric in ("r2", "rmse", "mae"):
                values = np.array([value[metric] for value in per_seed])
                mean, sd = float(values.mean()), float(values.std(ddof=1))
                for key, actual in (("mean", mean), ("sd", sd)):
                    delta = abs(actual - summary_index[material, width, method][metric][key])
                    differences.append(delta)
                    require(delta < 1e-12, "Saved group summary disagrees with recomputation")
                if metric != "mae":
                    bounds = (0.84, 1.00) if metric == "r2" else (0.0, 0.28)
                    require(bounds[0] <= min(values.min(), mean - sd) and max(values.max(), mean + sd) <= bounds[1], "Value outside approved axis limits")
                    intervals.append({"material": material, "width_mm": width, "method": method, "metric": metric,
                                      "n_per_split": 8, "n_splits": 5, "mean": mean, "sample_sd": sd,
                                      "lower": mean - sd, "upper": mean + sd, "y": GROUP_Y[group_index] + METHOD_Y[method]})
    row_sets = {seed: {int(row["row_id"]) for row in normal if int(row["seed"]) == seed} for seed in SEEDS}
    overlaps = [{"seed_a": a, "seed_b": b, "shared_rows": len(row_sets[a] & row_sets[b])} for a, b in itertools.combinations(SEEDS, 2)]
    require(len(set.union(*row_sets.values())) == 155, "Unexpected unique conventional rows")
    require(min(row["shared_rows"] for row in overlaps) == 7 and max(row["shared_rows"] for row in overlaps) == 14, "Unexpected split overlap")
    curve_change = {}
    for subset in ("common68", "target76"):
        curve_change[subset] = {str(geometry): report["transfer"][subset]["no_anchor"]["curves"][str(geometry)]["rmse"] - report["transfer"][subset]["matlab"]["curves"][str(geometry)]["rmse"] for geometry in GEOMETRY}
        require(sum(change < 0 for change in curve_change[subset].values()) == 2, "Expected two improved and two worsened target curves")
    validation = {"max_absolute_metric_difference": max(differences), "scalar_metric_checks": len(differences),
                  "conventional_test_appearances": 240, "unique_conventional_test_rows": 155, "pairwise_split_overlap": overlaps,
                  "target_modular_minus_matlab_curve_rmse": curve_change}
    return raw, target_points, transfer_dots + conventional_dots, group_metrics, intervals, validation


def configure_style():
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#777777",
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True, "grid.color": "#dedede",
        "grid.linewidth": 0.35, "grid.linestyle": "-", "lines.linewidth": 1.2,
        "lines.markersize": 4.5, "lines.solid_capstyle": "round", "lines.dash_capstyle": "round",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 144, "savefig.dpi": DPI,
        "savefig.bbox": None, "figure.autolayout": False, "figure.constrained_layout.use": False,
    })


def canvas(name):
    return plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHTS[name] / 25.4))


def axes_mm(fig, left, bottom, width, height):
    w, h = np.array(fig.get_size_inches()) * 25.4
    return fig.add_axes((left / w, bottom / h, width / w, height / h))


def legend_handle(method, line=True, conventional=False):
    style = STYLE[method]
    label = "Modular" if conventional and method == "modular" else style["label"]
    return Line2D([], [], color=style["color"], marker=style["marker"],
                  linestyle=style["linestyle"] if line else "none", linewidth=1.2, markersize=4.5,
                  markeredgecolor="white", markeredgewidth=0.35, label=label)


def panel_letter(fig, ax, letter, dy_mm=2.5):
    box = ax.get_position()
    h = fig.get_figheight() * 25.4
    fig.text(box.x0 - 3.0 / WIDTH_MM, box.y1 + dy_mm / h, f"({letter})", fontsize=10,
             fontweight="bold", ha="right", va="bottom")


def dot(ax, x, y, method, size=4.5, **kwargs):
    style = STYLE[method]
    return ax.plot(x, y, linestyle="none", marker=style["marker"], color=style["color"],
                   markersize=size, markeredgecolor="white", markeredgewidth=0.35, **kwargs)


def render_target(rows):
    fig = canvas("target_curves")
    axes = []
    for geometry, (width, orientation) in GEOMETRY.items():
        row, col = divmod(geometry, 2)
        ax = axes_mm(fig, 18 + col * 84, 26.5 + (1 - row) * 53.0, 77, 40.5)
        if axes:
            ax.sharex(axes[0])
        if col:
            ax.sharey(axes[-1])
        axes.append(ax)
        curve = [r for r in rows if int(r["geometry"]) == geometry]
        u = np.array([float(r["U"]) for r in curve])
        anchors = np.array([r["split"] == "anchor" for r in curve])
        observed = np.array([float(r["F_exp"]) for r in curve])
        ymax = 2.6 if width == 20 else 1.8
        require(all(0 <= float(r[key]) <= ymax for r in curve for key in ("F_exp", *STYLE)), "Target values exceed axis limits")
        ax.axvspan(0.475, 0.500, color="#f1f1f1", zorder=0)
        for method, style in STYLE.items():
            # Exactly 19 stored ordinates; straight segments are visual guides only.
            ax.plot(u, [float(r[method]) for r in curve], color=style["color"], linestyle=style["linestyle"],
                    marker=style["marker"], markersize=2.7, markeredgewidth=0, linewidth=1.2, zorder=2)
        ax.plot(u[~anchors], observed[~anchors], linestyle="none", marker="o", color=INK,
                markersize=4.5, markeredgecolor="white", markeredgewidth=0.35, zorder=4)
        ax.plot(u[anchors], observed[anchors], linestyle="none", marker="D", color=INK,
                markerfacecolor="white", markeredgewidth=0.8, markersize=4.5, zorder=5)
        ax.set(xlim=(0.04, 0.515), ylim=(0, ymax), xticks=(0.1, 0.2, 0.3, 0.4, 0.5),
               yticks=(0, 0.5, 1.0, 1.5, 2.0, 2.5) if width == 20 else (0, 0.4, 0.8, 1.2, 1.6))
        ax.set_title(f"{width} mm; orientation label {orientation}", pad=7)
        ax.grid(axis="y")
        ax.tick_params(labelbottom=row == 1, labelleft=col == 0)
        if col == 0:
            ax.set_ylabel("Drag force (N)", labelpad=5)
        panel_letter(fig, ax, chr(97 + geometry))
    fig.text(0.537, 17 / 130, r"Current velocity, $U$ (m s$^{-1}$)", ha="center", va="center", fontsize=9)
    fig.legend(handles=[legend_handle(method) for method in STYLE], loc="center", bbox_to_anchor=(0.53, 10 / 130),
               ncol=3, frameon=False, handlelength=3, columnspacing=2.0)
    observations = [Line2D([], [], color=INK, marker="o", linestyle="none", markersize=4.5, label="Experiment (common test)"),
                    Line2D([], [], color=INK, marker="D", markerfacecolor="white", markeredgewidth=0.8,
                           linestyle="none", markersize=4.5, label="Calibration anchors")]
    fig.legend(handles=observations, loc="center", bbox_to_anchor=(0.53, 4 / 130), ncol=2,
               frameon=False, handlelength=1.5, columnspacing=2.5)
    return fig


def render_errors(rows):
    fig = canvas("test_errors")
    titles = ("Common target, $n=68$", "Full target, $n=76$", "Conventional, $n=48$/split")
    for i, (regime, title) in enumerate(zip(("common68", "target76", "normal"), titles)):
        ax = axes_mm(fig, 20 + i * 61, 23, 37, 39.5)
        selected = [row for row in rows if row["regime"] == regime]
        if regime != "normal":
            methods = tuple(STYLE) if regime == "common68" else ("matlab", "modular")
            for j, method in enumerate(methods):
                row = next(row for row in selected if row["method"] == method)
                dot(ax, row["rmse"], j, method, zorder=3)
                ax.annotate(f"{row['rmse']:.4f}", (row["rmse"], j), xytext=(5, 0),
                            textcoords="offset points", fontsize=8.5, va="center")
            ax.set(yticks=range(len(methods)), yticklabels=["MATLAB", "Modular", "Eight-anchor"][:len(methods)], ylim=(2.6, -0.6))
        else:
            for j, seed in enumerate(SEEDS):
                values = {row["method"]: row["rmse"] for row in selected if row["seed"] == seed}
                ax.plot([values["matlab"], values["modular"]], [j, j], color="#b8b8b8", linewidth=0.6, zorder=1)
                for method in ("matlab", "modular"):
                    dot(ax, values[method], j, method, zorder=3)
            ax.set(yticks=range(5), yticklabels=[f"Seed {seed}" for seed in SEEDS], ylim=(4.6, -0.6))
        require(all(0.08 <= row["rmse"] <= 0.165 for row in selected), "RMSE dot falls outside shared scale")
        ax.set(xlim=(0.08, 0.165), xticks=(0.08, 0.10, 0.12, 0.14, 0.16), xlabel="Test RMSE (N)")
        ax.set_title(title, pad=8, fontsize=9)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=4)
        panel_letter(fig, ax, chr(97 + i), dy_mm=8)
    fig.legend(handles=[legend_handle(method, line=False, conventional=True) for method in STYLE], loc="center",
               bbox_to_anchor=(0.53, 5.5 / 78), frameon=False, ncol=3, handlelength=1.4, columnspacing=2.5)
    return fig


def render_groups(seed_rows, intervals):
    fig = canvas("normal_six_groups")
    for i, (metric, title, bounds, ticks) in enumerate((
        ("r2", r"$R^2$", (0.84, 1.00), (0.84, 0.88, 0.92, 0.96, 1.00)),
        ("rmse", "RMSE (N)", (0, 0.28), (0, 0.05, 0.10, 0.15, 0.20, 0.25)),
    )):
        ax = axes_mm(fig, 33 + i * 79, 19.5, 67, 64)
        for row in seed_rows:
            dot(ax, row[metric], row["y"], row["method"], size=2.8, alpha=0.28, zorder=2)
        for row in (row for row in intervals if row["metric"] == metric):
            style = STYLE[row["method"]]
            ax.errorbar(row["mean"], row["y"], xerr=row["sample_sd"], fmt=style["marker"],
                        color=style["color"], markersize=4.5, markeredgecolor="white", markeredgewidth=0.35,
                        elinewidth=0.8, capsize=2, capthick=0.8, zorder=3)
        ax.set(xlim=bounds, xticks=ticks, ylim=(6.05, -0.55), yticks=GROUP_Y,
               yticklabels=[f"{material}, {width} mm" for material, width in GROUPS] if i == 0 else [""] * 6)
        ax.set_title(title, fontsize=9, pad=8)
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0, pad=6)
        ax.spines["left"].set_visible(False)
        panel_letter(fig, ax, chr(97 + i), dy_mm=2.5)
    fig.legend(handles=[legend_handle(method, line=False, conventional=True) for method in ("matlab", "modular")],
               loc="center", bbox_to_anchor=(0.53, 6 / 98), ncol=2, frameon=False, handlelength=1.5, columnspacing=3)
    return fig


def save_figure(fig, output, name):
    # Never use bbox_inches='tight': it would alter the prescribed print size.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            require(box.x0 >= bounds.x0 - 0.5 and box.y0 >= bounds.y0 - 0.5 and
                    box.x1 <= bounds.x1 + 0.5 and box.y1 <= bounds.y1 + 0.5,
                    f"Text outside {name} canvas: {text.get_text()!r}")
    for extension in ("pdf", "png"):
        path = output / f"{name}.{extension}"
        with path.open("xb") as file:
            kwargs = {"metadata": {"Title": name, "Creator": "plot_publication_figures.py", "CreationDate": None, "ModDate": None}} if extension == "pdf" else {}
            fig.savefig(file, format=extension, dpi=DPI, bbox_inches=None, **kwargs)
    plt.close(fig)
    with Image.open(output / f"{name}.png") as image:
        expected = (WIDTH_MM / 25.4 * DPI, HEIGHTS[name] / 25.4 * DPI)
        require(all(abs(actual - desired) < 1 for actual, desired in zip(image.size, expected)), "PNG size changed")
        info = {"width_mm": WIDTH_MM, "height_mm": HEIGHTS[name], "png_pixels": list(image.size), "png_dpi": list(image.info["dpi"])}
    return info


def write_csv(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Saved regime_comparison_v2 JSON/CSV directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New directory; existing paths are refused, including empty directories")
    args = parser.parse_args()
    source, output = args.source.expanduser().resolve(), args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"Refusing to overwrite existing output path: {output}. Choose a fresh --output directory.")
    raw, target, errors, seeds, intervals, verification = load_and_verify(source)
    configure_style()
    output.mkdir(parents=True, exist_ok=False)
    for name, content in raw.items():
        with (output / name).open("xb") as file:
            file.write(content)
    write_csv(output / "target_curves_data.csv", target)
    write_csv(output / "test_errors_data.csv", errors)
    write_csv(output / "normal_six_groups_seed_data.csv", seeds)
    write_csv(output / "normal_six_groups_intervals.csv", intervals)
    dimensions = {}
    for name, figure in (("target_curves", render_target(target)), ("test_errors", render_errors(errors)),
                         ("normal_six_groups", render_groups(seeds, intervals))):
        dimensions[name] = save_figure(figure, output, name)
    for name, content in raw.items():
        require((source / name).read_bytes() == content, f"Source changed during rendering: {name}")
    metadata = {
        "schema_version": 1, "source_directory": str(source), "output_directory": str(output),
        "reproduce_command": shlex.join([sys.executable, str(Path(__file__).resolve()), "--source", str(source), "--output", str(output)]),
        "overwrite_policy": "Output directory must not exist; all written files use exclusive creation. For another run choose a fresh --output.",
        "source_sha256": {name: sha256(content) for name, content in raw.items()},
        "script_sha256": sha256(Path(__file__).read_bytes()),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__, "backend": matplotlib.get_backend()},
        "font": {"family": "STIXGeneral", "path": font_manager.findfont("STIXGeneral"), "pdf_fonttype": 42,
                 "labels_headers_pt": 9, "ticks_legends_pt": 8.5, "panel_letters_pt": 10},
        "dimensions": dimensions, "style": STYLE,
        "palette": {"surface": "#ffffff", "categorical_pairs": "all", "validator": "dataviz/scripts/validate_palette.js",
                    "observed_validation": "PASS all checks on white: lightness, chroma, all-pairs CVD (minimum 9.7; tritan 20.6), normal vision (minimum 18.8), all mark contrasts >= 3:1.",
                    "secondary_encoding": "Distinct line styles and markers, labeled legends, and complete CSV numerical companions."},
        "geometry_mapping": {str(key): {"width_mm": value[0], "orientation_label": value[1]} for key, value in GEOMETRY.items()},
        "geometry_mapping_provenance": "Existing saved-results plotting script plot_regime_comparison.py and manuscript geometry ordering; no original angles changed.",
        "figures": {
            "target_curves": {"data": "target_curves_data.csv", "row_filter": "predictions.csv: regime == transfer; 76 rows sorted by geometry then U",
                              "panel_order": [0, 1, 2, 3], "model_columns": list(STYLE), "observation_column": "F_exp",
                              "common_test": "split == test: 68 total, 17 per panel; excludes all anchors for all methods",
                              "anchors": "split == anchor: 8 total, 2 per panel; U = 0.475 and 0.500 m/s; open black diamonds",
                              "line_semantics": "Connect the 19 saved predictions per curve only; no smoothing, fitting, interpolation, or extra predictions.",
                              "target76": "Separate full-target evaluation for MATLAB and no-anchor modular only; no calibrated target76 score.",
                              "axis_limits": {"velocity_m_s": [0.04, 0.515], "force_20mm_N": [0, 2.6], "force_10mm_N": [0, 1.8]},
                              "shading_m_s": [0.475, 0.500]},
            "test_errors": {"data": "test_errors_data.csv", "metric": "rmse", "all_points": 15,
                            "transfer_rows": "Five overall estimates from common68 (3 methods) and target76 (2 methods), verified against results.json",
                            "conventional_rows": "Ten pooled estimates from normal[*].test for MATLAB/modular; 48 rows per split",
                            "seed_order": list(SEEDS), "horizontal_limits_N": [0.08, 0.165], "direct_labels": "Only five transfer estimates, four decimals",
                            "connector_semantics": "Each gray line joins the two methods on identical rows within one split."},
            "normal_six_groups": {"seed_data": "normal_six_groups_seed_data.csv", "interval_data": "normal_six_groups_intervals.csv",
                                  "metrics": ["r2", "rmse"], "group_order": [list(group) for group in GROUPS], "seed_order": list(SEEDS),
                                  "aggregation": "Unweighted mean of five per-split group metrics; sample SD uses ddof=1; horizontal intervals are mean +/- sample SD, not standard errors or confidence intervals.",
                                  "counts": "180 training/48 test rows per split; 8 test rows per material-width group, 4 per orientation",
                                  "individual_marks": "Faint, smaller seed markers use fixed vertical offsets; there is no random jitter or seed selection.",
                                  "group_y": list(GROUP_Y), "method_y_offsets": METHOD_Y, "seed_y_offsets": SEED_Y,
                                  "r2_limits": [0.84, 1.00], "rmse_limits_N": [0, 0.28]}},
        "formulas": {"rmse": "sqrt(mean((prediction - observation)^2))", "r2": "1 - sum((prediction - observation)^2) / sum((observation - mean(observation))^2)", "mae": "mean(abs(prediction - observation))"},
        "scientific_boundaries": ["All comparisons are exploratory.", "Five overlapping conventional splits measure partition variation, not uncertainty from independent experiments.",
                                  "Source and synthetic solver labels are used during training; no-anchor inference itself requires no MATLAB.",
                                  "Optional eight-anchor calibration changes frozen output scales; common68 excludes every calibration anchor for all methods.",
                                  "No fitting, inference, calibration, or model/seed selection is performed by this script.",
                                  "Modular improves two target curves and worsens two relative to MATLAB, on both common68 and target76.",
                                  "PVC20 is an exception: MATLAB/modular mean RMSE 0.2085/0.2105 N and mean R2 0.9640/0.9633."],
        "verification": verification,
    }
    metadata["generated_sha256"] = {path.name: sha256(path.read_bytes()) for path in sorted(output.iterdir()) if path.is_file()}
    with (output / "figure_metadata.json").open("x") as file:
        json.dump(metadata, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({"output": str(output), "dimensions": dimensions, "verification": verification}, indent=2))


if __name__ == "__main__":
    main()
