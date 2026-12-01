#!/usr/bin/env python3
"""Draw conventional-evaluation differences from saved test results only.

No model loading, fitting, inference, solver calls, or source mutation. The detail
is selected descriptively AFTER inspecting test metrics; all six groups remain in
the overview. Existing --output directories, including empty ones, are refused.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import platform
import shlex
import subprocess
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
DEFAULT_OUTPUT = PAPER / "figures/method_differences_20261012/revision_01"
SOURCES = ("predictions.csv", "six_group_test_metrics.csv", "six_group_test_summary.json", "results.json")
SEEDS = (1, 7, 42, 123, 200)
GROUPS = tuple((m, w) for m in ("PVC", "Rguijiao", "guijiao") for w in (20, 10))
GEOMETRY = {0: (20, 0), 1: (20, 180), 2: (10, 0), 3: (10, 180)}
WIDTH_MM = 183.462
HEIGHT_MM = {"normal_group_gains": 101.0, "normal_group_detail": 150.0}
DPI = 600
INK, MUTED = "#222222", "#777777"
BLUE, ORANGE = "#2a78d6", "#eb6834"
GROUP_Y = (0.0, 1.0, 2.25, 3.25, 4.5, 5.5)
SEED_Y = dict(zip(SEEDS, (-0.30, -0.18, -0.06, 0.06, 0.18)))
MEAN_Y = 0.34
U_OFFSET = dict(zip(SEEDS, (-0.008, -0.004, 0.0, 0.004, 0.008)))
GAIN_LIMITS = {"delta_rmse_N": (-0.030, 0.075), "delta_r2": (-0.065, 0.080)}
DETAIL_LIMITS = {"U_plot": (0.025, 0.525), "force_N": (0.0, 1.85), "residual_N": (-0.30, 0.15)}
FORMULAS = {
    "residual_N": "prediction - F_exp",
    "rmse": "sqrt(sum((prediction_i - F_exp_i)^2) / n)",
    "r2": "1 - sum((prediction_i - F_exp_i)^2) / sum((F_exp_i - mean(F_exp))^2)",
    "mae": "sum(abs(prediction_i - F_exp_i)) / n",
    "delta_rmse_N": "RMSE_MATLAB(seed, group) - RMSE_Modular(seed, group)",
    "delta_r2": "R2_Modular(seed, group) - R2_MATLAB(seed, group)",
    "mean_delta": "sum(delta_s for s in [1,7,42,123,200]) / 5",
    "sample_sd_of_differences": "sqrt(sum((delta_s - mean_delta)^2) / (5 - 1)); numpy.std(ddof=1)",
    "interval": "mean_delta +/- sample_sd_of_differences; not a confidence interval",
    "ratio_of_means_reduction_pct": "100 * (mean_s(RMSE_MATLAB_s) - mean_s(RMSE_Modular_s)) / mean_s(RMSE_MATLAB_s)",
    "U_plot": "U + U_OFFSET[seed] for Modular; U for experiment and MATLAB; display only",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric_values(rows, method):
    observed = np.array([r["F_exp"] for r in rows])
    residual = np.array([r[method] for r in rows]) - observed
    return {"n": len(rows), "rmse": float(np.sqrt(np.mean(residual ** 2))),
            "r2": float(1 - np.sum(residual ** 2) / np.sum((observed - observed.mean()) ** 2)),
            "mae": float(np.mean(np.abs(residual)))}


def load_analysis(source):
    raw = {name: (source / name).read_bytes() for name in SOURCES}
    records = list(csv.DictReader(io.StringIO(raw["predictions.csv"].decode())))
    require(len(records) == 316, "Expected 316 saved prediction records")
    normal = []
    for record in records:
        if record["regime"] != "normal":
            continue
        require(record["split"] == "test", "Only saved test rows are eligible")
        row = {k: record[k] for k in ("regime", "split", "material")}
        row.update({k: int(record[k]) for k in ("seed", "row_id", "geometry")})
        row.update({k: float(record[k]) for k in ("U", "F_exp", "matlab", "modular")})
        row["width_mm"], row["orientation_label"] = GEOMETRY[row["geometry"]]
        require(all(np.isfinite(row[k]) for k in ("U", "F_exp", "matlab", "modular")), "Nonfinite values")
        normal.append(row)
    require(len(normal) == 240, "Expected 240 conventional test appearances")
    require({r["seed"] for r in normal} == set(SEEDS), "Unexpected seeds")
    require(len({(r["seed"], r["row_id"]) for r in normal}) == 240, "Duplicate test row within seed")
    require(len({r["row_id"] for r in normal}) == 155, "Expected 155 distinct test rows")
    repeated = defaultdict(list)
    for row in normal:
        repeated[row["row_id"]].append(row)
    for row_id, appearances in repeated.items():
        for key in ("material", "geometry", "U", "F_exp", "matlab"):
            require(len({r[key] for r in appearances}) == 1, f"Repeated row {row_id} differs in {key}")
    saved_rows = list(csv.DictReader(io.StringIO(raw["six_group_test_metrics.csv"].decode())))
    saved = {(int(r["seed"]), r["material"], int(r["width_mm"]), r["method"]): r for r in saved_rows}
    require(len(saved) == len(saved_rows) == 60, "Expected 60 per-seed group metric entries")
    summaries = json.loads(raw["six_group_test_summary.json"])
    summary = {(r["material"], r["width_mm"], r["method"]): r for r in summaries}
    require(len(summary) == len(summaries) == 12, "Expected 12 group summaries")
    report = json.loads(raw["results.json"])
    results = {int(r["seed"]): r for r in report["normal"]}
    differences = []

    def check(actual, expected):
        error = abs(float(actual) - float(expected))
        differences.append(error)
        require(error < 1e-12, f"Saved metric mismatch {error}")

    for seed in SEEDS:
        rows = [r for r in normal if r["seed"] == seed]
        require(len(rows) == 48, "Expected 48 test rows per split")
        for method in ("matlab", "modular"):
            require(results[seed]["train"][method]["overall"]["n"] == 180, "Unexpected training count")
            metrics = metric_values(rows, method)
            for key in ("rmse", "r2", "mae"):
                check(metrics[key], results[seed]["test"][method]["overall"][key])
    groups, paired, intervals = [], [], []
    for index, (material, width) in enumerate(GROUPS):
        rows = [r for r in normal if (r["material"], r["width_mm"]) == (material, width)]
        per_method = {m: [] for m in ("matlab", "modular")}
        entries = []
        for seed in SEEDS:
            test = [r for r in rows if r["seed"] == seed]
            require(len(test) == 8, "Expected eight test rows per group and split")
            require(all(sum(r["orientation_label"] == o for r in test) == 4 for o in (0, 180)), "Expected four rows per orientation")
            entry = {"material": material, "width_mm": width, "seed": seed, "n_test": 8}
            for method in ("matlab", "modular"):
                computed = metric_values(test, method)
                reference = saved[seed, material, width, method]
                require(int(reference["n"]) == 8, "Unexpected metric count")
                for key in ("rmse", "r2", "mae"):
                    check(computed[key], reference[key])
                # Differences and group means use the saved per-split metric values.
                per_method[method].append({k: float(reference[k]) for k in ("rmse", "r2", "mae")})
                entry[f"rmse_{method}_N"] = float(reference["rmse"])
                entry[f"r2_{method}"] = float(reference["r2"])
            entry["delta_rmse_N"] = entry["rmse_matlab_N"] - entry["rmse_modular_N"]
            entry["delta_r2"] = entry["r2_modular"] - entry["r2_matlab"]
            entry["delta_rmse_sign"] = int(np.sign(entry["delta_rmse_N"]))
            entry["delta_r2_sign"] = int(np.sign(entry["delta_r2"]))
            entry["y_plot"] = GROUP_Y[index] + SEED_Y[seed]
            entries.append(entry)
        absolute = {}
        for method, values in per_method.items():
            absolute[method] = {}
            for key in ("rmse", "r2", "mae"):
                a = np.array([v[key] for v in values])
                absolute[method][key] = {"mean": float(a.mean()), "sample_sd": float(a.std(ddof=1))}
                check(a.mean(), summary[material, width, method][key]["mean"])
                check(a.std(ddof=1), summary[material, width, method][key]["sd"])
        gains = {}
        for key in ("delta_rmse_N", "delta_r2"):
            a = np.array([e[key] for e in entries])
            mean, sd = float(a.mean()), float(a.std(ddof=1))
            gains[key] = {"mean": mean, "sample_sd": sd, "positive": int(sum(a > 0)),
                          "zero": int(sum(a == 0)), "negative": int(sum(a < 0))}
            intervals.append({"material": material, "width_mm": width, "metric": key, "n_splits": 5,
                              "mean": mean, "sample_sd": sd, "lower": mean - sd, "upper": mean + sd,
                              "y_plot": GROUP_Y[index] + MEAN_Y})
        mean_matlab = absolute["matlab"]["rmse"]["mean"]
        mean_modular = absolute["modular"]["rmse"]["mean"]
        coverage = []
        for orientation in (0, 180):
            subset = [r for r in rows if r["orientation_label"] == orientation]
            unique = {r["row_id"]: r for r in subset}
            require(len({r["U"] for r in unique.values()}) == len(unique), "Multiple distinct observations at same U")
            counts = Counter(r["row_id"] for r in subset)
            coverage.append({"orientation_label": orientation, "test_appearances": len(subset), "unique_rows": len(unique),
                             "test_rows_per_seed": {str(s): sum(r["seed"] == s for r in subset) for s in SEEDS},
                             "eligible_prediction_count_min": min(counts.values()), "eligible_prediction_count_max": max(counts.values()),
                             "observed_U_values_m_s": sorted(r["U"] for r in unique.values())})
        groups.append({"material": material, "width_mm": width, "absolute_metrics": absolute,
                       "ratio_of_means_reduction_pct": float(100 * (mean_matlab - mean_modular) / mean_matlab),
                       "paired_differences": gains,
                       "per_seed_signs": [{"seed": e["seed"], "delta_rmse_sign": e["delta_rmse_sign"], "delta_r2_sign": e["delta_r2_sign"]} for e in entries],
                       "test_appearances": len(rows), "unique_rows": len({r["row_id"] for r in rows}), "orientation_coverage": coverage})
        paired.extend(entries)
    selected = max(groups, key=lambda g: g["ratio_of_means_reduction_pct"])
    require((selected["material"], selected["width_mm"]) == ("guijiao", 20), "Showcase changed; review required before plotting")
    row_sets = {s: {r["row_id"] for r in normal if r["seed"] == s} for s in SEEDS}
    overlap = [{"seed_a": a, "seed_b": b, "shared_test_rows": len(row_sets[a] & row_sets[b])} for a, b in itertools.combinations(SEEDS, 2)]
    analysis = {"scope": "Conventional evaluation; all three materials present during training; Modular RBF surrogate.",
                "seeds": list(SEEDS), "test_appearances": 240, "unique_test_rows": 155, "group_order": [list(g) for g in GROUPS],
                "selection": {"material": selected["material"], "width_mm": selected["width_mm"],
                              "criterion": "Largest ratio-of-means RMSE reduction across all six material-width groups, using all five saved splits.",
                              "disclosure": "Descriptive showcase selected after inspecting test results; no seed selection; not independent evidence of generalization."},
                "groups": groups, "pairwise_split_overlap": overlap, "formulas": FORMULAS}
    validation = {"source_metric_scalar_checks": len(differences), "maximum_absolute_metric_difference": max(differences),
                  "source_record_counts": {"total": 316, "transfer_excluded": 76, "normal_test": 240, "normal_unique": 155},
                  "per_split_test_rows": 48, "per_group_per_split": 8, "per_orientation_per_split": 4,
                  "repeated_row_experiment_matlab_U_geometry_identical": True,
                  "unique_U_within_each_group_orientation_verified": True,
                  "all_five_seeds_used": True, "sample_sd_ddof": 1}
    detail_raw = sorted((r for r in normal if (r["material"], r["width_mm"]) == (selected["material"], selected["width_mm"])),
                        key=lambda r: (r["orientation_label"], r["U"], r["seed"]))
    return raw, analysis, paired, intervals, detail_raw, validation


def detail_points(rows):
    by_row = defaultdict(list)
    for row in rows:
        by_row[row["row_id"]].append(row)
    points = []
    for row_id, repeats in sorted(by_row.items()):
        reference = repeats[0]
        methods = [("experiment", None, reference["F_exp"]), ("matlab", None, reference["matlab"])]
        methods.extend(("modular", r["seed"], r["modular"]) for r in repeats)
        for method, seed, value in methods:
            for quantity in ("force_N", "residual_N"):
                if quantity == "residual_N" and method == "experiment":
                    continue
                points.append({"panel": ("a" if reference["orientation_label"] == 0 else "b") if quantity == "force_N" else ("c" if reference["orientation_label"] == 0 else "d"),
                               "quantity": quantity, "material": reference["material"], "width_mm": reference["width_mm"],
                               "orientation_label": reference["orientation_label"], "seed": "" if seed is None else seed,
                               "row_id": row_id, "eligible_seeds": ";".join(str(r["seed"]) for r in repeats),
                               "eligible_count": len(repeats), "U": reference["U"],
                               "U_plot": reference["U"] + (U_OFFSET[seed] if seed is not None else 0), "method": method,
                               "F_exp_N": reference["F_exp"], "prediction_N": value,
                               "value_N": value if quantity == "force_N" else value - reference["F_exp"]})
    require(len(points) == 158, "Expected 92 force marks and 66 residual marks")
    return points


def configure_style():
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
                         "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "legend.fontsize": 8.5, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": MUTED,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True, "grid.color": "#dedede",
                         "grid.linewidth": 0.35, "grid.linestyle": "-", "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "method-differences-20261012",
                         "figure.dpi": 144, "savefig.dpi": DPI, "savefig.bbox": None,
                         "figure.autolayout": False, "figure.constrained_layout.use": False})


def axes_mm(fig, left, bottom, width, height):
    w, h = np.array(fig.get_size_inches()) * 25.4
    return fig.add_axes((left / w, bottom / h, width / w, height / h))


def text_mm(fig, x, y, text, **kwargs):
    h = fig.get_figheight() * 25.4
    return fig.text(x / WIDTH_MM, y / h, text, **kwargs)


def gains_figure(paired, intervals):
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM["normal_group_gains"] / 25.4))
    text_mm(fig, WIDTH_MM / 2, 97, "Conventional evaluation: all six material–width groups", ha="center", va="top", fontsize=10)
    text_mm(fig, WIDTH_MM / 2, 91, "Five overlapping test splits; positive differences favor Modular", ha="center", va="top", fontsize=9)
    checks = []
    for col, (key, title, xlabel) in enumerate((("delta_rmse_N", "(a) RMSE gain", r"$\Delta\mathrm{RMSE}$ (N)"),
                                              ("delta_r2", r"(b) $R^2$ gain", r"$\Delta R^2$"))):
        ax = axes_mm(fig, 32 + col * 78, 25, 66, 56)
        ax.set(xlim=GAIN_LIMITS[key], ylim=(6.12, -0.65), xlabel=xlabel)
        ax.set_title(title, loc="left", pad=6)
        ax.set_yticks(GROUP_Y, [f"{m}, {w} mm" for m, w in GROUPS])
        ax.tick_params(axis="y", length=0, labelleft=col == 0, pad=5)
        ax.set_xticks((-0.02, 0, 0.02, 0.04, 0.06) if col == 0 else (-0.05, 0, 0.05))
        ax.grid(axis="x")
        ax.axvline(0, color=INK, linewidth=0.85, zorder=1)
        ax.spines["left"].set_visible(False)
        ax.plot([r[key] for r in paired], [r["y_plot"] for r in paired], linestyle="none", marker="o",
                markersize=3.0, markerfacecolor="white", markeredgecolor=MUTED, markeredgewidth=0.65, zorder=3)
        for row in (r for r in intervals if r["metric"] == key):
            ax.errorbar(row["mean"], row["y_plot"], xerr=row["sample_sd"], fmt="D", color=INK,
                        markersize=3.6, markeredgecolor="white", markeredgewidth=0.35, elinewidth=0.85, capsize=2.1,
                        capthick=0.65, zorder=4)
        values = [r[key] for r in paired] + [r[b] for r in intervals if r["metric"] == key for b in ("lower", "upper")]
        lo, hi = GAIN_LIMITS[key]
        require(lo < min(values) and max(values) < hi, f"Clipped {key}")
        require(ax.get_xlim()[0] < 0 < ax.get_xlim()[1], "Missing zero reference")
        checks.append({"panel": col, "metric": key, "axis_limits": list(ax.get_xlim()),
                       "points_and_intervals_min": min(values), "points_and_intervals_max": max(values), "all_contained": True})
    handles = [Line2D([], [], color=MUTED, marker="o", markerfacecolor="white", markersize=3.5, markeredgewidth=0.65,
                      linestyle="none", label="Five paired split differences"),
               Line2D([], [], color=INK, marker="D", markersize=3.6, linewidth=0.85, label="Mean ± sample SD of differences")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.57, 9 / 101), ncol=2, frameon=False,
               handlelength=2.1, columnspacing=2.0)
    text_mm(fig, WIDTH_MM / 2, 3.5, "8 test rows per group per split; 240 test appearances of 155 unique rows in total", ha="center", va="center", fontsize=8.5)
    return fig, checks


def detail_figure(points, selected):
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM["normal_group_detail"] / 25.4))
    material, width = selected["material"], selected["width_mm"]
    text_mm(fig, WIDTH_MM / 2, 146, f"Conventional evaluation detail: {material}, {width} mm", ha="center", va="top", fontsize=10)
    matlab = selected["absolute_metrics"]["matlab"]["rmse"]["mean"]
    modular = selected["absolute_metrics"]["modular"]["rmse"]["mean"]
    text_mm(fig, WIDTH_MM / 2, 139, f"Group mean RMSE: MATLAB {matlab:.4f} N; Modular {modular:.4f} N; reduction {selected['ratio_of_means_reduction_pct']:.1f}%", ha="center", va="center", fontsize=9)
    styles = {"experiment": dict(marker="x", color=INK, markersize=4.1, markeredgewidth=0.85),
              "matlab": dict(marker="o", color=BLUE, markerfacecolor="white", markersize=4.0, markeredgewidth=0.85),
              "modular": dict(marker="s", color=ORANGE, markeredgecolor="white", markersize=2.9, markeredgewidth=0.3)}
    handles = [Line2D([], [], linestyle="none", **styles[m], label=label)
               for m, label in (("experiment", "Experiment"), ("matlab", "MATLAB"), ("modular", "Modular (all test predictions)"))]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.53, 133 / 150), ncol=3, frameon=False,
               handlelength=1.5, columnspacing=2)
    checks = []
    first_axes = {}
    for col, orientation in enumerate((0, 180)):
        coverage = next(r for r in selected["orientation_coverage"] if r["orientation_label"] == orientation)
        for row, quantity in enumerate(("force_N", "residual_N")):
            ax = axes_mm(fig, 18 + 84 * col, 83 if row == 0 else 24, 76, 40 if row == 0 else 48)
            if col:
                ax.sharex(first_axes[quantity]); ax.sharey(first_axes[quantity])
            else:
                first_axes[quantity] = ax
            subset = [p for p in points if p["orientation_label"] == orientation and p["quantity"] == quantity]
            for method in ("matlab", "modular", "experiment"):
                part = [p for p in subset if p["method"] == method]
                if part:
                    ax.plot([p["U_plot"] for p in part], [p["value_N"] for p in part], linestyle="none",
                            **styles[method], zorder=4 if method == "experiment" else 3)
            ax.set(xlim=DETAIL_LIMITS["U_plot"], ylim=DETAIL_LIMITS[quantity], xticks=(0.1, 0.2, 0.3, 0.4, 0.5))
            ax.set_yticks((0, 0.5, 1.0, 1.5) if row == 0 else (-0.3, -0.2, -0.1, 0, 0.1))
            ax.grid(axis="y")
            if row:
                ax.axhline(0, color=INK, linewidth=0.85, zorder=1)
            letter = chr(97 + col + 2 * row)
            title = f"({letter}) Orientation label {orientation}" if row == 0 else f"({letter}) Signed residual"
            ax.set_title(title, loc="left", pad=6)
            if not col:
                ax.set_ylabel("Drag force (N)" if row == 0 else "Prediction − experiment (N)", labelpad=5)
            ax.tick_params(labelleft=col == 0, labelbottom=True)
            if row == 0:
                ax.text(0.03, 0.96, f"{coverage['test_appearances']} test appearances; {coverage['unique_rows']} unique rows", transform=ax.transAxes,
                        va="top", fontsize=8.5)
            for p in subset:
                require(DETAIL_LIMITS["U_plot"][0] < p["U_plot"] < DETAIL_LIMITS["U_plot"][1], "Clipped U")
                require(DETAIL_LIMITS[quantity][0] < p["value_N"] < DETAIL_LIMITS[quantity][1], "Clipped detail value")
            checks.append({"panel": letter, "quantity": quantity, "orientation_label": orientation,
                           "xlim": list(ax.get_xlim()), "ylim": list(ax.get_ylim()), "marks": len(subset),
                           "x_min": min(p["U_plot"] for p in subset), "x_max": max(p["U_plot"] for p in subset),
                           "y_min": min(p["value_N"] for p in subset), "y_max": max(p["value_N"] for p in subset), "all_contained": True})
    text_mm(fig, WIDTH_MM / 2 + 6, 16.5, r"Current velocity, $U$ (m s$^{-1}$)", ha="center", va="center", fontsize=9)
    text_mm(fig, WIDTH_MM / 2, 9.0, "Largest relative group RMSE reduction among six groups; selected after inspecting test results.", ha="center", va="center", fontsize=8.5)
    text_mm(fig, WIDTH_MM / 2, 3.8, "Modular markers offset by seed by up to ±0.008 m/s for visibility; true velocities retained in data.", ha="center", va="center", fontsize=8.5)
    return fig, checks


def save_figure(fig, output, name):
    fig.canvas.draw()
    renderer, bounds = fig.canvas.get_renderer(), fig.bbox
    text_boxes, fonts, failures = [], [], []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent(renderer)
        fonts.append(float(text.get_fontsize()))
        if not (box.x0 >= bounds.x0 - 0.5 and box.y0 >= bounds.y0 - 0.5 and box.x1 <= bounds.x1 + 0.5 and box.y1 <= bounds.y1 + 0.5):
            failures.append(text.get_text())
        text_boxes.append({"text": text.get_text(), "font_size_pt": text.get_fontsize(), "bbox_px": [float(v) for v in box.extents]})
    require(not failures, f"Text outside canvas: {failures}")
    require(min(fonts) >= 8, "Font smaller than 8 pt")
    overlaps = []
    for a, b in itertools.combinations(text_boxes, 2):
        ax0, ay0, ax1, ay1 = a["bbox_px"]; bx0, by0, bx1, by1 = b["bbox_px"]
        if min(ax1, bx1) - max(ax0, bx0) > 1.0 and min(ay1, by1) - max(ay0, by0) > 1.0:
            overlaps.append([a["text"], b["text"]])
    require(not overlaps, f"Overlapping text: {overlaps}")
    for extension in ("pdf", "svg", "png"):
        with (output / f"{name}.{extension}").open("xb") as stream:
            metadata = {"Title": name, "Creator": "plot_method_differences.py"}
            if extension == "pdf":
                metadata.update(CreationDate=None, ModDate=None)
            elif extension == "svg":
                metadata["Date"] = None
            fig.savefig(stream, format=extension, dpi=DPI, bbox_inches=None, metadata=metadata)
    plt.close(fig)
    with Image.open(output / f"{name}.png") as image:
        expected = (WIDTH_MM / 25.4 * DPI, HEIGHT_MM[name] / 25.4 * DPI)
        require(all(abs(v - e) < 1 for v, e in zip(image.size, expected)), "Incorrect native export size")
        dimensions = {"width_mm": WIDTH_MM, "height_mm": HEIGHT_MM[name], "png_pixels": list(image.size), "png_dpi": list(image.info["dpi"])}
        preview = image.copy()
        preview.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        with (output / f"{name}_preview.png").open("xb") as stream:
            preview.save(stream, format="PNG")
    return {**dimensions, "minimum_font_pt": min(fonts), "text_inside_canvas": True,
            "text_overlap_count": len(overlaps), "text_box_count": len(text_boxes), "text_boxes": text_boxes}


def captions(selected):
    return {
        "normal_group_gains": "Paired method differences for all six material–width groups in the conventional evaluation, in which all three materials are represented during training. (a) ΔRMSE = RMSE_MATLAB − RMSE_Modular (N); (b) ΔR² = R²_Modular − R²_MATLAB. Positive values favor the modular RBF surrogate. Open circles show the five paired split differences (seeds 1, 7, 42, 123, 200, from top to bottom within each group); diamonds and horizontal intervals show their mean ± sample SD (ddof = 1), computed from the differences themselves. These intervals are descriptive, not confidence intervals. Each split contributes eight held-out rows per group (four per orientation), for 48 test rows per split. The five splits overlap: the 240 test appearances represent 155 unique rows. PVC, 20 mm has a negative mean gain and is retained. Absolute metric values are reported in the accompanying table.",
        "normal_group_detail": f"Saved held-out predictions for guijiao, 20 mm, in the conventional evaluation. This descriptive showcase was selected after inspecting test results because it has the largest ratio-of-means RMSE reduction among the six groups; the companion overview retains every group. Columns show the unchanged orientation labels 0 and 180. (a,b) Drag-force context; (c,d) signed residuals, prediction minus experiment (N), on a common scale including zero. Black crosses denote experiment, open blue circles MATLAB, and orange squares every eligible modular RBF test prediction from seeds 1, 7, 42, 123 and 200. Experiment and MATLAB are drawn once per distinct input after exact agreement across repeated rows was verified. Modular markers have display-only U offsets of −0.008, −0.004, 0, 0.004 and 0.008 m/s, respectively; true U values are retained in the data companion. All 40 test appearances are included, comprising 26 unique rows: 20 appearances of 13 rows per orientation, with four rows per seed. Eligible modular predictions at a sampled velocity vary from one to three for label 0 and one to four for label 180; no prediction is drawn at an unsampled input. There is no smoothing or connecting curve. Across both orientations, the five-split group mean RMSE is {selected['absolute_metrics']['matlab']['rmse']['mean']:.6f} N for MATLAB and {selected['absolute_metrics']['modular']['rmse']['mean']:.6f} N for Modular, giving {selected['ratio_of_means_reduction_pct']:.4f}% reduction, defined as 100 × (mean RMSE_MATLAB − mean RMSE_Modular) / mean RMSE_MATLAB. The annotation is group-level, not an orientation-specific or pooled-row metric. Overlapping test splits are not independent experimental replicates; points with larger residuals remain visible."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--palette-validator", type=Path)
    parser.add_argument("--node", type=Path)
    args = parser.parse_args()
    source, output = args.source.expanduser().resolve(), args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"Refusing existing output directory: {output}; choose a fresh --output.")
    require(bool(args.palette_validator) == bool(args.node), "Provide both --palette-validator and --node")
    raw, analysis, paired, intervals, detail_raw, numerical = load_analysis(source)
    selected = next(g for g in analysis["groups"] if (g["material"], g["width_mm"]) == (analysis["selection"]["material"], analysis["selection"]["width_mm"]))
    points = detail_points(detail_raw)
    palette = {"colors": [BLUE, ORANGE], "surface": "#ffffff", "secondary_encoding": "Experiment crosses, MATLAB open circles, Modular filled squares; gray split circles and black mean diamonds in gains.",
               "validation": "Not rerun; use --palette-validator and --node for the original validator."}
    if args.palette_validator:
        validator = args.palette_validator.read_bytes()
        call = '\nconst result=validate(["#2a78d6","#eb6834"],{mode:"light",surface:"#ffffff",pairs:"all"}); console.log(JSON.stringify(result)); if(!result.ok) process.exit(1);\n'
        result = subprocess.run([str(args.node), "--input-type=module"], input=validator.decode() + call, text=True, capture_output=True, check=True)
        palette.update(validation=json.loads(result.stdout), validator_path=str(args.palette_validator), validator_sha256=sha256(validator))
    configure_style()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "analysis.json", analysis)
    write_csv(output / "normal_group_gains_per_seed.csv", paired)
    write_csv(output / "normal_group_gains_intervals.csv", intervals)
    write_csv(output / "normal_group_detail_points.csv", points)
    write_csv(output / "normal_group_detail_test_appearances.csv", detail_raw)
    write_json(output / "proposed_captions.json", captions(selected))
    write_json(output / "formulas.json", FORMULAS)
    write_json(output / "palette_validation.json", palette)
    layout, axes_checks = {}, {}
    for name, (fig, checks) in (("normal_group_gains", gains_figure(paired, intervals)),
                                ("normal_group_detail", detail_figure(points, selected))):
        layout[name] = save_figure(fig, output, name)
        axes_checks[name] = checks
    numerical.update(detail_force_marks=sum(p["quantity"] == "force_N" for p in points),
                     detail_residual_marks=sum(p["quantity"] == "residual_N" for p in points),
                     detail_modular_marks_per_quantity=40, detail_reference_marks_per_method=26,
                     axes_checks=axes_checks)
    for name, content in raw.items():
        require((source / name).read_bytes() == content, f"Source changed: {name}")
    numerical["source_bytes_unchanged"] = True
    write_json(output / "numerical_checks.json", numerical)
    write_json(output / "layout_checks.json", layout)
    metadata = {"schema_version": 1, "source_directory": str(source), "output_directory": str(output),
                "source_sha256": {n: sha256(b) for n, b in raw.items()},
                "script_path": str(Path(__file__).resolve()), "script_sha256": sha256(Path(__file__).read_bytes()),
                "reproduce_command": shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
                "overwrite_policy": "Refuses existing directories or symlinks; use a fresh revision directory for changes.",
                "runtime": {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__},
                "font": {"family": "STIXGeneral", "path": font_manager.findfont("STIXGeneral"), "minimum_visible_pt": min(r["minimum_font_pt"] for r in layout.values()), "pdf_fonttype": 42, "svg_text": "vector paths"},
                "width_mm": WIDTH_MM, "heights_mm": HEIGHT_MM, "dpi": DPI, "palette": palette,
                "seed_order": list(SEEDS), "group_order": [list(g) for g in GROUPS], "geometry_mapping": {str(k): {"width_mm": v[0], "orientation_label": v[1]} for k, v in GEOMETRY.items()},
                "geometry_mapping_provenance": "Unchanged mapping in existing plot_publication_figures.py; these are orientation labels, not reinterpreted angles.",
                "display": {"group_y": list(GROUP_Y), "seed_y_offsets": SEED_Y, "mean_y_offset": MEAN_Y, "U_offsets_m_s": U_OFFSET,
                            "gain_limits": GAIN_LIMITS, "detail_limits": DETAIL_LIMITS, "line_connections": "None; all saved raw modular test predictions are individual marks."},
                "scope": "Conventional evaluation only; trained with all three materials. Main method is Modular RBF. Descriptive group selection after test inspection, not model or seed selection.",
                "formulas": FORMULAS,
                "not_performed": ["training", "inference", "model artifact loading", "solver calls", "fitting", "new split or regrouping", "source changes"],
                "generated_sha256": {p.name: sha256(p.read_bytes()) for p in sorted(output.iterdir()) if p.is_file()}}
    write_json(output / "figure_metadata.json", metadata)
    print(json.dumps({"output": str(output), "selection": analysis["selection"], "numerical_checks": numerical,
                      "minimum_font_pt": metadata["font"]["minimum_visible_pt"]}, indent=2))


if __name__ == "__main__":
    main()
