#!/usr/bin/env python3
"""Render publication tables using saved results only (Python standard library).

Run without arguments for a new tables/publication_20261012 directory. Subsequent
runs use a numbered sibling; --output requires a path that does not yet exist.
No overwrite/force option is provided. No fitting, inference, or selection occurs.

Required LaTeX packages: booktabs, multirow, siunitx (v3). Include each .tex once;
labels match manuscript.tex. All results use full-width table* floats except the
single-column dataset and robust-correction tables. Body text is 9 pt, notes 8 pt.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import statistics
from collections import Counter

PAPER = Path(__file__).resolve().parents[1]
EXPERIMENTS = PAPER.parent / "myproject/experiment_results/no_anchor_20261008"
SEEDS = (1, 7, 42, 123, 200)
MATERIALS = ("PVC", "Rguijiao", "guijiao")
METRICS = ("r2", "rmse", "mae")
METHODS = ("matlab", "modular")
METHOD_NAMES = {"matlab": "MATLAB", "modular": "Modular",
                "no_anchor": "Modular, no anchors", "few_anchor": "Modular, eight anchors"}
REPRESENTATIONS = {
    "normalized_components": "Normalized components",
    "raw_components": "Dimensional components",
    "total_force": "Total force",
    "normalized_no_synthetic": "Normalized, no synthetic",
}
NUMCOL = "S[table-format=1.4]"
PAIRCOL = "S[table-format=1.4(4),uncertainty-mode=separate]"


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Sources:
    """Read each input once, retain its digest, and check it before writing."""
    def __init__(self):
        self.hashes = {}

    def text(self, path):
        path = path.resolve()
        data = path.read_bytes()
        self.hashes[str(path)] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8-sig")

    def json(self, path):
        return json.loads(self.text(path))

    def csv(self, path):
        return list(csv.DictReader(io.StringIO(self.text(path))))

    def verify_unchanged(self):
        for name, before in self.hashes.items():
            require(hashlib.sha256(Path(name).read_bytes()).hexdigest() == before,
                    f"Input changed during generation: {name}")


class Verification:
    def __init__(self):
        self.groups = {}

    def close(self, actual, expected, group, label, atol=2e-12):
        require(math.isfinite(actual) and math.isfinite(expected), label + ": nonfinite value")
        delta = abs(actual - expected)
        summary = self.groups.setdefault(group, {"comparisons": 0, "max_abs_difference": 0.0})
        summary["comparisons"] += 1
        summary["max_abs_difference"] = max(summary["max_abs_difference"], delta)
        require(delta <= atol, f"{label}: {actual} != {expected} (difference {delta})")

    def metrics(self, computed, saved, group, label):
        require(computed["n"] == int(saved["n"]), f"{label}: n mismatch")
        for metric in METRICS:
            self.close(computed[metric], float(saved[metric]), group, label + "/" + metric)


def scores(rows, prediction):
    y = [float(row["F_exp"]) for row in rows]
    p = [float(row[prediction]) for row in rows]
    require(len(y) > 1, "Metrics require at least two records")
    average = statistics.fmean(y)
    sse = math.fsum((a - b) ** 2 for a, b in zip(y, p))
    sst = math.fsum((a - average) ** 2 for a in y)
    require(sst > 0, "Undefined R squared")
    return {"n": len(y), "r2": 1 - sse / sst,
            "rmse": math.sqrt(sse / len(y)),
            "mae": math.fsum(abs(a - b) for a, b in zip(y, p)) / len(y)}


def summary(per_seed):
    counts = {row["n"] for row in per_seed}
    require(len(counts) == 1 and len(per_seed) == 5, "Expected five equally sized splits")
    return {"n_per_split": counts.pop(), "split_count": len(per_seed),
            "per_seed": per_seed,
            "metrics": {metric: {"mean": statistics.fmean(row[metric] for row in per_seed),
                                  "sd": statistics.stdev(row[metric] for row in per_seed)}
                        for metric in METRICS}}


def add_best(rows, metric_keys=METRICS, aggregate=False):
    """Mark extrema from unrounded comparable values, never from rounded text."""
    for row in rows:
        row["best_metrics"] = []
    for metric in metric_keys:
        values = [row["metrics"][metric]["mean"] if aggregate else row["metrics"][metric]
                  for row in rows]
        best = (max if metric == "r2" else min)(values)
        for row, value in zip(rows, values):
            if value == best:
                row["best_metrics"].append(metric)


def number(value, bold=False, decimals=4):
    return (r"\bfseries " if bold else "") + f"{value:.{decimals}f}"


def pair(row, metric):
    value = row["metrics"][metric]
    bold = metric in row["best_metrics"]
    return number(value["mean"], bold) + " +- " + number(value["sd"])


def table(name, caption, columns, body, notes, *, wide=True, spacing=5):
    env = "table*" if wide else "table"
    lines = [
        "% Generated by scripts/build_publication_tables.py; do not edit numerical cells.",
        "% Required packages: booktabs, multirow, siunitx (v3). No resizing is used.",
        rf"\begin{{{env}}}[t]", r"\centering", rf"\caption{{{caption}}}",
        rf"\label{{tab:{name}}}", r"\begingroup", r"\fontsize{9}{11}\selectfont",
        rf"\setlength{{\tabcolsep}}{{{spacing}pt}}", r"\renewcommand{\arraystretch}{1.13}",
        r"\sisetup{detect-weight=true,detect-family=true,table-number-alignment=center}",
        rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{columns}@{{}}}}",
        r"\toprule", *body, r"\bottomrule", r"\end{tabular*}", r"\par\vspace{3pt}",
        r"\begin{minipage}{\linewidth}", r"\fontsize{8}{10}\selectfont\raggedright",
        r"\textit{Notes.} " + notes, r"\end{minipage}", r"\endgroup", rf"\end{{{env}}}", "",
    ]
    return "\n".join(lines)


def transfer_table(rows):
    body = [r"Method & {$n$} & {$R^2$} & {RMSE (N)} & {MAE (N)} \\", r"\midrule"]
    for index, block in enumerate(("common68", "target76")):
        if index:
            body.append(r"\addlinespace[6pt]")
        title = "Common target: all eight anchors excluded" if index == 0 else "Full target: all observations"
        body.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for row in [r for r in rows if r["block"] == block]:
            cells = [METHOD_NAMES[row["method"]], str(row["n"])]
            cells.extend(number(row["metrics"][m], m in row["best_metrics"]) for m in METRICS)
            body.append(" & ".join(cells) + r" \\")
    return table("transfer_matched", "Exploratory cross-material transfer to Rguijiao on the common non-anchor target subset and the separate full target set.",
                 "lS[table-format=2.0]" + NUMCOL * 3, body,
                 r"$n$ counts target experimental records. All methods use the same 68 test rows in the first block; the second uses 76 rows and contains no calibrated-model score. Eight-anchor calibration scales the frozen no-anchor output using two high-velocity measurements per geometry. Calibration worsens common-target RMSE. Bold marks the best metric within each block; it does not indicate significance. Prior target inspection makes these comparisons exploratory.")


def overlap_note(overlap):
    return (rf"Five overlapping splits (seeds {', '.join(map(str, SEEDS))}); each uses 180 training and 48 test records. "
            rf"There are {overlap['test_appearances']} test appearances but {overlap['unique_test_rows']} unique rows, "
            rf"with {overlap['pairwise_min']}--{overlap['pairwise_max']} shared rows between pairs of splits. "
            r"$\pm$ is sample SD across the five per-split metrics (denominator $5-1$), describing partition variation, not uncertainty from independent experiments. ")


def normal_table(name, rows, overlap, training=False):
    body = [r"Subset & {$n$/split} & Method & {$R^2$} & {RMSE (N)} & {MAE (N)} \\", r"\midrule"]
    for index, subset in enumerate(("pooled",) + MATERIALS):
        if index:
            body.append(r"\addlinespace[4pt]")
        group = [r for r in rows if r["subset"] == subset]
        for j, row in enumerate(group):
            label = "Pooled" if subset == "pooled" else subset
            cells = [rf"\multirow{{2}}{{*}}{{{label}}}" if j == 0 else "",
                     rf"\multirow{{2}}{{*}}{{{row['n_per_split']}}}" if j == 0 else "",
                     METHOD_NAMES[row["method"]]]
            cells.extend(pair(row, m) for m in METRICS)
            body.append(" & ".join(cells) + r" \\")
    caption = ("Conventional training-set performance: mean $\\pm$ sample SD across five overlapping splits. "
               "Each split has 180 pooled training records and 60 per material; these are fitted-set scores."
               if training else
               "Conventional held-out test performance: mean $\\pm$ sample SD across five overlapping splits. "
               "Each split has 48 pooled test records and 16 per material.")
    notes = overlap_note(overlap) + r"$n$/split counts experimental " + ("training" if training else "test") + r" records; synthetic rows are excluded. Bold compares MATLAB and modular mean metrics within each subset, without a significance claim. "
    notes += (r"Training statistics use the saved per-split training metrics and are not test estimates."
              if training else
              r"These exploratory holdouts share normalized component states with training; material-level improvement is not universal in individual splits.")
    return table(name, caption, "lcl" + PAIRCOL * 3, body, notes, spacing=4)


def groups_table(rows, overlap):
    body = [r"Material & \shortstack{Width\\(mm)} & {$n$/split} & Method & {$R^2$} & {RMSE (N)} & {MAE (N)} \\", r"\midrule"]
    for i, material in enumerate(MATERIALS):
        if i:
            body.append(r"\addlinespace[5pt]")
        for width in (20, 10):
            for j, row in enumerate(r for r in rows if r["material"] == material and r["width_mm"] == width):
                cells = [rf"\multirow{{4}}{{*}}{{{material}}}" if width == 20 and j == 0 else "",
                         rf"\multirow{{2}}{{*}}{{{width}}}" if j == 0 else "",
                         rf"\multirow{{2}}{{*}}{{{row['n_per_split']}}}" if j == 0 else "",
                         METHOD_NAMES[row["method"]]]
                cells.extend(pair(row, m) for m in METRICS)
                body.append(" & ".join(cells) + r" \\")
    return table("six_groups", "Conventional held-out performance by material and leaf width: mean $\\pm$ sample SD across five overlapping splits, each with 180 training and 48 test records. Every group has eight test records per split, four per orientation.",
                 "lccl" + PAIRCOL * 3, body,
                 overlap_note(overlap) + r"$n$/split counts test records in each material--width group. Bold compares the two methods' means within each group. PVC at 20 mm is an exception: MATLAB/modular mean RMSE is 0.2085/0.2105 N and mean $R^2$ is 0.9640/0.9633. No significance claim is made.", spacing=3)


def ablation_table(rows):
    body = [r"\multirow{2}{*}{Representation} & \shortstack{Synthetic\\$n$} & \shortstack{Valid/attempted\\specifications} & {\multirow{2}{*}{$\alpha$}} & \multicolumn{2}{c}{Teacher} & \multicolumn{2}{c}{Corrected} \\",
            r"\cmidrule(lr){5-6}\cmidrule(l){7-8}",
            r" & & & & {$R^2$} & {RMSE (N)} & {$R^2$} & {RMSE (N)} \\", r"\midrule"]
    for row in rows:
        if not row["synthetic_n"]:
            body.append(r"\addlinespace[6pt]")
        cells = [row["representation"], str(row["synthetic_n"]),
                 f"{row['valid_specifications']}/{row['attempted_specifications']}",
                 number(row["alpha"], decimals=2)]
        for stage in ("teacher", "corrected"):
            cells.extend(number(row[stage]["metrics"][m], m in row[stage]["best_metrics"]) for m in ("r2", "rmse"))
        body.append(" & ".join(cells) + r" \\")
    return table("representation_ablation", "Source-selected representation ablations scored against experimental force on all target observations ($n=76$). Teacher and corrected predictions share the same target records.",
                 "lr c S[table-format=1.2]" + NUMCOL * 4, body,
                 r"Teacher denotes the uncorrected surrogate, not MATLAB. Corrected predictions include the source-selected experimental gain blend $\alpha$, without target anchors. Synthetic $n$ counts solver-labeled training samples, excluded from target metrics. Each row attempts 48 specifications. With no synthetic samples, only 16/48 are valid and 32 fail; correction worsens RMSE from 0.1511 to 0.1571 N. Bold marks the best metric among the three synthetic-augmented representations, separately for Teacher and Corrected. The no-synthetic row is separate because its feasible model family changes. These exploratory comparisons do not isolate a single causal factor.", spacing=3)


def robust_table(rows, counts, reference):
    body = [r"Source selection rule & {$\alpha$} & {$R^2$} & {RMSE (N)} \\", r"\midrule"]
    for row in rows:
        body.append(" & ".join([row["rule"], number(row["alpha"], decimals=2),
                                number(row["metrics"]["r2"], "r2" in row["best_metrics"]),
                                number(row["metrics"]["rmse"], "rmse" in row["best_metrics"])]) + r" \\")
    count_text = ", ".join(str(counts[str(i)]) for i in range(5))
    return table("robust_correction", "Flexible source-residual corrections evaluated on the full target set ($n=76$). All three source-selected rules are retained.",
                 "lS[table-format=1.2]" + NUMCOL * 2, body,
                 rf"$\alpha$ is selected using source data only. Bold compares the three rules, not the main reference ($R^2={reference['r2']:.4f}$, RMSE $={reference['rmse']:.4f}$ N); every rule performs worse than that reference. "
                 rf"Among 702 configuration--rule combinations, {count_text} improve on MATLAB for zero through four target curves, respectively. These are descriptive counts, not independent experiments or target-based model selection. The residual regressions differ from the main MATLAB-gain correction; all results are exploratory.", wide=False, spacing=3)


def dataset_table(data):
    body = [r"Quantity & Values & Count \\", r"\midrule"]
    moduli = []
    for material in MATERIALS:
        value = data["modulus_pa"][material]
        exponent = int(math.floor(math.log10(value)))
        moduli.append(rf"{material}: ${value / 10**exponent:.2f}\times10^{{{exponent}}}$")
    for index, modulus in enumerate(moduli):
        cells = [r"\multirow{3}{*}{\shortstack[l]{Material and\\modulus $E$ (Pa)}}" if index == 0 else "",
                 modulus, r"\multirow{3}{*}{3}" if index == 0 else ""]
        body.append(" & ".join(cells) + r" \\")
    body.extend([
        r"\addlinespace[2pt]",
        r"Leaf width $h$ (mm) & " + ", ".join(str(x) for x in data["width_mm"]) + r" & 2 \\",
        r"Orientation label & " + ", ".join(str(x) for x in data["orientation_labels"]) + r" & 2 \\",
        rf"Velocity $U$ (m s$^{{-1}}$) & {min(data['velocity_m_per_s']):.2f}--{max(data['velocity_m_per_s']):.2f} & {len(data['velocity_m_per_s'])} \\",
        rf"Experimental records & $3\times4\times19$ & {data['experimental_n']} \\",
    ])
    return table("dataset", "Experimental matrix used in the present study.", "llr", body,
                 r"Counts describe the recorded experimental matrix. Each material has four width--orientation configurations and 19 velocities per configuration. Orientation labels identify arrangements, not a common angle for all leaves; original column angles are retained. Synthetic solver-labeled training samples are separate from these 228 records.", wide=False, spacing=3)


def build():
    sources, check = Sources(), Verification()
    regime = EXPERIMENTS / "regime_comparison_v2"
    ablation = EXPERIMENTS / "representation_ablation_v2"
    robust = EXPERIMENTS / "robust_components_v2"
    saved = sources.json(regime / "results.json")
    predictions = sources.csv(regime / "predictions.csv")
    splits = sources.json(regime / "split_manifest.json")
    group_metrics = sources.csv(regime / "six_group_test_metrics.csv")
    group_summary = sources.json(regime / "six_group_test_summary.json")
    ablation_results = sources.json(ablation / "results.json")
    ablation_selection = sources.json(ablation / "selection.json")
    ablation_predictions = sources.csv(ablation / "predictions.csv")
    robust_results = sources.json(robust / "results.json")
    robust_predictions = sources.csv(robust / "predictions.csv")
    # Read only raw experimental metadata from this legacy export. Its historical
    # neural predictions and membership columns are deliberately never accessed.
    metadata = sources.csv(PAPER / "full_228_experimental_with_predictions.csv")
    metadata_by_id = {int(row["sample_index"]): row for row in metadata}
    require(len(metadata_by_id) == len(metadata) == 228, "Experimental matrix has changed")
    geometry_metadata = {}
    for row in metadata:
        material, width, orientation = row["config_name"].rsplit("_", 2)
        require(material in MATERIALS, "Unknown material")
        width = int(width)
        check.close(float(row["h"]) * 1000, width, "raw_metadata", "width/mm")
        geometry = int(row["config_index"]) % 4
        value = {"width_mm": width, "orientation_label": int(orientation)}
        require(geometry_metadata.setdefault(geometry, value) == value, "Inconsistent geometry map")
    geometry_width = {g: v["width_mm"] for g, v in geometry_metadata.items()}
    dataset = {"experimental_n": len(metadata), "modulus_pa": {},
               "width_mm": sorted({int(round(float(r['h']) * 1000)) for r in metadata}),
               "orientation_labels": sorted({v["orientation_label"] for v in geometry_metadata.values()}),
               "velocity_m_per_s": sorted({float(r["U"]) for r in metadata}),
               "geometry_metadata": geometry_metadata,
               "metadata_source_columns": ["sample_index", "config_index", "config_name", "E", "h", "U"]}
    require(len(dataset["velocity_m_per_s"]) == 19, "Expected 19 velocities")
    for material in MATERIALS:
        rows = [r for r in metadata if r["config_name"].rsplit("_", 2)[0] == material]
        moduli = {float(row["E"]) for row in rows}
        require(len(moduli) == 1 and len(rows) == 76, "Invalid material matrix")
        dataset["modulus_pa"][material] = moduli.pop()

    transfer = []
    transfer_predictions = [r for r in predictions if r["regime"] == "transfer"]
    transfer_ids = {int(r["row_id"]) for r in transfer_predictions}
    require(len(transfer_predictions) == len(transfer_ids) == 76, "Transfer row count mismatch")
    require(transfer_ids == set(splits["transfer"]["target"]), "Transfer manifest mismatch")
    require(set(splits["transfer"]["common_test"]).isdisjoint(splits["transfer"]["anchors"]), "Anchor leakage")
    for block, ids_key in (("common68", "common_test"), ("target76", "target")):
        ids = set(splits["transfer"][ids_key])
        subset = [r for r in transfer_predictions if int(r["row_id"]) in ids]
        rows = []
        for method, value in saved["transfer"][block].items():
            prediction = "modular" if method == "no_anchor" else method
            check.metrics(scores(subset, prediction), value["overall"], "transfer_from_predictions", block + "/" + method)
            rows.append({"block": block, "method": method, "n": value["overall"]["n"],
                         "metrics": {m: value["overall"][m] for m in METRICS}})
        require(set(r["method"] for r in rows) == ({"matlab", "no_anchor", "few_anchor"} if block == "common68" else {"matlab", "no_anchor"}), "Unexpected transfer methods")
        add_best(rows)
        transfer.extend(rows)

    normal_by_seed = {record["seed"]: record for record in saved["normal"]}
    manifest_by_seed = {record["seed"]: record for record in splits["normal"]}
    require(set(normal_by_seed) == set(manifest_by_seed) == set(SEEDS), "Expected five specified seeds")
    normal_predictions = [r for r in predictions if r["regime"] == "normal"]
    require(all(r["split"] == "test" for r in normal_predictions), "CSV role changed; review protocol")
    normal_sets = {}
    for seed in SEEDS:
        rows = [r for r in normal_predictions if int(r["seed"]) == seed]
        ids = {int(r["row_id"]) for r in rows}
        require(len(ids) == len(rows) == 48 and ids == set(manifest_by_seed[seed]["test"]), "Conventional test manifest mismatch")
        require(len(manifest_by_seed[seed]["train"]) == 180 and ids.isdisjoint(manifest_by_seed[seed]["train"]), "Conventional training split mismatch")
        normal_sets[seed] = ids
    shared = [{"seeds": [a, b], "shared_test_rows": len(normal_sets[a] & normal_sets[b])}
              for a, b in itertools.combinations(SEEDS, 2)]
    overlap = {"test_appearances": sum(map(len, normal_sets.values())),
               "unique_test_rows": len(set.union(*normal_sets.values())),
               "pairwise_min": min(r["shared_test_rows"] for r in shared),
               "pairwise_max": max(r["shared_test_rows"] for r in shared), "pairwise": shared}
    require((overlap["test_appearances"], overlap["unique_test_rows"], overlap["pairwise_min"], overlap["pairwise_max"]) == (240, 155, 7, 14), "Overlap audit changed")
    normal = {}
    for role in ("test", "train"):
        result_rows = []
        for subset in ("pooled",) + MATERIALS:
            pair_rows = []
            for method in METHODS:
                per_seed = []
                for seed in SEEDS:
                    record = normal_by_seed[seed][role][method]
                    value = record["overall"] if subset == "pooled" else record["material"][subset]
                    expected_n = (48 if role == "test" else 180) if subset == "pooled" else (16 if role == "test" else 60)
                    require(value["n"] == expected_n, "Unexpected conventional n")
                    per_seed.append({"seed": seed, **value})
                    if role == "test":
                        rows = [r for r in normal_predictions if int(r["seed"]) == seed and (subset == "pooled" or r["material"] == subset)]
                        check.metrics(scores(rows, method), value, "normal_test_from_predictions", f"{seed}/{subset}/{method}")
                aggregate = summary(per_seed)
                if role == "test":
                    for metric in METRICS:
                        for statistic in ("mean", "sd"):
                            check.close(aggregate["metrics"][metric][statistic], saved["normal_aggregate"][subset][method][metric][statistic], "normal_aggregate_from_per_seed", f"{subset}/{method}/{metric}/{statistic}")
                pair_rows.append({"subset": subset, "method": method, **aggregate})
            add_best(pair_rows, aggregate=True)
            result_rows.extend(pair_rows)
        normal[role] = result_rows

    six_groups = []
    require(len(group_metrics) == 60 and len(group_summary) == 12, "Six-group source shape changed")
    for material in MATERIALS:
        for width in (20, 10):
            pair_rows = []
            for method in METHODS:
                per_seed = []
                for seed in SEEDS:
                    matches = [r for r in group_metrics if int(r["seed"]) == seed and r["material"] == material and int(r["width_mm"]) == width and r["method"] == method]
                    require(len(matches) == 1, "Missing or repeated group metric")
                    value = {"n": int(matches[0]["n"]), **{m: float(matches[0][m]) for m in METRICS}}
                    rows = [r for r in normal_predictions if int(r["seed"]) == seed and r["material"] == material and geometry_width[int(r["geometry"])] == width]
                    require(len(rows) == 8 and sorted(Counter(r["geometry"] for r in rows).values()) == [4, 4], "Group must have four records per orientation")
                    check.metrics(scores(rows, method), value, "six_groups_from_predictions", f"{seed}/{material}/{width}/{method}")
                    per_seed.append({"seed": seed, **value})
                aggregate = summary(per_seed)
                expected = [r for r in group_summary if r["material"] == material and r["width_mm"] == width and r["method"] == method]
                require(len(expected) == 1, "Missing six-group summary")
                for metric in METRICS:
                    for statistic in ("mean", "sd"):
                        check.close(aggregate["metrics"][metric][statistic], expected[0][metric][statistic], "six_groups_aggregate_from_per_seed", f"{material}/{width}/{method}/{metric}/{statistic}")
                pair_rows.append({"material": material, "width_mm": width, "method": method, **aggregate})
            add_best(pair_rows, aggregate=True)
            six_groups.extend(pair_rows)

    representation_rows = []
    require({int(r["row_id"]) for r in ablation_predictions} == transfer_ids and len(ablation_predictions) == 76, "Ablation target rows changed")
    for key, name in REPRESENTATIONS.items():
        selection = ablation_selection[key]
        statuses = Counter(c["status"] for c in selection["candidates"])
        require(len(selection["candidates"]) == selection["candidate_budget"] == 48, "Ablation budget changed")
        require(statuses["valid"] == selection["valid_candidate_count"] and statuses["failed"] == selection["failed_candidate_count"], "Ablation failure count mismatch")
        row = {"key": key, "representation": name, "n": 76,
               "synthetic_n": selection["synthetic_rows"], "alpha": selection["alpha"],
               "valid_specifications": selection["valid_candidate_count"],
               "attempted_specifications": selection["candidate_budget"],
               "failed_specifications": selection["failed_candidate_count"],
               "failed_candidate_ids": selection["failed_candidate_ids"],
               "saved_selected_specification": selection["spec"]}
        for stage in ("teacher", "corrected"):
            value = ablation_results["results"][key][stage]["overall"]
            check.metrics(scores(ablation_predictions, key + "_" + stage), value, "ablation_from_predictions", key + "/" + stage)
            row[stage] = {"metrics": {m: value[m] for m in METRICS}, "best_metrics": []}
        representation_rows.append(row)
    for stage in ("teacher", "corrected"):
        add_best([r[stage] for r in representation_rows if r["synthetic_n"] == 80], ("r2", "rmse"))

    robust_rows = []
    require({int(r["row_id"]) for r in robust_predictions} == transfer_ids and len(robust_predictions) == 76, "Correction target rows changed")
    for key, name in (("pooled", "Pooled"), ("worst_curve", "Worst curve"), ("balanced", "Balanced")):
        value = robust_results["metrics"][key]["overall"]
        check.metrics(scores(robust_predictions, key), value, "robust_from_predictions", key)
        robust_rows.append({"key": key, "rule": name, "n": value["n"],
                            "alpha": robust_results["selected"][key]["alpha"],
                            "saved_selected_specification": robust_results["selected"][key]["spec"],
                            "metrics": {m: value[m] for m in METRICS}})
    add_best(robust_rows, ("r2", "rmse"))
    counts = Counter()
    candidate_counts = []
    for candidate in robust_results["all_candidates"]:
        count = sum(candidate["metrics"]["curves"][str(g)]["rmse"] < robust_results["metrics"]["matlab"]["curves"][str(g)]["rmse"] for g in range(4))
        require(count == candidate["curves_better_than_matlab"], "Correction curve-improvement count mismatch")
        counts[count] += 1
        candidate_counts.append({"id": candidate["id"], "source_rule": candidate["source_rule"],
                                 "alpha": candidate["alpha"], "curves_better_than_matlab": count})
    require([counts[i] for i in range(5)] == [34, 287, 335, 46, 0], "Correction histogram changed")
    counts = {str(i): counts[i] for i in range(5)}
    reference = saved["transfer"]["target76"]["no_anchor"]["overall"]

    fragments = {
        "dataset": dataset_table(dataset),
        "transfer_matched": transfer_table(transfer),
        "normal_test": normal_table("normal_test", normal["test"], overlap),
        "six_groups": groups_table(six_groups, overlap),
        "representation_ablation": ablation_table(representation_rows),
        "robust_correction": robust_table(robust_rows, counts, reference),
        "normal_train": normal_table("normal_train", normal["train"], overlap, training=True),
    }
    companion = {
        "schema_version": 1,
        "generator": {"path": str(Path(__file__).resolve()), "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "source_sha256": sources.hashes,
        "rules": {
            "metrics": "R2 = 1 - SSE/SST; RMSE = sqrt(SSE/n); MAE = sum(abs(error))/n. Force errors in N.",
            "display_rounding": "Python fixed-point formatting to four decimals for metrics, means and SDs; two decimals for alpha; integer counts. No rounding before aggregation or ranking.",
            "companion_precision": "Unrounded Python float values from saved data or independent standard-library arithmetic; JSON preserves float round-trip precision.",
            "aggregation": "Arithmetic mean of the five saved per-split metrics; sample SD with ddof=1. Never pool repeated test appearances to calculate a metric.",
            "n": "Transfer/ablation/correction n counts scored experimental rows; n_per_split counts rows in one conventional partition; synthetic_n counts solver-labeled training samples.",
            "best": "Extrema of unrounded metrics: higher R2, lower RMSE/MAE. Compare within each transfer block or conventional subset/group pair; ablation compares only 80-synthetic rows separately by stage; robust compares only its three source rules. Bold entire mean/SD cell based on its mean. No significance claim.",
            "training": "Only results.json normal[*].train supplies training scores; pointwise predictions.csv contains no training rows.",
            "metadata": "Only original physical-input metadata columns are read from full_228_experimental_with_predictions.csv; its historical predictions and membership flags do not enter any score or split.",
            "inference_boundary": "No fitting, inference, MATLAB, model selection, or model-code imports. No-anchor inference is MATLAB-free; source/synthetic solver labels were used in training.",
            "limitations": "Exploratory due to prior target inspection. Splits overlap and share component states with training; sample SD describes partition variation, not independent-experiment uncertainty. Negative calibration, failed candidates and PVC20 exception are retained.",
        },
        "seeds": list(SEEDS), "overlap": overlap,
        "tables": {"dataset": dataset, "transfer_matched": transfer,
                   "normal_test": normal["test"], "six_groups": six_groups,
                   "representation_ablation": representation_rows,
                   "robust_correction": {"rows": robust_rows, "main_reference": reference,
                                         "configuration_rule_count": len(candidate_counts),
                                         "curve_improvement_histogram": counts,
                                         "candidate_curve_counts": candidate_counts},
                   "normal_train": normal["train"]},
        "verification": {"absolute_tolerance": 2e-12, "comparisons": check.groups,
                         "inputs_unchanged": True,
                         "training_verification_boundary": "Means/SDs independently recomputed from saved per-seed training metrics; no training pointwise predictions available."},
        "latex": {"required_packages": ["booktabs", "multirow", "siunitx"],
                  "textwidth_pt": 522, "columnwidth_pt": 252,
                  "body_font_pt": 9, "notes_font_pt": 8,
                  "labels": {name: "tab:" + name for name in fragments}},
        "table_sha256": {name + ".tex": hashlib.sha256(tex.encode()).hexdigest() for name, tex in fragments.items()},
    }
    sources.verify_unchanged()
    return fragments, companion, sources


def reserve_output(explicit):
    if explicit is not None:
        path = explicit.expanduser().absolute()
        # lexists-equivalent check also rejects broken symlinks.
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
        path.mkdir(parents=True, exist_ok=False)
        return path
    base = PAPER / "tables/publication_20261012"
    base.parent.mkdir(parents=True, exist_ok=True)
    for number in itertools.count():
        path = base if number == 0 else base.with_name(f"{base.name}_{number:02d}")
        try:
            path.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, help="New output directory; existing directories are refused")
    args = parser.parse_args()
    if args.output is not None and (args.output.expanduser().exists() or args.output.expanduser().is_symlink()):
        parser.error(f"Refusing to overwrite existing output: {args.output}")
    fragments, companion, sources = build()
    output = reserve_output(args.output)
    for name, text in fragments.items():
        with (output / (name + ".tex")).open("x", encoding="utf-8") as handle:
            handle.write(text)
    with (output / "table_values.json").open("x", encoding="utf-8") as handle:
        json.dump(companion, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    sources.verify_unchanged()
    print(json.dumps({"output": str(output), "tables": list(fragments),
                      "numeric_companion": str(output / "table_values.json"),
                      "verification": companion["verification"]}, indent=2))


if __name__ == "__main__":
    main()
