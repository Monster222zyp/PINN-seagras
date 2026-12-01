"""Generate same-row comparison tables and plots for all completed experiments."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def metrics(y, p):
    error = p - y
    return {"n": len(y), "r2": float(1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2)),
            "rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error)))}


def main():
    records = read_csv(OUT / "distillation_predictions.csv")
    report = json.loads((OUT / "distillation_results.json").read_text())
    tables = []
    for seed in [7, 1, 42, 123, 200]:
        rows = [r for r in records if int(r["seed"]) == seed and r["split"] == "target"]
        assert len(rows) == 76 and len({r["row_id"] for r in rows}) == 76
        y = np.array([float(r["F_exp"]) for r in rows])
        for model in ["matlab", "hybrid_fixed_gain", "distilled_teacher", "distilled_corrected"]:
            p = np.array([float(r[model]) for r in rows])
            result = metrics(y, p)
            saved = next(s for s in report["seeds"] if s["seed"] == seed)["metrics"][model]["target76"]
            np.testing.assert_allclose([result[k] for k in ["r2", "rmse", "mae"]],
                                       [saved[k] for k in ["r2", "rmse", "mae"]], atol=1e-12)
            tables.append({"model": model, "seed": seed, "inference_matlab_required": model in ["matlab", "hybrid_fixed_gain"],
                           **result, "best_epoch": "", "artifact": "distillation_predictions.csv"})
    beam_predictions = {}
    for path in sorted(OUT.glob("beam_*/full_evaluation.json")):
        data = json.loads(path.read_text())
        rows = [r for r in read_csv(path.parent / "full_predictions.csv") if r["split"] == "target"]
        assert len(rows) == 76
        y = np.array([float(r["F_exp"]) for r in rows])
        pred = np.array([float(r["F_pred"]) for r in rows])
        result = metrics(y, pred)
        np.testing.assert_allclose(result["r2"], data["metrics"]["target76"]["model"]["r2"], atol=1e-12)
        tables.append({"model": path.parent.name, "seed": data["variant"]["seed"], "inference_matlab_required": False,
                       **result, "best_epoch": data["best_epoch"], "artifact": str(path.relative_to(OUT))})
        beam_predictions[path.parent.name] = (rows, pred)
    with (OUT / "verified_comparison.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(tables[0]))
        writer.writeheader()
        writer.writerows(tables)
    old = json.loads((PROJECT / "experiment_results/no_anchor_20260923-194552/evaluation.json").read_text())
    rows = [r for r in records if int(r["seed"]) == 7 and r["split"] == "target"]
    g = np.array([int(r["geometry"]) for r in rows])
    u = np.array([float(r["U"]) for r in rows])
    y = np.array([float(r["F_exp"]) for r in rows])
    m = np.array([float(r["matlab"]) for r in rows])
    p = np.array([float(r["hybrid_fixed_gain"]) for r in rows])
    config_names = ["Rguijiao_20_0", "Rguijiao_20_180", "Rguijiao_10_0", "Rguijiao_10_180"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for j, ax in enumerate(axes.flat):
        idx = g == j
        ax.scatter(u[idx], y[idx], label="Experiment", color="black", s=22, zorder=5)
        ax.plot(u[idx], m[idx], "--", label="MATLAB")
        ax.plot(u[idx], p[idx], label="MATLAB + source-only gain (seed 7)")
        for name, (_, pred) in beam_predictions.items():
            if name == "beam_normalized_seed7_fsi10_epochs2000":
                ax.plot(u[idx], pred[idx], ":", label="Normalized beam (seed 7)")
        ax.set_title(config_names[j])
        ax.set_xlabel("Velocity (m/s)")
        ax.set_ylabel("Force (N)")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("No target experimental anchors: exploratory, not a fresh blind test")
    fig.tight_layout()
    fig.savefig(OUT / "target_force_comparison.png", dpi=180)
    fig.savefig(OUT / "target_force_comparison.pdf")
    plt.close(fig)
    # Descriptive grouping sensitivity, not a claim of independent test replicates.
    loo = []
    for j in range(4):
        idx = g != j
        loo.append({"omitted_geometry": config_names[j],
                    "hybrid_minus_matlab_R2": metrics(y[idx], p[idx])["r2"] - metrics(y[idx], m[idx])["r2"]})
    summary = {"metrics_verified_from_csv": True, "distillation_aggregate": report["aggregate"],
               "completed_beam_runs": [r for r in tables if r["model"].startswith("beam_")],
               "seed7_leave_one_geometry_out_sensitivity": loo,
               "historical_no_anchor_runs": [{"name": r["name"], "metrics": r["metrics"]["Rgui76"]} for r in old["runs"]]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
