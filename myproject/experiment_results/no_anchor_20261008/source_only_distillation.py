"""Exploratory solver distillation and source-only discrepancy transfer.

No target experimental OR solver labels enter fit/selection. No few-shot PINN
predictions are used. RBF inference uses input quantities only. Geometry coverage
is restricted to the four configurations present in the experiment.
"""
import csv
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import RBFInterpolator

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
SEEDS = [7, 1, 42, 123, 200]
CANDIDATES = [
    {"kernel": kernel, "smoothing": smoothing, "coordinates": coordinates}
    for coordinates in ["logU_logE", "logCa_logE"]
    for kernel in ["linear", "thin_plate_spline", "cubic"]
    for smoothing in [0.0, 0.001, 0.01, 0.1, 1.0]
]


def load(path):
    with h5py.File(path) as file:
        return file["pinn_data/X_matrix"][()].T, file["pinn_data/Y_matrix"][()].T


def geometry(x):
    assert set(np.round(x[:, 4], 6)) <= {0.01, 0.02}
    assert set(np.round(x[:, 7], 6)) <= {120.0, 180.0}
    return (x[:, 4] < 0.015).astype(int) * 2 + (x[:, 7] > 150).astype(int)


def coordinates(x, kind):
    log_e = (np.log10(x[:, 3]) - np.log10(4.8e5)) / np.log10(1.25e7 / 4.8e5)
    if kind == "logU_logE":
        first = np.log10(x[:, 0] / 0.05)
    else:
        first = np.log10(x[:, 2]) / 3.0
    return np.column_stack([first, log_e])


def fit_teacher(x, force, candidate):
    assert np.all(force > 0)
    gx = geometry(x)
    z = coordinates(x, candidate["coordinates"])
    response = np.log(force / x[:, 0] ** 2)
    models = {}
    for g in range(4):
        idx = gx == g
        models[g] = RBFInterpolator(z[idx], response[idx],
                                   kernel=candidate["kernel"],
                                   smoothing=candidate["smoothing"])

    def predict(new_x):
        new_z, new_g = coordinates(new_x, candidate["coordinates"]), geometry(new_x)
        prediction = np.empty(len(new_x))
        for g in range(4):
            idx = new_g == g
            if idx.any():
                prediction[idx] = np.exp(models[g](new_z[idx])) * new_x[idx, 0] ** 2
        assert np.isfinite(prediction).all()
        return prediction

    return predict


def gain_features(x, force):
    t = (np.log10(x[:, 3]) - np.log10(4.8e5)) / np.log10(1.25e7 / 4.8e5)
    oh = np.eye(4)[geometry(x)]
    return np.concatenate([force[:, None] * oh * (1 - t[:, None]),
                           force[:, None] * oh * t[:, None]], axis=1)


def metrics(truth, pred):
    err = pred - truth
    return {"n": len(truth), "r2": float(1 - np.sum(err ** 2) / np.sum((truth - truth.mean()) ** 2)),
            "rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err)))}


def train_pipeline(x, y, sx, sy, train, val):
    # Only source slices are provided to fitters; target y never enters here.
    assert not np.isclose(x[train, 3], 3.55e6).any()
    assert not np.isclose(x[val, 3], 3.55e6).any()
    fit_x = np.concatenate([x[train], sx])
    fit_teacher_y = np.concatenate([y[train, 1], sy[:, 1]])
    candidates = []
    for spec in CANDIDATES:
        model = fit_teacher(fit_x, fit_teacher_y, spec)
        pred = model(x)
        candidates.append({"spec": spec, "teacher_source_val": metrics(y[val, 1], pred[val]),
                           "prediction": pred})
    selected = min(range(len(candidates)), key=lambda i: candidates[i]["teacher_source_val"]["rmse"])
    correction = np.linalg.lstsq(gain_features(x[train], y[train, 1]), y[train, 0], rcond=None)[0]
    teacher_pred = candidates[selected]["prediction"]
    hybrid = gain_features(x, y[:, 1]) @ correction
    distilled = gain_features(x, teacher_pred) @ correction
    return candidates, selected, correction, teacher_pred, hybrid, distilled


def main():
    start = time.perf_counter()
    x, y = load(PROJECT / "data/pinn_training_data.mat")
    sx, sy = load(PROJECT / "data/pinn_training_data_synth.mat")
    target = np.isclose(x[:, 3], 3.55e6)
    assert target.sum() == 76 and len(x) == 228 and len(sx) == 80
    source = np.flatnonzero(~target)
    records, predictions = [], []
    for seed in SEEDS:
        shuffled = source.copy()
        np.random.default_rng(seed).shuffle(shuffled)
        val, train = np.sort(shuffled[:38]), np.sort(shuffled[38:])
        candidates, selected, coeff, teacher_pred, hybrid, distilled = train_pipeline(x, y, sx, sy, train, val)
        # Label-isolation test includes BOTH target experimental and solver labels.
        modified_y = y.copy()
        modified_y[target, :2] += 1000.0
        altered = train_pipeline(x, modified_y, sx, sy, train, val)
        assert altered[1] == selected
        np.testing.assert_array_equal(altered[2], coeff)
        np.testing.assert_array_equal(altered[3], teacher_pred)
        np.testing.assert_array_equal(altered[5], distilled)
        assert not np.intersect1d(train, val).size
        masks = {"source_train": train, "source_val": val, "target76": target}
        masks.update({f"target_geometry_{g}": target & (geometry(x) == g) for g in range(4)})
        named = {"matlab": y[:, 1], "hybrid_fixed_gain": hybrid,
                 "distilled_teacher": teacher_pred, "distilled_corrected": distilled}
        item = {"seed": seed, "train_row_ids": train.tolist(), "val_row_ids": val.tolist(),
                "selected_spec": candidates[selected]["spec"], "correction_coefficients": coeff.tolist(),
                "target_label_perturbation_invariance": True,
                "metrics": {name: {subset: metrics(y[idx, 0], pred[idx]) for subset, idx in masks.items()}
                            for name, pred in named.items()},
                "target_teacher_fidelity": metrics(y[target, 1], teacher_pred[target]), "candidates": []}
        for candidate in candidates:
            pred = candidate.pop("prediction")
            candidate["target_teacher_fidelity"] = metrics(y[target, 1], pred[target])
            candidate["target_experimental_corrected"] = metrics(y[target, 0],
                (gain_features(x, pred) @ coeff)[target])
            item["candidates"].append(candidate)
        # All velocity-polynomial degrees are retained as a negative control.
        item["velocity_dependent_gain_controls"] = []
        z = np.log10(x[:, 0] / 0.05)
        base_features = gain_features(x, y[:, 1])
        for degree in range(4):
            design = np.concatenate([base_features * z[:, None] ** k for k in range(degree + 1)], axis=1)
            weights = np.linalg.lstsq(design[train], y[train, 0], rcond=None)[0]
            pred = design @ weights
            item["velocity_dependent_gain_controls"].append({"degree": degree,
                "source_val": metrics(y[val, 0], pred[val]), "target76": metrics(y[target, 0], pred[target])})
        records.append(item)
        for i in range(len(x)):
            predictions.append([seed, i, int(geometry(x)[i]), float(x[i, 0]),
                "target" if target[i] else ("train" if i in train else "val"), float(y[i, 0]),
                *[float(named[name][i]) for name in named]])
        print(json.dumps({"seed": seed, "selected": item["selected_spec"],
              "target_R2": {name: v["target76"]["r2"] for name, v in item["metrics"].items()},
              "teacher_fidelity": item["target_teacher_fidelity"]}), flush=True)
    report = {"protocol": "Exploratory, source114 train/source38 validation, existing synthetic80; RBF selection uses source validation MATLAB force only; no target experimental OR solver labels used to train/select independent surrogate.",
              "source_hashes": {name: hashlib.sha256((PROJECT / "data" / name).read_bytes()).hexdigest()
                                for name in ["pinn_training_data.mat", "pinn_training_data_synth.mat"]},
              "seeds": records, "seconds": time.perf_counter() - start, "aggregate": {}}
    for name in records[0]["metrics"]:
        values = [r["metrics"][name]["target76"]["r2"] for r in records]
        report["aggregate"][name] = {"r2_mean": float(np.mean(values)), "r2_sample_sd": float(np.std(values, ddof=1)),
                                    "r2_each": values}
    (OUT / "distillation_results.json").write_text(json.dumps(report, indent=2))
    with (OUT / "distillation_predictions.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "row_id", "geometry", "U", "split", "F_exp",
                         "matlab", "hybrid_fixed_gain", "distilled_teacher", "distilled_corrected"])
        writer.writerows(predictions)
    print(json.dumps(report["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
