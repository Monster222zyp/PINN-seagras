"""Input-only modular teacher distillation, then source experimental correction.

Fit per-initial-angle unshielded column responses and tip angles from source
training solver components + synthetic solver components. Width cancels out of
q/EI for fixed thickness/length; dimensional force scales with h U² N L Cd.
Reassemble shielding from predicted tip angles via the fixed MATLAB linear law.
No target experimental OR solver outputs are inputs to fitting/selection/inference.
"""
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
import source_only_distillation as base

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "component_teacher"
SPECS = [{"kernel": k, "smoothing": s, "coordinates": c, "response": r}
         for c in ["logU_logE", "logCa_logE"]
         for k in ["linear", "thin_plate_spline", "cubic"]
         for s in [0.0, 0.001, 0.01, 0.1]
         for r in ["direct", "log"]]


def force_scale(x):
    return 0.5 * 1000 * x[:, 15] * x[:, 4] * x[:, 11] * x[:, 14] * x[:, 0] ** 2


def fit_modular(x, y, spec):
    z = base.coordinates(x, spec["coordinates"])
    scale = force_scale(x)
    models = {}
    for angle in np.unique(x[:, 6:9]):
        sample, col = np.where(x[:, 6:9] == angle)
        zz = z[sample]
        response = y[sample, 19 + col] / scale[sample]
        assert np.isfinite(response).all() and np.all(response >= 0)
        if spec["response"] == "log":
            response = np.log(np.maximum(response, 1e-12))
        values = np.column_stack([response, y[sample, 7 + col] / 360])
        assert np.isfinite(values).all()
        # Same E/U may appear at multiple widths; deduplicate coordinates.
        unique, inverse = np.unique(zz, axis=0, return_inverse=True)
        means = np.zeros((len(unique), 2))
        np.add.at(means, inverse, values)
        means /= np.bincount(inverse)[:, None]
        models[float(angle)] = RBFInterpolator(unique, means,
            kernel=spec["kernel"], smoothing=spec["smoothing"])

    def predict(new_x):
        new_z = base.coordinates(new_x, spec["coordinates"])
        response = np.empty((len(new_x), 3))
        tip = np.empty_like(response)
        for angle in np.unique(new_x[:, 6:9]):
            sample, col = np.where(new_x[:, 6:9] == angle)
            value = models[float(angle)](new_z[sample])
            response[sample, col] = np.exp(value[:, 0]) if spec["response"] == "log" else np.maximum(value[:, 0], 0)
            tip[sample, col] = value[:, 1] * 360
        columns = force_scale(new_x)[:, None] * response
        shielding = 0.4 + 0.6 * np.clip(np.abs(tip[:, 1] - tip[:, 0]) / 120, 0, 1)
        columns[:, 1] *= shielding
        stem = 0.5 * 1000 * new_x[:, 16] * new_x[:, 9] * new_x[:, 10] * new_x[:, 0] ** 2
        total = stem + np.sum(columns, axis=1)
        assert np.isfinite(total).all()
        return total

    return predict


def train(x, y, sx, sy, tr, va):
    assert not np.isclose(x[tr, 3], 3.55e6).any()
    assert not np.isclose(x[va, 3], 3.55e6).any()
    fit_x, fit_y = np.concatenate([x[tr], sx]), np.concatenate([y[tr], sy])
    candidates = []
    for spec in SPECS:
        model = fit_modular(fit_x, fit_y, spec)
        pred = model(x)
        candidates.append({"spec": spec, "source_val_teacher": base.metrics(y[va, 1], pred[va]), "prediction": pred})
    selected = min(range(len(candidates)), key=lambda i: candidates[i]["source_val_teacher"]["rmse"])
    coeff = np.linalg.lstsq(base.gain_features(x[tr], y[tr, 1]), y[tr, 0], rcond=None)[0]
    pred = candidates[selected]["prediction"]
    corrected = base.gain_features(x, pred) @ coeff
    return candidates, selected, coeff, pred, corrected


def main():
    OUT.mkdir(exist_ok=False)
    start = time.perf_counter()
    x, y = base.load(base.PROJECT / "data/pinn_training_data.mat")
    sx, sy = base.load(base.PROJECT / "data/pinn_training_data_synth.mat")
    target = np.isclose(x[:, 3], 3.55e6)
    source = np.flatnonzero(~target)
    assert len(source) == 152 and target.sum() == 76
    # Stored experimental shielding must agree with the fixed law, not a new fit.
    shield = 0.4 + 0.6 * np.clip(np.abs(y[:, 8] - y[:, 7]) / 120, 0, 1)
    np.testing.assert_allclose(shield, y[:, 25], rtol=1e-9, atol=1e-10)
    records, prediction_rows = [], []
    for seed in base.SEEDS:
        shuffled = source.copy()
        np.random.default_rng(seed).shuffle(shuffled)
        va, tr = np.sort(shuffled[:38]), np.sort(shuffled[38:])
        candidates, selected, coeff, pred, corrected = train(x, y, sx, sy, tr, va)
        changed = y.copy()
        changed[target] += 1000
        alt = train(x, changed, sx, sy, tr, va)
        assert alt[1] == selected
        np.testing.assert_array_equal(alt[2], coeff)
        np.testing.assert_array_equal(alt[3], pred)
        np.testing.assert_array_equal(alt[4], corrected)
        masks = {"source_train": tr, "source_val": va, "target76": target}
        masks.update({f"target_geometry_{g}": target & (base.geometry(x) == g) for g in range(4)})
        models = {"matlab": y[:, 1], "modular_teacher": pred, "modular_corrected": corrected}
        rec = {"seed": seed, "selected_spec": candidates[selected]["spec"], "train_row_ids": tr.tolist(),
               "val_row_ids": va.tolist(), "coefficients": coeff.tolist(), "target_label_invariance": True,
               "metrics": {name: {subset: base.metrics(y[idx, 0], p[idx]) for subset, idx in masks.items()} for name, p in models.items()},
               "target_teacher_fidelity": base.metrics(y[target, 1], pred[target]), "candidates": []}
        for item in candidates:
            p = item.pop("prediction")
            item["target_teacher_fidelity"] = base.metrics(y[target, 1], p[target])
            item["target_corrected"] = base.metrics(y[target, 0], (base.gain_features(x, p) @ coeff)[target])
            rec["candidates"].append(item)
        records.append(rec)
        for i in range(len(x)):
            prediction_rows.append([seed, i, int(base.geometry(x)[i]), float(x[i, 0]),
                "target" if target[i] else ("val" if i in va else "train"), float(y[i, 0]),
                *[float(p[i]) for p in models.values()]])
        print(json.dumps({"seed": seed, "spec": rec["selected_spec"],
            "target_R2": {name: scores["target76"]["r2"] for name, scores in rec["metrics"].items()},
            "teacher_fidelity": rec["target_teacher_fidelity"]}), flush=True)
    result = {"protocol": "Exploratory input-only modular surrogate; source114 solver columns/tips and synthetic80 fit; source38 solver total selects RBF; eight-coefficient correction fits source114 experimental labels; no target experimental or solver labels in fitting or selection. Fixed Cd cylinder and shielding assembly.",
              "seeds": records, "aggregate": {}, "seconds": time.perf_counter() - start,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for name in models:
        vals = [r["metrics"][name]["target76"]["r2"] for r in records]
        result["aggregate"][name] = {"r2_mean": float(np.mean(vals)), "r2_sample_sd": float(np.std(vals, ddof=1)), "r2_each": vals}
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    with (OUT / "predictions.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "row_id", "geometry", "U", "split", "F_exp", *models.keys()])
        writer.writerows(prediction_rows)
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()
