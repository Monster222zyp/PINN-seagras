"""Source-only grouped-velocity CV, model export, and standalone inference check.

All source rows at each held-out velocity are removed together, so repeated
angle-level source solver responses at different widths cannot cross the split.
Five source partitions remain descriptive sensitivity, NOT independent tests.
"""
import csv
import hashlib
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
import component_distillation as component
import source_only_distillation as base
from modular_predictor import ModularPredictor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "modular_grouped_cv"


def artifact_for(x, y, sx, sy, tr, spec):
    xx, yy = np.concatenate([x[tr], sx]), np.concatenate([y[tr], sy])
    assert not np.isclose(x[tr, 3], 3.55e6).any()
    z = base.coordinates(xx, spec["coordinates"])
    scale = component.force_scale(xx)
    models = {}
    for angle in np.unique(xx[:, 6:9]):
        rows, cols = np.where(xx[:, 6:9] == angle)
        response = yy[rows, 19+cols] / scale[rows]
        if spec["response"] == "log":
            response = np.log(np.maximum(response, 1e-12))
        values = np.column_stack([response, yy[rows, 7+cols] / 360])
        unique, inverse = np.unique(z[rows], axis=0, return_inverse=True)
        means = np.zeros((len(unique), 2))
        np.add.at(means, inverse, values)
        means /= np.bincount(inverse)[:, None]
        models[float(angle)] = RBFInterpolator(unique, means, kernel=spec["kernel"], smoothing=spec["smoothing"])
    coeff = np.linalg.lstsq(base.gain_features(x[tr], y[tr, 1]), y[tr, 0], rcond=None)[0]
    return {"models": models, "spec": spec, "correction": coeff, "source_row_ids": tr.tolist(),
            "target_experimental_anchors": 0, "target_solver_training_rows": 0,
            "synthetic_training_rows": len(sx), "label_definitions": "Unshielded Fcol/force_scale + tip angles; fixed shielding and cylinder assembly"}


def main():
    OUT.mkdir(exist_ok=False)
    start = time.perf_counter()
    x, y = base.load(base.PROJECT / "data/pinn_training_data.mat")
    sx, sy = base.load(base.PROJECT / "data/pinn_training_data_synth.mat")
    target = np.isclose(x[:, 3], 3.55e6)
    source = np.flatnonzero(~target)
    velocities = np.unique(x[source, 0])
    # Hold out interleaved whole-velocity groups, shared across source configurations.
    folds = []
    for k in range(5):
        held = velocities[k::5]
        va = source[np.isin(x[source, 0], held)]
        tr = source[~np.isin(x[source, 0], held)]
        assert not np.intersect1d(x[tr, 0], x[va, 0]).size
        folds.append((tr, va))
    cv = []
    for spec in component.SPECS:
        errors, fold_metrics = [], []
        for tr, va in folds:
            pred = component.fit_modular(np.concatenate([x[tr], sx]), np.concatenate([y[tr], sy]), spec)(x[va])
            errors.extend((pred-y[va, 1]).tolist())
            fold_metrics.append(base.metrics(y[va, 1], pred))
        cv.append({"spec": spec, "rmse": float(np.sqrt(np.mean(np.square(errors)))), "fold_metrics": fold_metrics})
    selected = min(range(len(cv)), key=lambda i: cv[i]["rmse"])
    spec = cv[selected]["spec"]
    selection = {"rule": "Minimum pooled source-only MATLAB teacher RMSE over five whole-velocity folds; no target scores used",
                 "selected_spec": spec, "selected_rmse": cv[selected]["rmse"], "candidates": cv,
                 "folds": [{"train": tr.tolist(), "val": va.tolist()} for tr, va in folds]}
    # Freeze selection on disk before any target metric computation.
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2))
    print("GROUPED_CV_SELECTED", json.dumps({"spec": spec, "rmse": cv[selected]["rmse"]}), flush=True)
    partitions = []
    for seed in base.SEEDS:
        shuffled = source.copy()
        np.random.default_rng(seed).shuffle(shuffled)
        partitions.append((f"seed{seed}", seed, np.sort(shuffled[38:])))
    partitions.append(("all_source152", None, source))
    results, rows = [], []
    for name, seed, tr in partitions:
        artifact = artifact_for(x, y, sx, sy, tr, spec)
        predictor = ModularPredictor(artifact)
        pred = predictor.predict(x)
        teacher = predictor.predict(x, corrected=False)
        reference = component.fit_modular(np.concatenate([x[tr], sx]), np.concatenate([y[tr], sy]), spec)(x)
        np.testing.assert_allclose(teacher, reference, rtol=1e-12, atol=1e-12)
        reference_corrected = base.gain_features(x, teacher) @ artifact["correction"]
        np.testing.assert_allclose(pred, reference_corrected, rtol=1e-12, atol=1e-12)
        # Perturb every target label, including components; exported prediction unchanged.
        perturbed = y.copy()
        perturbed[target] += 1000
        altered = ModularPredictor(artifact_for(x, perturbed, sx, sy, tr, spec)).predict(x)
        np.testing.assert_array_equal(pred, altered)
        model_path = OUT / f"{name}.pkl"
        with model_path.open("wb") as file:
            pickle.dump(artifact, file, protocol=pickle.HIGHEST_PROTOCOL)
        masks = {"target76": target, "source_train": tr}
        masks.update({f"target_geometry_{g}": target & (base.geometry(x) == g) for g in range(4)})
        named = {"matlab": y[:, 1], "teacher": teacher, "corrected": pred}
        result = {"name": name, "seed": seed, "n_source_train": len(tr),
                  "metrics": {model: {subset: base.metrics(y[idx, 0], p[idx]) for subset, idx in masks.items()} for model, p in named.items()},
                  "teacher_fidelity_target": base.metrics(y[target, 1], teacher[target]),
                  "target_label_perturbation_invariant": True, "artifact": model_path.name,
                  "artifact_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(), "artifact_bytes": model_path.stat().st_size}
        results.append(result)
        for i in np.flatnonzero(target):
            rows.append([name, seed, i, int(base.geometry(x)[i]), x[i, 0], y[i, 0], y[i, 1], teacher[i], pred[i]])
        print("EVALUATED", name, result["metrics"]["corrected"]["target76"], flush=True)
    # Standalone CLI: only physical X and a saved source-trained artifact are passed.
    input_path = OUT / "target_inputs_only.npy"
    np.save(input_path, x[target])
    output_path = OUT / "standalone_predictions.npy"
    command = [sys.executable, str(ROOT / "modular_predictor.py"), "--model", str(OUT / "all_source152.pkl"),
               "--inputs", str(input_path), "--output", str(output_path)]
    proc = subprocess.run(command, check=True, capture_output=True, text=True)
    np.testing.assert_array_equal(np.load(output_path), ModularPredictor.load(OUT / "all_source152.pkl").predict(x[target]))
    # Descriptive timing; no matched MATLAB runtime is available, so no speedup claim.
    model = ModularPredictor.load(OUT / "all_source152.pkl")
    model.predict(x[target])
    t0 = time.perf_counter()
    for _ in range(100):
        model.predict(x[target])
    batch_seconds = (time.perf_counter()-t0)/100
    vals = [r["metrics"]["corrected"]["target76"]["r2"] for r in results if r["seed"] is not None]
    report = {"protocol": "Exploratory source-grouped-CV-selected modular distillation. Hyperparameter validation uses all152 source solver labels across folds. Repeated114-label calibrations describe split sensitivity, not strictly unseen source-validation generalization. Final model fits all152 source experimental labels. No target experimental/solver labels used for fit/selection; synthetic80.",
              "selected_spec": spec, "source_cv_teacher_rmse": cv[selected]["rmse"], "results": results,
              "five_partition_corrected": {"r2_each": vals, "r2_mean": float(np.mean(vals)), "r2_sample_sd": float(np.std(vals, ddof=1))},
              "standalone_cli": {"command": command, "returncode": proc.returncode, "stdout": proc.stdout,
                                 "input_shape": list(x[target].shape), "prediction_parity_exact": True,
                                 "batch76_seconds": batch_seconds, "matlab_speedup": None},
              "seconds": time.perf_counter()-start}
    (OUT / "results.json").write_text(json.dumps(report, indent=2))
    with (OUT / "predictions.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["name", "seed", "row_id", "geometry", "U", "F_exp", "matlab", "teacher", "corrected"])
        writer.writerows(rows)
    print(json.dumps(report["five_partition_corrected"], indent=2))
    print("STANDALONE_INFERENCE", proc.stdout.strip(), "batch76_seconds", batch_seconds)


if __name__ == "__main__":
    main()
