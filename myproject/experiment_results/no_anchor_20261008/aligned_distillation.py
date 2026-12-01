"""Repeat the same frozen RBF search after correcting synthetic force semantics.

Experimental total = cylinder + Fcol1 + shielding*Fcol2 + Fcol3.
Synthetic Fcol and shielding already exist; no MATLAB rerun or target labels are
needed. Original MAT files are read-only. Optional angle coordinate tests whether
grouping nominal geometries hides different first-blade angles (20 vs 60 deg).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
import source_only_distillation as base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--angle-aware", action="store_true")
    opt = parser.parse_args()
    original_load = base.load
    audit = {}

    def aligned_load(path):
        x, y = original_load(path)
        stem = 0.5 * 1000 * x[:, 0] ** 2 * x[:, 16] * x[:, 9] * x[:, 10]
        assert np.isfinite(y[:, 19:22]).all()
        assert np.all((y[:, 25] > 0) & (y[:, 25] <= 1))
        total = stem + y[:, 19] + y[:, 25] * y[:, 20] + y[:, 21]
        audit[Path(path).name] = {"force_reconstruction_rmse": float(np.sqrt(np.mean((total - y[:, 1]) ** 2))),
                                 "stored_leaf_zero_count": int(np.sum(y[:, 4] == 0)),
                                 "theta_triples": np.unique(x[:, 6:9], axis=0).tolist()}
        if Path(path).name == "pinn_training_data_synth.mat":
            y = y.copy()
            y[:, 0] = total
            y[:, 1] = total
            # Experimental F_leaf_iter stores the UNSHIELDED sum (main_clean.m:342).
            y[:, 4] = np.sum(y[:, 19:22], axis=1)
        else:
            np.testing.assert_allclose(total, y[:, 1], rtol=1e-10, atol=1e-12)
        return x, y

    def angle_teacher(x, force, candidate):
        gx = base.geometry(x)
        z = np.column_stack([base.coordinates(x, candidate["coordinates"]), (x[:, 6] - 20) / 40])
        response = np.log(force / x[:, 0] ** 2)
        models = {}
        for g in range(4):
            idx = gx == g
            active = np.ptp(z[idx], axis=0) > 1e-10
            models[g] = (active, RBFInterpolator(z[idx][:, active], response[idx],
                                                kernel=candidate["kernel"], smoothing=candidate["smoothing"]))

        def predict(new_x):
            new_z = np.column_stack([base.coordinates(new_x, candidate["coordinates"]), (new_x[:, 6] - 20) / 40])
            new_g = base.geometry(new_x)
            prediction = np.empty(len(new_x))
            for g in range(4):
                idx = new_g == g
                active, model = models[g]
                if idx.any():
                    prediction[idx] = np.exp(model(new_z[idx][:, active])) * new_x[idx, 0] ** 2
            assert np.isfinite(prediction).all()
            return prediction

        return predict

    base.load = aligned_load
    if opt.angle_aware:
        base.fit_teacher = angle_teacher
    base.OUT = Path(__file__).resolve().parent / ("aligned_angle_teacher" if opt.angle_aware else "aligned_teacher")
    base.OUT.mkdir(exist_ok=False)
    base.main()
    (base.OUT / "label_alignment_audit.json").write_text(json.dumps(audit, indent=2))
    report_path = base.OUT / "distillation_results.json"
    report = json.loads(report_path.read_text())
    report["label_alignment"] = "Synthetic Y0/Y1 reconstructed from stored Fcol1 + shielding*Fcol2 + Fcol3 + cylinder, matching experimental solver total. Synthetic Y4 becomes unshielded Fcol sum. Original MAT files unchanged."
    report["first_blade_angle_in_coordinates"] = opt.angle_aware
    report_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
