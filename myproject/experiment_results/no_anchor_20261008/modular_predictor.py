"""Standalone input-only inference for locally trained modular surrogate artifacts.

No MATLAB, experimental data, torch, or training module is imported.
Only load trusted .pkl model files (pickle can execute code).
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np


class ModularPredictor:
    def __init__(self, artifact):
        self.models = artifact["models"]
        self.spec = artifact["spec"]
        self.correction = artifact["correction"]

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as file:
            return cls(pickle.load(file))

    def predict(self, x, corrected=True):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != 17:
            raise ValueError("Expected physical input matrix with shape (n, 17)")
        if not np.isfinite(x).all() or np.any(x[:, [0, 2, 3]] <= 0):
            raise ValueError("Inputs must be finite and U, Ca, E strictly positive")
        # This artifact only covers the experiment's fixed structural parameters.
        constants = {5: .002, 9: .025, 10: .23, 11: .08, 14: 5., 15: 2., 16: 1.2}
        for col, value in constants.items():
            if not np.allclose(x[:, col], value):
                raise ValueError(f"Unsupported structural input column {col}")
        if not np.isin(np.round(x[:, 4], 6), [.01, .02]).all():
            raise ValueError("Only leaf widths 0.01 and 0.02 m are supported")
        supported = {(20.,120.,240.), (60.,120.,240.), (60.,180.,300.)}
        if any(tuple(a) not in supported for a in x[:, 6:9]):
            raise ValueError("Unsupported initial-angle configuration")
        t = (np.log10(x[:, 3]) - np.log10(4.8e5)) / np.log10(1.25e7 / 4.8e5)
        first = np.log10(x[:, 0] / .05) if self.spec["coordinates"] == "logU_logE" else np.log10(x[:, 2]) / 3.
        z = np.column_stack([first, t])
        response = np.empty((len(x), 3))
        tip = np.empty_like(response)
        for angle in np.unique(x[:, 6:9]):
            sample, col = np.where(x[:, 6:9] == angle)
            values = self.models[float(angle)](z[sample])
            response[sample, col] = np.exp(values[:, 0]) if self.spec["response"] == "log" else np.maximum(values[:, 0], 0)
            tip[sample, col] = values[:, 1] * 360
        scale = .5 * 1000 * x[:, 15] * x[:, 4] * x[:, 11] * x[:, 14] * x[:, 0] ** 2
        cols = scale[:, None] * response
        shielding = .4 + .6 * np.clip(np.abs(tip[:, 1] - tip[:, 0]) / 120, 0, 1)
        cols[:, 1] *= shielding
        stem = .5 * 1000 * x[:, 16] * x[:, 9] * x[:, 10] * x[:, 0] ** 2
        force = stem + cols.sum(axis=1)
        if corrected:
            geometry = (x[:, 4] < .015).astype(int) * 2 + (x[:, 7] > 150).astype(int)
            gain = (1-t) * self.correction[geometry] + t * self.correction[4+geometry]
            force = force * gain
        if not np.isfinite(force).all():
            raise ValueError("Nonfinite surrogate prediction")
        return force


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path, help=".npy matrix, physical inputs only")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    pred = ModularPredictor.load(args.model).predict(np.load(args.inputs, allow_pickle=False))
    np.save(args.output, pred)
    print(json.dumps({"n": len(pred), "finite": bool(np.isfinite(pred).all()), "output": str(args.output)}))
