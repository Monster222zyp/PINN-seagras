"""Train isolated latent ablations with internally consistent force labels.

The model predicts shielded leaf and column forces, whereas original component
labels are unshielded and synthetic leaf labels are all zero. Align labels in
memory only; preserve experimental force targets and both original MAT files.
"""
import json
from pathlib import Path

import numpy as np
import beam_normalization_experiment as experiment

ORIGINAL_LOAD = experiment.training.load_dataset
ROOT = Path(__file__).resolve().parent


def load_aligned(path):
    data = ORIGINAL_LOAD(path)
    x = data.raw_x
    data.y = data.y.copy()
    cols = data.y[:, 19:22].copy()
    shield = data.y[:, 25]
    assert np.isfinite(cols).all() and np.all((shield > 0) & (shield <= 1))
    cols[:, 1] *= shield
    leaf = cols.sum(axis=1)
    stem = 0.5 * 1000 * x[:, 0] ** 2 * x[:, 16] * x[:, 9] * x[:, 10]
    total = stem + leaf
    if Path(path).name == "pinn_training_data_synth.mat":
        data.y[:, 0] = total
        data.y[:, 1] = total
    else:
        np.testing.assert_allclose(total, data.y[:, 1], rtol=1e-5, atol=1e-6)
    data.y[:, 4] = leaf
    data.y[:, 19:22] = cols
    return data


if __name__ == "__main__":
    experiment.training.load_dataset = load_aligned
    experiment.OUT = ROOT / "aligned_latent"
    experiment.OUT.mkdir(exist_ok=True)
    experiment.main()
