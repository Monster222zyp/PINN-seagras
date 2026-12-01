"""Isolated normalization ablation; never changes the original training module.

Usage: python beam_normalization_experiment.py --seed 7 --epochs 2000
       python beam_normalization_experiment.py --evaluate RUN_DIRECTORY
The original dimensional modal force includes L; modal stiffness must include L
as well. Dividing the original slope by L implements that one correction only.
"""
import argparse
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
sys.path.insert(0, str(PROJECT))
import train_latent_physics_pinn as training

ORIGINAL_BEAM = training.BeamPhysics


class NormalizedBeamPhysics(ORIGINAL_BEAM):
    def _solve_beam(self, q_dist, EI, L):
        # K_n = EI * lambda_n**4 * M_n / L**3, not / L**4,
        # when Q_n = L * integral(q * phi_n, dxi).
        return super()._solve_beam(q_dist, EI, L) / L


def normalization_test():
    old = ORIGINAL_BEAM(n_quad=32, n_fsi=10, n_modes=5)
    fixed = NormalizedBeamPhysics(n_quad=32, n_fsi=10, n_modes=5)
    lengths = torch.tensor([[0.08], [0.16], [0.32]])
    ei = torch.full_like(lengths, 0.1)
    q = torch.full((len(lengths), 32), 0.01)
    xi = old._xi.unsqueeze(0)
    # Exact slope of a uniformly loaded clamped-free Euler-Bernoulli beam.
    exact = 0.01 * lengths ** 3 / (6 * ei) * (3 * xi - 3 * xi ** 2 + xi ** 3)
    orig = old._solve_beam(q, ei, lengths)
    corrected = fixed._solve_beam(q, ei, lengths)
    rel_old = torch.linalg.vector_norm(orig - exact, dim=1) / torch.linalg.vector_norm(exact, dim=1)
    rel_new = torch.linalg.vector_norm(corrected - exact, dim=1) / torch.linalg.vector_norm(exact, dim=1)
    assert torch.all(rel_new < 0.01), rel_new
    # Scaling under doubled length must be 8, not 16, for fixed q and EI.
    ratio_old = float(orig[1, -1] / orig[0, -1])
    ratio_new = float(corrected[1, -1] / corrected[0, -1])
    assert abs(ratio_old - 16) < 0.01 and abs(ratio_new - 8) < 0.01
    return {"L": lengths.squeeze().tolist(), "original_relative_slope_error": rel_old.tolist(),
            "corrected_relative_slope_error": rel_new.tolist(),
            "original_double_length_ratio": ratio_old, "corrected_double_length_ratio": ratio_new}


def evaluate(run):
    meta = json.loads((run / "run_config.json").read_text())
    variant = json.loads((run / "variant.json").read_text())
    args = meta["args"]
    assert sorted(args["exclude_configs"]) == [4, 5, 6, 7]
    assert not args["leak_holdout_velocities"] and not args["leak_velocity_indices"]
    training.BeamPhysics = NormalizedBeamPhysics if variant["corrected"] else ORIGINAL_BEAM
    params = inspect.signature(training.LatentPhysicsPINN.__init__).parameters
    kwargs = {k: args[k] for k in params if k not in ("self", "input_dim") and k in args}
    model = training.LatentPhysicsPINN(len(meta["engineered_feature_names"]), **kwargs)
    state = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"], strict=True)
    data = training.load_dataset(PROJECT / "data/pinn_training_data.mat")
    features, _ = training.build_features(data.raw_x)
    norm = meta["normalization"]
    scaler = training.Standardizer(np.asarray(norm["feature_mean"], dtype=np.float32)[None, :],
                                   np.asarray(norm["feature_std"], dtype=np.float32)[None, :])
    pred = training.predict_all(model, data, scaler.transform(features), torch.device("cpu"))["force"][:, 0]
    target = np.isin(data.config_index, [4, 5, 6, 7])
    assert target.sum() == 76
    source = np.flatnonzero(~target)
    shuffled = source.copy()
    np.random.default_rng(args["seed"]).shuffle(shuffled)
    val = np.sort(shuffled[:round(len(source) * args["val_ratio"])] )
    train = np.sort(shuffled[round(len(source) * args["val_ratio"]):])
    masks = {"target76": target, "source_train": train, "source_val": val}
    masks.update({f"config_{i}": data.config_index == i for i in range(12)})
    def metrics(p, mask):
        y = data.y[mask, 0].astype(np.float64)
        err = np.asarray(p, dtype=np.float64)[mask] - y
        return {"n": len(y), "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
                "rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err)))}
    result = {"variant": variant, "best_epoch": json.loads((run / "metrics.json").read_text())["best_epoch"],
              "checkpoint_sha256": hashlib.sha256((run / "model.pt").read_bytes()).hexdigest(),
              "metrics": {s: {"model": metrics(pred, idx), "matlab": metrics(data.y[:, 1], idx)} for s, idx in masks.items()}}
    (run / "full_evaluation.json").write_text(json.dumps(result, indent=2))
    import csv
    with (run / "full_predictions.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["row_id", "config_index", "velocity_index", "split", "F_exp", "F_matlab", "F_pred"])
        for i in range(len(pred)):
            writer.writerow([i, int(data.config_index[i]), int(data.velocity_index[i]),
                             "target" if target[i] else ("val" if i in val else "train"),
                             float(data.y[i, 0]), float(data.y[i, 1]), float(pred[i])])
    print("EVALUATED", run.name, result["metrics"]["target76"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--fsi", type=int, default=10)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--evaluate", type=Path)
    opt = parser.parse_args()
    torch.set_num_threads(2)
    test = normalization_test()
    print("UNIFORM_LOAD_TEST", json.dumps(test), flush=True)
    if opt.test_only:
        (OUT / "beam_normalization_test.json").write_text(json.dumps(test, indent=2))
        return
    if opt.evaluate:
        evaluate(opt.evaluate)
        return
    # CPU is explicit for reproducibility and avoids slow MPS on this small data set.
    torch.backends.mps.is_available = lambda: False
    torch.cuda.is_available = lambda: False
    training.BeamPhysics = ORIGINAL_BEAM if opt.original else NormalizedBeamPhysics
    baseline = PROJECT / "runs/pinn_drag/20260923-185201__latent_physics/run_config.json"
    args = json.loads(baseline.read_text())["args"]
    args.update(seed=opt.seed, epochs=opt.epochs, beam_n_fsi=opt.fsi,
                data=str(PROJECT / "data/pinn_training_data.mat"),
                synthetic_data=str(PROJECT / "data/pinn_training_data_synth.mat"))
    label = "original" if opt.original else "normalized"
    run = OUT / f"beam_{label}_seed{opt.seed}_fsi{opt.fsi}_epochs{opt.epochs}"
    run.mkdir(exist_ok=False)
    training.make_run_dir = lambda script_dir: run
    training.parse_args = lambda: argparse.Namespace(**args)
    variant = {"corrected": not opt.original, "seed": opt.seed, "epochs": opt.epochs,
               "fsi": opt.fsi, "device": "cpu", "torch_version": torch.__version__,
               "change": "original modal slope divided by physical L" if not opt.original else "none",
               "training_module_sha256": hashlib.sha256(Path(training.__file__).read_bytes()).hexdigest(),
               "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "analytical_test": test, "status": "running"}
    (run / "variant.json").write_text(json.dumps(variant, indent=2))
    start = time.perf_counter()
    try:
        training.main()
    except Exception:
        variant.update(status="failed", seconds=time.perf_counter() - start)
        (run / "variant.json").write_text(json.dumps(variant, indent=2))
        raise
    variant.update(status="completed", seconds=time.perf_counter() - start)
    (run / "variant.json").write_text(json.dumps(variant, indent=2))
    evaluate(run)


if __name__ == "__main__":
    main()
