"""Source-only follow-up experiments for a bounded angle-conditioned latent closure.

This sibling runner never opens target labels during train/check/freeze. Target rows
are read only by ``evaluate`` after a complete freeze manifest has been verified.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib
import json
import math
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
DATA = PROJECT / "data/pinn_training_data.mat"
BASELINE = PROJECT / "experiment_results/no_anchor_20261008/beam_original_seed7_fsi10_epochs2000/run_config.json"
OLD_RUN = PROJECT / "experiment_results/latent_science_20261013/run_latent_closure.py"
OLD_PHYSICS = PROJECT / "experiment_results/latent_science_20261013/latent_closure.py"
ARMS = ("fixed_physics", "output_gain", "scalar_load", "neural_frozen", "neural_coupled", "plain_ann", "angle_frozen", "angle_coupled")
TRAINABLE_ARMS = tuple(a for a in ARMS if a != "fixed_physics")
Z_NAMES = ["log10_Re_recomputed", "log10_Ca_Cd2_recomputed", "h/L", "t/L", "b/L"]
ANGLE_NAMES = ["mean_sin2_theta", "std_sin2_theta", "mean_pair_sin2_delta"]
FEATURE_NAMES_17 = ["U", "Re", "Ca", "E", "h", "t", "theta1_init_deg", "theta2_init_deg", "theta3_init_deg", "D", "H", "L", "H_soft", "b", "N_per_column", "Cd_soft", "Cd_cyl"]
FORMAT_VERSION = 2
FEATURE_SCHEMA_VERSION = "state5_plus_angle_invariants_v1"
MODEL_SPEC = {
    "activation": "SiLU", "hidden": [16, 16],
    "closure_inputs": 5, "angle_closure_inputs": 8, "ann_inputs": 11,
    "multiplier": "exp(log(2)*tanh(g))", "stem_cd": 1.2,
    "leaf_cd_prior": 2., "shielding": 1., "angles": "raw angles unchanged",
    "angle_features": ANGLE_NAMES,
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def setup(seed=7):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)


# Imports are deliberately local to the sibling copy, so the old experiment remains immutable.
sys.path.insert(0, str(ROOT))
import h5py
import numpy as np
import torch
from torch import nn
import latent_closure as physics


def new_output(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT) or path == ROOT:
        raise ValueError(f"output must be a new child of {ROOT}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def read_config(group):
    cfg = (np.asarray(group["config_index"][()], dtype=np.int64).reshape(-1)
           if "config_index" in group else np.repeat(np.arange(12), 19))
    if cfg.shape != (228,) or np.any((cfg < 0) | (cfg > 11)) or not np.array_equal(np.bincount(cfg, minlength=12), np.full(12, 19)):
        raise ValueError("configuration metadata must contain 12 configurations with 19 rows each")
    if "source_id" in group and np.any(group["source_id"][()] != 0):
        raise ValueError("synthetic data is forbidden")
    return cfg


def read_x_config(group, rows=None):
    cfg = read_config(group)
    rows = np.arange(228) if rows is None else np.asarray(rows, dtype=np.int64)
    ds = group["X_matrix"]
    if ds.shape == (17, 228):
        x = np.asarray(ds[:, rows], dtype=np.float64).T
    elif ds.shape == (228, 17):
        x = np.asarray(ds[rows, :], dtype=np.float64)
    else:
        raise ValueError(f"unexpected X shape {ds.shape}")
    if not np.isfinite(x).all():
        raise ValueError("selected X must be finite")
    return np.ascontiguousarray(x), cfg[rows]


def read_y0(dataset, rows):
    rows = np.asarray(rows, dtype=np.int64)
    if dataset.shape == (27, 228):
        out = dataset[0, rows]
    elif dataset.shape == (228, 27):
        out = dataset[rows, 0]
    else:
        raise ValueError(f"unexpected Y shape {dataset.shape}")
    return np.asarray(out, dtype=np.float64).reshape(-1, 1)


def source_split(row_ids, baseline=BASELINE):
    shuffled = np.arange(len(row_ids))
    np.random.default_rng(7).shuffle(shuffled)
    val = np.sort(shuffled[:38])
    train = np.sort(shuffled[38:])
    provenance = {"method": "fixed historical source split seed7/val_ratio0.25", "seed": 7}
    if baseline is not None and Path(baseline).exists():
        meta = json.loads(Path(baseline).read_text())
        args = meta["args"]
        if args["seed"] != 7 or args["exclude_configs"] != [4, 5, 6, 7] or args["val_ratio"] != .25:
            raise ValueError("historical baseline split protocol mismatch")
        saved_train = np.asarray(meta.get("train_indices", []), dtype=np.int64)
        saved_val = np.asarray(meta.get("val_indices", []), dtype=np.int64)
        if saved_train.size and saved_val.size:
            saved_train = saved_train[saved_train < len(row_ids)]
            if not np.array_equal(saved_train, train) or not np.array_equal(saved_val, val):
                raise ValueError("historical filtered indices do not match source row mapping")
            train, val = saved_train, saved_val
            provenance = {"method": "historical filtered indices mapped to original source rows", "path": str(Path(baseline).resolve()), "sha256": sha256(baseline), "seed": 7}
    return train, val, provenance


@dataclass
class SourceData:
    raw_x: np.ndarray
    y0: np.ndarray
    config_ids: np.ndarray
    row_ids: np.ndarray
    train: np.ndarray
    val: np.ndarray
    split_provenance: dict


def load_source(path=DATA, baseline=BASELINE):
    with h5py.File(path, "r") as f:
        group = f["pinn_data"]
        cfg = read_config(group)
        rows = np.flatnonzero(~np.isin(cfg, [4, 5, 6, 7]))
        if len(rows) != 152:
            raise ValueError("source data must contain 152 rows")
        x, source_cfg = read_x_config(group, rows)
        y0 = read_y0(group["Y_matrix"], rows)
    if not np.isfinite(y0).all():
        raise ValueError("source Y0 must be finite")
    train, val, provenance = source_split(rows, baseline)
    return SourceData(x, y0, source_cfg, rows, train, val, provenance)


def base_features(raw):
    x = np.asarray(raw, dtype=np.float64)
    if np.any(x[:, [3, 4, 5, 9, 11]] <= 0) or np.any(x[:, 0] < 0):
        raise ValueError("material and geometry must be positive; U must be nonnegative")
    re = 1000.0 * x[:, 0] * x[:, 9] / 1e-3
    ca = 6.0 * 1000.0 * 2.0 * x[:, 0] ** 2 * x[:, 11] ** 3 / (x[:, 3] * x[:, 5] ** 3)
    z = np.column_stack((np.log10(np.maximum(re, 1e-12)), np.log10(np.maximum(ca, 1e-12)), x[:, 4]/x[:, 11], x[:, 5]/x[:, 11], x[:, 13]/x[:, 11]))
    return z


def angle_invariants(raw):
    theta = np.deg2rad(np.asarray(raw, dtype=np.float64)[:, 6:9])
    sin2 = np.sin(theta) ** 2
    pair = np.stack((np.sin(theta[:, 0]-theta[:, 1])**2,
                     np.sin(theta[:, 0]-theta[:, 2])**2,
                     np.sin(theta[:, 1]-theta[:, 2])**2), axis=1)
    return np.column_stack((sin2.mean(axis=1), sin2.std(axis=1), pair.mean(axis=1)))


def features(raw):
    z = base_features(raw)
    a = angle_invariants(raw)
    return z, np.column_stack((z, np.sin(np.deg2rad(raw[:, 6:9])), np.cos(np.deg2rad(raw[:, 6:9])))), np.column_stack((z, a))


def normalization(data):
    z, ann, angle = features(data.raw_x[data.train])
    result = {"force_scale": max(float(np.std(data.y0[data.train])), 1e-6), "fitted_original_row_ids": data.row_ids[data.train].tolist(), "feature_schema_version": FEATURE_SCHEMA_VERSION}
    for name, values in (("closure", z), ("ann", ann), ("angle", angle)):
        std = values.std(axis=0)
        result[name] = {"mean": values.mean(axis=0).tolist(), "std": np.where(std < 1e-8, 1., std).tolist()}
    return result


def force_objective(pred, target, scale):
    abs_loss = ((pred-target)/max(scale, 1e-8)).square().mean()
    rel_loss = ((pred-target)/torch.maximum(target.abs(), target.new_tensor(max(scale, 1e-6)*.08))).square().mean()
    log_loss = (torch.log1p(pred.clamp_min(0))-torch.log1p(target.clamp_min(0))).square().mean()
    return abs_loss + .35*rel_loss + .2*log_loss


class ClosureModel(nn.Module):
    def __init__(self, arm, norm, config, seed):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm, self.norm, self.config, self.seed = arm, norm, config, int(seed)
        self._fixed_cache = {}
        self.physics = physics.LatentDragPhysics(config=physics.BeamConfig(**config)).double()
        for parameter in self.physics.parameters():
            if parameter.requires_grad:
                raise ValueError("physics layer must not have trainable parameters")
        if arm == "plain_ann":
            spec = norm["ann"]
        elif arm.startswith("angle_"):
            spec = norm["angle"]
        else:
            spec = norm["closure"]
        self.register_buffer("mean", torch.tensor(spec["mean"], dtype=torch.float64))
        self.register_buffer("std", torch.tensor(spec["std"], dtype=torch.float64))
        if arm in ("scalar_load", "output_gain"):
            self.g = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        elif arm in TRAINABLE_ARMS and arm not in ("scalar_load", "output_gain"):
            n = len(spec["mean"])
            self.net = nn.Sequential(nn.Linear(n, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)).double()
            if arm != "plain_ann":
                nn.init.zeros_(self.net[-1].weight)
                nn.init.zeros_(self.net[-1].bias)

    def fixed_result(self, raw_x):
        key = (tuple(raw_x.shape), raw_x.detach().contiguous().numpy().tobytes())
        if key not in self._fixed_cache:
            with torch.no_grad():
                self._fixed_cache[key] = {k: v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v) for k, v in self.physics(raw_x).items()}
        return dict(self._fixed_cache[key])

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self._fixed_cache.clear()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, raw_x):
        if raw_x.dtype != torch.float64 or raw_x.device.type != "cpu":
            raise ValueError("CPU float64 inputs required")
        z, ann, angle = features(raw_x.detach().numpy())
        if self.arm == "plain_ann":
            value = torch.as_tensor(ann)
            g = self.net((value-self.mean)/self.std)
            result = {"force": torch.nn.functional.softplus(g)*self.norm["force_scale"], "multiplier": torch.ones_like(g)}
            return result
        if self.arm.startswith("angle_"):
            value = torch.as_tensor(angle)
            g = self.net((value-self.mean)/self.std)
        elif self.arm in ("neural_frozen", "neural_coupled"):
            value = torch.as_tensor(z)
            g = self.net((value-self.mean)/self.std)
        elif self.arm in ("scalar_load", "output_gain"):
            g = self.g.expand(len(raw_x), 1)
        else:
            g = raw_x.new_zeros((len(raw_x), 1))
        multiplier = torch.exp(math.log(2.)*torch.tanh(g))
        if self.arm in ("fixed_physics", "output_gain", "neural_frozen", "angle_frozen"):
            result = self.fixed_result(raw_x)
            if self.arm == "output_gain":
                result["force"] = result["force"]*multiplier
            elif self.arm in ("neural_frozen", "angle_frozen"):
                result["leaf"] = result["leaf"]*multiplier
                result["columns"] = result["columns"]*multiplier
                result["force"] = result["stem"]+result["leaf"]
        else:
            result = dict(self.physics(raw_x, multiplier=multiplier, frozen_shape=False))
        result["multiplier"] = multiplier
        if not torch.isfinite(result["force"]).all():
            raise FloatingPointError(f"{self.arm} produced non-finite force")
        return result


def make_model(arm, norm, config, seed):
    return ClosureModel(arm, norm, config, seed).double()


def factory(checkpoint):
    if checkpoint["format_version"] != FORMAT_VERSION or checkpoint["physics_version"] != physics.PHYSICS_VERSION:
        raise ValueError("checkpoint format or physics version mismatch")
    if checkpoint["architecture"] != MODEL_SPEC or checkpoint["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
        raise ValueError("checkpoint architecture/feature schema mismatch")
    if asdict(physics.BeamConfig(**checkpoint["physics_config"])) != checkpoint["physics_config"]:
        raise ValueError("checkpoint must contain complete physical configuration")
    model = make_model(checkpoint["arm"], checkpoint["normalization"], checkpoint["physics_config"], checkpoint["seed"])
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != checkpoint["num_parameters"]:
        raise ValueError("restored parameter count mismatch")
    expected_mean, expected_std = model.mean.clone(), model.std.clone()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if not torch.equal(model.mean, expected_mean) or not torch.equal(model.std, expected_std):
        raise ValueError("checkpoint normalization mismatch")
    return model.eval()


def metrics(y, p):
    y, p = np.asarray(y).reshape(-1), np.asarray(p).reshape(-1)
    variance = float(np.square(y-y.mean()).sum())
    return {"n": len(y), "r2": 1-float(np.square(p-y).sum())/variance if variance else None, "rmse": float(np.sqrt(np.square(p-y).mean())), "mae": float(np.abs(p-y).mean())}


def predictions_csv(path, row_ids, cfg, labels, out, split):
    values = {key: value.detach().numpy() for key, value in out.items() if isinstance(value, torch.Tensor) and value.ndim == 2 and value.shape[0] == len(row_ids)}
    names = ["original_row_id_0based", "config_id_0based", "split", "Y0"]
    for key, value in values.items():
        names.extend([key] if value.shape[1] == 1 else [f"{key}_{i}" for i in range(value.shape[1])])
    with Path(path).open("x", newline="") as f:
        writer = csv.writer(f); writer.writerow(names)
        for i in range(len(row_ids)):
            writer.writerow([int(row_ids[i]), int(cfg[i]), split[i], float(labels[i, 0])] + [float(v) for value in values.values() for v in value[i]])


def train_arm(arm, data, norm, config, epochs, patience, seed):
    setup(seed)
    model = make_model(arm, norm, config, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=3e-4) if params else None
    x, y = torch.as_tensor(data.raw_x), torch.as_tensor(data.y0)
    tr, va = data.train, data.val
    best, best_epoch, state = math.inf, 0, None
    history = []
    start = time.perf_counter()
    for epoch in range(0, epochs+1 if params else 1):
        model.train()
        if epoch:
            optimizer.zero_grad(set_to_none=True)
            out = model(x[tr])
            objective = force_objective(out["force"], y[tr], norm["force_scale"])
            prior = .02*torch.log(out["multiplier"]).square().mean() if arm not in ("plain_ann", "output_gain") else objective.new_zeros(())
            loss = objective + prior; loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                raise FloatingPointError(f"{arm} seed{seed} invalid gradient at epoch {epoch}")
            optimizer.step()
        model.eval()
        with torch.no_grad():
            tr_out, va_out = model(x[tr]), model(x[va])
            tr_loss = float(force_objective(tr_out["force"], y[tr], norm["force_scale"]))
            va_loss = float(force_objective(va_out["force"], y[va], norm["force_scale"]))
            prior_value = float(.02*torch.log(tr_out["multiplier"]).square().mean()) if arm not in ("plain_ann", "output_gain") else 0.
        if not math.isfinite(tr_loss+va_loss+prior_value):
            raise FloatingPointError(f"{arm} seed{seed} non-finite objective")
        history.append({"epoch": epoch, "train_force_objective": tr_loss, "val_force_objective": va_loss, "train_prior": prior_value, "seconds": time.perf_counter()-start})
        if va_loss < best:
            best, best_epoch, state = va_loss, epoch, copy.deepcopy(model.state_dict())
        if epoch and epoch-best_epoch >= patience:
            break
    model.load_state_dict(state)
    checkpoint = {"format_version": FORMAT_VERSION, "feature_schema_version": FEATURE_SCHEMA_VERSION, "arm": arm, "seed": int(seed), "physics_version": physics.PHYSICS_VERSION, "physics_config": config, "normalization": norm, "architecture": copy.deepcopy(MODEL_SPEC), "num_parameters": sum(p.numel() for p in params), "best_epoch": best_epoch, "best_val_force_objective": best, "state_dict": state, "train_original_row_ids": data.row_ids[tr].tolist(), "val_original_row_ids": data.row_ids[va].tolist()}
    restored = factory(checkpoint)
    with torch.no_grad():
        selected = model(x); roundtrip = restored(x)
    for key in selected:
        if isinstance(selected[key], torch.Tensor):
            torch.testing.assert_close(selected[key], roundtrip[key], rtol=0, atol=0)
    report = {"seed": int(seed), "arm": arm, "train": metrics(data.y0[tr], selected["force"][tr].detach().numpy()), "val": metrics(data.y0[va], selected["force"][va].detach().numpy()), "best_epoch": best_epoch, "best_val_force_objective": best, "num_parameters": checkpoint["num_parameters"], "elapsed_seconds": time.perf_counter()-start, "roundtrip_exact": True}
    return checkpoint, history, report, selected


def local_hashes():
    return {str(p): sha256(p) for p in (Path(__file__), ROOT/"latent_closure.py", OLD_RUN, OLD_PHYSICS) if p.is_file()}


def metadata(data, norm, config, arms, seeds, epochs, patience, pilot):
    return {"status": "source_only_train", "format_version": FORMAT_VERSION, "feature_schema_version": FEATURE_SCHEMA_VERSION, "data_path": str(DATA.resolve()), "data_sha256": sha256(DATA), "old_runner_sha256": sha256(OLD_RUN), "old_physics_sha256": sha256(OLD_PHYSICS), "physics_version": physics.PHYSICS_VERSION, "physics_config": config, "normalization": norm, "arms": list(arms), "seeds": list(seeds), "epochs": int(epochs), "patience": int(patience), "pilot": bool(pilot), "source_original_row_ids": data.row_ids.tolist(), "train_original_row_ids": data.row_ids[data.train].tolist(), "val_original_row_ids": data.row_ids[data.val].tolist(), "split_provenance": data.split_provenance, "feature_names": FEATURE_NAMES_17, "closure_feature_names": Z_NAMES, "angle_feature_names": Z_NAMES+ANGLE_NAMES, "ann_feature_names": Z_NAMES+[f"sin_theta{i}" for i in range(1,4)]+[f"cos_theta{i}" for i in range(1,4)], "angle_feature_definition": "mean(sin(theta)^2), std(sin(theta)^2), mean pairwise sin(theta_i-theta_j)^2; original degrees; permutation and 360-degree invariant", "dtype": "float64", "device": "cpu", "threads": 2, "python": sys.version, "executable": sys.executable, "torch": torch.__version__, "numpy": np.__version__, "h5py": h5py.__version__, "platform": platform.platform(), "optimizer": {"name": "AdamW", "lr": 5e-4, "weight_decay": 3e-4}, "force_loss": {"absolute_standardized_mse": 1., "relative_mse": .35, "log1p_mse": .2, "relative_floor_scale": .08, "closure_logmultiplier_prior": .02}, "checkpoint_selection": "source validation force objective only; epoch0 included", "interpretation": "angle-conditioned effective closure; no claim of true Cd, shielding or shape recovery; target is retrospective and report-only", "script_hashes": local_hashes()}


def train(args):
    if not 1 <= args.epochs <= 2000 or args.patience < 1:
        raise ValueError("epochs must be 1..2000 and patience positive")
    if any(a not in ARMS for a in args.arms) or len(set(args.arms)) != len(args.arms):
        raise ValueError("invalid or duplicate arms")
    data = load_source(args.data, args.baseline)
    setup(7)
    config = asdict(physics.BeamConfig(n_modes=9, n_quad=64))
    norm = normalization(data)
    outdir = new_output(args.outputdir)
    meta = metadata(data, norm, config, args.arms, args.seeds, args.epochs, args.patience, args.pilot)
    dump(outdir/"metadata.json", meta)
    all_report = {}
    for seed in args.seeds:
        seed_dir = outdir/f"seed_{seed}"; seed_dir.mkdir()
        for arm in args.arms:
            folder = seed_dir/arm; folder.mkdir()
            checkpoint, history, report, selected = train_arm(arm, data, norm, config, args.epochs, args.patience, seed)
            with (folder/"checkpoint.pt").open("xb") as f: torch.save(checkpoint, f)
            loaded = factory(torch.load(folder/"checkpoint.pt", map_location="cpu", weights_only=False))
            with torch.no_grad(): disk_out = loaded(torch.as_tensor(data.raw_x))
            torch.testing.assert_close(disk_out["force"], selected["force"], rtol=0, atol=0)
            dump(folder/"history.json", history); dump(folder/"source_metrics.json", report)
            split = np.full(152, "train", dtype=object); split[data.val] = "val"
            predictions_csv(folder/"source_predictions.csv", data.row_ids, data.config_ids, data.y0, selected, split)
            all_report[f"seed_{seed}/{arm}"] = report
            print(json.dumps(report, ensure_ascii=False), flush=True)
    dump(outdir/"source_metrics.json", all_report)
    print(f"source-only training complete: {outdir}", flush=True)


def check(args):
    data = load_source(args.data, args.baseline)
    z, ann, angle = features(data.raw_x)
    shifted = data.raw_x.copy(); shifted[:, 6:9] += 360.
    permuted = data.raw_x.copy(); permuted[:, 6:9] = permuted[:, [7, 8, 6]]
    angle_values = angle[:, -3:]
    if not np.allclose(angle_invariants(shifted), angle_values, rtol=0, atol=1e-14): raise AssertionError("angle periodicity failed")
    if not np.allclose(angle_invariants(permuted), angle_values, rtol=0, atol=1e-14): raise AssertionError("angle permutation invariance failed")
    raw = torch.as_tensor(data.raw_x)
    model = physics.LatentDragPhysics(config=physics.BeamConfig(n_modes=9, n_quad=64)).double()
    with torch.no_grad(): out = model(raw)
    max_residual = float(out["equilibrium_residual"].max())
    if max_residual > 1e-8: raise AssertionError(f"equilibrium residual too large: {max_residual}")
    summary = {"status": "PASS", "source_rows": len(data.row_ids), "train_rows": len(data.train), "val_rows": len(data.val), "angle_features": ANGLE_NAMES, "angle_periodicity": True, "angle_permutation_invariance": True, "max_equilibrium_residual": max_residual, "physics_version": physics.PHYSICS_VERSION, "physics_config": asdict(physics.BeamConfig(n_modes=9, n_quad=64)), "data_sha256": sha256(args.data), "old_physics_sha256": sha256(OLD_PHYSICS)}
    dump(args.output, summary); print(json.dumps(summary, ensure_ascii=False, indent=2))


def freeze(args):
    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_relative_to(ROOT) or run_dir == ROOT: raise ValueError("run directory must be inside follow-up root")
    meta = json.loads((run_dir/"metadata.json").read_text())
    if meta["format_version"] != FORMAT_VERSION or meta["status"] != "source_only_train": raise ValueError("invalid training metadata")
    expected = set(f"seed_{seed}/{arm}" for seed in meta["seeds"] for arm in meta["arms"])
    actual = set(str(p.parent.relative_to(run_dir)) for p in run_dir.glob("seed_*/**/checkpoint.pt"))
    if actual != expected: raise ValueError(f"checkpoint set mismatch: expected {len(expected)}, found {len(actual)}")
    for rel in sorted(expected):
        checkpoint = torch.load(run_dir/(rel+"/checkpoint.pt"), map_location="cpu", weights_only=False)
        factory(checkpoint)
        if checkpoint["arm"] not in meta["arms"] or checkpoint["seed"] not in meta["seeds"]: raise ValueError("checkpoint metadata mismatch")
        if any(checkpoint[k] != meta[k] for k in ("physics_version", "physics_config", "normalization", "train_original_row_ids", "val_original_row_ids")): raise ValueError("checkpoint/training metadata mismatch")
    if sha256(meta["data_path"]) != meta["data_sha256"] or local_hashes() != meta["script_hashes"]: raise ValueError("data or source scripts changed")
    files = [p for p in run_dir.rglob("*") if p.is_file() and p.name != "freeze_manifest.json"]
    hashes = {str(p): sha256(p) for p in files}; hashes.update(meta["script_hashes"]); hashes[meta["data_path"]] = meta["data_sha256"]
    manifest = {"format_version": FORMAT_VERSION, "created_unix": time.time(), "run_dir": str(run_dir), "physics_version": meta["physics_version"], "physics_config": meta["physics_config"], "sha256": hashes, "arms": meta["arms"], "seeds": meta["seeds"], "data_path": meta["data_path"], "interpretation": "frozen source-only candidates; target evaluation is report-only and retrospective"}
    dump(run_dir/"freeze_manifest.json", manifest); print("source-only run frozen; target labels not read")


def verify_freeze(run_dir):
    run_dir = Path(run_dir).resolve(); manifest = json.loads((run_dir/"freeze_manifest.json").read_text())
    if manifest["format_version"] != FORMAT_VERSION or str(run_dir) != manifest["run_dir"]: raise ValueError("freeze identity mismatch")
    for path, expected in manifest["sha256"].items():
        if not Path(path).is_file() or sha256(path) != expected: raise ValueError(f"freeze expired: {path}")
    if physics.PHYSICS_VERSION != manifest["physics_version"]: raise ValueError("physics version changed")
    return manifest


def evaluate(args):
    run_dir = Path(args.run_dir).resolve(); manifest = verify_freeze(run_dir)
    outdir = new_output(args.outputdir)
    models = {}
    for seed in manifest["seeds"]:
        for arm in manifest["arms"]:
            key = f"seed_{seed}/{arm}"; models[key] = factory(torch.load(run_dir/(key+"/checkpoint.pt"), map_location="cpu", weights_only=False))
    # This is the first operation in this function that opens Y0 from the target rows.
    with h5py.File(manifest["data_path"], "r") as f:
        group = f["pinn_data"]; raw, cfg = read_x_config(group); rows = np.flatnonzero(np.isin(cfg, [4,5,6,7])); y = read_y0(group["Y_matrix"], rows)
    if len(rows) != 76 or not np.isfinite(y).all(): raise ValueError("target evaluation requires 76 finite Y0 rows")
    data = load_source(); result = {}
    for key, model in models.items():
        with torch.no_grad(): pred = model(torch.as_tensor(raw[rows]))
        values = pred["force"].numpy(); result[key] = {"overall": metrics(y, values), "per_config": {str(c): metrics(y[cfg[rows] == c], values[cfg[rows] == c]) for c in [4,5,6,7]}}
        predictions_csv(outdir/f"{key.replace('/', '__')}_target_predictions.csv", rows, cfg[rows], y, pred, ["retrospective_target"]*76)
    dump(outdir/"target_metrics.json", result); dump(outdir/"evaluation_metadata.json", {"run_dir": str(run_dir), "freeze_sha256": sha256(run_dir/"freeze_manifest.json"), "target_row_ids": rows.tolist(), "physics_version": manifest["physics_version"], "interpretation": "historically viewed retrospective target report; not used for selection"}); print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__); commands = parser.add_subparsers(dest="command", required=True)
    tr = commands.add_parser("train"); tr.add_argument("--outputdir", required=True); tr.add_argument("--data", type=Path, default=DATA); tr.add_argument("--baseline", type=Path, default=BASELINE); tr.add_argument("--epochs", type=int, default=20); tr.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS)); tr.add_argument("--seeds", nargs="+", type=int, default=[7,42,123]); tr.add_argument("--patience", type=int, default=250); tr.add_argument("--pilot", action="store_true")
    ck = commands.add_parser("check"); ck.add_argument("--output", type=Path, required=True); ck.add_argument("--data", type=Path, default=DATA); ck.add_argument("--baseline", type=Path, default=BASELINE)
    fr = commands.add_parser("freeze"); fr.add_argument("--run-dir", required=True)
    ev = commands.add_parser("evaluate"); ev.add_argument("--run-dir", required=True); ev.add_argument("--outputdir", required=True)
    args = parser.parse_args()
    if args.command == "train": train(args)
    elif args.command == "check": check(args)
    elif args.command == "freeze": freeze(args)
    else: evaluate(args)


if __name__ == "__main__": main()
