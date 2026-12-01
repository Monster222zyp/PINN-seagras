"""独立潜变量闭合实验：仅源实验 Y0 训练；冻结后才可评估回顾性目标留出集。"""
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
import h5py
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
DATA = PROJECT / "data/pinn_training_data.mat"
BASELINE = PROJECT / "experiment_results/no_anchor_20261008/beam_original_seed7_fsi10_epochs2000/run_config.json"
ARMS = ("fixed_physics", "output_gain", "scalar_load", "neural_frozen", "neural_coupled", "plain_ann")
FEATURE_NAMES_17 = ["U", "Re", "Ca", "E", "h", "t", "theta1_init_deg", "theta2_init_deg", "theta3_init_deg", "D", "H", "L", "H_soft", "b", "N_per_column", "Cd_soft", "Cd_cyl"]
Z_NAMES = ["log10_Re_recomputed", "log10_Ca_Cd2_recomputed", "h/L", "t/L", "b/L"]
FORMAT_VERSION = 1
MODEL_SPEC = {"activation": "SiLU", "hidden": [16, 16], "ann_inputs": 11, "closure_inputs": 5,
              "multiplier": "exp(log(2)*tanh(g))", "stem_cd": 1.2, "leaf_cd_prior": 2.,
              "shielding": 1., "angles": "原始输入角度保持不变"}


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


def physics_api():
    # 延迟导入：数据权限检查不依赖物理层已交付。
    return importlib.import_module("latent_closure")


def new_output(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT) or path == ROOT:
        raise ValueError(f"输出必须位于实验目录下的新子目录：{ROOT}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def read_config(group):
    cfg = (np.asarray(group["config_index"][()], dtype=np.int64).reshape(-1)
           if "config_index" in group else np.repeat(np.arange(12), 19))
    if (cfg.shape != (228,) or np.any((cfg < 0) | (cfg > 11))
            or not np.array_equal(np.bincount(cfg, minlength=12), np.full(12, 19))):
        raise ValueError("配置元数据必须是0-based的12配置、每配置19行")
    if "source_id" in group and np.any(group["source_id"][()] != 0):
        raise ValueError("禁止synthetic数据")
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
        raise ValueError(f"仅接受原始228行实验17输入，实际{ds.shape}")
    if not np.isfinite(x).all():
        raise ValueError("选定的实验X必须有限")
    return np.ascontiguousarray(x), cfg[rows]


def read_y0(dataset, rows):
    # HDF5 hyperslab只请求选中行的第0列；从未读取Y[:,1:]或未选中的Y0。
    rows = np.asarray(rows, dtype=np.int64)
    if dataset.shape == (27, 228):
        out = dataset[0, rows]
    elif dataset.shape == (228, 27):
        out = dataset[rows, 0]
    else:
        raise ValueError(f"Y矩阵形状异常：{dataset.shape}")
    return np.asarray(out, dtype=np.float64).reshape(-1, 1)


def source_split(row_ids, baseline=BASELINE):
    # 精确复现主split_experimental_random：先过滤源数据，再以seed7随机划分。
    shuffled = np.arange(len(row_ids))
    np.random.default_rng(7).shuffle(shuffled)
    val = np.sort(shuffled[:38])
    train = np.sort(shuffled[38:])
    provenance = {"method": "主split_experimental_random的seed7/val_ratio0.25复现", "seed": 7}
    if baseline is not None and Path(baseline).exists():
        meta = json.loads(Path(baseline).read_text())
        args = meta["args"]
        if args["seed"] != 7 or args["exclude_configs"] != [4, 5, 6, 7] or args["val_ratio"] != .25:
            raise ValueError("历史baseline的源划分协议不匹配")
        saved_train = np.asarray(meta.get("train_indices", []), dtype=np.int64)
        saved_val = np.asarray(meta.get("val_indices", []), dtype=np.int64)
        if saved_train.size and saved_val.size:
            # 历史train_indices在filtered experimental + synthetic中；只取前152实验行。
            saved_train = saved_train[saved_train < len(row_ids)]
            if not np.array_equal(saved_train, train) or not np.array_equal(saved_val, val):
                raise ValueError("历史filtered索引与主函数复现不一致，拒绝混淆原始行号")
            train, val = saved_train, saved_val
            provenance = {"method": "历史filtered索引经实际source rowIDs映射原行", "path": str(Path(baseline).resolve()), "sha256": sha256(baseline), "seed": 7}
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
            raise ValueError("源实验必须152行")
        # HDF5直接切source：目标X/Y与源Y1:均不进入训练对象。
        x, source_cfg = read_x_config(group, rows)
        y0 = read_y0(group["Y_matrix"], rows)
    if not np.isfinite(y0).all():
        raise ValueError("源Y0必须有限；目标标签可以全部NaN")
    train, val, provenance = source_split(rows, baseline)
    return SourceData(x, y0, source_cfg, rows, train, val, provenance)


def features(raw):
    x = np.asarray(raw, dtype=np.float64)
    if np.any(x[:, [3, 4, 5, 9, 11]] <= 0) or np.any(x[:, 0] < 0):
        raise ValueError("材料、几何必须正值，流速必须非负")
    re = 1000.0 * x[:, 0] * x[:, 9] / 1e-3
    ca = 6.0 * 1000.0 * 2.0 * x[:, 0] ** 2 * x[:, 11] ** 3 / (x[:, 3] * x[:, 5] ** 3)
    z = np.column_stack((np.log10(np.maximum(re, 1e-12)), np.log10(np.maximum(ca, 1e-12)), x[:, 4]/x[:, 11], x[:, 5]/x[:, 11], x[:, 13]/x[:, 11]))
    theta = np.deg2rad(x[:, 6:9])
    return z, np.column_stack((z, np.sin(theta), np.cos(theta)))


def normalization(data):
    z, ann = features(data.raw_x[data.train])
    result = {"force_scale": max(float(np.std(data.y0[data.train])), 1e-6), "fitted_original_row_ids": data.row_ids[data.train].tolist()}
    for name, values in (("closure", z), ("ann", ann)):
        std = values.std(axis=0)
        result[name] = {"mean": values.mean(axis=0).tolist(), "std": np.where(std < 1e-8, 1., std).tolist()}
    return result


def force_objective(pred, target, scale):
    # 与主代码normalized_mse/relative_mse/log_mse及默认权重完全一致。
    abs_loss = ((pred-target)/max(scale, 1e-8)).square().mean()
    rel_loss = ((pred-target)/torch.maximum(target.abs(), target.new_tensor(max(scale, 1e-6)*.08))).square().mean()
    log_loss = (torch.log1p(pred.clamp_min(0))-torch.log1p(target.clamp_min(0))).square().mean()
    return abs_loss + .35*rel_loss + .2*log_loss


class ClosureModel(nn.Module):
    def __init__(self, arm, norm, config, api=None):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm, self.norm, self.config = arm, norm, config
        self._fixed_cache = {}
        api = physics_api() if api is None else api
        self.physics = api.LatentDragPhysics(config=api.BeamConfig(**config)).double()
        for parameter in self.physics.parameters():
            if parameter.requires_grad:
                raise ValueError("物理层不得包含额外可训练参数")
        spec = norm["ann" if arm == "plain_ann" else "closure"]
        self.register_buffer("mean", torch.tensor(spec["mean"], dtype=torch.float64))
        self.register_buffer("std", torch.tensor(spec["std"], dtype=torch.float64))
        if arm in ("scalar_load", "output_gain"):
            self.g = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        elif arm in ("neural_frozen", "neural_coupled", "plain_ann"):
            n = 11 if arm == "plain_ann" else 5
            self.net = nn.Sequential(nn.Linear(n, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)).double()
            if arm != "plain_ann":
                nn.init.zeros_(self.net[-1].weight)
                nn.init.zeros_(self.net[-1].bias)

    def fixed_result(self, raw_x):
        # 按输入内容缓存m=1的完整平衡状态，避免每个epoch重求冻结形状。
        key = (tuple(raw_x.shape), raw_x.detach().contiguous().numpy().tobytes())
        if key not in self._fixed_cache:
            with torch.no_grad():
                self._fixed_cache[key] = {k: v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
                                          for k, v in self.physics(raw_x).items()}
        return dict(self._fixed_cache[key])

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self._fixed_cache.clear()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, raw_x):
        if raw_x.dtype != torch.float64 or raw_x.device.type != "cpu":
            raise ValueError("仅支持CPU float64")
        if self.arm in ("plain_ann", "neural_frozen", "neural_coupled"):
            z, ann = features(raw_x.detach().numpy())
            value = torch.as_tensor(ann if self.arm == "plain_ann" else z)
            g = self.net((value-self.mean)/self.std)
            if self.arm == "plain_ann":
                return {"force": torch.nn.functional.softplus(g)*self.norm["force_scale"], "multiplier": torch.ones_like(g)}
        elif self.arm in ("scalar_load", "output_gain"):
            g = self.g.expand(len(raw_x), 1)
        else:
            g = raw_x.new_zeros((len(raw_x), 1))
        multiplier = torch.exp(math.log(2.)*torch.tanh(g))
        if self.arm in ("fixed_physics", "output_gain", "neural_frozen"):
            result = self.fixed_result(raw_x)
            if self.arm == "output_gain":
                result["force"] = result["force"]*multiplier
            elif self.arm == "neural_frozen":
                result["leaf"] = result["leaf"]*multiplier
                result["columns"] = result["columns"]*multiplier
                result["force"] = result["stem"]+result["leaf"]
            # 形状及平衡残差仍指向m=1基态；冻结形状不声称满足修正载荷的平衡。
        else:
            result = dict(self.physics(raw_x, multiplier=multiplier, frozen_shape=False))
        result["multiplier"] = multiplier
        if not torch.isfinite(result["force"]).all():
            raise FloatingPointError(f"{self.arm}得到非有限阻力")
        return result


def make_model(arm, norm, config, api=None):
    setup(7)  # frozen/coupled严格同网络初始化。
    return ClosureModel(arm, norm, config, api=api).double()


def factory(checkpoint, api=None):
    api = physics_api() if api is None else api
    if checkpoint["format_version"] != FORMAT_VERSION or checkpoint["physics_version"] != api.PHYSICS_VERSION:
        raise ValueError("checkpoint格式或物理版本不一致")
    if checkpoint["architecture"] != MODEL_SPEC:
        raise ValueError("checkpoint网络构造参数不一致")
    if asdict(api.BeamConfig(**checkpoint["physics_config"])) != checkpoint["physics_config"]:
        raise ValueError("checkpoint必须保存完整物理构造参数")
    model = make_model(checkpoint["arm"], checkpoint["normalization"], checkpoint["physics_config"], api)
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != checkpoint["num_parameters"]:
        raise ValueError("恢复模型的参数量不匹配")
    expected_mean, expected_std = model.mean.clone(), model.std.clone()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if not torch.equal(model.mean, expected_mean) or not torch.equal(model.std, expected_std):
        raise ValueError("checkpoint标准化配置与state不一致")
    return model.eval()


def metrics(y, p):
    y, p = np.asarray(y).reshape(-1), np.asarray(p).reshape(-1)
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("指标输入包含非有限值")
    variance = float(np.square(y-y.mean()).sum())
    return {"n": len(y), "r2": 1-float(np.square(p-y).sum())/variance if variance else None, "rmse": float(np.sqrt(np.square(p-y).mean())), "mae": float(np.abs(p-y).mean())}


def predictions_csv(path, row_ids, cfg, labels, out, split):
    values = {key: value.detach().numpy() for key, value in out.items() if isinstance(value, torch.Tensor) and value.ndim == 2 and value.shape[0] == len(row_ids)}
    names = ["original_row_id_0based", "config_id_0based", "split", "Y0"]
    for key, value in values.items():
        names.extend([key] if value.shape[1] == 1 else [f"{key}_{i}" for i in range(value.shape[1])])
    with Path(path).open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(names)
        for i in range(len(row_ids)):
            writer.writerow([int(row_ids[i]), int(cfg[i]), split[i], float(labels[i, 0])] + [float(v) for value in values.values() for v in value[i]])


def train_arm(arm, data, norm, config, epochs, patience, api=None):
    api = physics_api() if api is None else api
    model = make_model(arm, norm, config, api)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=3e-4) if params else None
    x = torch.as_tensor(data.raw_x)
    y = torch.as_tensor(data.y0)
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
            loss = objective+prior
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                raise FloatingPointError(f"{arm}第{epoch}轮梯度缺失或非有限")
            optimizer.step()
        model.eval()
        with torch.no_grad():
            tr_out, va_out = model(x[tr]), model(x[va])
            tr_loss = float(force_objective(tr_out["force"], y[tr], norm["force_scale"]))
            va_loss = float(force_objective(va_out["force"], y[va], norm["force_scale"]))
            prior_value = float(.02*torch.log(tr_out["multiplier"]).square().mean()) if arm not in ("plain_ann", "output_gain") else 0.
        if not math.isfinite(tr_loss+va_loss+prior_value):
            raise FloatingPointError(f"{arm}训练/验证目标非有限")
        history.append({"epoch": epoch, "train_force_objective": tr_loss, "val_force_objective": va_loss, "train_prior": prior_value, "seconds": time.perf_counter()-start})
        if va_loss < best:
            best, best_epoch = va_loss, epoch
            state = copy.deepcopy(model.state_dict())  # 包含物理层get_extra_state的字典。
        if epoch and epoch-best_epoch >= patience:
            break
    model.load_state_dict(state)
    checkpoint = {"format_version": FORMAT_VERSION, "arm": arm, "physics_version": api.PHYSICS_VERSION, "physics_config": config, "normalization": norm, "architecture": copy.deepcopy(MODEL_SPEC), "num_parameters": sum(p.numel() for p in params), "best_epoch": best_epoch, "best_val_force_objective": best, "state_dict": state, "train_original_row_ids": data.row_ids[tr].tolist(), "val_original_row_ids": data.row_ids[va].tolist()}
    restored = factory(checkpoint, api)
    with torch.no_grad():
        selected = model(x)
        roundtrip = restored(x)
    for key in selected:
        if isinstance(selected[key], torch.Tensor):
            torch.testing.assert_close(selected[key], roundtrip[key], rtol=0, atol=0)
    report = {"train": metrics(data.y0[tr], selected["force"][tr].detach().numpy()), "val": metrics(data.y0[va], selected["force"][va].detach().numpy()), "best_epoch": best_epoch, "best_val_force_objective": best, "num_parameters": checkpoint["num_parameters"], "elapsed_seconds": time.perf_counter()-start, "roundtrip_exact": True}
    return checkpoint, history, report, selected


def run_train(args):
    setup()
    if not 1 <= args.epochs <= 2000:
        raise ValueError("epochs必须在1..2000")
    data = load_source(args.data, args.baseline)
    api = physics_api()
    config = asdict(api.BeamConfig(n_modes=args.n_modes, n_quad=args.n_quad))
    norm = normalization(data)
    outdir = new_output(args.outputdir)
    metadata = {"status": "source_only_train", "format_version": FORMAT_VERSION, "data_path": str(Path(args.data).resolve()), "data_sha256": sha256(args.data), "physics_version": api.PHYSICS_VERSION, "physics_config": config, "normalization": norm, "arms": args.arms, "seed": 7, "epochs": args.epochs, "patience": args.patience, "pilot": args.pilot, "batch_size_requested": 128, "batch_size_actual": 114, "optimizer": {"name": "AdamW", "lr": 5e-4, "weight_decay": 3e-4}, "force_loss": {"absolute_standardized_mse": 1., "relative_mse": .35, "log1p_mse": .2, "relative_floor_scale": .08, "closure_logmultiplier_prior": .02}, "checkpoint_selection": "仅源验证force objective；含epoch0", "split_provenance": data.split_provenance, "source_original_row_ids": data.row_ids.tolist(), "train_original_row_ids": data.row_ids[data.train].tolist(), "val_original_row_ids": data.row_ids[data.val].tolist(), "feature_names": FEATURE_NAMES_17, "closure_feature_names": Z_NAMES, "ann_feature_names": Z_NAMES+[f"sin_theta{i}" for i in range(1,4)]+[f"cos_theta{i}" for i in range(1,4)], "dtype": "float64", "device": "cpu", "threads": 2, "python": sys.version, "executable": sys.executable, "torch": torch.__version__, "numpy": np.__version__, "h5py": h5py.__version__, "platform": platform.platform(), "command": sys.argv, "interpretation": "有效闭合参数不代表唯一真实内部参数；目标是已被历史开发查看的回顾性留出集", "script_hashes": script_hashes()}
    dump(outdir/"metadata.json", metadata)
    report = {}
    for arm in args.arms:
        folder = outdir/arm
        folder.mkdir()
        checkpoint, history, report[arm], selected = train_arm(arm, data, norm, config, args.epochs, args.patience)
        with (folder/"checkpoint.pt").open("xb") as f:
            torch.save(checkpoint, f)
        # 真正磁盘checkpoint工厂往返，覆盖高风险架构恢复。
        loaded = factory(torch.load(folder/"checkpoint.pt", map_location="cpu", weights_only=False))
        with torch.no_grad():
            disk_out = loaded(torch.as_tensor(data.raw_x))
        torch.testing.assert_close(disk_out["force"], selected["force"], rtol=0, atol=0)
        dump(folder/"history.json", history)
        with (folder/"history.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        dump(folder/"source_metrics.json", report[arm])
        split = np.full(152, "train", dtype=object)
        split[data.val] = "val"
        predictions_csv(folder/"source_predictions.csv", data.row_ids, data.config_ids, data.y0, selected, split)
        print(json.dumps({"arm": arm, **report[arm]}, ensure_ascii=False), flush=True)
    dump(outdir/"source_metrics.json", report)
    print(f"仅源训练完成：{outdir}；需独立freeze后才能evaluate。", flush=True)


def script_hashes():
    names = ["run_latent_closure.py", "check_protocol.py", "latent_closure.py", "check_physics.py", "PHYSICS_MODEL.md", "RESEARCH_CRITERIA.md", "PILOT_PROTOCOL.md", "PROTECTED_INPUTS.json"]
    return {str(ROOT/name): sha256(ROOT/name) for name in names if (ROOT/name).is_file()}


def freeze(run_dir):
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_relative_to(ROOT) or run_dir == ROOT:
        raise ValueError("训练目录必须在独立实验目录内")
    meta = json.loads((run_dir/"metadata.json").read_text())
    if meta["format_version"] != FORMAT_VERSION or meta["status"] != "source_only_train":
        raise ValueError("训练元数据格式或状态不匹配")
    if not (run_dir/"source_metrics.json").is_file():
        raise ValueError("训练未全部完成，不能冻结")
    for arm in meta["arms"]:
        checkpoint = torch.load(run_dir/arm/"checkpoint.pt", map_location="cpu", weights_only=False)
        factory(checkpoint)
        if checkpoint["arm"] != arm or any(checkpoint[k] != meta[k] for k in
                ("physics_version", "physics_config", "normalization", "train_original_row_ids", "val_original_row_ids")):
            raise ValueError("checkpoint与训练配置不一致，不能冻结")
    if sha256(meta["data_path"]) != meta["data_sha256"]:
        raise ValueError("数据已改变，不能冻结")
    if script_hashes() != meta["script_hashes"]:
        raise ValueError("训练后脚本已改变，不能冻结旧checkpoint")
    files = [p for p in run_dir.rglob("*") if p.is_file() and p.name != "freeze_manifest.json"]
    hashes = {str(p): sha256(p) for p in files}
    hashes.update(meta["script_hashes"])
    hashes[meta["data_path"]] = meta["data_sha256"]
    manifest = {"format_version": FORMAT_VERSION, "created_unix": time.time(), "run_dir": str(run_dir), "physics_version": meta["physics_version"], "physics_config": meta["physics_config"], "sha256": hashes, "arms": meta["arms"], "data_path": meta["data_path"], "interpretation": "冻结后目标只用于报告，禁止据此改选checkpoint、模型或超参数"}
    dump(run_dir/"freeze_manifest.json", manifest)
    return manifest


def verify_freeze(run_dir):
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_relative_to(ROOT) or run_dir == ROOT:
        raise ValueError("冻结目录必须在独立实验目录内")
    manifest = json.loads((run_dir/"freeze_manifest.json").read_text())
    if manifest["format_version"] != FORMAT_VERSION or str(run_dir) != manifest["run_dir"]:
        raise ValueError("冻结格式或目录身份不一致")
    if any(manifest["sha256"].get(path) != value for path, value in script_hashes().items()):
        raise ValueError("冻结已过期，脚本集合或内容已改变")
    for path, expected in manifest["sha256"].items():
        if not Path(path).is_file() or sha256(path) != expected:
            raise ValueError(f"冻结已过期，文件变动：{path}")
    if physics_api().PHYSICS_VERSION != manifest["physics_version"]:
        raise ValueError("物理版本已变更")
    return manifest


def run_evaluate(args):
    setup()
    run_dir = Path(args.run_dir).resolve()
    manifest = verify_freeze(run_dir)  # 验证完整性之后才允许打开目标Y0。
    outdir = new_output(args.outputdir)
    models = {arm: factory(torch.load(run_dir/arm/"checkpoint.pt", map_location="cpu", weights_only=False)) for arm in manifest["arms"]}
    with h5py.File(manifest["data_path"], "r") as f:
        group = f["pinn_data"]
        raw, cfg = read_x_config(group)
        rows = np.flatnonzero(np.isin(cfg, [4,5,6,7]))
        y = read_y0(group["Y_matrix"], rows)
    if len(rows) != 76 or not np.isfinite(y).all():
        raise ValueError("目标评估需要76个有限Y0")
    result = {}
    for arm, model in models.items():
        model.eval()
        with torch.no_grad():
            pred = model(torch.as_tensor(raw[rows]))
        values = pred["force"].detach().numpy()
        result[arm] = {"overall": metrics(y, values), "per_config": {str(c): metrics(y[cfg[rows] == c], values[cfg[rows] == c]) for c in [4,5,6,7]}}
        predictions_csv(outdir/f"{arm}_target_predictions.csv", rows, cfg[rows], y, pred, ["retrospective_target"]*76)
    dump(outdir/"target_metrics.json", result)
    dump(outdir/"evaluation_metadata.json", {"run_dir": str(run_dir), "freeze_sha256": sha256(run_dir/"freeze_manifest.json"), "target_row_ids": rows.tolist(), "physics_version": manifest["physics_version"], "interpretation": "历史已查看的回顾性留出检验；本结果不用于选型"})
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--outputdir", required=True)
    train.add_argument("--data", type=Path, default=DATA)
    train.add_argument("--baseline", type=Path, default=BASELINE)
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    train.add_argument("--patience", type=int, default=250)
    train.add_argument("--n-modes", type=int, default=5)
    train.add_argument("--n-quad", type=int, default=32)
    train.add_argument("--pilot", action="store_true", help="仅源计时；不打开目标标签")
    fr = commands.add_parser("freeze")
    fr.add_argument("--run-dir", required=True)
    ev = commands.add_parser("evaluate")
    ev.add_argument("--run-dir", required=True)
    ev.add_argument("--outputdir", required=True)
    args = parser.parse_args()
    if args.command == "train":
        if args.patience < 1 or len(set(args.arms)) != len(args.arms):
            parser.error("patience必须正值且arms不能重复")
        run_train(args)
    elif args.command == "freeze":
        freeze(args.run_dir)
        print("协议与结果已冻结，尚未读取目标标签。")
    else:
        run_evaluate(args)


if __name__ == "__main__":
    main()
