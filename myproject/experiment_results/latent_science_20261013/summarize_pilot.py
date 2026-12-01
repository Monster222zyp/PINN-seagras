"""独立复算已冻结实验的目标指标，补充同记录 MATLAB 参照。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


LABELS = {
    "fixed_physics": "固定物理",
    "output_gain": "总力比例校准",
    "scalar_load": "标量载荷校准",
    "neural_frozen": "潜变量网络、冻结变形",
    "neural_coupled": "潜变量网络、耦合变形",
    "plain_ann": "普通神经网络",
    "matlab": "保存的 MATLAB",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(y, pred):
    error = np.asarray(pred) - np.asarray(y)
    return {"n": len(y), "r2": float(1 - np.sum(error**2) / np.sum((y - np.mean(y))**2)),
            "rmse": float(np.sqrt(np.mean(error**2))), "mae": float(np.mean(abs(error)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.evaluation / "evaluation_metadata.json").read_text())
    run = Path(meta["run_dir"])
    freeze_file = run / "freeze_manifest.json"
    assert sha(freeze_file) == meta["freeze_sha256"], "评价后冻结清单发生变化"
    freeze = json.loads(freeze_file.read_text())
    saved = json.loads((args.evaluation / "target_metrics.json").read_text())
    source = json.loads((run / "source_metrics.json").read_text())
    rows = np.asarray(meta["target_row_ids"], dtype=int)
    assert np.array_equal(rows, np.arange(76, 152)), "非预定76条目标记录"
    with h5py.File(freeze["data_path"], "r") as f:
        group = f["pinn_data"]
        ds = group["Y_matrix"]
        y = np.asarray(ds[0, rows]) if ds.shape[0] == 27 else np.asarray(ds[rows, 0])
        matlab = np.asarray(ds[1, rows]) if ds.shape[0] == 27 else np.asarray(ds[rows, 1])
    configs = rows // 19
    predictions = {"matlab": matlab}
    multipliers = {}
    for arm in saved:
        with (args.evaluation / f"{arm}_target_predictions.csv").open() as f:
            records = list(csv.DictReader(f))
        assert np.array_equal([int(r["original_row_id_0based"]) for r in records], rows)
        np.testing.assert_allclose([float(r["Y0"]) for r in records], y, rtol=0, atol=0)
        pred = np.array([float(r["force"]) for r in records])
        predictions[arm] = pred
        for key, value in metrics(y, pred).items():
            np.testing.assert_allclose(value, saved[arm]["overall"][key], rtol=1e-12, atol=1e-12)
        for config in np.unique(configs):
            mask = configs == config
            for key, value in metrics(y[mask], pred[mask]).items():
                np.testing.assert_allclose(value, saved[arm]["per_config"][str(config)][key], rtol=1e-12, atol=1e-12)
        if "multiplier" in records[0]:
            m = np.array([float(r["multiplier"]) for r in records])
            multipliers[arm] = {"min": float(m.min()), "median": float(np.median(m)), "max": float(m.max())}
    all_metrics = {arm: {"overall": metrics(y, pred), "per_config": {str(c): metrics(y[configs == c], pred[configs == c]) for c in np.unique(configs)}} for arm, pred in predictions.items()}
    args.output.mkdir(exist_ok=False)
    comparison = {"interpretation": "统一冻结后的回顾性76条目标评价，不用于模型或种子选择", "metrics": all_metrics,
                  "source_metrics": source, "effective_multiplier_summary": multipliers,
                  "verification": "独立从逐行CSV复算，与已保存总体及四配置指标一致", "source_files": {
                      "freeze": {"path": str(freeze_file), "sha256": sha(freeze_file)},
                      "target_metrics": {"path": str(args.evaluation / "target_metrics.json"), "sha256": sha(args.evaluation / "target_metrics.json")},
                      "analysis_script": {"path": str(Path(__file__).resolve()), "sha256": sha(__file__)}}}
    (args.output / "comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n")
    with (args.output / "comparison.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arm", "group", "n", "r2", "rmse_N", "mae_N"])
        for arm, groups in all_metrics.items():
            for group, values in [("all_76", groups["overall"]), *groups["per_config"].items()]:
                writer.writerow([arm, group, values["n"], values["r2"], values["rmse"], values["mae"]])
    lines = ["# 独立复算：潜变量初步比较", "", "全部模型先冻结后评价；同一76条Rguijiao记录，属于回顾性检验。", "", "| 模型 | 目标 R² | 目标 RMSE / N | 目标 MAE / N | 源验证 RMSE / N | 选中 epoch |", "|---|---:|---:|---:|---:|---:|"]
    for arm, groups in all_metrics.items():
        v = groups["overall"]
        sv = source.get(arm, {})
        vr = f'{sv["val"]["rmse"]:.6f}' if sv else "—"
        epoch = str(sv.get("best_epoch", "—"))
        lines.append(f'| {LABELS[arm]} | {v["r2"]:.6f} | {v["rmse"]:.6f} | {v["mae"]:.6f} | {vr} | {epoch} |')
    lines += ["", "逐配置完整结果见 comparison.csv。结果只能支持相应模型、数据权限和计算预算下的结论；数值正确不自动意味着实验机制已验证。", ""]
    (args.output / "COMPARISON.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
