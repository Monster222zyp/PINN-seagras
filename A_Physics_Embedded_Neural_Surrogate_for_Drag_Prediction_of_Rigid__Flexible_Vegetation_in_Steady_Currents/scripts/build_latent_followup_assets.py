"""Build publication assets from the frozen latent follow-up outputs.

This script only reads saved source metrics, frozen target CSVs and the
original saved MATLAB column in the protected MAT file. It never trains,
selects a seed, calls MATLAB, or edits the original data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import h5py
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parents[1]
FOLLOW = ROOT / "myproject/experiment_results/latent_science_20261013_followup"
RUN = FOLLOW / "formal_seed7_42_123_300"
EVAL = FOLLOW / "formal_seed7_42_123_300_target"
SUMMARY = FOLLOW / "followup_summary.json"
DATA = ROOT / "myproject/data/pinn_training_data.mat"
PROTECTED = ROOT / "myproject/experiment_results/latent_science_20261013/PROTECTED_INPUTS.json"
OLD_FREEZE = ROOT / "myproject/experiment_results/latent_science_20261013/pilot_seed7_100epochs/freeze_manifest.json"

CONFIG_LABELS = {
    4: "20 mm; label 0",
    5: "20 mm; label 180",
    6: "10 mm; label 0",
    7: "10 mm; label 180",
}
ARMS = ["fixed_physics", "output_gain", "scalar_load", "neural_frozen", "neural_coupled", "plain_ann", "angle_frozen", "angle_coupled"]
SEEDS = [7, 42, 123]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "ids": np.array([int(row["original_row_id_0based"]) for row in rows]),
        "cfg": np.array([int(row["config_id_0based"]) for row in rows]),
        "y": np.array([float(row["Y0"]) for row in rows]),
        "p": np.array([float(row["force"]) for row in rows]),
    }


def metrics(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return {
        "n": int(y.size),
        "r2": float(1.0 - np.square(p - y).sum() / np.square(y - y.mean()).sum()),
        "rmse": float(np.sqrt(np.square(p - y).mean())),
        "mae": float(np.abs(p - y).mean()),
    }


def load_mat_target():
    with h5py.File(DATA, "r") as handle:
        x = np.asarray(handle["pinn_data/X_matrix"], dtype=np.float64).T
        y = np.asarray(handle["pinn_data/Y_matrix"], dtype=np.float64).T
    # The target rows are the original 0-based rows 76..151.
    rows = np.arange(76, 152)
    return x[rows], y[rows, 0], y[rows, 1]


def collect_target():
    files = sorted(EVAL.glob("seed_*__*_target_predictions.csv"))
    expected = len(SEEDS) * len(ARMS)
    if len(files) != expected:
        raise RuntimeError(f"expected {expected} target files, found {len(files)}")
    records = {}
    ids_ref = cfg_ref = y_ref = None
    for path in files:
        stem = path.name.removesuffix("_target_predictions.csv")
        seed_text, arm = stem.split("__", 1)
        seed = int(seed_text.removeprefix("seed_"))
        value = read_csv(path)
        if ids_ref is None:
            ids_ref, cfg_ref, y_ref = value["ids"], value["cfg"], value["y"]
        elif not (np.array_equal(ids_ref, value["ids"]) and np.array_equal(cfg_ref, value["cfg"]) and np.array_equal(y_ref, value["y"])):
            raise RuntimeError(f"row/label mismatch in {path}")
        records[(seed, arm)] = value
    return records, ids_ref, cfg_ref, y_ref


def verify_freeze_manifest():
    manifest_path = RUN / "freeze_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    mismatches = []
    for raw_path, expected in manifest["sha256"].items():
        path = Path(raw_path)
        if not path.is_file():
            mismatches.append({"path": raw_path, "reason": "missing"})
            continue
        actual = sha256(path)
        if actual != expected:
            mismatches.append({"path": raw_path, "expected": expected, "actual": actual})
    evaluation_meta = json.loads((EVAL / "evaluation_metadata.json").read_text())
    return {
        "status": "PASS" if not mismatches and evaluation_meta["freeze_sha256"] == sha256(manifest_path) else "FAIL",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "manifest_file_count": len(manifest["sha256"]),
        "evaluation_freeze_sha256": evaluation_meta["freeze_sha256"],
        "mismatches": mismatches,
    }


def verify_protected():
    expected = {entry["path"]: entry["sha256"] for entry in json.loads(PROTECTED.read_text())["files"]}
    checks = {}
    for rel, target in expected.items():
        path = ROOT / rel
        actual = sha256(path)
        checks[rel] = {"expected": target, "actual": actual, "matches": actual == target}
    return {"status": "PASS" if all(item["matches"] for item in checks.values()) else "FAIL", "files": checks}


def verify_summary(records, summary):
    """Recompute table metrics from CSVs without importing the experiment code."""
    source = json.loads((RUN / "source_metrics.json").read_text())
    target = json.loads((EVAL / "target_metrics.json").read_text())
    errors = []

    def check(actual, expected):
        if not math.isfinite(actual) or not math.isfinite(expected):
            raise AssertionError("non-finite metric")
        errors.append(abs(actual - expected))
        if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise AssertionError(f"metric mismatch: {actual} != {expected}")

    def recompute(y, p):
        n = len(y)
        mean = math.fsum(y) / n
        sse = math.fsum((a - b) ** 2 for a, b in zip(y, p))
        sst = math.fsum((a - mean) ** 2 for a in y)
        return {"n": n, "r2": 1 - sse / sst, "rmse": math.sqrt(sse / n),
                "mae": math.fsum(abs(a - b) for a, b in zip(y, p)) / n}

    def moments(values):
        mean = math.fsum(values) / len(values)
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))
        return mean, sd

    expected_keys = {f"seed_{seed}/{arm}" for seed in SEEDS for arm in ARMS}
    assert set(source) == set(target) == expected_keys
    assert set(records) == {(seed, arm) for seed in SEEDS for arm in ARMS}
    config_sds = {}
    for arm in ARMS:
        runs = []
        for seed in SEEDS:
            key = f"seed_{seed}/{arm}"
            row = records[(seed, arm)]
            assert np.array_equal(row["ids"], np.arange(76, 152))
            assert np.array_equal(row["cfg"], row["ids"] // 19)
            run = {"overall": recompute(row["y"], row["p"]), "per_config": {}}
            for cfg in range(4, 8):
                mask = row["cfg"] == cfg
                assert int(mask.sum()) == 19
                run["per_config"][str(cfg)] = recompute(row["y"][mask], row["p"][mask])
            for scope in ["overall"] + list(run["per_config"]):
                actual = run["overall"] if scope == "overall" else run["per_config"][scope]
                saved = target[key]["overall"] if scope == "overall" else target[key]["per_config"][scope]
                for metric, value in actual.items():
                    check(value, saved[metric])
            runs.append(run)
            assert source[key]["roundtrip_exact"]
            assert source[key]["train"]["n"] == 114 and source[key]["val"]["n"] == 38
        saved = summary["target_summary"][arm]
        config_sds[arm] = {}
        for metric in ["r2", "rmse", "mae"]:
            mean, sd = moments([r["overall"][metric] for r in runs])
            check(mean, saved["overall_mean"][metric])
            check(sd, saved["overall_sample_std"][metric])
            for cfg in range(4, 8):
                mean, sd = moments([r["per_config"][str(cfg)][metric] for r in runs])
                check(mean, saved["per_config_mean"][str(cfg)][metric])
                config_sds[arm].setdefault(str(cfg), {})[metric] = sd
        source_runs = [source[f"seed_{seed}/{arm}"] for seed in SEEDS]
        saved_source = summary["source_summary"][arm]
        for metric in ["rmse", "r2"]:
            mean, sd = moments([r["val"][metric] for r in source_runs])
            check(mean, saved_source["mean"][f"val_{metric}"])
            check(sd, saved_source["sample_std"][f"val_{metric}"])
        epochs = [r["best_epoch"] for r in source_runs]
        assert {str(e): epochs.count(e) for e in set(epochs)} == saved_source["best_epoch_counts"]
        assert sorted({r["num_parameters"] for r in source_runs}) == saved_source["parameters"]
    return {"status": "PASS", "scalar_comparisons": len(errors),
            "max_absolute_difference": max(errors), "target_csv_count": len(records),
            "source_run_count": len(source), "per_config_sample_sd": config_sds,
            "scope": "CSV target metrics and seed aggregates; source aggregates from frozen source_metrics.json, without re-solving or retraining"}


def build_tables(records, summary, matlab_metrics, table_dir):
    table_dir.mkdir(parents=True, exist_ok=True)
    source = summary["source_summary"]
    target = summary["target_summary"]
    def pm(mean, sd, digits=4):
        return f"{mean:.{digits}f} $\\pm$ {sd:.{digits}f}"
    def metric(value, digits=4):
        return f"{value:.{digits}f}"

    rows = []
    rows.append(r"\begin{table*}[t]")
    rows.append(r"\centering")
    rows.append(r"\caption{Source-only validation and retrospective target results for the frozen latent follow-up. Source validation uses the fixed 114/38 split and reports the mean $\pm$ sample SD over initialization seeds 7, 42 and 123. Target values likewise summarize all three frozen seeds over 76 previously viewed target records; MATLAB is the stored reference column and has no seed variation. The target rows were read only after freezing and were not used for candidate, seed or checkpoint selection.}")
    rows.append(r"\label{tab:latent_followup_summary}")
    rows.append(r"\small")
    rows.append(r"\setlength{\tabcolsep}{3.5pt}")
    rows.append(r"\begin{tabular}{lrrrrr}")
    rows.append(r"\toprule")
    rows.append(r"Model & Source val. RMSE (N) & Selected epochs & Target $R^2$ & Target RMSE (N) & Target MAE (N) \\")
    rows.append(r"\midrule")
    rows.append(f"Stored MATLAB & -- & -- & {matlab_metrics['overall']['r2']:.4f} & {matlab_metrics['overall']['rmse']:.4f} & {matlab_metrics['overall']['mae']:.4f} \\\\")
    names = {
        "fixed_physics": "Fixed physics",
        "output_gain": "Output gain",
        "scalar_load": "Scalar load",
        "neural_frozen": "Neural frozen",
        "neural_coupled": "Neural coupled",
        "plain_ann": "Plain ANN",
        "angle_frozen": "Angle frozen",
        "angle_coupled": "Angle coupled",
    }
    for arm in ARMS:
        s = source[arm]
        t = target[arm]
        epochs = ", ".join(f"{k} ({v})" for k, v in s["best_epoch_counts"].items())
        rows.append(f"{names[arm]} & {pm(s['mean']['val_rmse'], s['sample_std']['val_rmse'])} & {epochs} & {t['overall_mean']['r2']:.4f} $\\pm$ {t['overall_sample_std']['r2']:.4f} & {t['overall_mean']['rmse']:.4f} $\\pm$ {t['overall_sample_std']['rmse']:.4f} & {t['overall_mean']['mae']:.4f} $\\pm$ {t['overall_sample_std']['mae']:.4f} \\\\")
    rows.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (table_dir / "latent_followup_summary.tex").write_text("\n".join(rows))

    rows = [r"\begin{table*}[t]", r"\centering", r"\caption{Retrospective target performance by configuration for the two angle-conditioned effective closures. Values for the learned models are means over seeds 7, 42 and 123; the displayed $R^2$ and RMSE remain based on all 19 records in each configuration. The two orientation labels identify arrangements and are not treated as common angles for every leaf.}", r"\label{tab:latent_followup_per_config}", r"\begin{tabular}{llrrrrr}", r"\toprule", r"Config. & Arrangement & MATLAB RMSE (N) & Frozen $R^2$ & Frozen RMSE (N) & Coupled $R^2$ & Coupled RMSE (N) \\", r"\midrule"]
    for cfg in [4, 5, 6, 7]:
        frozen = target["angle_frozen"]["per_config_mean"][str(cfg)]
        coupled = target["angle_coupled"]["per_config_mean"][str(cfg)]
        rows.append(f"{cfg} & {CONFIG_LABELS[cfg]} & {matlab_metrics['per_config'][str(cfg)]['rmse']:.4f} & {frozen['r2']:.4f} & {frozen['rmse']:.4f} & {coupled['r2']:.4f} & {coupled['rmse']:.4f} \\\\")
    rows.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (table_dir / "latent_followup_per_config.tex").write_text("\n".join(rows))

    rows = [r"\begin{table}[t]", r"\centering", r"\caption{Source validation on the fixed 38-row subset. Entries are the mean $\pm$ sample SD of three initialization-seed metrics; the SD is not a confidence interval.}", r"\label{tab:latent_followup_source}", r"\small", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r"Model & $R^2$ & RMSE (N) & Parameters \\", r"\midrule"]
    for arm in ["fixed_physics", "output_gain", "scalar_load", "neural_frozen", "neural_coupled", "plain_ann", "angle_frozen", "angle_coupled"]:
        s = source[arm]
        rows.append(f"{names[arm]} & {s['mean']['val_r2']:.4f} $\\pm$ {s['sample_std']['val_r2']:.4f} & {s['mean']['val_rmse']:.4f} $\\pm$ {s['sample_std']['val_rmse']:.4f} & {int(s['parameters'][0])} \\\\")
    rows.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (table_dir / "latent_followup_source.tex").write_text("\n".join(rows))


def build_pilot_table(table_dir):
    pilot = OLD_FREEZE.parents[1]
    comparison = json.loads((pilot / "pilot_comparison/comparison.json").read_text())
    rows = [r"\begin{table*}[t]", r"\centering",
            r"\caption{Initial latent pilot with seed 7 and a 100-epoch budget. All six controls are retained. Checkpoints use source validation only; target metrics describe 76 previously viewed records and are retrospective.}",
            r"\label{tab:latent_pilot_summary}", r"\small",
            r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"Model & Source val. RMSE (N) & Epoch & Target $R^2$ & RMSE (N) & MAE (N) \\", r"\midrule"]
    for arm in ["matlab"] + ARMS[:6]:
        saved = comparison["metrics"][arm]
        if arm != "matlab":
            record = read_csv(pilot / f"pilot_seed7_100epochs_target/{arm}_target_predictions.csv")
            assert np.array_equal(record["ids"], np.arange(76, 152))
            actual = metrics(record["y"], record["p"])
            for name in ["r2", "rmse", "mae"]:
                assert math.isclose(actual[name], saved["overall"][name], rel_tol=1e-12, abs_tol=1e-12)
            source = comparison["source_metrics"][arm]
            val, epoch = f"{source['val']['rmse']:.4f}", str(source["best_epoch"])
        else:
            _, y, prediction = load_mat_target()
            actual = metrics(y, prediction)
            for name in ["r2", "rmse", "mae"]:
                assert math.isclose(actual[name], saved["overall"][name], rel_tol=1e-12, abs_tol=1e-12)
            val = epoch = "--"
        m = saved["overall"]
        name = "Stored MATLAB" if arm == "matlab" else arm.replace("_", " ").capitalize()
        rows.append(f"{name} & {val} & {epoch} & {m['r2']:.4f} & {m['rmse']:.4f} & {m['mae']:.4f} " + r"\\")
    rows.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (table_dir / "latent_pilot_summary.tex").write_text("\n".join(rows))


def build_figure(records, ids, cfg, y, matlab, figure_dir):
    figure_dir.mkdir(parents=True, exist_ok=True)
    # The first CSV has rows in original target order. Recover the original U
    # from the protected MAT and assert all labels align before plotting.
    x_target, y_mat, y_matlab = load_mat_target()
    if not np.array_equal(ids, np.arange(76, 152)):
        raise RuntimeError("target row order is not the frozen 76..151 order")
    if not np.allclose(y, y_mat, rtol=0, atol=1e-14):
        raise RuntimeError("CSV Y0 does not match protected MAT Y[:,0]")
    u = x_target[:, 0]
    if not np.allclose(matlab, y_matlab, rtol=0, atol=1e-14):
        raise RuntimeError("MATLAB input mismatch")

    mpl.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    colors = {"experiment": "#222222", "matlab": "#2a78d6", "frozen": "#eb6834", "coupled": "#873b9c"}
    fig, axes = plt.subplots(2, 2, figsize=(7.223, 4.85), sharex=True, sharey=True)
    axes = axes.ravel()
    all_predictions = [y, matlab]
    for seed in SEEDS:
        all_predictions.extend([
            records[(seed, "angle_frozen")]["p"],
            records[(seed, "angle_coupled")]["p"],
        ])
    y_upper = max(float(np.max(values)) for values in all_predictions) * 1.06
    plotted = []
    for ax, config in zip(axes, [4, 5, 6, 7]):
        mask = cfg == config
        order = np.argsort(u[mask])
        uu = u[mask][order]
        yy = y[mask][order]
        mm = matlab[mask][order]
        frozen = np.stack([records[(seed, "angle_frozen")]["p"][mask][order] for seed in SEEDS])
        coupled = np.stack([records[(seed, "angle_coupled")]["p"][mask][order] for seed in SEEDS])
        frozen_mean, frozen_sd = frozen.mean(axis=0), frozen.std(axis=0, ddof=1)
        coupled_mean, coupled_sd = coupled.mean(axis=0), coupled.std(axis=0, ddof=1)
        ax.scatter(uu, yy, s=16, color=colors["experiment"], marker="x", linewidths=0.8, label="Experiment", zorder=4)
        ax.plot(uu, mm, color=colors["matlab"], linestyle="--", linewidth=1.25, marker="o", markersize=2.8, markerfacecolor="white", label="MATLAB", zorder=2)
        ax.plot(uu, frozen_mean, color=colors["frozen"], linewidth=1.25, marker="s", markersize=2.6, label="Angle frozen", zorder=3)
        ax.fill_between(uu, frozen_mean - frozen_sd, frozen_mean + frozen_sd, color=colors["frozen"], alpha=0.12, linewidth=0)
        ax.plot(uu, coupled_mean, color=colors["coupled"], linewidth=1.25, marker="^", markersize=2.7, label="Angle coupled", zorder=3)
        ax.fill_between(uu, coupled_mean - coupled_sd, coupled_mean + coupled_sd, color=colors["coupled"], alpha=0.12, linewidth=0)
        ax.set_title(f"config {config}: {CONFIG_LABELS[config]}", pad=5)
        ax.grid(True, color="#d8d8d8", linewidth=0.35, alpha=0.7)
        ax.set_xlim(0.04, 0.51)
        ax.set_ylim(-0.03, y_upper)
        ax.tick_params(length=2.5, width=0.5)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
        plotted.append({"config": config, "u": uu.tolist(), "experiment": yy.tolist(), "matlab": mm.tolist(), "angle_frozen_mean": frozen_mean.tolist(), "angle_frozen_sd": frozen_sd.tolist(), "angle_coupled_mean": coupled_mean.tolist(), "angle_coupled_sd": coupled_sd.tolist()})
    axes[0].set_ylabel("Total drag force (N)")
    axes[2].set_ylabel("Total drag force (N)")
    axes[2].set_xlabel("Velocity, $U$ (m s$^{-1}$)")
    axes[3].set_xlabel("Velocity, $U$ (m s$^{-1}$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, handlelength=2.2, columnspacing=1.2)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.115, top=0.87, wspace=0.16, hspace=0.28)
    pdf = figure_dir / "latent_followup_target_curves.pdf"
    png = figure_dir / "latent_followup_target_curves.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=600)
    plt.close(fig)
    (figure_dir / "plotted_points.json").write_text(json.dumps({"status": "PASS", "rows": 76, "seed_dispersion": "sample SD across seeds 7,42,123", "data": plotted}, indent=2))
    return {"pdf": str(pdf), "png": str(png), "pdf_sha256": sha256(pdf), "png_sha256": sha256(png), "pixels": list(plt.imread(png).shape[:2][::-1])}


def write_results(summary, matlab_metrics, freeze_check, protected_check, figure_info, table_dir, figure_dir, report_path):
    source = summary["source_summary"]
    target = summary["target_summary"]
    report = []
    report.append("# 角度不变量 latent closure follow-up 结果")
    report.append("")
    report.append("日期：2026-10-15  ")
    report.append("实验目录：`myproject/experiment_results/latent_science_20261013_followup`  ")
    report.append("实验性质：预注册的源材料训练、冻结后统一目标回顾性评价；不是新的盲测。")
    report.append("")
    report.append("## 结论先行")
    report.append("")
    report.append(f"在固定的显式有限转角梁物理层上，加入三个预先定义的角度不变量作为闭合输入后，`angle_frozen` 的三 seed 源验证 RMSE 为 `{source['angle_frozen']['mean']['val_rmse']:.6f} ± {source['angle_frozen']['sample_std']['val_rmse']:.6f} N`，目标 76 条记录的回顾性 R² 为 `{target['angle_frozen']['overall_mean']['r2']:.6f} ± {target['angle_frozen']['overall_sample_std']['r2']:.6f}`，RMSE 为 `{target['angle_frozen']['overall_mean']['rmse']:.6f} ± {target['angle_frozen']['overall_sample_std']['rmse']:.6f} N`。这比旧 shared-closure 的目标 R² 约 0.60 有明显改善，但仍低于保存的 MATLAB 参考 R² `{matlab_metrics['overall']['r2']:.6f}`、RMSE `{matlab_metrics['overall']['rmse']:.6f} N`。")
    report.append("")
    report.append(f"`angle_coupled` 的目标 R² 为 `{target['angle_coupled']['overall_mean']['r2']:.6f} ± {target['angle_coupled']['overall_sample_std']['r2']:.6f}`，RMSE 为 `{target['angle_coupled']['overall_mean']['rmse']:.6f} ± {target['angle_coupled']['overall_sample_std']['rmse']:.6f} N`，低于 `angle_frozen`。因此本轮没有观察到把同一个角度修正反馈到形变平衡中带来的总体预测收益；config 4 的局部收益仍需保留。当前结果支持配置相关的有效载荷表达改善，不能证明真实形变机制得到恢复。")
    report.append("")
    report.append("## 数据权限与冻结协议")
    report.append("")
    report.append("正式训练固定使用 152 条源材料记录、既有 seed=7 行映射的 114/38 train/validation 划分、CPU float64、9 模态/64 Gauss 点、AdamW（学习率 5e-4，weight decay 3e-4）、300 epochs 上限、patience 250 和源 validation force objective checkpoint。候选、三个初始化 seed（7、42、123）、特征定义、训练预算和停止规则均在目标读取前固定。")
    report.append("")
    report.append("三个角度输入为 `mean(sin^2(theta))`、`std(sin^2(theta))` 和列对之间 `mean(sin^2(theta_i-theta_j))`。它们使用原始 MAT 中的原始角度，并只作为网络输入；物理求解器继续接收 raw 17-dimensional input。它们是有效配置描述量，不解释为真实 Cd、shielding 或形状。")
    report.append("")
    report.append(f"源训练共完成 24/24 个运行，全部 checkpoint 往返通过；冻结清单校验状态为 `{freeze_check['status']}`，覆盖 `{freeze_check['manifest_file_count']}` 个文件，evaluation metadata 的 freeze hash 与清单为 `{freeze_check['evaluation_freeze_sha256']}` / `{freeze_check['manifest_sha256']}`。保护文件哈希复核状态为 `{protected_check['status']}`。")
    report.append("")
    report.append("目标评价在 freeze 后一次性读取 76 条 Rguijiao 记录和保存的 MATLAB 列。由于目标材料和相关开发结果在历史阶段已经查看，所有目标数字均称为 retrospective；目标标签没有参与候选、seed、epoch、特征、checkpoint、停止或绘图选择。")
    report.append("")
    report.append("## 三 seed 源验证")
    report.append("")
    report.append("| Model | Source validation R² | Source validation RMSE (N) | Parameters | Selected epochs |")
    report.append("|---|---:|---:|---:|---|")
    names = {"fixed_physics":"fixed_physics","output_gain":"output_gain","scalar_load":"scalar_load","neural_frozen":"neural_frozen","neural_coupled":"neural_coupled","plain_ann":"plain_ann","angle_frozen":"angle_frozen","angle_coupled":"angle_coupled"}
    for arm in ARMS:
        s = source[arm]
        epochs = ", ".join(f"{e}×{n}" for e, n in s["best_epoch_counts"].items())
        report.append(f"| {names[arm]} | {s['mean']['val_r2']:.6f} ± {s['sample_std']['val_r2']:.6f} | {s['mean']['val_rmse']:.6f} ± {s['sample_std']['val_rmse']:.6f} | {int(s['parameters'][0])} | {epochs} |")
    report.append("")
    report.append("角度闭合在三个 seed 上都选择 epoch 300，因此 300 epochs 是预先固定的上限，不能写成已经充分收敛。`plain_ann` 的 seed 波动明显，不能从这三个运行推出普通 ANN 的一般性结论。")
    report.append("")
    report.append("## 目标总体和四配置结果")
    report.append("")
    report.append("保存的 MATLAB 参考为：R² `{:.6f}`，RMSE `{:.6f} N`，MAE `{:.6f} N`。".format(matlab_metrics["overall"]["r2"], matlab_metrics["overall"]["rmse"], matlab_metrics["overall"]["mae"]))
    report.append("")
    report.append("| Model | Target R² | Target RMSE (N) | Target MAE (N) |")
    report.append("|---|---:|---:|---:|")
    for arm in ARMS:
        t = target[arm]
        report.append(f"| {arm} | {t['overall_mean']['r2']:.6f} ± {t['overall_sample_std']['r2']:.6f} | {t['overall_mean']['rmse']:.6f} ± {t['overall_sample_std']['rmse']:.6f} | {t['overall_mean']['mae']:.6f} ± {t['overall_sample_std']['mae']:.6f} |")
    report.append("")
    report.append("| Config. | MATLAB RMSE (N) | angle_frozen R² / RMSE (N) | angle_coupled R² / RMSE (N) |")
    report.append("|---|---:|---:|---:|")
    for cfg_id in [4, 5, 6, 7]:
        f = target["angle_frozen"]["per_config_mean"][str(cfg_id)]
        c = target["angle_coupled"]["per_config_mean"][str(cfg_id)]
        m = matlab_metrics["per_config"][str(cfg_id)]
        report.append(f"| config {cfg_id} ({CONFIG_LABELS[cfg_id]}) | {m['rmse']:.6f} | {f['r2']:.6f} / {f['rmse']:.6f} | {c['r2']:.6f} / {c['rmse']:.6f} |")
    report.append("")
    report.append("`angle_coupled` 在 config 4 的 RMSE 为 0.209979 N，低于 frozen 的 0.360724 N；但在 config 5–7 和总体指标上更差，其中 config 5 约为 0.560 N。MATLAB 在 config 4、5、7 和总体 RMSE 上更低；config 6 的 frozen/coupled 均值分别为 0.088938/0.099913 N，低于 MATLAB 的 0.100000 N，后一个差距很小。这是数值比较，不代表统计显著优势。四配置表和图保留全部配置，没有按照目标表现删组；表中是逐 seed 指标的均值，不是对图中平均预测曲线计算的指标。")
    report.append("")
    report.append("## 科研解释边界")
    report.append("")
    report.append("本轮支持一个有限的表示诊断：在不增加独立 geometry gain、stem gain、多个 Cd、shielding 或总力 residual 的条件下，配置不变量作为受限闭合输入可以稳定改善源验证，并在目标回顾性评价上改善旧 shared closure。它不支持角度不变量就是唯一正确机制，也不支持已经恢复真实内部物理参数。")
    report.append("")
    report.append("`angle_frozen` 的形状保持为 m=1 的基态，修正只进入叶片载荷，因此不能把它的输出解释为修正载荷下的平衡形状。`angle_coupled` 才把同一个修正反馈到平衡中，但其结果更差；这不能被包装为形变反馈成功。数值平衡残差通过只说明求解器路径自洽，不等于当前物理假设得到实验验证。")
    report.append("")
    report.append("后续不应根据这些 retrospective 目标结果继续增加角度特征、调 seed、延长预算后挑选 checkpoint，或加入任意总力拟合自由度。若要证明真实形状、分量力、Cd 或 shielding，需要独立观测与新的外部验证协议。")
    report.append("")
    report.append("## 复现入口")
    report.append("")
    report.append("源训练、冻结和目标评价的命令保存在 follow-up runner 的 manifest 和实验日志中；本报告资产生成命令为：")
    report.append("")
    report.append("```bash")
    report.append("/Users/zyp/miniforge3/envs/pinn-seagrass/bin/python -B \\")
    report.append("  A_Physics_Embedded_Neural_Surrogate_for_Drag_Prediction_of_Rigid__Flexible_Vegetation_in_Steady_Currents/scripts/build_latent_followup_assets.py \\")
    report.append("  --output-root A_Physics_Embedded_Neural_Surrogate_for_Drag_Prediction_of_Rigid__Flexible_Vegetation_in_Steady_Currents")
    report.append("```")
    report.append("")
    report.append(f"自动生成的表格位于 `{table_dir.relative_to(PAPER)}`，图位于 `{figure_dir.relative_to(PAPER)}`。图中显示全部四个配置、实验点、保存的 MATLAB 曲线、三个 seed 的 angle_frozen/angle_coupled 均值及样本 SD 带。")
    report.append("")
    report.append("## 资产与哈希")
    report.append("")
    report.append(f"- figure PDF: `{figure_info['pdf_sha256']}`")
    report.append(f"- figure PNG: `{figure_info['png_sha256']}`")
    report.append(f"- followup summary: `{sha256(SUMMARY)}`")
    report.append(f"- followup manifest: `{sha256(FOLLOW / 'manifest.json')}`")
    report.append(f"- source check: `{sha256(FOLLOW / 'check_source.json')}`")
    report.append(f"- freeze manifest: `{freeze_check['manifest_sha256']}`")
    report.append(f"- evaluation metadata: `{sha256(EVAL / 'evaluation_metadata.json')}`")
    report.append("")
    report.append("本文件只汇总冻结产物与已保存参考值；没有修改主训练代码、MATLAB、原始 MAT、原始角度或 LATEST 指针，也没有提交、推送或发布外部内容。")
    report_path.write_text("\n".join(report) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=PAPER)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    table_dir = output_root / "tables/publication_20261015"
    figure_dir = output_root / "figures/latent_followup_20261015"
    summary = json.loads(SUMMARY.read_text())
    records, ids, cfg, y = collect_target()
    _, y_mat, matlab = load_mat_target()
    if not np.array_equal(ids, np.arange(76, 152)) or not np.allclose(y, y_mat, rtol=0, atol=1e-14):
        raise RuntimeError("frozen target CSVs do not match the protected MAT target rows")
    matlab_metrics = {"overall": metrics(y, matlab), "per_config": {str(c): metrics(y[cfg == c], matlab[cfg == c]) for c in [4,5,6,7]}}
    freeze_check = verify_freeze_manifest()
    protected_check = verify_protected()
    if freeze_check["status"] != "PASS" or protected_check["status"] != "PASS":
        raise RuntimeError("freeze or protected input verification failed")
    metric_check = verify_summary(records, summary)
    build_tables(records, summary, matlab_metrics, table_dir)
    build_pilot_table(table_dir)
    figure_info = build_figure(records, ids, cfg, y, matlab, figure_dir)
    report_path = FOLLOW / "RESULTS.md" if output_root == PAPER else output_root / "latent_followup_RESULTS.md"
    write_results(summary, matlab_metrics, freeze_check, protected_check, figure_info, table_dir, figure_dir, report_path)
    verification = {
        "status": "PASS",
        "target_csv_count": len(records),
        "target_rows": int(len(ids)),
        "arms": ARMS,
        "seeds": SEEDS,
        "matlab_metrics": matlab_metrics,
        "metrics": metric_check,
        "generator_sha256": sha256(Path(__file__)),
        "freeze": freeze_check,
        "protected": protected_check,
        "assets": {
            "tables": {str(path.relative_to(PAPER)): sha256(path) for path in sorted(table_dir.glob("*.tex"))},
            "figure": figure_info,
            "results_md": sha256(report_path),
        },
        "scope": "report generation from frozen outputs; no training, fitting, target selection or MATLAB call",
    }
    (figure_dir / "independent_verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "target_csv_count": len(records), "table_dir": str(table_dir), "figure_dir": str(figure_dir), "results": str(report_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
