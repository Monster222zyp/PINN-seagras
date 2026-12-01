"""源数据上诊断共享载荷闭合的表达限制；不用于选择本轮模型。"""
from pathlib import Path
import csv
import hashlib
import json
import time
import numpy as np
import torch
from run_latent_closure import load_source, features, setup
from latent_closure import LatentDragPhysics, BeamConfig, PHYSICS_VERSION


def main():
    root = Path(__file__).resolve().parent
    output = root / "source_shared_closure_diagnostic.json"
    points = root / "source_shared_closure_grid.csv"
    if output.exists() or points.exists():
        raise FileExistsError("诊断结果已存在，拒绝覆盖")
    setup()
    start = time.perf_counter()
    data = load_source()
    x = torch.as_tensor(data.raw_x)
    physics = LatentDragPhysics(BeamConfig(n_modes=9, n_quad=64))
    grid = np.exp(np.linspace(np.log(.5), np.log(2.), 9))
    forces, gradients = [], []
    for value in grid:
        m = torch.full((len(x), 1), float(value), requires_grad=True)
        result = physics(x, m)
        derivative, = torch.autograd.grad(result["force"].sum(), m)
        forces.append(result["force"].detach().numpy().ravel())
        gradients.append(derivative.detach().numpy().ravel())
    forces, gradients = np.asarray(forces), np.asarray(gradients)
    z, _ = features(data.raw_x)
    pairs = []
    best_grid_error = []
    for c0, c1 in ((0, 1), (2, 3), (8, 9), (10, 11)):
        i0 = np.flatnonzero(data.config_ids == c0)
        i1 = np.flatnonzero(data.config_ids == c1)
        np.testing.assert_allclose(data.raw_x[i0, 0], data.raw_x[i1, 0], rtol=0, atol=0)
        np.testing.assert_allclose(z[i0], z[i1], rtol=0, atol=0)
        observed = data.y0[i1, 0] - data.y0[i0, 0]
        predicted = forces[:, i1] - forces[:, i0]
        disagreement = np.sign(predicted) != np.sign(observed)[None, :]
        pair_errors = (forces[:, i0]-data.y0[i0, 0])**2 + (forces[:, i1]-data.y0[i1, 0])**2
        best_grid_error.extend(pair_errors.min(axis=0).tolist())
        pairs.append({"config_pair": [c0, c1], "n_velocities": len(i0),
                      "identical_closure_features": True,
                      "observed_label180_minus_label0_mean_N": float(observed.mean()),
                      "predicted_mean_contrast_range_over_grid_N": [float(predicted.mean(axis=1).min()), float(predicted.mean(axis=1).max())],
                      "opposite_contrast_for_every_sampled_multiplier_count": int(disagreement.all(axis=0).sum()),
                      "observed_contrast_positive_count": int((observed>0).sum())})
    outside = (data.y0[:, 0] < forces.min(axis=0)) | (data.y0[:, 0] > forces.max(axis=0))
    report = {"scope": "全部152源记录的描述性诊断，包含训练和验证；不属于留出分数，不用于调整本轮设置",
              "physics_version": PHYSICS_VERSION, "multiplier_grid": grid.tolist(),
              "per_pair": pairs,
              "outside_sampled_force_envelope_count": int(outside.sum()),
              "minimum_sampled_force_derivative_dF_dm": float(gradients.min()),
              "independent_per_pair_best_grid_rmse_N": float(np.sqrt(sum(best_grid_error)/len(x))),
              "interpretation": "每对配置共享同一网络输入。按每个流速对单独选择九点网格中最优乘子的RMSE是过于灵活的源数据拟合诊断，不是训练结果，也不是连续乘子空间的误差下界。网格上的同号导数不等于区间内单调性的数学证明。",
              "elapsed_seconds": time.perf_counter()-start,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with output.open("x") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with points.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["original_row_id", "config_id", "U", "Y0", "multiplier", "predicted_force", "dF_dm"])
        for j, value in enumerate(grid):
            for i, row in enumerate(data.row_ids):
                writer.writerow([row, data.config_ids[i], data.raw_x[i, 0], data.y0[i, 0], value, forces[j, i], gradients[j, i]])
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
