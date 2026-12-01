"""绘制全部四个目标配置；只展示已冻结模型在实测流速处的预测。"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.evaluation/"evaluation_metadata.json").read_text())
    freeze_path = Path(meta["run_dir"])/"freeze_manifest.json"
    assert hashlib.sha256(freeze_path.read_bytes()).hexdigest() == meta["freeze_sha256"]
    freeze = json.loads(freeze_path.read_text())
    run = Path(meta["run_dir"])
    epochs = json.loads((run/"metadata.json").read_text())["epochs"]
    best_epoch = json.loads((run/"source_metrics.json").read_text())["neural_coupled"]["best_epoch"]
    with (args.evaluation/"neural_coupled_target_predictions.csv").open() as f:
        records = list(csv.DictReader(f))
    rows = np.array([int(r["original_row_id_0based"]) for r in records])
    y = np.array([float(r["Y0"]) for r in records])
    predicted = np.array([float(r["force"]) for r in records])
    assert np.array_equal(rows, np.arange(76, 152))
    with h5py.File(freeze["data_path"], "r") as f:
        xx = f["pinn_data/X_matrix"]
        x = np.asarray(xx[:, rows]).T if xx.shape[0] == 17 else np.asarray(xx[rows, :])
        yy = f["pinn_data/Y_matrix"]
        measured = np.asarray(yy[0, rows]) if yy.shape[0] == 27 else np.asarray(yy[rows, 0])
        matlab = np.asarray(yy[1, rows]) if yy.shape[0] == 27 else np.asarray(yy[rows, 1])
    np.testing.assert_allclose(y, measured, rtol=0, atol=0)
    args.output.mkdir(exist_ok=False)
    surface = "#fcfcfb"
    plt.rcParams.update({"font.family":"STIXGeneral", "mathtext.fontset":"stix", "font.size":10,
                         "pdf.fonttype":42, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.linewidth":.6, "axes.facecolor":surface, "figure.facecolor":surface,
                         "savefig.facecolor":surface})
    fig, axes = plt.subplots(2, 4, figsize=(11.8, 6.0), sharex=True, sharey="row")
    colors = ("#2a78d6", "#eb6834")
    cfg = rows // 19
    ymax = max(y.max(), matlab.max(), predicted.max())*1.07
    ymin = min(0., float(y.min()))-.03
    residual_limit = max(np.abs(matlab-y).max(), np.abs(predicted-y).max())*1.1
    for j, c in enumerate((4, 5, 6, 7)):
        use = cfg == c
        u, obs, old, new = x[use, 0], y[use], matlab[use], predicted[use]
        width = int(round(x[use, 4][0]*1000))
        label = 0 if c%2 == 0 else 180
        axes[0, j].set_title(f"({chr(97+j)}) {width} mm; label {label}", loc="left", fontsize=11)
        axes[0, j].plot(u, obs, "x", color="#222222", ms=5, mew=1, zorder=4)
        for value, color, marker, style in ((old, colors[0], "o", "-"), (new, colors[1], "s", "--")):
            axes[0, j].plot(u, value, color=color, marker=marker, mfc=surface, ms=3.5, lw=1.3, ls=style)
            axes[1, j].plot(u, value-obs, color=color, marker=marker, mfc=surface, ms=3.5, lw=1.3, ls=style)
        axes[0, j].set_ylim(ymin, ymax)
        axes[1, j].axhline(0, color="#777777", lw=.65)
        axes[1, j].set_ylim(-residual_limit, residual_limit)
        axes[1, j].set_xlabel(r"Velocity $U$ (m s$^{-1}$)")
        for ax in axes[:, j]:
            ax.grid(axis="y", color="#dededc", lw=.5)
            ax.set_axisbelow(True)
            ax.set_xlim(.035, .515)
            ax.set_xticks([.1, .2, .3, .4, .5])
    axes[0, 0].set_ylabel("Drag force (N)")
    axes[1, 0].set_ylabel("Prediction minus experiment (N)")
    handles = [Line2D([], [], color="#222222", marker="x", ls="None", label="Experiment"),
               Line2D([], [], color=colors[0], marker="o", mfc=surface, label="MATLAB"),
               Line2D([], [], color=colors[1], marker="s", mfc=surface, ls="--", label="Coupled latent pilot")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5,.965))
    fig.text(.08,.018,f"Rguijiao: all 76 retrospective target records. Source-only checkpoint selection; {epochs}-epoch budget.\n"
             f"The coupled model selected epoch {best_epoch}. Lines connect predictions at measured velocities only.", fontsize=9)
    fig.subplots_adjust(left=.075, right=.99, bottom=.15, top=.86, wspace=.17, hspace=.20)
    fig.savefig(args.output/"target_force_residual.pdf")
    fig.savefig(args.output/"target_force_residual.png", dpi=300)
    plt.close(fig)
    with (args.output/"plotted_points.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["original_row_id", "config_id", "U", "experiment_N", "matlab_N", "coupled_latent_N"])
        w.writerows(zip(rows, cfg, x[:,0], y, matlab, predicted))
    report = {"scope":"完整四配置、76条记录；不是选取表现最佳子组", "models":["MATLAB", "neural_coupled"],
              "selection":f"预先指定的耦合潜变量主候选，按源验证选择epoch{best_epoch}；不按目标结果选图",
              "lines":"只连接实测流速点，无额外插值采样", "palette_surface":surface,
              "source_freeze_sha256":meta["freeze_sha256"], "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/"figure_metadata.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(args.output/"target_force_residual.png")


if __name__ == "__main__":
    main()
