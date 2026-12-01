from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "full_228_experimental_with_predictions.csv"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 160,
    "savefig.dpi": 300,
})

COLORS = {"PVC": "#2878B5", "Rguijiao": "#D95319", "guijiao": "#3A923A"}
MARKERS = {"PVC": "o", "Rguijiao": "s", "guijiao": "^"}


def material(name):
    return name.split("_")[0]


def metrics(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    r2 = 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    rmse = np.sqrt(np.mean((y - p) ** 2))
    mae = np.mean(np.abs(y - p))
    return r2, rmse, mae


df["material"] = df["config_name"].map(material)
limit = max(df["F_exp"].max(), df["F_matlab_iter"].max(), df["F_pinn_pred"].max()) * 1.04

# Material-wise parity comparison.
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), constrained_layout=True)
for ax, pred, title in zip(
    axes,
    ["F_matlab_iter", "F_pinn_pred"],
    ["(a) 200-node MATLAB FDM", "(b) Physics-embedded surrogate"],
):
    ax.plot([0, limit], [0, limit], color="0.25", lw=1.0, ls="--", label="1:1")
    for mat in ["PVC", "Rguijiao", "guijiao"]:
        sub = df[df["material"] == mat]
        ax.scatter(
            sub["F_exp"], sub[pred], s=18, marker=MARKERS[mat],
            facecolor=COLORS[mat], edgecolor="white", linewidth=0.35,
            alpha=0.88, label=mat,
        )
    r2, rmse, _ = metrics(df["F_exp"], df[pred])
    ax.text(0.04, 0.95, f"Overall $R^2$ = {r2:.3f}\nRMSE = {rmse:.3f} N",
            transform=ax.transAxes, va="top", ha="left")
    ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Measured drag (N)",
           ylabel="Predicted drag (N)", title=title)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.18, lw=0.5)
axes[1].legend(frameon=False, loc="lower right")
fig.savefig(FIG / "material_parity_comparison.pdf", bbox_inches="tight")
fig.savefig(FIG / "material_parity_comparison.png", bbox_inches="tight")
plt.close(fig)

# Fair comparison on the 68 truly unseen Rguijiao samples.
unseen = df[(df["material"] == "Rguijiao") & (df["is_leaked_anchor"] == 0)].copy()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), constrained_layout=True)
unseen_limit = max(unseen["F_exp"].max(), unseen["F_matlab_iter"].max(), unseen["F_pinn_pred"].max()) * 1.05
for ax, pred, title in zip(
    axes,
    ["F_matlab_iter", "F_pinn_pred"],
    ["(a) MATLAB FDM", "(b) Physics-embedded surrogate"],
):
    ax.plot([0, unseen_limit], [0, unseen_limit], color="0.25", lw=1.0, ls="--")
    ax.scatter(unseen["F_exp"], unseen[pred], s=22, marker="s",
               facecolor=COLORS["Rguijiao"], edgecolor="white", linewidth=0.4, alpha=0.9)
    r2, rmse, mae = metrics(unseen["F_exp"], unseen[pred])
    ax.text(0.04, 0.95, f"$R^2$ = {r2:.4f}\nRMSE = {rmse:.4f} N\nMAE = {mae:.4f} N",
            transform=ax.transAxes, va="top", ha="left")
    ax.set(xlim=(0, unseen_limit), ylim=(0, unseen_limit), xlabel="Measured drag (N)",
           ylabel="Predicted drag (N)", title=title)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.18, lw=0.5)
fig.savefig(FIG / "unseen_rguijiao_parity.pdf", bbox_inches="tight")
fig.savefig(FIG / "unseen_rguijiao_parity.png", bbox_inches="tight")
plt.close(fig)

# Curves for the four held-out geometries, distinguishing anchors.
configs = sorted(df.loc[df["material"] == "Rguijiao", "config_name"].unique())
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3), sharex=True, constrained_layout=True)
for ax, cfg in zip(axes.flat, configs):
    sub = df[df["config_name"] == cfg].sort_values("U")
    unseen_cfg = sub[sub["is_leaked_anchor"] == 0]
    anchors = sub[sub["is_leaked_anchor"] == 1]
    ax.scatter(unseen_cfg["U"], unseen_cfg["F_exp"], s=24, color="black", marker="o",
               label="Unseen experiment", zorder=3)
    ax.scatter(anchors["U"], anchors["F_exp"], s=35, facecolor="white", edgecolor="#D95319",
               linewidth=1.2, marker="o", label="Calibration anchor", zorder=4)
    ax.plot(sub["U"], sub["F_matlab_iter"], color="#2878B5", lw=1.2, ls="--", label="MATLAB FDM")
    ax.plot(sub["U"], sub["F_pinn_pred"], color="#D95319", lw=1.5, label="Surrogate")
    ax.set_title(cfg.replace("Rguijiao_", "Rguijiao: ").replace("_", ", "))
    ax.grid(alpha=0.18, lw=0.5)
for ax in axes[-1, :]:
    ax.set_xlabel("Current velocity, $U$ (m s$^{-1}$)")
for ax in axes[:, 0]:
    ax.set_ylabel("Total drag, $F$ (N)")
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.025))
fig.savefig(FIG / "rguijiao_force_curves.pdf", bbox_inches="tight")
fig.savefig(FIG / "rguijiao_force_curves.png", bbox_inches="tight")
plt.close(fig)

# Machine-readable verification table.
rows = []
for mat in ["PVC", "Rguijiao", "guijiao"]:
    sub = df[df["material"] == mat]
    for model, pred in [("MATLAB FDM", "F_matlab_iter"), ("Physics-embedded surrogate", "F_pinn_pred")]:
        r2, rmse, mae = metrics(sub["F_exp"], sub[pred])
        rows.append({"subset": mat, "model": model, "n": len(sub), "R2": r2, "RMSE_N": rmse, "MAE_N": mae})
for model, pred in [("MATLAB FDM", "F_matlab_iter"), ("Physics-embedded surrogate", "F_pinn_pred")]:
    r2, rmse, mae = metrics(unseen["F_exp"], unseen[pred])
    rows.append({"subset": "Rguijiao truly unseen", "model": model, "n": len(unseen), "R2": r2, "RMSE_N": rmse, "MAE_N": mae})
pd.DataFrame(rows).to_csv(ROOT / "verified_metrics.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
