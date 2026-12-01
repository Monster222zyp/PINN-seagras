"""Generate static manuscript figures from the saved matched-regime CSV only."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'regime_comparison_v2'
PAPER = ROOT.parents[2] / 'A_Physics_Embedded_Neural_Surrogate_for_Drag_Prediction_of_Rigid__Flexible_Vegetation_in_Steady_Currents'
OUT = PAPER / 'figures' / 'regime_20261012'
COLORS = {'matlab': '#2a78d6', 'modular': '#eb6834', 'few_anchor': '#1baf7a'}
NAMES = {'matlab': 'MATLAB', 'modular': 'No anchor', 'few_anchor': 'Eight anchors'}
STYLES = {'matlab': '--', 'modular': '-', 'few_anchor': '-.'}


def save(fig, name):
    for ext in ['pdf', 'png']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': '#222222', 'text.color': '#222222', 'axes.edgecolor': '#aaaaaa',
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'lines.linewidth': 1.7})
    records = list(csv.DictReader((DATA / 'predictions.csv').open()))
    report = json.loads((DATA / 'results.json').read_text())
    target = [r for r in records if r['regime'] == 'transfer']
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, layout='constrained')
    for g, ax in enumerate(axes.flat):
        rows = sorted([r for r in target if int(r['geometry']) == g], key=lambda r: float(r['U']))
        u = np.array([float(r['U']) for r in rows])
        exp = np.array([float(r['F_exp']) for r in rows])
        anchors = np.array([r['split'] == 'anchor' for r in rows])
        ax.axvspan(.463, .512, color='#eeeeee', zorder=0)
        for key in COLORS:
            ax.plot(u, [float(r[key]) for r in rows], STYLES[key], color=COLORS[key], label=NAMES[key])
        ax.scatter(u[~anchors], exp[~anchors], s=28, c='#222222', label='Experiment (test)', zorder=4)
        ax.scatter(u[anchors], exp[anchors], s=60, facecolor='white', edgecolor='#222222', marker='D', label='Calibration anchors', zorder=5)
        ax.set_title(f"({chr(97+g)}) Rguijiao, {20 if g < 2 else 10} mm, label {0 if g % 2 == 0 else 180}", loc='left')
        ax.set(xlim=(.035, .512), ylim=(0, max(exp.max(), max(float(r['matlab']) for r in rows)) * 1.10), ylabel='Drag force (N)')
        ax.grid(axis='y', color='#e5e5e5', linewidth=.6)
        if g >= 2:
            ax.set_xlabel('Velocity (m/s)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    save(fig, 'target_curves')

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout='constrained')
    for ax, subset, title, methods in [(axes[0], 'common68', '(a) Matched target test: 68 points', ['matlab', 'no_anchor', 'few_anchor']),
                                      (axes[1], 'target76', '(b) Full target: 76 points', ['matlab', 'no_anchor'])]:
        for j, method in enumerate(methods):
            key = 'modular' if method == 'no_anchor' else method
            rmse = report['transfer'][subset][method]['overall']['rmse']
            ax.scatter(rmse, j, color=COLORS[key], marker=['o', 's', '^'][j], s=65, label=NAMES[key])
            ax.text(rmse + .0012, j, f'{rmse:.4f}', va='center', fontsize=9)
        ax.set(yticks=range(len(methods)), yticklabels=[NAMES['modular' if m == 'no_anchor' else m] for m in methods],
               xlim=(.075, .116), ylim=(len(methods)-.5, -.5), xlabel='Test RMSE (N)')
        ax.set_title(title, loc='left', fontsize=10)
        ax.grid(axis='x', color='#e5e5e5', linewidth=.6)
    ax = axes[2]
    for j, row in enumerate(report['normal']):
        a = row['test']['matlab']['overall']['rmse']
        b = row['test']['modular']['overall']['rmse']
        ax.plot([a, b], [j, j], color='#bbbbbb', linewidth=1)
        ax.scatter(a, j, color=COLORS['matlab'], marker='o', s=55, label='MATLAB' if j == 0 else None)
        ax.scatter(b, j, color=COLORS['modular'], marker='s', s=55, label='Modular' if j == 0 else None)
    ax.set(yticks=range(5), yticklabels=[f"Seed {r['seed']}" for r in report['normal']], xlabel='Test RMSE (N)', xlim=(.085, .165), ylim=(4.7, -.7))
    ax.set_title('(c) Conventional tests: 48 points/split', loc='left', fontsize=10)
    ax.grid(axis='x', color='#e5e5e5', linewidth=.6)
    ax.legend(frameon=False, fontsize=9, loc='lower right')
    save(fig, 'test_errors')

    # Fixed first seed illustrates all six material-by-width groups without choosing a favorable split.
    normal = [r for r in records if r['regime'] == 'normal' and r['seed'] == '7']
    fig, axes = plt.subplots(3, 2, figsize=(8.6, 10), layout='constrained')
    for mi, material in enumerate(['PVC', 'Rguijiao', 'guijiao']):
        for wi, width in enumerate([20, 10]):
            ax = axes[mi, wi]
            rows = [r for r in normal if r['material'] == material and int(r['geometry']) // 2 == wi]
            assert len(rows) == 8
            exp = np.array([float(r['F_exp']) for r in rows])
            limit = max([*exp, *[float(r[k]) for r in rows for k in ['matlab', 'modular']]]) * 1.07
            ax.plot([0, limit], [0, limit], color='#999999', linestyle=':', label='Identity')
            for key, marker in [('matlab', 'o'), ('modular', '^')]:
                ax.scatter(exp, [float(r[key]) for r in rows], color=COLORS[key], marker=marker, s=50,
                           edgecolor='white', linewidth=.6, label='MATLAB' if key == 'matlab' else 'Modular')
            ax.set(xlim=(0, limit), ylim=(0, limit), xlabel='Measured force (N)', ylabel='Predicted force (N)', aspect='equal')
            ax.set_title(f'({chr(97+2*mi+wi)}) {material}, {width} mm; n = 8', loc='left')
            ax.grid(color='#eeeeee', linewidth=.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    save(fig, 'normal_six_groups')
    # Exact data table accompanying all figures, including every seed.
    (OUT / 'predictions.csv').write_bytes((DATA / 'predictions.csv').read_bytes())
    print(OUT)


if __name__ == '__main__':
    main()
