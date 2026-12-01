"""Summarize held-out metrics for all six material-by-width groups."""
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / 'regime_comparison_v2'


def main():
    records = list(csv.DictReader((OUT / 'predictions.csv').open()))
    normal = [r for r in records if r['regime'] == 'normal']
    metrics = []
    for seed in [7, 1, 42, 123, 200]:
        for material in ['PVC', 'Rguijiao', 'guijiao']:
            for group, width in [(0, 20), (1, 10)]:
                rows = [r for r in normal if int(r['seed']) == seed and r['material'] == material and int(r['geometry']) // 2 == group]
                assert len(rows) == 8
                y = np.array([float(r['F_exp']) for r in rows])
                for method in ['matlab', 'modular']:
                    p = np.array([float(r[method]) for r in rows])
                    error = p - y
                    metrics.append({'seed': seed, 'material': material, 'width_mm': width, 'method': method, 'n': len(y),
                                    'r2': float(1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2)),
                                    'rmse': float(np.sqrt(np.mean(error ** 2))), 'mae': float(np.mean(np.abs(error)))})
    with (OUT / 'six_group_test_metrics.csv').open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    lines = [r'\begin{table*}[htbp]', r'\centering',
             r'\caption{Conventional held-out performance for the six material--width groups. Each group contains eight test records per split (four from each orientation label). Values are means $\pm$ sample standard deviations across five overlapping splits.}',
             r'\label{tab:six_groups}', r'\begin{tabular}{lrlrrr}', r'\toprule',
             r'Material & Width (mm) & Method & $R^2$ & RMSE (N) & MAE (N)\\', r'\midrule']
    summary = []
    for material in ['PVC', 'Rguijiao', 'guijiao']:
        for width in [20, 10]:
            for method in ['matlab', 'modular']:
                rows = [r for r in metrics if r['material'] == material and r['width_mm'] == width and r['method'] == method]
                scores = {key: {'mean': float(np.mean([r[key] for r in rows])), 'sd': float(np.std([r[key] for r in rows], ddof=1))} for key in ['r2', 'rmse', 'mae']}
                summary.append({'material': material, 'width_mm': width, 'method': method, **scores})
                cells = [f"${scores[key]['mean']:.5f} \\pm {scores[key]['sd']:.5f}$" for key in scores]
                lines.append(f"{material} & {width} & {'MATLAB' if method == 'matlab' else 'Modular'} & " + ' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
    with (OUT / 'six_group_test_table.tex').open('x') as file:
        file.write('\n'.join(lines))
    with (OUT / 'six_group_test_summary.json').open('x') as file:
        json.dump(summary, file, indent=2, allow_nan=False)
    for row in summary:
        print(row['material'], row['width_mm'], row['method'], row['r2'])


if __name__ == '__main__':
    main()
