"""Source-only MATLAB correction diagnostics; not an independent neural surrogate.
Run with the project's Python. No Rgui labels used for fitting or selection.
Seeds change source train/validation partition, not neural initialization.
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SEEDS = [7, 1, 42, 123, 200]

with (ROOT / 'data/full_228_experimental_with_predictions.csv').open() as f:
    rows = list(csv.DictReader(f))
y = np.array([float(r['F_exp']) for r in rows])
m = np.array([float(r['F_matlab_iter']) for r in rows])
u = np.array([float(r['U']) for r in rows])
e = np.log10([float(r['E']) for r in rows])
config = np.array([int(r['config_index']) for r in rows])
target = np.isin(config, [4, 5, 6, 7])
source = np.flatnonzero(~target)
oh = np.eye(4)[config % 4]
t = (e - np.log10(4.8e5)) / (np.log10(1.25e7) - np.log10(4.8e5))
features = {
    'global_gain': m[:, None],
    'geometry_gain': m[:, None] * oh,
    'geometry_logE_gain': np.concatenate([
        m[:, None] * oh * (1 - t[:, None]),
        m[:, None] * oh * t[:, None]], axis=1),
    'global_gain_plus_U2': np.column_stack([m, u * u]),
}


def metrics(pred, idx):
    truth, prediction = y[idx], pred[idx]
    return {
        'n': len(truth),
        'r2': float(1 - np.sum((truth - prediction)**2) / np.sum((truth - truth.mean())**2)),
        'rmse': float(np.sqrt(np.mean((truth - prediction)**2))),
        'mae': float(np.mean(np.abs(truth - prediction))),
    }


results = []
prediction_rows = []
for seed in SEEDS:
    shuffled = source.copy()
    np.random.default_rng(seed).shuffle(shuffled)
    n_val = round(len(source) * .25)
    val, train = np.sort(shuffled[:n_val]), np.sort(shuffled[n_val:])
    assert len(train) == 114 and len(val) == 38 and target.sum() == 76
    assert not target[train].any() and not target[val].any()
    assert not set(train) & set(val)
    if seed == 7:
        with (ROOT / 'runs/pinn_drag/20260923-185201__latent_physics/latent_predictions.csv').open() as f:
            reference = list(csv.DictReader(f))
        reference_keys = {(r['config_name'], int(r['velocity_index'])) for r in reference
                          if int(r['source_id']) == 0 and r['split'] == 'train'}
        assert reference_keys == {(rows[i]['config_name'], int(rows[i]['velocity_index'])) for i in train}
    predictions, coefficients = {}, {}
    for name, x in features.items():
        coeff = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
        predictions[name] = x @ coeff
        coefficients[name] = coeff.tolist()
        # Perturbing target truth must not change the fitted coefficients.
        perturbed = y.copy()
        perturbed[target] += 1000
        np.testing.assert_array_equal(coeff, np.linalg.lstsq(x[train], perturbed[train], rcond=None)[0])
    selected = min(features, key=lambda name: metrics(predictions[name], val)['rmse'])
    predictions['matlab'] = m
    results.append({
        'seed': seed, 'source_val_selected': selected,
        'train_row_ids': train.tolist(), 'val_row_ids': val.tolist(),
        'target_row_ids': np.flatnonzero(target).tolist(), 'coefficients': coefficients,
        'metrics': {name: {
            'train': metrics(p, train), 'val': metrics(p, val),
            'target76': metrics(p, target),
            'target_configs': {str(c): metrics(p, config == c) for c in [4, 5, 6, 7]},
        } for name, p in predictions.items()},
    })
    for i, row in enumerate(rows):
        prediction_rows.append([seed, i, row['config_name'], row['velocity_index'],
                                'target' if target[i] else ('train' if i in train else 'val'),
                                y[i], *[predictions[k][i] for k in features], m[i]])
report = {
    'protocol': 'MATLAB-dependent correction, fit on source114, select on source38; target76 exploratory evaluation only. No synthetic. All four fixed hypotheses reported for all five partition seeds.',
    'seeds': results,
    'aggregate': {},
}
for name in [*features, 'source_val_selected', 'matlab']:
    values = [r['metrics'][r['source_val_selected'] if name == 'source_val_selected' else name]['target76']['r2'] for r in results]
    report['aggregate'][name] = {'r2_mean': float(np.mean(values)), 'r2_sample_sd': float(np.std(values, ddof=1)), 'r2_min': min(values), 'r2_max': max(values), 'r2_each': values}
(OUT / 'matlab_transfer_multiseed.json').write_text(json.dumps(report, indent=2))
with (OUT / 'matlab_transfer_multiseed_predictions.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(['seed', 'row_id', 'config_name', 'velocity_index', 'split', 'F_exp', *features, 'matlab'])
    writer.writerows(prediction_rows)
print(json.dumps({'selected': [(r['seed'], r['source_val_selected']) for r in results], 'aggregate': report['aggregate']}, indent=2))
