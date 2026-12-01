"""Re-evaluate completed no-anchor checkpoints on identical experimental rows."""
import csv
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
REPO = PROJECT.parent
sys.path.insert(0, str(PROJECT))
from train_latent_physics_pinn import LatentPhysicsPINN, Standardizer, build_features, load_dataset, predict_all

torch.set_num_threads(2)
data = load_dataset(PROJECT / 'data/pinn_training_data.mat')
features, _ = build_features(data.raw_x)
y = data.y[:, 0].astype(np.float64)
matlab = data.y[:, 1].astype(np.float64)
target = np.isin(data.config_index, [4, 5, 6, 7])
assert target.sum() == 76


def metrics(pred, mask):
    truth = y[mask]
    error = np.asarray(pred, dtype=np.float64)[mask] - truth
    assert len(truth) and np.isfinite(error).all()
    return {'n': int(len(truth)), 'r2': float(1 - (error**2).sum() / ((truth-truth.mean())**2).sum()),
            'rmse': float(np.sqrt(np.mean(error**2))), 'mae': float(np.mean(np.abs(error)))}


records = [{'name': 'baseline_2000', 'status': 'completed',
            'run_dirs': ['myproject/runs/pinn_drag/20260923-185201__latent_physics']}]
for filename in ['manifest.json', 'extended_manifest.json']:
    path = OUT / filename
    if path.exists():
        manifest = json.loads(path.read_text())
        records.extend(manifest['experiments'] if isinstance(manifest, dict) else manifest)
results, skipped, prediction_rows = [], [], []
for rec in records:
    if rec['status'] != 'completed':
        skipped.append({'name': rec['name'], 'reason': rec['status']})
        continue
    assert len(rec['run_dirs']) == 1
    run = REPO / rec['run_dirs'][0]
    meta = json.loads((run / 'run_config.json').read_text())
    args = meta['args']
    assert sorted(args['exclude_configs']) == [4, 5, 6, 7]
    assert not args['leak_holdout_velocities'] and not args['leak_velocity_indices']
    assert not args['e_interp_steps'] and not args['holdout_velocity_indices']
    parameters = inspect.signature(LatentPhysicsPINN.__init__).parameters
    kwargs = {k: args[k] for k in parameters if k not in ('self', 'input_dim') and k in args}
    model = LatentPhysicsPINN(len(meta['engineered_feature_names']), **kwargs)
    checkpoint = torch.load(run / 'model.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state'], strict=True)
    norm = meta['normalization']
    scaler = Standardizer(mean=np.array(norm['feature_mean'], dtype=np.float32).reshape(1, -1),
                          std=np.array(norm['feature_std'], dtype=np.float32).reshape(1, -1))
    pred = predict_all(model, data, scaler.transform(features), torch.device('cpu'))['force'][:, 0]
    with (run / 'latent_predictions.csv').open() as f:
        saved = [r for r in csv.DictReader(f) if int(r['source_id']) == 0]
    mapping = {(r['config_name'], int(r['velocity_index'])): r for r in saved}
    assert len(mapping) == len(saved) == 152
    labels = []
    source_errors = []
    for i in range(len(y)):
        key = (data.config_names[int(data.config_index[i])], int(data.velocity_index[i]))
        if target[i]:
            assert key not in mapping
            label = 'target'
        else:
            row = mapping[key]
            label = row['split']
            source_errors.append(abs(float(pred[i]) - float(row['F_pred'])))
        labels.append(label)
        prediction_rows.append([rec['name'], i, key[0], key[1], label, y[i], matlab[i], float(pred[i])])
    labels = np.array(labels)
    # CPU/MPS float32 differences are allowed, but mismatched reconstruction is not.
    assert max(source_errors) < 0.002, max(source_errors)
    metrics_file = json.loads((run / 'metrics.json').read_text())
    subsets = {'Rgui76': target, 'source_train': labels == 'train', 'source_val': labels == 'val',
               **{f'config_{c}': data.config_index == c for c in range(12)}}
    result = {'name': rec['name'], 'run_dir': rec['run_dirs'][0], 'device': 'cpu',
              'best_epoch': metrics_file['best_epoch'], 'epochs': args['epochs'],
              'checkpoint_sha256': hashlib.sha256((run / 'model.pt').read_bytes()).hexdigest(),
              'target_train_count': 0, 'target_val_count': 0,
              'max_source_prediction_difference_vs_saved': max(source_errors),
              'metrics': {k: {'model': metrics(pred, mask), 'matlab': metrics(matlab, mask)} for k, mask in subsets.items()}}
    results.append(result)
    print(rec['name'], 'best_epoch', result['best_epoch'], result['metrics']['Rgui76'], flush=True)
report = {'protocol': 'No target experimental anchors; source validation selects checkpoints. Rgui76 is an exploratory benchmark. Model inference independent of MATLAB outputs; training uses MATLAB synthetic/component supervision as recorded in each config.',
          'runs': results, 'skipped': skipped}
(OUT / 'evaluation.json').write_text(json.dumps(report, indent=2))
with (OUT / 'evaluated_predictions.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(['experiment', 'original_row_id', 'config_name', 'velocity_index', 'split', 'F_exp', 'F_matlab', 'F_pred'])
    writer.writerows(prediction_rows)
