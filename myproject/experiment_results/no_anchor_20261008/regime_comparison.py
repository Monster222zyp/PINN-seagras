"""Matched no-anchor/few-anchor and conventional held-out test comparisons.

No original angles, datasets, MATLAB source or neural training code are changed.
Selection and fitting take explicit training row IDs. All reported experiments
reuse historically inspected data; the procedural label isolation is not a
claim that the benchmark was blind during method development.
"""
import argparse
import csv
import hashlib
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator

import component_distillation as component
import source_only_distillation as base
from regime_predictor import predict

ROOT = Path(__file__).resolve().parent
MATERIALS = {1.25e7: 'PVC', 3.55e6: 'Rguijiao', 4.8e5: 'guijiao'}


def material(x):
    return np.array([MATERIALS[float(e)] for e in x[:, 3]])


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def fit_teacher(x, y, sx, sy, train, spec):
    xx, yy = np.concatenate([x[train], sx]), np.concatenate([y[train], sy])
    z, scale = base.coordinates(xx, spec['coordinates']), component.force_scale(xx)
    models = {}
    for angle in np.unique(xx[:, 6:9]):
        row, col = np.where(xx[:, 6:9] == angle)
        response = yy[row, 19 + col] / scale[row]
        if spec['response'] == 'log':
            response = np.log(np.maximum(response, 1e-12))
        values = np.column_stack([response, yy[row, 7 + col] / 360])
        unique, inverse = np.unique(z[row], axis=0, return_inverse=True)
        means = np.zeros((len(unique), 2))
        np.add.at(means, inverse, values)
        means /= np.bincount(inverse)[:, None]
        models[float(angle)] = RBFInterpolator(unique, means, kernel=spec['kernel'], smoothing=spec['smoothing'])
    coeff = np.linalg.lstsq(base.gain_features(x[train], y[train, 1]), y[train, 0], rcond=None)[0]
    return {'models': models, 'spec': spec, 'correction': coeff, 'source_row_ids': train.tolist(), 'synthetic_training_rows': len(sx)}


def fit_pipeline(x, y, sx, sy, train):
    # Every label index in this function belongs to train, including inner CV.
    train = np.asarray(train, dtype=int)
    velocities = np.unique(x[train, 0])
    folds = []
    for k in range(5):
        va = train[np.isin(x[train, 0], velocities[k::5])]
        tr = train[~np.isin(x[train, 0], velocities[k::5])]
        assert len(va) and len(tr) and not np.intersect1d(x[tr, 0], x[va, 0]).size
        folds.append((tr, va))
    candidates, oof = [], []
    for spec in component.SPECS:
        raw, corrected = np.full(len(x), np.nan), np.full(len(x), np.nan)
        for tr, va in folds:
            model = component.fit_modular(np.concatenate([x[tr], sx]), np.concatenate([y[tr], sy]), spec)
            raw[va] = model(x[va])
            coeff = np.linalg.lstsq(base.gain_features(x[tr], y[tr, 1]), y[tr, 0], rcond=None)[0]
            corrected[va] = base.gain_features(x[va], raw[va]) @ coeff
        candidates.append({'spec': spec, 'source_teacher_cv_rmse': base.metrics(y[train, 1], raw[train])['rmse']})
        oof.append((raw[train], corrected[train]))
    best = min(range(len(candidates)), key=lambda i: candidates[i]['source_teacher_cv_rmse'])
    raw, corrected = oof[best]
    alphas = np.linspace(0, 1, 101)
    mse = np.mean((raw[:, None] + (corrected - raw)[:, None] * alphas - y[train, 0, None]) ** 2, axis=0)
    ai = int(np.argmin(mse))
    spec, alpha = candidates[best]['spec'], float(alphas[ai])
    teacher = fit_teacher(x, y, sx, sy, train, spec)
    artifact = {'teacher': teacher, 'alpha': alpha, 'target_calibration': None}
    selection = {'teacher_spec': spec, 'alpha': alpha, 'teacher_cv_rmse': candidates[best]['source_teacher_cv_rmse'],
                 'experimental_cv_rmse': float(np.sqrt(mse[ai])), 'candidates': candidates,
                 'alpha_cv': [{'alpha': float(a), 'mse': float(m)} for a, m in zip(alphas, mse)],
                 'folds': [{'train': tr.tolist(), 'validation': va.tolist()} for tr, va in folds]}
    return artifact, selection


def summarize(x, y, pred, rows):
    return {'overall': base.metrics(y[rows, 0], pred[rows]),
            'material': {name: base.metrics(y[idx, 0], pred[idx]) for name in MATERIALS.values() if len(idx := rows[material(x[rows]) == name])},
            'curves': {str(g): base.metrics(y[idx, 0], pred[idx]) for g in range(4) if len(idx := rows[base.geometry(x[rows]) == g])}}


def save_model(path, model):
    with path.open('xb') as file:
        pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)


def formatted(metrics):
    return f"{metrics['n']} & {metrics['r2']:.6f} & {metrics['rmse']:.6f} & {metrics['mae']:.6f}"


def tables(report):
    lines = [r'\begin{table}[htbp]', r'\centering', r'\caption{Cross-material transfer on identical target observations. Eight anchors are excluded from every row of the primary comparison.}', r'\label{tab:transfer_matched}', r'\begin{tabular}{llrrrr}', r'\toprule', r'Test subset & Method & $n$ & $R^2$ & RMSE (N) & MAE (N)\\', r'\midrule']
    for subset, names in [('common68', ['matlab', 'no_anchor', 'few_anchor']), ('target76', ['matlab', 'no_anchor'])]:
        for name in names:
            label = {'matlab': 'MATLAB', 'no_anchor': 'No anchor', 'few_anchor': 'Eight anchors'}[name]
            lines.append(f"{subset} & {label} & {formatted(report['transfer'][subset][name]['overall'])} " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '', r'\begin{table}[htbp]', r'\centering', r'\caption{Conventional held-out test performance, mean $\pm$ sample standard deviation across five overlapping stratified splits. Each split has 180 training and 48 test observations.}', r'\label{tab:normal_test}', r'\begin{tabular}{llrrr}', r'\toprule', r'Test subset & Method & $R^2$ & RMSE (N) & MAE (N)\\', r'\midrule']
    for group, methods in report['normal_aggregate'].items():
        for name, scores in methods.items():
            values = [f"${scores[k]['mean']:.5f} \\pm {scores[k]['sd']:.5f}$" for k in ['r2', 'rmse', 'mae']]
            lines.append(f"{group} & {'MATLAB' if name == 'matlab' else 'Modular'} & " + ' & '.join(values) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(lines).replace('\\begin{table}', '\\begin{table*}').replace('\\end{table}', '\\end{table*}')


def run(out):
    out.mkdir(exist_ok=False)
    x, y = base.load(base.PROJECT / 'data/pinn_training_data.mat')
    sx, sy = base.load(base.PROJECT / 'data/pinn_training_data_synth.mat')
    target = np.flatnonzero(np.isclose(x[:, 3], 3.55e6))
    source = np.flatnonzero(~np.isclose(x[:, 3], 3.55e6))
    velocities = np.unique(x[:, 0])
    anchors = target[np.isin(x[target, 0], velocities[[17, 18]])]
    test68 = np.setdiff1d(target, anchors)
    assert len(source) == 152 and len(target) == 76 and len(anchors) == 8 and len(test68) == 68
    assert not np.isclose(sx[:, 3], 3.55e6).any()
    exact_synthetic_overlap = np.any(np.all(np.isclose(x[:, None, :], sx[None, :, :], rtol=1e-10, atol=1e-12), axis=2), axis=1)
    assert not exact_synthetic_overlap.any()
    protocol = {'target_material': 'Rguijiao', 'source_materials': ['PVC', 'guijiao'],
                'source': source.tolist(), 'target': target.tolist(), 'anchors': anchors.tolist(), 'common_test': test68.tolist(),
                'source_training_labels': 'experimental total + solver column forces, tips and total',
                'few_anchor': 'Four positive least-squares scalar gains, one per geometry, fitted to two designated target experimental anchors each; no target solver outputs.',
                'normal': '15 training + 4 testing rows per 19-point configuration, five seeds. Hyperparameters reselected only inside outer training rows.',
                'synthetic_exact_input_overlap': exact_synthetic_overlap.tolist(), 'historical_target_exposure': True,
                'selection_note': 'Teacher and alpha selection reuse inner folds; selection CV is not an unbiased test score.',
                'angle_policy': 'Unmodified original inputs',
                'software': {'python': sys.version, 'numpy': np.__version__, 'scipy': __import__('scipy').__version__},
                'code_hashes': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in ['regime_comparison.py', 'regime_predictor.py', 'modular_predictor.py', 'component_distillation.py', 'source_only_distillation.py']},
                'data_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [base.PROJECT / 'data/pinn_training_data.mat', base.PROJECT / 'data/pinn_training_data_synth.mat']}}
    dump(out / 'protocol.json', protocol)
    noanchor, selection = fit_pipeline(x, y, sx, sy, source)
    dump(out / 'selection_transfer.json', selection)
    save_model(out / 'no_anchor.pkl', noanchor)
    # Perturb all target outputs through the same complete dataset API.
    changed = y.copy()
    changed[target, :] = np.nan
    noanchor2, selection2 = fit_pipeline(x, changed, sx, sy, source)
    assert selection == selection2
    np.testing.assert_array_equal(predict(noanchor, x), predict(noanchor2, x))
    p_no = predict(noanchor, x)
    gains = np.empty(4)
    for g in range(4):
        ids = anchors[base.geometry(x[anchors]) == g]
        assert len(ids) == 2
        gains[g] = max(float(np.dot(p_no[ids], y[ids, 0]) / np.dot(p_no[ids], p_no[ids])), 0.)
    few = dict(noanchor, target_calibration=gains, calibration_modulus=3.55e6, anchor_row_ids=anchors.tolist())
    save_model(out / 'few_anchor.pkl', few)
    # The few-anchor fitter has no access to the 68 held-out rows or solver Y.
    few_changed = y.copy()
    few_changed[test68] = np.nan
    few_changed[anchors, 1:] = np.nan
    alt = np.array([max(float(np.dot(p_no[ids := anchors[base.geometry(x[anchors]) == g]], few_changed[ids, 0]) / np.dot(p_no[ids], p_no[ids])), 0.) for g in range(4)])
    np.testing.assert_array_equal(gains, alt)
    p_few = predict(few, x)
    named = {'matlab': y[:, 1], 'no_anchor': p_no, 'few_anchor': p_few}
    transfer = {subset: {name: summarize(x, y, p, rows) for name, p in named.items() if subset != 'target76' or name != 'few_anchor'} for subset, rows in [('common68', test68), ('target76', target)]}
    print('TRANSFER', json.dumps({s: {m: v['overall'] for m, v in methods.items()} for s, methods in transfer.items()}), flush=True)
    csvrows = []
    for i in target:
        csvrows.append(['transfer', '', int(i), 'anchor' if i in anchors else 'test', material(x[i:i+1])[0], int(base.geometry(x[i:i+1])[0]), float(x[i, 0]), float(y[i, 0]), float(y[i, 1]), float(p_no[i]), float(p_few[i])])
    normal, manifests, selections = [], [], []
    for seed in base.SEEDS:
        rng = np.random.default_rng(seed)
        train, test = [], []
        config = (x[:, 3, None] == np.array(list(MATERIALS))).argmax(axis=1) * 4 + base.geometry(x)
        for c in range(12):
            ids = np.flatnonzero(config == c)
            assert len(ids) == 19
            shuffled = rng.permutation(ids)
            test.extend(shuffled[:4].tolist())
            train.extend(shuffled[4:].tolist())
        train, test = np.sort(train), np.sort(test)
        assert len(train) == 180 and len(test) == 48 and not np.intersect1d(train, test).size
        model, sel = fit_pipeline(x, y, sx, sy, train)
        selections.append({'seed': seed, **sel})
        dump(out / f'selection_normal_seed{seed}.json', sel)
        save_model(out / f'normal_seed{seed}.pkl', model)
        altered = y.copy()
        altered[test, :] = np.nan
        replay, replay_sel = fit_pipeline(x, altered, sx, sy, train)
        assert replay_sel == sel
        pred = predict(model, x)
        np.testing.assert_array_equal(pred, predict(replay, x))
        # Count shared physical component states to qualify random-split claims.
        overlap = []
        for i in test:
            at_state = train[np.isclose(x[train, 0], x[i, 0]) & np.isclose(x[train, 3], x[i, 3])]
            overlap.append([bool(np.any(x[at_state, 6:9] == angle)) for angle in x[i, 6:9]])
        manifests.append({'seed': seed, 'train': train.tolist(), 'test': test.tolist(),
                          'test_components_shared_with_training': int(np.sum(overlap)), 'test_component_count': 3 * len(test),
                          'test_rows_all_components_shared': int(np.all(overlap, axis=1).sum())})
        entry = {'seed': seed, 'selection': {'spec': sel['teacher_spec'], 'alpha': sel['alpha']},
                 'test': {name: summarize(x, y, p, test) for name, p in [('matlab', y[:, 1]), ('modular', pred)]},
                 'train': {name: summarize(x, y, p, train) for name, p in [('matlab', y[:, 1]), ('modular', pred)]},
                 'outer_test_all_outputs_nan_invariant': True}
        normal.append(entry)
        for i in test:
            csvrows.append(['normal', seed, int(i), 'test', material(x[i:i+1])[0], int(base.geometry(x[i:i+1])[0]), float(x[i, 0]), float(y[i, 0]), float(y[i, 1]), float(pred[i]), ''])
        print('NORMAL', seed, {m: v['overall'] for m, v in entry['test'].items()}, flush=True)
    aggregate = {}
    for group in ['pooled', *MATERIALS.values()]:
        aggregate[group] = {}
        for method in ['matlab', 'modular']:
            scores = [r['test'][method]['overall'] if group == 'pooled' else r['test'][method]['material'][group] for r in normal]
            aggregate[group][method] = {key: {'mean': float(np.mean([s[key] for s in scores])), 'sd': float(np.std([s[key] for s in scores], ddof=1))} for key in ['r2', 'rmse', 'mae']}
    np.save(out / 'target_inputs_only.npy', x[target])
    cli = {}
    for name, expected in [('no_anchor', p_no[target]), ('few_anchor', p_few[target])]:
        command = [sys.executable, str(ROOT / 'regime_predictor.py'), '--model', str(out / f'{name}.pkl'), '--inputs', str(out / 'target_inputs_only.npy'), '--output', str(out / f'{name}_standalone.npy')]
        proc = subprocess.run(command, check=True, capture_output=True, text=True)
        standalone = np.load(out / f'{name}_standalone.npy')
        np.testing.assert_allclose(standalone, expected, rtol=1e-10, atol=1e-12)
        cli[name] = {'parity': True, 'rtol': 1e-10, 'atol': 1e-12,
                     'max_absolute_error': float(np.max(np.abs(standalone - expected))), 'returncode': proc.returncode}
    report = {'transfer': transfer, 'transfer_selection': {'spec': selection['teacher_spec'], 'alpha': selection['alpha']},
              'few_anchor_gains': gains.tolist(), 'normal': normal, 'normal_aggregate': aggregate,
              'checks': {'target_all_labels_nan_invariant': True, 'few_nonanchor_and_solver_nan_invariant': True,
                         'all_normal_outer_tests_nan_invariant': True, 'synthetic_exact_input_overlap': False, 'standalone': cli},
              'limitations': ['Exploratory prior target exposure.', 'Random record splits can share normalized component states between configurations.', 'Five overlapping test splits are not independent experiments.', 'Teacher and alpha tuning share inner folds; report outer test scores only.']}
    dump(out / 'results.json', report)
    dump(out / 'split_manifest.json', {'transfer': {k: protocol[k] for k in ['source', 'target', 'anchors', 'common_test']}, 'normal': manifests})
    with (out / 'predictions.csv').open('w') as file:
        writer = csv.writer(file)
        writer.writerow(['regime', 'seed', 'row_id', 'split', 'material', 'geometry', 'U', 'F_exp', 'matlab', 'modular', 'few_anchor'])
        writer.writerows(csvrows)
    (out / 'tables.tex').write_text(tables(report))
    print('COMPLETE', json.dumps(aggregate['pooled']), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='mode', required=True)
    train = sub.add_parser('run')
    train.add_argument('--output', type=Path, default=ROOT / 'regime_comparison_v2')
    infer = sub.add_parser('predict')
    for name in ['model', 'inputs', 'output']:
        infer.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'run':
        run(args.output.resolve())
    else:
        output = args.output if str(args.output).endswith('.npy') else Path(str(args.output) + '.npy')
        if output.exists():
            raise FileExistsError(output)
        with args.model.open('rb') as file:
            model = pickle.load(file)
        pred = predict(model, np.load(args.inputs, allow_pickle=False))
        with output.open('xb') as file:
            np.save(file, pred)
        print(json.dumps({'n': len(pred), 'finite': bool(np.isfinite(pred).all())}))


if __name__ == '__main__':
    main()
