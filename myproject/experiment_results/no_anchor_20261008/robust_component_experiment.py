"""Source-selected component corrections, retaining every target evaluation.

This is exploratory reuse of a previously inspected target benchmark. The source
folds select correction specifications and strengths; target curves only score
frozen predictions. The original MATLAB, neural code, angles, and MAT files stay
unchanged. Source CV is conditional on the previously source-selected teacher.
"""
import argparse
import csv
import hashlib
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

import source_only_distillation as base
from export_modular_models import artifact_for
from modular_predictor import ModularPredictor
from robust_component_predictor import components, features, geometry, predict

ROOT = Path(__file__).resolve().parent
ALPHAS = np.linspace(0, 1, 101)
ROW_ID_CONVENTION = 'Zero-based original row index in pinn_training_data.mat, pinn_data/X_matrix transposed to (228, 17); not an index within a source subset. Synthetic rows are separate.'


def source_artifact(x, y, sx, sy, tr, teacher_spec, source_row_ids):
    row_ids = np.asarray(source_row_ids)
    if (row_ids.shape != (len(x),) or not np.issubdtype(row_ids.dtype, np.integer)
            or np.any(row_ids < 0) or len(np.unique(row_ids)) != len(row_ids)):
        raise ValueError('Expected one unique original integer row ID per source input')
    artifact = artifact_for(x, y, sx, sy, tr, teacher_spec)
    artifact['source_row_ids'] = row_ids[tr].tolist()
    artifact['row_id_convention'] = ROW_ID_CONVENTION
    return artifact


def fold_row_ids(folds, source_row_ids):
    row_ids = np.asarray(source_row_ids)
    return [{'train_row_ids': row_ids[tr].tolist(), 'validation_row_ids': row_ids[va].tolist()}
            for tr, va in folds]


def candidates():
    structures = []
    for group in ['global', 'width', 'geometry']:
        for basis in ['constant', 'material']:
            for kind in ['total', 'leaf', 'stem_leaf', 'shielded_column']:
                structures.append(dict(group=group, basis=basis, kind=kind, velocity_degree=0))
    for basis in ['constant', 'material']:
        structures.append(dict(group='global', basis=basis, kind='columns', velocity_degree=0))
    for group in ['global', 'width', 'geometry']:
        for basis in ['ca_linear', 'ca_rbf']:
            for kind in ['total', 'leaf']:
                structures.append(dict(group=group, basis=basis, kind=kind, velocity_degree=0))
        structures.append(dict(group=group, basis='material', kind='area', velocity_degree=0))
    for degree in [1, 2]:
        for group in ['global', 'geometry']:
            structures.append(dict(group=group, basis='material', kind='total', velocity_degree=degree))
    specs = [dict(s, ridge=r, bound=None) for s in structures for r in [0., .01, .1, 1., 10.]]
    for group in ['global', 'width', 'geometry']:
        for kind in ['total', 'leaf', 'stem_leaf']:
            specs.append(dict(group=group, basis='material', kind=kind, velocity_degree=0, ridge=.01, bound=.25))
    return specs


def fit_correction(x, parts, force, spec):
    a = features(x, parts, spec)
    residual = force - parts.sum(axis=1)
    rms = np.maximum(np.sqrt(np.mean(a * a, axis=0)), 1e-10)
    lhs = np.vstack([a / np.sqrt(len(x)), np.sqrt(spec['ridge']) * np.diag(rms)])
    rhs = np.r_[residual / np.sqrt(len(x)), np.zeros(a.shape[1])]
    if spec['bound'] is None:
        return np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    solution = lsq_linear(lhs, rhs, bounds=(-spec['bound'], spec['bound']), tol=1e-10)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.x


def source_folds(x):
    velocities = np.unique(x[:, 0])
    result = []
    for fold in range(5):
        va = np.flatnonzero(np.isin(x[:, 0], velocities[fold::5]))
        tr = np.flatnonzero(~np.isin(x[:, 0], velocities[fold::5]))
        assert not np.intersect1d(x[tr, 0], x[va, 0]).size
        result.append((tr, va))
    return result


def prepare_source(x, y, sx, sy, teacher_spec, source_row_ids):
    assert not np.isclose(x[:, 3], 3.55e6).any()
    folds, cache = source_folds(x), []
    for tr, va in folds:
        artifact = source_artifact(x, y, sx, sy, tr, teacher_spec, source_row_ids)
        cache.append((tr, va, components(artifact, x[tr]), components(artifact, x[va])))
    return folds, cache


def select_source(x, y, sx, sy, teacher_spec, specs, source_row_ids):
    folds, cache = prepare_source(x, y, sx, sy, teacher_spec, source_row_ids)
    groups = geometry(x) + 4 * (x[:, 3] > 1e6)
    baseline_error = (y[:, 1] - y[:, 0]) ** 2
    baseline_group_mse = [float(np.mean(baseline_error[groups == g])) for g in range(8)]
    records, oof = [], []
    for index, spec in enumerate(specs):
        teacher, delta = np.empty(len(x)), np.empty(len(x))
        for tr, va, train_parts, val_parts in cache:
            coeff = fit_correction(x[tr], train_parts, y[tr, 0], spec)
            teacher[va] = val_parts.sum(axis=1)
            delta[va] = features(x[va], val_parts, spec) @ coeff
        pred = np.maximum(teacher[:, None] + delta[:, None] * ALPHAS, 0)
        sq = (pred - y[:, 0, None]) ** 2
        group_ratios = np.array([np.mean(sq[groups == g], axis=0) / baseline_group_mse[g] for g in range(8)])
        objective = {'pooled': np.mean(sq, axis=0), 'worst_curve': np.max(group_ratios, axis=0),
                     'balanced': np.mean(group_ratios, axis=0)}
        scores = {}
        for name, values in objective.items():
            aidx = int(np.argmin(values))
            scores[name] = {'alpha': float(ALPHAS[aidx]), 'objective': float(values[aidx]),
                            'rmse': float(np.sqrt(np.mean(sq[:, aidx]))),
                            'curve_mse_ratios': group_ratios[:, aidx].tolist()}
        records.append({'id': index, 'spec': spec, 'source_cv': scores})
        oof.append(np.column_stack([teacher, delta]))
    selected = {name: min(range(len(records)), key=lambda i: records[i]['source_cv'][name]['objective'])
                for name in ['pooled', 'worst_curve', 'balanced']}
    return records, selected, folds, oof


def score(truth, pred, x):
    return {'overall': base.metrics(truth, pred), 'curves': {str(g): base.metrics(truth[geometry(x) == g], pred[geometry(x) == g]) for g in range(4)}}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'robust_components_v2')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    historical_path = ROOT / 'modular_grouped_cv/all_source152.pkl'
    paths = [base.PROJECT / 'data/pinn_training_data.mat', base.PROJECT / 'data/pinn_training_data_synth.mat', base.PROJECT / 'train_latent_physics_pinn.py', base.PROJECT / 'matlab/calculate_drag_coefficient_v2.m', historical_path]
    before = {str(p): sha(p) for p in paths}
    x, y = base.load(paths[0])
    sx, sy = base.load(paths[1])
    original_x = x.copy()
    target = np.isclose(x[:, 3], 3.55e6)
    source = np.flatnonzero(~target)
    xs, ys = x[source].copy(), y[source].copy()
    teacher_spec = json.loads((ROOT / 'modular_grouped_cv/selection.json').read_text())['selected_spec']
    with historical_path.open('rb') as file:
        historical_teacher = pickle.load(file)
    assert historical_teacher['spec'] == teacher_spec
    assert historical_teacher['source_row_ids'] == source.tolist()
    baseline_definitions = {
        'historical_original_matlab_gain': {
            'definition': 'Exact saved teacher artifact, including its unchanged correction: source experimental force regressed on source MATLAB gain features, then applied to teacher force. No residual refit or clipping.',
            'artifact': str(historical_path), 'artifact_sha256': before[str(historical_path)],
            'correction': historical_teacher['correction'].tolist()},
        'teacher_residual_full_correction': {
            'definition': 'Teacher + geometry/material/total features times coefficients fitted to source experimental-minus-teacher residual; alpha=1, clipped at zero.',
            'v1_name': 'original_full_correction'},
        'teacher_residual_source_blend': {
            'definition': 'Same teacher residual refit; alpha chosen by pooled source velocity CV, clipped at zero. This alpha does not calibrate the historical MATLAB gain.',
            'v1_name': 'original_source_blend'}}
    specs = candidates()
    write_json(out / 'protocol.json', {'n_specs': len(specs), 'alpha_grid': ALPHAS.tolist(),
        'teacher_spec': teacher_spec, 'teacher_selection': 'Previously source-only selected; correction CV conditional on fixed teacher specification, not a fresh nested score',
        'selection_rules': ['pooled MSE', 'worst source-curve MSE ratio to source MATLAB', 'mean source-curve MSE ratio'],
        'row_id_convention': ROW_ID_CONVENTION,
        'source_rows': source.tolist(), 'target_rows': np.flatnonzero(target).tolist(),
        'baseline_definitions': baseline_definitions,
        'target_previously_inspected': True, 'angles': 'Original X unchanged', 'candidates': specs, 'input_sha256': before})
    print('SOURCE_SELECTION_START', len(specs), flush=True)
    records, selected, folds, oof = select_source(xs, ys, sx, sy, teacher_spec, specs, source)
    frozen = {'selected': selected, 'candidates': records, 'row_id_convention': ROW_ID_CONVENTION,
              'folds': fold_row_ids(folds, source)}
    write_json(out / 'selection.json', frozen)
    print('SOURCE_SELECTION_FROZEN', selected, flush=True)
    # No target labels are passed to selection or fit. Remove every output field
    # and repeat the entire selection to verify the data boundary in execution.
    changed = y.copy()
    changed[target] = np.nan
    records2, selected2, _, oof2 = select_source(x[~target], changed[~target], sx, sy, teacher_spec, specs, source)
    assert records == records2 and selected == selected2
    for a, b in zip(oof, oof2):
        np.testing.assert_array_equal(a, b)
    teacher = source_artifact(xs, ys, sx, sy, np.arange(len(xs)), teacher_spec, source)
    teacher_nan = source_artifact(x[~target], changed[~target], sx, sy, np.arange(len(xs)), teacher_spec, source)
    source_parts = components(teacher, xs)
    target_parts = components(teacher, x[target])
    np.testing.assert_array_equal(target_parts, components(teacher_nan, x[target]))
    np.testing.assert_array_equal(x, original_x)
    selections, predictions, fitted = {}, {}, {}
    for name, index in selected.items():
        spec = specs[index]
        coeff = fit_correction(xs, source_parts, ys[:, 0], spec)
        alpha = records[index]['source_cv'][name]['alpha']
        model = {'teacher': teacher, 'spec': spec, 'coefficients': coeff, 'alpha': alpha}
        predictions[name] = predict(model, x[target])
        fitted[name] = model
        with (out / f'{name}.pkl').open('wb') as file:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
        selections[name] = {'id': index, 'spec': spec, 'alpha': alpha, 'source_cv': records[index]['source_cv'][name]}
    predictions['teacher'] = target_parts.sum(axis=1)
    predictions['historical_original_matlab_gain'] = ModularPredictor(historical_teacher).predict(x[target])
    residual_spec = dict(group='geometry', basis='material', kind='total', velocity_degree=0, ridge=0., bound=None)
    residual_index = specs.index(residual_spec)
    residual_coeff = fit_correction(xs, source_parts, ys[:, 0], residual_spec)
    residual_model = dict(teacher=teacher, spec=residual_spec, coefficients=residual_coeff, alpha=1.)
    predictions['teacher_residual_full_correction'] = predict(residual_model, x[target])
    residual_alpha = records[residual_index]['source_cv']['pooled']['alpha']
    residual_blend = dict(residual_model, alpha=residual_alpha)
    predictions['teacher_residual_source_blend'] = predict(residual_blend, x[target])
    with (out / 'teacher_residual_source_blend.pkl').open('wb') as file:
        pickle.dump(residual_blend, file, protocol=pickle.HIGHEST_PROTOCOL)
    # All fitting and selection are complete before reading target truth below.
    truth, matlab = y[target, 0], y[target, 1]
    predictions['matlab'] = matlab
    metrics = {name: score(truth, p, x[target]) for name, p in predictions.items()}
    print('LOCKED_TARGET_RESULTS', {k: v['overall']['r2'] for k, v in metrics.items()}, flush=True)
    all_candidates = []
    for record, spec in zip(records, specs):
        coeff = fit_correction(xs, source_parts, ys[:, 0], spec)
        delta = features(x[target], target_parts, spec) @ coeff
        for rule in ['pooled', 'worst_curve', 'balanced']:
            alpha = record['source_cv'][rule]['alpha']
            pred = np.maximum(predictions['teacher'] + alpha * delta, 0)
            scores = score(truth, pred, x[target])
            wins = sum(scores['curves'][str(g)]['rmse'] < metrics['matlab']['curves'][str(g)]['rmse'] for g in range(4))
            all_candidates.append({'id': record['id'], 'source_rule': rule, 'alpha': alpha, 'metrics': scores, 'curves_better_than_matlab': wins})
    # Descriptive subset sensitivity: fixed source-selected structures, fresh
    # grouped source CV selects alpha after retaining 14/19 whole velocities.
    sensitivity = []
    velocities = np.unique(xs[:, 0])
    for seed in base.SEEDS:
        chosen = np.random.default_rng(seed).permutation(velocities)[:14]
        keep = np.isin(xs[:, 0], chosen)
        subx, suby = xs[keep], ys[keep]
        subrow_ids = source[keep]
        subteacher = source_artifact(subx, suby, sx, sy, np.arange(len(subx)), teacher_spec, subrow_ids)
        subparts = components(subteacher, subx)
        for name, index in selected.items():
            spec = specs[index]
            subrecords, _, subfolds, _ = select_source(subx, suby, sx, sy, teacher_spec, [spec], subrow_ids)
            alpha = subrecords[0]['source_cv'][name]['alpha']
            coeff = fit_correction(subx, subparts, suby[:, 0], spec)
            pred = predict(dict(teacher=subteacher, spec=spec, coefficients=coeff, alpha=alpha), x[target])
            sensitivity.append({'seed': seed, 'selection': name, 'source_train_n': len(subx),
                                'row_id_convention': ROW_ID_CONVENTION,
                                'source_train_row_ids': subteacher['source_row_ids'],
                                'source_omitted_row_ids': source[~keep].tolist(),
                                'source_cv_folds': fold_row_ids(subfolds, subrow_ids),
                                'alpha': alpha, 'metrics': score(truth, pred, x[target])})
    np.save(out / 'target_inputs_only.npy', x[target])
    cli_checks = {}
    for name in selected:
        command = [sys.executable, str(ROOT / 'robust_component_predictor.py'), '--model', str(out / f'{name}.pkl'), '--inputs', str(out / 'target_inputs_only.npy'), '--output', str(out / f'{name}_standalone.npy')]
        proc = subprocess.run(command, check=True, capture_output=True, text=True)
        np.testing.assert_array_equal(np.load(out / f'{name}_standalone.npy'), predictions[name])
        cli_checks[name] = {'returncode': proc.returncode, 'stdout': proc.stdout.strip(), 'exact_parity': True}
    after = {str(p): sha(p) for p in paths}
    assert before == after
    report = {'selected': selections, 'metrics': metrics, 'baseline_definitions': baseline_definitions,
              'row_id_convention': ROW_ID_CONVENTION,
              'teacher_residual_blend_source_selected_alpha': residual_alpha,
              'teacher_residual_blend_source_cv': records[residual_index]['source_cv']['pooled'],
              'sensitivity': sensitivity, 'all_candidates': all_candidates,
              'all_four_curve_candidates': [v for v in all_candidates if v['curves_better_than_matlab'] == 4],
              'checks': {'target_all_outputs_nan_selection_invariant': True, 'target_prediction_invariant': True,
                         'original_angles_unchanged': True, 'data_and_main_code_sha256_unchanged': True, 'standalone': cli_checks},
              'limitations': ['Historical target exposure; not blind.', 'Source velocity validation does not identify material interpolation law.',
                             'Sensitivity subsets overlap and share one target benchmark.', 'All-candidate target scores are descriptive, not a selection criterion.',
                             'Correction CV conditions on teacher hyperparameters previously selected using all source solver labels.'],
              'seconds': time.perf_counter() - start}
    write_json(out / 'results.json', report)
    with (out / 'predictions.csv').open('w') as file:
        writer = csv.writer(file)
        writer.writerow(['row_id', 'geometry', 'U', 'F_exp', *predictions])
        for j, i in enumerate(np.flatnonzero(target)):
            writer.writerow([int(i), int(geometry(x[i:i+1])[0]), float(x[i, 0]), float(truth[j]), *[float(p[j]) for p in predictions.values()]])
    print('FINISHED', json.dumps({'seconds': report['seconds'], 'all_four_count': len(report['all_four_curve_candidates']), 'teacher_residual_blend_alpha': residual_alpha}), flush=True)


if __name__ == '__main__':
    main()
