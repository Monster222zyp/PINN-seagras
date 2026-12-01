"""Matched source-selected representation ablations for the modular surrogate.

All variants use the same source material labels, correction, candidate budget,
and velocity folds. Target metrics are computed after source selections freeze.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator

import component_distillation as component
import source_only_distillation as base

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'representation_ablation'


def assemble(x, columns, tip):
    shield = .4 + .6 * np.clip(np.abs(tip[:, 1] - tip[:, 0]) / 120, 0, 1)
    stem = .5 * 1000 * x[:, 16] * x[:, 9] * x[:, 10] * x[:, 0] ** 2
    return stem + columns[:, 0] + shield * columns[:, 1] + columns[:, 2]


def fit(x, y, spec, mode):
    if mode.startswith('normalized'):
        return component.fit_modular(x, y, spec)
    if mode == 'raw_components':
        z = np.column_stack([base.coordinates(x, spec['coordinates']), x[:, 4] / .01])
        models = {}
        for angle in np.unique(x[:, 6:9]):
            row, col = np.where(x[:, 6:9] == angle)
            response = y[row, 19 + col]
            if spec['response'] == 'log':
                response = np.log(np.maximum(response, 1e-12))
            values = np.column_stack([response, y[row, 7 + col] / 360])
            unique, inverse = np.unique(z[row], axis=0, return_inverse=True)
            means = np.zeros((len(unique), 2))
            np.add.at(means, inverse, values)
            means /= np.bincount(inverse)[:, None]
            models[float(angle)] = RBFInterpolator(unique, means, kernel=spec['kernel'], smoothing=spec['smoothing'])

        def predict(new_x):
            new_z = np.column_stack([base.coordinates(new_x, spec['coordinates']), new_x[:, 4] / .01])
            columns, tip = np.empty((len(new_x), 3)), np.empty((len(new_x), 3))
            for angle in np.unique(new_x[:, 6:9]):
                row, col = np.where(new_x[:, 6:9] == angle)
                value = models[float(angle)](new_z[row])
                columns[row, col] = np.exp(value[:, 0]) if spec['response'] == 'log' else np.maximum(value[:, 0], 0)
                tip[row, col] = value[:, 1] * 360
            return assemble(new_x, columns, tip)
        return predict
    # Align both experimental and synthetic total-label assembly before fitting.
    total = assemble(x, y[:, 19:22], y[:, 7:10])
    z, groups = base.coordinates(x, spec['coordinates']), base.geometry(x)
    scale = .5 * 1000 * x[:, 0] ** 2 * (x[:, 16] * x[:, 9] * x[:, 10] + 3 * x[:, 15] * x[:, 4] * x[:, 11] * x[:, 14])
    response = total / scale
    if spec['response'] == 'log':
        response = np.log(np.maximum(response, 1e-12))
    models = {g: RBFInterpolator(z[groups == g], response[groups == g], kernel=spec['kernel'], smoothing=spec['smoothing']) for g in range(4)}

    def predict(new_x):
        new_z, new_g = base.coordinates(new_x, spec['coordinates']), base.geometry(new_x)
        response = np.empty(len(new_x))
        for g in range(4):
            rows = new_g == g
            if rows.any():
                response[rows] = models[g](new_z[rows])
        response = np.exp(response) if spec['response'] == 'log' else np.maximum(response, 0)
        scale = .5 * 1000 * new_x[:, 0] ** 2 * (new_x[:, 16] * new_x[:, 9] * new_x[:, 10] + 3 * new_x[:, 15] * new_x[:, 4] * new_x[:, 11] * new_x[:, 14])
        return response * scale
    return predict


def require_finite(values):
    if not np.isfinite(values).all():
        raise FloatingPointError('Non-finite source predictions or selection scores')


def select_source(xs, ys, synthetic_x, synthetic_y, folds, mode):
    """Select using source data only; numerical failures consume candidate slots."""
    assert len(component.SPECS) == 48
    assert not np.isclose(xs[:, 3], 3.55e6).any()
    assert not np.isclose(synthetic_x[:, 3], 3.55e6).any()
    alphas = np.linspace(0, 1, 101)
    rows, oof = [], {}
    for candidate_id, spec in enumerate(component.SPECS):
        row = {'candidate_id': candidate_id, 'spec': spec, 'status': 'valid', 'teacher_cv_rmse': None}
        teacher_oof, corrected_oof = np.empty(len(xs)), np.empty(len(xs))
        fold_id, stage = None, 'cv_fit'
        try:
            with np.errstate(over='raise', divide='raise', invalid='raise'):
                for fold_id, (tr, va) in enumerate(folds):
                    assert not np.intersect1d(xs[tr, 0], xs[va, 0]).size
                    stage = 'cv_fit'
                    model = fit(np.concatenate([xs[tr], synthetic_x]), np.concatenate([ys[tr], synthetic_y]), spec, mode)
                    stage = 'cv_predict'
                    teacher_oof[va] = model(xs[va])
                    require_finite(teacher_oof[va])
                    stage = 'cv_correction'
                    coeff = np.linalg.lstsq(base.gain_features(xs[tr], ys[tr, 1]), ys[tr, 0], rcond=None)[0]
                    corrected_oof[va] = base.gain_features(xs[va], teacher_oof[va]) @ coeff
                    require_finite(corrected_oof[va])
                fold_id, stage = None, 'cv_score'
                score = base.metrics(ys[:, 1], teacher_oof)['rmse']
                require_finite(score)
                row['teacher_cv_rmse'] = score
                oof[candidate_id] = (teacher_oof, corrected_oof)
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            row.update(status='failed', failed_stage=stage, failed_fold=fold_id,
                       error_type=type(error).__name__, error=str(error))
        rows.append(row)

    selected, model, coeff = None, None, None
    # Refit failures are also source-only: try the next CV-ranked candidate.
    ranked = sorted((r for r in rows if r['status'] == 'valid'), key=lambda r: r['teacher_cv_rmse'])
    for row in ranked:
        stage = 'alpha_selection'
        try:
            with np.errstate(over='raise', divide='raise', invalid='raise'):
                a, b = oof[row['candidate_id']]
                mse = np.mean((a[:, None] + (b - a)[:, None] * alphas - ys[:, 0, None]) ** 2, axis=0)
                require_finite(mse)
                alpha = float(alphas[np.argmin(mse)])
                stage = 'full_source_fit'
                model = fit(np.concatenate([xs, synthetic_x]), np.concatenate([ys, synthetic_y]), row['spec'], mode)
                stage = 'full_source_predict'
                require_finite(model(xs))
                stage = 'full_source_correction'
                coeff = np.linalg.lstsq(base.gain_features(xs, ys[:, 1]), ys[:, 0], rcond=None)[0]
                require_finite(coeff)
            selected = {'status': 'selected', 'candidate_id': row['candidate_id'], 'spec': row['spec'],
                        'alpha': alpha, 'teacher_cv_rmse': row['teacher_cv_rmse'],
                        'experimental_cv_rmse': float(np.sqrt(mse.min()))}
            break
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            row.update(status='failed', failed_stage=stage, failed_fold=None,
                       error_type=type(error).__name__, error=str(error))
    if selected is None:
        model, coeff = None, None
        selected = {'status': 'unidentifiable',
                    'reason': 'All 48 candidates failed source CV or full-source refit; this mode is unidentifiable under the fixed candidate family and original angles.'}
    failed_ids = [r['candidate_id'] for r in rows if r['status'] == 'failed']
    selected.update(candidate_budget=len(rows), valid_candidate_count=len(rows) - len(failed_ids),
                    failed_candidate_count=len(failed_ids), failed_candidate_ids=failed_ids,
                    synthetic_rows=len(synthetic_x), candidates=rows)
    return selected, model, coeff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT, help='New output directory; existing directories are never overwritten.')
    args = parser.parse_args()
    out = args.output.expanduser().resolve()
    if out.exists():
        parser.error(f'Output already exists: {out}. Choose a new directory with --output.')
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    x, y = base.load(base.PROJECT / 'data/pinn_training_data.mat')
    sx, sy = base.load(base.PROJECT / 'data/pinn_training_data_synth.mat')
    target = np.isclose(x[:, 3], 3.55e6)
    xs, ys = x[~target], y[~target]
    assert len(xs) == 152 and target.sum() == 76 and len(sx) == 80
    velocities = np.unique(xs[:, 0])
    folds = [(np.flatnonzero(~np.isin(xs[:, 0], velocities[k::5])), np.flatnonzero(np.isin(xs[:, 0], velocities[k::5]))) for k in range(5)]
    np.testing.assert_array_equal(np.sort(np.concatenate([va for _, va in folds])), np.arange(len(xs)))
    modes = ['normalized_components', 'raw_components', 'total_force', 'normalized_no_synthetic']
    frozen, fitted, outputs = {}, {}, {}
    for mode in modes:
        synthetic_x, synthetic_y = (sx[:0], sy[:0]) if mode.endswith('no_synthetic') else (sx, sy)
        selection, model, coeff = select_source(xs, ys, synthetic_x, synthetic_y, folds, mode)
        frozen[mode] = selection
        if selection['status'] == 'selected':
            fitted[mode] = (model, coeff)
        print('SOURCE_SELECTED', mode, json.dumps({k: v for k, v in selection.items() if k != 'candidates'}), flush=True)
    # Persist every selection and failure before any target inference/scoring.
    (out / 'selection.json').write_text(json.dumps(frozen, indent=2, allow_nan=False))
    for mode, (model, coeff) in fitted.items():
        raw = model(x[target])
        corrected = base.gain_features(x[target], raw) @ coeff
        alpha = frozen[mode]['alpha']
        outputs[mode] = {'teacher': raw, 'corrected': (1 - alpha) * raw + alpha * corrected}
    result = {mode: {'status': selection['status'], 'reason': selection['reason']}
              for mode, selection in frozen.items() if selection['status'] != 'selected'}
    for mode, variants in outputs.items():
        result[mode] = {}
        for name, pred in variants.items():
            result[mode][name] = {'overall': base.metrics(y[target, 0], pred), 'curves': {str(g): base.metrics(y[target, 0][base.geometry(x[target]) == g], pred[base.geometry(x[target]) == g]) for g in range(4)}}
    with (out / 'predictions.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['row_id', 'geometry', 'U', 'F_exp', 'matlab', *[f'{m}_{v}' for m in modes for v in ['teacher', 'corrected']]])
        for j, i in enumerate(np.flatnonzero(target)):
            writer.writerow([i, int(base.geometry(x[i:i+1])[0]), x[i, 0], y[i, 0], y[i, 1], *[outputs[m][v][j] if m in outputs else '' for m in modes for v in ['teacher', 'corrected']]])
    report = {'results': result, 'seconds': time.perf_counter() - start,
              'protocol': 'Source-only 5-fold whole-velocity teacher selection, then experimental OOF alpha; 48 specifications per representation including failed candidates. All selections freeze before target inference/scores. Exploratory, not target-blind.',
              'mode_status': {m: s['status'] for m, s in frozen.items()},
              'source_folds': [{'fold': k, 'train_row_ids': np.flatnonzero(~target)[tr].tolist(),
                                'validation_row_ids': np.flatnonzero(~target)[va].tolist(),
                                'validation_velocities': np.unique(xs[va, 0]).tolist()} for k, (tr, va) in enumerate(folds)],
              'limitations': ['Raw components add width as an input because width cannot cancel without force normalization.', 'Teacher-selection and alpha-selection reuse source folds; CV is for selection, not an unbiased generalization estimate.', 'Same synthetic80 except the explicitly labeled no-synthetic ablation.', 'Original angles and RBF defaults are unchanged. Some no-synthetic angle subsets lack polynomial rank; failed candidates consume the same 48-slot budget, so valid candidate counts can differ.', 'Whole-velocity folds hold out source experimental/solver rows; the same fixed synthetic80 are available to each augmented training fold.', 'Unidentifiable means all candidates failed in this fixed search, not a proof of physical non-identifiability. Unavailable modes have blank prediction cells and no numerical metrics.']}
    (out / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    summary = {m: {v: z['overall']['r2'] for v, z in result[m].items()} if m in outputs else result[m] for m in modes}
    print('ABLATION_TARGET', json.dumps(summary, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
