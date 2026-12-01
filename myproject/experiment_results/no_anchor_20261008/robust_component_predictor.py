"""Input-only inference and correction features for the robust-component experiment.

The fitted artifacts use the original angles and an existing component teacher.
Only load pickle artifacts created locally by the accompanying experiment.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from modular_predictor import ModularPredictor


def geometry(x):
    return (x[:, 4] < .015).astype(int) * 2 + (x[:, 7] > 150).astype(int)


def components(artifact, x):
    # Run the original predictor's domain checks before evaluating components.
    total = ModularPredictor(artifact).predict(x, corrected=False)
    t = (np.log10(x[:, 3]) - np.log10(4.8e5)) / np.log10(1.25e7 / 4.8e5)
    first = np.log10(x[:, 0] / .05) if artifact['spec']['coordinates'] == 'logU_logE' else np.log10(x[:, 2]) / 3
    z = np.column_stack([first, t])
    response, tips = np.empty((len(x), 3)), np.empty((len(x), 3))
    for angle in np.unique(x[:, 6:9]):
        row, col = np.where(x[:, 6:9] == angle)
        values = artifact['models'][float(angle)](z[row])
        response[row, col] = np.exp(values[:, 0]) if artifact['spec']['response'] == 'log' else np.maximum(values[:, 0], 0)
        tips[row, col] = values[:, 1] * 360
    scale = .5 * 1000 * x[:, 15] * x[:, 4] * x[:, 11] * x[:, 14] * x[:, 0] ** 2
    leaves = scale[:, None] * response
    leaves[:, 1] *= .4 + .6 * np.clip(np.abs(tips[:, 1] - tips[:, 0]) / 120, 0, 1)
    stem = .5 * 1000 * x[:, 16] * x[:, 9] * x[:, 10] * x[:, 0] ** 2
    parts = np.column_stack([stem, leaves])
    np.testing.assert_allclose(parts.sum(axis=1), total, atol=1e-12, rtol=1e-12)
    return parts


def features(x, parts, spec):
    group = spec['group']
    if group == 'geometry':
        groups = np.eye(4)[geometry(x)]
    elif group == 'width':
        groups = np.eye(2)[(x[:, 4] < .015).astype(int)]
    else:
        groups = np.ones((len(x), 1))
    basis = spec['basis']
    t = (np.log10(x[:, 3]) - np.log10(4.8e5)) / np.log10(1.25e7 / 4.8e5)
    if basis == 'material':
        groups = np.column_stack([groups * (1 - t[:, None]), groups * t[:, None]])
    elif basis in ('ca_linear', 'ca_rbf'):
        ca = np.log10(x[:, 2])
        b = np.column_stack([np.ones(len(x)), ca / 3]) if basis == 'ca_linear' else np.exp(-.5 * ((ca[:, None] - np.linspace(-1, 3, 7)) / .65) ** 2)
        groups = (groups[:, :, None] * b[:, None, :]).reshape(len(x), -1)
    kind = spec['kind']
    if kind == 'total':
        physical = parts.sum(axis=1)[:, None]
    elif kind == 'leaf':
        physical = parts[:, 1:].sum(axis=1)[:, None]
    elif kind == 'stem_leaf':
        physical = np.column_stack([parts[:, 0], parts[:, 1:].sum(axis=1)])
    elif kind == 'columns':
        physical = parts
    elif kind == 'shielded_column':
        physical = parts[:, 2:3]
    elif kind == 'area':
        physical = (.5 * 1000 * x[:, 15] * x[:, 4] * x[:, 11] * x[:, 14] * x[:, 0] ** 2)[:, None]
    else:
        raise ValueError(kind)
    if spec['velocity_degree']:
        u = (x[:, 0] - .275) / .225
        physical = np.concatenate([physical * u[:, None] ** d for d in range(spec['velocity_degree'] + 1)], axis=1)
    return (physical[:, :, None] * groups[:, None, :]).reshape(len(x), -1)


def predict(artifact, x):
    x = np.asarray(x, dtype=float)
    parts = components(artifact['teacher'], x)
    if len(x) == 0:
        return np.empty(0)
    correction = features(x, parts, artifact['spec']) @ artifact['coefficients']
    pred = np.maximum(parts.sum(axis=1) + artifact['alpha'] * correction, 0)
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite prediction')
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output if str(args.output).endswith('.npy') else Path(str(args.output) + '.npy')
    if output.exists():
        raise FileExistsError(output)
    with args.model.open('rb') as file:
        artifact = pickle.load(file)
    result = predict(artifact, np.load(args.inputs, allow_pickle=False))
    with output.open('xb') as file:
        np.save(file, result)
    print(json.dumps({'n': len(result), 'finite': bool(np.isfinite(result).all())}))


if __name__ == '__main__':
    main()
