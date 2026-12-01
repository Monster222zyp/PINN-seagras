"""Input-only inference for the matched-regime artifacts; no data/training imports.

Only load trusted locally generated pickle artifacts.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from modular_predictor import ModularPredictor


def predict(artifact, x):
    x = np.asarray(x, dtype=float)
    model = ModularPredictor(artifact['teacher'])
    raw = model.predict(x, corrected=False)
    full = model.predict(x, corrected=True)
    pred = (1 - artifact['alpha']) * raw + artifact['alpha'] * full
    if artifact['target_calibration'] is not None:
        geometry = (x[:, 4] < .015).astype(int) * 2 + (x[:, 7] > 150).astype(int)
        target = np.isclose(x[:, 3], artifact['calibration_modulus'])
        pred[target] *= artifact['target_calibration'][geometry[target]]
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite prediction')
    return pred


def main():
    parser = argparse.ArgumentParser()
    for name in ['model', 'inputs', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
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
