"""Independently summarize frozen source and retrospective target CSVs."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np


def metrics(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    variance = np.square(y-y.mean()).sum()
    return {"n": int(len(y)), "r2": float(1-np.square(p-y).sum()/variance), "rmse": float(np.sqrt(np.square(p-y).mean())), "mae": float(np.abs(p-y).mean())}


def read_prediction(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([float(r["Y0"]) for r in rows])
    p = np.array([float(r["force"]) for r in rows])
    cfg = np.array([int(r["config_id_0based"]) for r in rows])
    ids = np.array([int(r["original_row_id_0based"]) for r in rows])
    return ids, cfg, y, p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve(); evaluation = args.evaluation.resolve()
    manifest = json.loads((run/"freeze_manifest.json").read_text())
    target_files = sorted(evaluation.glob("seed_*__*_target_predictions.csv"))
    if len(target_files) != len(manifest["seeds"])*len(manifest["arms"]):
        raise ValueError("target prediction file count does not match frozen seed/arm matrix")
    target = {}
    rows_ref = None
    y_ref = None
    cfg_ref = None
    for path in target_files:
        key = path.stem.removesuffix("_target_predictions").replace("__", "/")
        ids, cfg, y, p = read_prediction(path)
        if rows_ref is None:
            rows_ref, y_ref, cfg_ref = ids, y, cfg
        else:
            if not np.array_equal(ids, rows_ref) or not np.array_equal(cfg, cfg_ref) or not np.array_equal(y, y_ref):
                raise ValueError(f"target row/label mismatch in {path.name}")
        target[key] = {"overall": metrics(y, p), "per_config": {str(c): metrics(y[cfg == c], p[cfg == c]) for c in [4,5,6,7]}}
    source = json.loads((run/"source_metrics.json").read_text())
    grouped = {}
    for arm in manifest["arms"]:
        entries = [source[f"seed_{s}/{arm}"] for s in manifest["seeds"]]
        vals = {"val_rmse": [e["val"]["rmse"] for e in entries], "val_r2": [e["val"]["r2"] for e in entries], "best_epoch": [e["best_epoch"] for e in entries], "parameters": [e["num_parameters"] for e in entries]}
        grouped[arm] = {"seeds": entries, "mean": {k: float(np.mean(v)) for k,v in vals.items() if k != "best_epoch"}, "sample_std": {k: float(np.std(v, ddof=1)) for k,v in vals.items() if k != "best_epoch"}, "best_epoch_counts": {str(k): int(vals["best_epoch"].count(k)) for k in sorted(set(vals["best_epoch"]))}, "parameters": sorted(set(vals["parameters"]))}
    target_grouped = {}
    for arm in manifest["arms"]:
        entries = [target[f"seed_{s}/{arm}"] for s in manifest["seeds"]]
        target_grouped[arm] = {"seeds": entries, "overall_mean": {k: float(np.mean([e["overall"][k] for e in entries])) for k in ("r2","rmse","mae")}, "overall_sample_std": {k: float(np.std([e["overall"][k] for e in entries], ddof=1)) for k in ("r2","rmse","mae")}, "per_config_mean": {str(c): {k: float(np.mean([e["per_config"][str(c)][k] for e in entries])) for k in ("r2","rmse","mae")} for c in [4,5,6,7]}}
    result = {"status":"PASS", "run_dir":str(run), "evaluation_dir":str(evaluation), "source_summary":grouped, "target_summary":target_grouped, "target_rows":rows_ref.tolist(), "target_configs":[4,5,6,7], "recomputed_from":"source_metrics.json and all frozen target prediction CSVs", "interpretation":"retrospective target report; no candidate or checkpoint selection used target labels"}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"status":"PASS", "target_files":len(target_files), "arms":len(manifest["arms"]), "seeds":len(manifest["seeds"]), "output":str(args.output)}, ensure_ascii=False))

if __name__ == "__main__": main()
