#!/usr/bin/env python3
"""Trace included manuscript figures/tables to data, code and actual citing prose.

Reads only. Writes one JSON file exclusively; choose a fresh --output on reruns.
Run after manuscript integration so caption text and hashes describe that version.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
DATA = ROOT / 'myproject/experiment_results/no_anchor_20261008'
FLOAT = re.compile(r'\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}', re.S)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path):
    path = path.resolve()
    return {'path': str(path.relative_to(ROOT)), 'sha256': digest(path)}


def braced(text, command):
    match = re.search(r'\\' + command + r'(?:\[[^\]]*\])?\{', text)
    if not match:
        return None
    start, depth = match.end(), 1
    for end in range(start, len(text)):
        if text[end] in '{}' and (end == 0 or text[end - 1] != '\\'):
            depth += 1 if text[end] == '{' else -1
            if depth == 0:
                return text[start:end]
    raise ValueError(f'Unbalanced {command}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a fresh --output file.')
    manuscript = PAPER / 'manuscript.tex'
    tex = manuscript.read_text()
    prose = FLOAT.sub('', tex)
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', prose) if p.strip()]
    sources = [manuscript] + [PAPER / p for p in re.findall(r'\\input\{(tables/[^}]+)\}', tex)]
    mapping = {
        'tab:dataset': ([PAPER / 'full_228_experimental_with_predictions.csv'], 'build_publication_tables.py', 'Counts describe the existing 228-record matrix; original orientation labels and angles are preserved.'),
        'tab:transfer_matched': ([DATA / 'regime_comparison_v2/results.json', DATA / 'regime_comparison_v2/predictions.csv'], 'build_publication_tables.py', 'Common68 excludes eight calibration anchors for every method; target76 is a separate MATLAB/no-anchor comparison. Exploratory evaluation.'),
        'tab:normal_test': ([DATA / 'regime_comparison_v2/results.json'], 'build_publication_tables.py', 'Mean and sample SD of five per-split metrics; overlapping splits are not independent experiments or confidence intervals.'),
        'tab:six_groups': ([DATA / 'regime_comparison_v2/six_group_test_metrics.csv', DATA / 'regime_comparison_v2/six_group_test_summary.json'], 'build_publication_tables.py', 'Eight test rows per group per split; sample SD measures partition variation. PVC20 exception retained.'),
        'tab:representation_ablation': ([DATA / 'representation_ablation_v2/results.json', DATA / 'representation_ablation_v2/selection.json', DATA / 'representation_ablation_v2/predictions.csv'], 'build_publication_tables.py', 'Not a single-factor causal ablation; no-synthetic comparison changes coverage and feasible family (32 failed candidates).'),
        'tab:robust_correction': ([DATA / 'robust_components_v2/results.json', DATA / 'robust_components_v2/predictions.csv'], 'build_publication_tables.py', 'Source-selected exploratory negative result; 702 configuration-rule records are not independent experiments.'),
        'tab:normal_train': ([DATA / 'regime_comparison_v2/results.json'], 'build_publication_tables.py', 'Fitted-set metrics only; no synthetic rows. Five per-split metrics summarized with sample SD.'),
        'fig:target_curves': ([DATA / 'regime_comparison_v2/predictions.csv'], 'plot_publication_figures.py', 'Only the 19 stored points per curve are connected. Eight anchors are separate from common68; two configurations improve and two worsen.'),
        'fig:test_errors': ([DATA / 'regime_comparison_v2/predictions.csv', DATA / 'regime_comparison_v2/results.json'], 'plot_publication_figures.py', '68 and 76 target sets remain separate; normal-split pairs use identical rows. Nonzero RMSE point-plot axis; no bars or significance claims.'),
        'fig:normal_six_groups': ([DATA / 'regime_comparison_v2/predictions.csv', DATA / 'regime_comparison_v2/six_group_test_metrics.csv', DATA / 'regime_comparison_v2/six_group_test_summary.json'], 'plot_method_differences.py', 'Paired RMSE reduction and R2 gain, each positive for improvement. Mean +/- sample SD of five split-wise differences, ddof=1, not CI. All six groups retained, including PVC20 deterioration.'),
        'fig:normal_group_detail': ([DATA / 'regime_comparison_v2/predictions.csv', DATA / 'regime_comparison_v2/six_group_test_metrics.csv', DATA / 'regime_comparison_v2/six_group_test_summary.json'], 'plot_method_differences.py', 'Descriptive showcase chosen by largest relative reduction of five-split mean test RMSE. Both orientations and all five splits retained; repeated test appearances are not independent observations. Conventional testing is not no-anchor transfer.'),
        'fig:modular_architecture': ([DATA / 'regime_predictor.py', DATA / 'modular_predictor.py', DATA / 'regime_comparison.py'], 'plot_framework.py', 'Conceptual architecture, not performance data or a neural network. Training uses allowed solver labels; no MATLAB execution at inference. Optional anchor calibration is separate.'),
        'fig:architecture': ([ROOT / 'myproject/train_latent_physics_pinn.py'], None, 'Historical neural schematic only; detached residual scale and historical beam normalization caveat do not establish a corrected or protocol-matched experiment.'),
    }
    follow = ROOT / 'myproject/experiment_results/latent_science_20261013_followup'
    pilot = ROOT / 'myproject/experiment_results/latent_science_20261013'
    evaluation = follow / 'formal_seed7_42_123_300_target'
    source_data = [follow / 'manifest.json', follow / 'check_source.json',
                   follow / 'formal_seed7_42_123_300/source_metrics.json',
                   follow / 'formal_seed7_42_123_300/freeze_manifest.json',
                   follow / 'followup_summary.json']
    target_data = source_data + [ROOT / 'myproject/data/pinn_training_data.mat',
                                evaluation / 'evaluation_metadata.json',
                                evaluation / 'target_metrics.json'] + sorted(evaluation.glob('*_target_predictions.csv'))
    limitations = ('Source-only selection on a fixed 114/38 split, seeds 7/42/123, 300-epoch cap; '
                   'target previously viewed and retrospective. Seed SD is not a confidence interval. '
                   'Effective closure only, no identified Cd, shielding or shape. '
                   'Coupling improves config 4 but worsens pooled accuracy and configs 5-7. '
                   'Both angle variants have lower mean RMSE than MATLAB only in config 6.')
    for label in ['tab:latent_followup_summary', 'tab:latent_followup_per_config', 'fig:latent_followup_curves']:
        mapping[label] = (target_data, 'build_latent_followup_assets.py', limitations)
    mapping['tab:latent_followup_source'] = (source_data, 'build_latent_followup_assets.py',
                                           'Mean and sample SD across three initialization seeds; source validation, not a target test. All angle-aware checkpoints selected epoch 300, which is not evidence of convergence.')
    pilot_data = [pilot / 'pilot_comparison/comparison.json',
                  pilot / 'pilot_seed7_100epochs/freeze_manifest.json',
                  pilot / 'source_shared_closure_diagnostic.json'] + sorted((pilot / 'pilot_seed7_100epochs_target').glob('*_target_predictions.csv'))
    mapping['tab:latent_pilot_summary'] = (pilot_data, 'build_latent_followup_assets.py',
                                         'Single-seed 100-epoch pilot, source-only checkpoint selection and retrospective target report; six controls retained. Coupled epoch 0, not a general ANN or latent-physics ranking.')
    mapping['fig:latent_pilot_curves'] = (pilot_data + [pilot / 'pilot_comparison/figures/figure_metadata.json'],
                                        str(pilot / 'plot_pilot.py'),
                                        'Archived coupled epoch-0 curves, all four configurations and 76 retrospective target records; numerical consistency does not validate experimental physics.')
    artifacts = []
    for source in sources:
        for match in FLOAT.finditer(source.read_text()):
            block = match.group()
            label = braced(block, 'label')
            if label not in mapping:
                raise ValueError(f'Unmapped artifact {label!r} in {source}')
            data, script, limitations = mapping[label]
            citing = [p for p in paragraphs if '\\ref{' + label + '}' in p]
            graphics = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', block)
            item = {'label': label, 'source_tex': record(source),
                    'source_data': [record(p) for p in data],
                    'caption_claim': braced(block, 'caption'),
                    'supported_manuscript_claims': citing,
                    'limitations': limitations,
                    'rendered_assets': [record(PAPER / p) for p in graphics]}
            if script:
                item['transformation_script'] = record(PAPER / 'scripts' / script)
            else:
                item['manual_derivation'] = 'Native TikZ schematic in the labeled figure environment of manuscript.tex. Node labels and arrows describe the retained historical implementation; no numerical transformation.'
                item['diagram_tex_sha256'] = hashlib.sha256(block.encode()).hexdigest()
            artifacts.append(item)
    labels = [a['label'] for a in artifacts]
    if len(labels) != len(set(labels)) or set(labels) != set(mapping):
        raise ValueError(f'Duplicate or missing artifacts: {labels}')
    trace = {'schema_version': 1, 'manuscript': record(manuscript),
             'trace_generator': record(Path(__file__)),
             'scope': 'All included manuscript figures and tables, including the archived latent pilot and frozen follow-up. Captions and supporting prose are copied from the current TeX. Hashes bind this trace to this version.',
             'artifacts': artifacts,
             'uncited_labels': [a['label'] for a in artifacts if not a['supported_manuscript_claims']]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as file:
        json.dump(trace, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write('\n')
    print(json.dumps({'output': str(args.output), 'artifacts': len(artifacts), 'uncited_labels': trace['uncited_labels']}))


if __name__ == '__main__':
    main()
