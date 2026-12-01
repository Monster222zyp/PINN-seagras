"""Verify the delivered publication without training or editing frozen results."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

BUILD = Path(__file__).resolve().parent
PAPER = BUILD.parent
ROOT = PAPER.parent
FOLLOW = ROOT / 'myproject/experiment_results/latent_science_20261013_followup'
PILOT = ROOT / 'myproject/experiment_results/latent_science_20261013'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashed(path):
    return {'path': str(path.relative_to(ROOT)), 'sha256': digest(path)}


def verify_records(value):
    checked = []
    if isinstance(value, dict):
        if 'path' in value and 'sha256' in value:
            path = ROOT / value['path']
            assert digest(path) == value['sha256'], str(path)
            checked.append(str(path))
        for item in value.values():
            checked.extend(verify_records(item))
    elif isinstance(value, list):
        for item in value:
            checked.extend(verify_records(item))
    return checked


def verify_freeze(path):
    manifest = json.loads(path.read_text())
    for filename, expected in manifest['sha256'].items():
        assert digest(Path(filename)) == expected, filename
    return {'status': 'PASS', 'file_count': len(manifest['sha256']), **hashed(path)}


trace_path = BUILD / 'figure_table_trace_final.json'
trace = json.loads(trace_path.read_text())
trace_checks = verify_records(trace)
assert len(trace['artifacts']) == 19 and not trace['uncited_labels']
labels = [a['label'] for a in trace['artifacts']]
assert len(set(labels)) == len(labels)

log = (BUILD / 'manuscript.log').read_text()
assert not re.search(r'Warning|Overfull|undefined|Fatal error|multiply defined', log)
pdf = BUILD / 'manuscript.pdf'
info = subprocess.check_output(['pdfinfo', str(pdf)], text=True)
pages = int(re.search(r'^Pages:\s+(\d+)', info, re.M)[1])
assert pages == 20
fonts = subprocess.check_output(['pdffonts', str(pdf)], text=True)
font_rows = fonts.splitlines()[2:]
assert all(re.search(r'\byes\s+yes\s+(?:yes|no)\s+\d+\s+\d+\s*$', row) for row in font_rows)
(BUILD / 'page_review/fonts.txt').write_text(fonts)

bbox_path = BUILD / 'page_review/word_bounds.html'
subprocess.run(['pdftotext', '-bbox', str(pdf), str(bbox_path)], check=True)
raw_bbox = bbox_path.read_text()
clean_bbox = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', raw_bbox)
xml = ET.fromstring(clean_bbox)
ns = {'x': 'http://www.w3.org/1999/xhtml'}
words = 0
for page in xml.findall('.//x:page', ns):
    width, height = float(page.attrib['width']), float(page.attrib['height'])
    for word in page.findall('.//x:word', ns):
        x0, y0, x1, y1 = (float(word.attrib[k]) for k in ['xMin', 'yMin', 'xMax', 'yMax'])
        assert -1 <= x0 <= x1 <= width + 1 and -1 <= y0 <= y1 <= height + 1, word.text
        words += 1
assert words > 0 and len(xml.findall('.//x:page', ns)) == pages

fls = (BUILD / 'manuscript.fls').read_text().splitlines()
inputs = {(PAPER / line[6:]).resolve() for line in fls if line.startswith('INPUT ')}
for item in trace['artifacts']:
    for asset in item['rendered_assets'] + [item['source_tex']]:
        assert (ROOT / asset['path']).resolve() in inputs, asset['path']

old_trace = json.loads((PAPER / 'build_publication_differences_20261012/figure_table_trace_final.json').read_text())
old_checks = []
for item in old_trace['artifacts']:
    old_checks.extend(verify_records(item['source_data']))
    old_checks.extend(verify_records(item['rendered_assets']))
    if 'transformation_script' in item:
        old_checks.extend(verify_records(item['transformation_script']))
    if not item['source_tex']['path'].endswith('/manuscript.tex'):
        old_checks.extend(verify_records(item['source_tex']))
old_pdfs = {
    'build_publication_ai_20261012/manuscript.pdf': 'afc84206df9c6a99ff57c63560651071b4ef277e7539ffd8700851f1292b701d',
    'build_publication_restrained_20261012/manuscript.pdf': '66a31e00d130f46e5cc40f66893d125a875b8c5550087477944a4c41a47c8875',
    'build_publication_differences_20261012/manuscript.pdf': '338465b7bd5ad49d80ea7f2b5a30fdf516539c3fb630dac7ff427c3d1a1ecdb7',
}
for filename, expected in old_pdfs.items():
    assert digest(PAPER / filename) == expected, filename

verification_path = PAPER / 'figures/latent_followup_20261015/independent_verification.json'
verification = json.loads(verification_path.read_text())
assert verification['metrics']['status'] == 'PASS'
assert verification['generator_sha256'] == digest(PAPER / 'scripts/build_latent_followup_assets.py')
for filename, value in verification['protected']['files'].items():
    assert digest(ROOT / filename) == value['expected'], filename
for filename, expected in verification['assets']['tables'].items():
    assert digest(PAPER / filename) == expected, filename
for ext in ['pdf', 'png']:
    assert digest(Path(verification['assets']['figure'][ext])) == verification['assets']['figure'][ext + '_sha256']
assert digest(FOLLOW / 'RESULTS.md') == verification['assets']['results_md']

reproduced = BUILD / 'reproduced_assets'
reproduced.mkdir(exist_ok=False)
report_before = digest(FOLLOW / 'RESULTS.md')
subprocess.run([sys.executable, '-B', str(PAPER / 'scripts/build_latent_followup_assets.py'), '--output-root', str(reproduced)], check=True)
reproduced_files = []
for filename in [
    'figures/latent_followup_20261015/latent_followup_target_curves.pdf',
    'figures/latent_followup_20261015/latent_followup_target_curves.png',
    'figures/latent_followup_20261015/plotted_points.json',
] + [str(p.relative_to(PAPER)) for p in sorted((PAPER / 'tables/publication_20261015').glob('*.tex'))]:
    assert digest(PAPER / filename) == digest(reproduced / filename), filename
    reproduced_files.append(filename)
assert digest(FOLLOW / 'RESULTS.md') == report_before

checks = {
    'status': 'PASS',
    'scope': 'Publication consistency, saved-output recomputation and artifact integrity; not experimental validation of physics or new blind testing.',
    'manuscript': hashed(PAPER / 'manuscript.tex'), 'pdf': hashed(pdf),
    'trace': hashed(trace_path), 'verification_script': hashed(Path(__file__)),
    'independent_verification': hashed(verification_path),
    'metrics': verification['metrics'],
    'protected_files': verification['protected'],
    'freeze_manifests': [verify_freeze(FOLLOW / 'formal_seed7_42_123_300/freeze_manifest.json'), verify_freeze(PILOT / 'pilot_seed7_100epochs/freeze_manifest.json')],
    'trace_hash_records': len(trace_checks), 'unique_trace_files': len(set(trace_checks)),
    'figures': sum(label.startswith('fig:') for label in labels),
    'tables': sum(label.startswith('tab:') for label in labels),
    'uncited_labels': trace['uncited_labels'],
    'prior_trace_unchanged_records': len(old_checks),
    'prior_trace_unchanged_unique_files': len(set(old_checks)),
    'prior_pdfs_unchanged': old_pdfs,
    'pages': pages, 'embedded_font_subsets': len(font_rows),
    'latex_warnings': 0, 'overfull_boxes': 0,
    'underfull_hboxes': log.count('Underfull \\hbox'),
    'underfull_vboxes': log.count('Underfull \\vbox'),
    'page_bound_words_checked': words,
    'xml_control_characters_removed_for_parsing_only': len(raw_bbox) - len(clean_bbox),
    'visual_review': {'contact_sheet': hashed(BUILD / 'page_review/contact.png'),
                      'inspected_full_pages': [5, 8, 10, 11, 18],
                      'observations': 'All-page contact sheet and equation, source table, target figure, summary/config tables and archived pilot page inspected; no clipping or overlap observed. Underfull diagnostics retained.'},
    'reproduction': {'status': 'PASS', 'byte_identical_files': reproduced_files, 'canonical_report_unchanged': True},
    'limitations': ['Target previously viewed; retrospective only.', 'Three-seed SD is not an independent experimental confidence interval.', 'All angle-aware checkpoints selected at 300-epoch cap; convergence unestablished.', 'Internal physical parameters and shapes not independently identified.', 'Author metadata, disclosures, release permissions and preceding-study bibliography remain TODOs.'],
}
with (BUILD / 'final_checks.json').open('x') as handle:
    json.dump(checks, handle, ensure_ascii=False, indent=2)
    handle.write('\n')
print(json.dumps({k: checks[k] for k in ['status', 'pages', 'figures', 'tables', 'trace_hash_records', 'embedded_font_subsets', 'underfull_hboxes', 'underfull_vboxes']}, ensure_ascii=False))
