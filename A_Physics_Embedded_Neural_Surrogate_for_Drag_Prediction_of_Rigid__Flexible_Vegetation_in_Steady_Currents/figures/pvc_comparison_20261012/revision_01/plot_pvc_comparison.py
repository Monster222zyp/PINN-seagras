#!/usr/bin/env python3
"""Compare saved conventional test predictions; create a fresh diagnostic bundle.

Only CSV/JSON predictions and read-only publication references are read. No models,
training, inference, solvers, source edits, smoothing, or unsampled predictions.
Run with --output pointing to a NEW directory. The script copies itself there.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
from PIL import Image

ROOT = Path('/Users/zyp/Documents/GitHub/PINN-seagras')
PAPER = ROOT / 'A_Physics_Embedded_Neural_Surrogate_for_Drag_Prediction_of_Rigid__Flexible_Vegetation_in_Steady_Currents'
SOURCE = ROOT / 'myproject/experiment_results/no_anchor_20261008/regime_comparison_v2'
SOURCES = ('predictions.csv', 'six_group_test_metrics.csv', 'six_group_test_summary.json')
SEEDS = (1, 7, 42, 123, 200)
GEOMETRY = {0: (20, 0), 1: (20, 180), 2: (10, 0), 3: (10, 180)}
OFFSETS = dict(zip(SEEDS, (-0.008, -0.004, 0.0, 0.004, 0.008)))
BLUE, ORANGE, INK = '#2a78d6', '#eb6834', '#222222'
WIDTH, HEIGHT, DPI = 300.0, 178.0, 450
LIMITS = {'U_display_m_s': (0.025, 0.525), 'force_N': (-0.16, 4.4), 'residual_N': (-0.6, 0.6)}
FORMULAS = {
    'per_seed_rmse_N': 'sqrt(mean_i((prediction_i - F_exp_i)^2)); 4 held-out rows per configuration per seed',
    'mean_rmse_N': 'mean_s(per_seed_rmse_N); five seeds, NOT pooled-appearance RMSE',
    'paired_rmse_gain_N': 'RMSE_MATLAB_s - RMSE_Modular_s; positive favors Modular',
    'mean_paired_gain_N': 'mean_s(paired_rmse_gain_N)',
    'gain_sample_sd_N': 'sample SD of the five paired gains, ddof=1; NOT a confidence interval',
    'relative_rmse_gain_pct': '100 * (mean_s(RMSE_MATLAB_s) - mean_s(RMSE_Modular_s)) / mean_s(RMSE_MATLAB_s)',
    'separation_appearance_mean_N': 'mean_(row,seed) abs(Modular_row,seed - MATLAB_row); 20 held-out appearances/configuration',
    'separation_row_balanced_mean_N': 'mean_unique_row(mean_eligible_seed(abs(Modular_row,seed - MATLAB_row))); equal weight for each distinct row; primary separation ranking',
    'separation_of_row_mean_prediction_N': 'mean_unique_row(abs(mean_eligible_seed(Modular_row,seed) - MATLAB_row)); secondary summary, may cancel across seeds',
    'normalized_row_balanced_separation_pct': '100 * separation_row_balanced_mean_N / mean_unique_row(F_exp); scale diagnostic, NOT an accuracy metric',
    'matched_U_comparison': 'Use intersection of existing sampled U values in both configurations; equal weight per U, mean abs separation over eligible predictions at each U. No interpolation.',
    'signed_residual_N': 'prediction - F_exp',
    'display_U': 'true U + seed offset for Modular only; experiment and MATLAB retain true U',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(rows, method):
    y = np.array([r['F_exp'] for r in rows])
    e = np.array([r[method] for r in rows]) - y
    return {'rmse': float(np.sqrt(np.mean(e**2))), 'mae': float(np.mean(abs(e))),
            'r2': float(1 - np.sum(e**2) / np.sum((y-y.mean())**2))}


def analyze(source):
    raw = {n: (source/n).read_bytes() for n in SOURCES}
    records = list(csv.DictReader(io.StringIO(raw['predictions.csv'].decode())))
    rows = []
    for line, r in enumerate(records, 2):
        if r['regime'] != 'normal':
            continue
        require(r['split'] == 'test', 'Non-test normal row')
        q = {k: r[k] for k in ('material', 'regime', 'split')}
        q.update({k: int(r[k]) for k in ('seed', 'row_id', 'geometry')})
        q.update({k: float(r[k]) for k in ('U', 'F_exp', 'matlab', 'modular')})
        q['source_csv_line'] = line
        q['width_mm'], q['orientation_label'] = GEOMETRY[q['geometry']]
        q['configuration'] = f"{q['material']}{q['width_mm']}_label{q['orientation_label']}"
        require(all(np.isfinite(q[k]) for k in ('U','F_exp','matlab','modular')), 'Nonfinite source')
        rows.append(q)
    require(len(records) == 316 and len(rows) == 240, 'Unexpected record counts')
    require({r['seed'] for r in rows} == set(SEEDS), 'Unexpected seeds')
    require(len({(r['seed'],r['row_id']) for r in rows}) == 240, 'Repeated row within a seed')
    by_row = defaultdict(list)
    for r in rows:
        by_row[r['row_id']].append(r)
    require(len(by_row) == 155, 'Unexpected unique rows')
    for group in by_row.values():
        require(all(len({r[k] for r in group}) == 1 for k in ('material','geometry','U','F_exp','matlab')), 'Inconsistent repeated baseline')
    saved = {(int(r['seed']),r['material'],int(r['width_mm']),r['method']):r for r in csv.DictReader(io.StringIO(raw['six_group_test_metrics.csv'].decode()))}
    summary = {(r['material'],r['width_mm'],r['method']):r for r in json.loads(raw['six_group_test_summary.json'])}
    errors, group_metrics = [], []
    def check(a,b):
        errors.append(abs(float(a)-float(b)))
        require(errors[-1] < 1e-12, 'Mismatch with saved group metrics')
    for seed in SEEDS:
        require(sum(r['seed']==seed for r in rows)==48, 'Expected 48 rows/split')
    for material in ('PVC','Rguijiao','guijiao'):
        for width in (20,10):
            group = [r for r in rows if (r['material'],r['width_mm'])==(material,width)]
            method_values = {}
            for method in ('matlab','modular'):
                v = []
                for seed in SEEDS:
                    test = [r for r in group if r['seed']==seed]
                    require(len(test)==8 and all(sum(r['orientation_label']==o for r in test)==4 for o in (0,180)), 'Unbalanced split')
                    m = metrics(test,method)
                    require(int(saved[seed,material,width,method]['n'])==8, 'Wrong saved n')
                    for k in m: check(m[k],saved[seed,material,width,method][k])
                    v.append(m)
                for k in v[0]:
                    check(np.mean([x[k] for x in v]), summary[material,width,method][k]['mean'])
                    check(np.std([x[k] for x in v],ddof=1), summary[material,width,method][k]['sd'])
                method_values[method] = np.array([x['rmse'] for x in v])
            a,b = method_values['matlab'],method_values['modular']
            group_metrics.append({'material':material,'width_mm':width,'matlab_mean_rmse_N':float(a.mean()),'modular_mean_rmse_N':float(b.mean()),
                                  'mean_paired_gain_N':float((a-b).mean()),'relative_gain_pct':float(100*(a.mean()-b.mean())/a.mean()),
                                  'improved_seed_count':int(sum(a>b))})
    configs, per_seed, row_stats = [], [], []
    for material in ('PVC','Rguijiao','guijiao'):
        for geo,(width,label) in GEOMETRY.items():
            q = [r for r in rows if (r['material'],r['geometry'])==(material,geo)]
            config = q[0]['configuration']
            seed_stats=[]
            for seed in SEEDS:
                s = [r for r in q if r['seed']==seed]
                a,b = metrics(s,'matlab')['rmse'],metrics(s,'modular')['rmse']
                seed_stats.append({'configuration':config,'material':material,'width_mm':width,'orientation_label':label,'seed':seed,'n_test_rows':len(s),
                                   'matlab_rmse_N':a,'modular_rmse_N':b,'paired_gain_N':a-b,'relative_gain_pct':100*(a-b)/a,
                                   'absolute_separation_mean_N':float(np.mean([abs(r['modular']-r['matlab']) for r in s])),
                                   'closer_to_experiment_appearances':sum(abs(r['modular']-r['F_exp'])<abs(r['matlab']-r['F_exp']) for r in s)})
            per_seed.extend(seed_stats)
            unique_stats=[]
            for rid in sorted({r['row_id'] for r in q}):
                repeats=sorted(by_row[rid],key=lambda r:r['seed']); r=repeats[0]
                delta=np.array([x['modular']-x['matlab'] for x in repeats])
                unique_stats.append({'configuration':config,'material':material,'width_mm':width,'orientation_label':label,'row_id':rid,
                                     'U_true_m_s':r['U'],'F_exp_N':r['F_exp'],'matlab_N':r['matlab'],
                                     'eligible_seeds':';'.join(str(x['seed']) for x in repeats),'source_csv_lines':';'.join(str(x['source_csv_line']) for x in repeats),
                                     'eligible_count':len(repeats),'mean_modular_N':float(np.mean([x['modular'] for x in repeats])),
                                     'mean_absolute_separation_N':float(np.mean(abs(delta))), 'absolute_separation_of_mean_prediction_N':float(abs(np.mean(delta))),
                                     'mean_signed_separation_N':float(np.mean(delta))})
            require(len({r['U_true_m_s'] for r in unique_stats})==len(unique_stats),'Repeated U across distinct rows')
            row_stats.extend(unique_stats)
            a=np.array([s['matlab_rmse_N'] for s in seed_stats]);b=np.array([s['modular_rmse_N'] for s in seed_stats]);g=a-b
            sep=float(np.mean([r['mean_absolute_separation_N'] for r in unique_stats]));fmean=float(np.mean([r['F_exp_N'] for r in unique_stats]))
            biggest=max(q,key=lambda r:abs(r['modular']-r['matlab']))
            configs.append({'configuration':config,'material':material,'width_mm':width,'orientation_label':label,'seeds':len(SEEDS),'test_appearances':len(q),'unique_rows':len(unique_stats),
                            'matlab_mean_rmse_N':float(a.mean()),'matlab_rmse_sample_sd_N':float(a.std(ddof=1)),
                            'modular_mean_rmse_N':float(b.mean()),'modular_rmse_sample_sd_N':float(b.std(ddof=1)),
                            'mean_paired_gain_N':float(g.mean()),'gain_sample_sd_N':float(g.std(ddof=1)),
                            'relative_gain_pct':float(100*(a.mean()-b.mean())/a.mean()),'improved_seed_count':int(sum(g>0)),
                            'tied_seed_count':int(sum(g==0)),'worse_seed_count':int(sum(g<0)),
                            'separation_row_balanced_mean_N':sep,'separation_appearance_mean_N':float(np.mean([abs(r['modular']-r['matlab']) for r in q])),
                            'separation_of_row_mean_prediction_N':float(np.mean([r['absolute_separation_of_mean_prediction_N'] for r in unique_stats])),
                            'experiment_unique_mean_N':fmean,'experiment_unique_max_N':max(r['F_exp_N'] for r in unique_stats),
                            'normalized_row_balanced_separation_pct':100*sep/fmean,
                            'maximum_separation_N':abs(biggest['modular']-biggest['matlab']),'maximum_separation_seed':biggest['seed'],
                            'maximum_separation_row_id':biggest['row_id'],'maximum_separation_U_m_s':biggest['U'],
                            'closer_to_experiment_appearances':sum(s['closer_to_experiment_appearances'] for s in seed_stats)})
    rankings={}
    for key in ('mean_paired_gain_N','relative_gain_pct','separation_row_balanced_mean_N','separation_appearance_mean_N','normalized_row_balanced_separation_pct'):
        ordered=sorted(configs,key=lambda c:c[key],reverse=True)
        rankings[key]=[{'rank':i,'configuration':c['configuration'],'value':c[key]} for i,c in enumerate(ordered,1)]
        for i,c in enumerate(ordered,1):c['rank_'+key]=i
    comparisons=[]
    for pvc in (c for c in configs if c['material']=='PVC'):
        for gui in (c for c in configs if c['material']=='guijiao' and c['width_mm']==20):
            maps=[{r['U_true_m_s']:r for r in row_stats if r['configuration']==c['configuration']} for c in (pvc,gui)]
            common=sorted(set(maps[0])&set(maps[1]));require(common,'No shared sampled velocities')
            means=[{k:float(np.mean([m[u][k] for u in common])) for k in ('F_exp_N','mean_absolute_separation_N')} for m in maps]
            comparisons.append({'pvc_configuration':pvc['configuration'],'guijiao_configuration':gui['configuration'],
                                'pvc_minus_guijiao_absolute_gain_N':pvc['mean_paired_gain_N']-gui['mean_paired_gain_N'],
                                'pvc_minus_guijiao_relative_gain_percentage_points':pvc['relative_gain_pct']-gui['relative_gain_pct'],
                                'pvc_minus_guijiao_row_balanced_separation_N':pvc['separation_row_balanced_mean_N']-gui['separation_row_balanced_mean_N'],
                                'pvc_to_guijiao_row_balanced_separation_ratio':pvc['separation_row_balanced_mean_N']/gui['separation_row_balanced_mean_N'],
                                'pvc_to_guijiao_unique_mean_force_ratio':pvc['experiment_unique_mean_N']/gui['experiment_unique_mean_N'],
                                'pvc_to_guijiao_normalized_separation_ratio':pvc['normalized_row_balanced_separation_pct']/gui['normalized_row_balanced_separation_pct'],
                                'common_U_count':len(common),'common_U_m_s':';'.join(repr(u) for u in common),
                                'common_U_pvc_mean_force_N':means[0]['F_exp_N'],'common_U_guijiao_mean_force_N':means[1]['F_exp_N'],
                                'common_U_pvc_to_guijiao_force_ratio':means[0]['F_exp_N']/means[1]['F_exp_N'],
                                'common_U_pvc_separation_N':means[0]['mean_absolute_separation_N'],'common_U_guijiao_separation_N':means[1]['mean_absolute_separation_N'],
                                'common_U_pvc_normalized_separation_pct':100*means[0]['mean_absolute_separation_N']/means[0]['F_exp_N'],
                                'common_U_guijiao_normalized_separation_pct':100*means[1]['mean_absolute_separation_N']/means[1]['F_exp_N']})
    overlap=[{'seed_a':a,'seed_b':b,'shared_test_rows':len({r['row_id'] for r in rows if r['seed']==a}&{r['row_id'] for r in rows if r['seed']==b})} for a,b in itertools.combinations(SEEDS,2)]
    checks={'source_rows':len(records),'transfer_rows_excluded':len(records)-len(rows),'normal_appearances':len(rows),'unique_normal_rows':len(by_row),
            'all_seeds':list(SEEDS),'rows_per_seed':48,'rows_per_group_per_seed':8,'rows_per_configuration_per_seed':4,
            'saved_metric_checks':len(errors),'maximum_saved_metric_difference':max(errors),'identical_repeated_baselines':True}
    return raw,rows,configs,per_seed,row_stats,group_metrics,rankings,comparisons,overlap,checks


def plotted_points(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['material']=='PVC':groups[r['row_id']].append(r)
    points=[]
    for rid,repeats in sorted(groups.items()):
        repeats.sort(key=lambda r:r['seed']); ref=repeats[0]
        methods=[('experiment',None,ref['F_exp'],repeats),('matlab',None,ref['matlab'],repeats)]
        methods += [('modular',r['seed'],r['modular'],[r]) for r in repeats]
        for method,seed,value,provenance in methods:
            for quantity in ('force_N','residual_N'):
                if quantity=='residual_N' and method=='experiment':continue
                points.append({'panel':chr(97+ref['geometry']+(4 if quantity=='residual_N' else 0)),
                               'quantity':quantity,'configuration':ref['configuration'],'material':'PVC','width_mm':ref['width_mm'],
                               'geometry':ref['geometry'],'orientation_label':ref['orientation_label'],'method':method,'row_id':rid,
                               'seed':'' if seed is None else seed,'eligible_seeds':';'.join(str(r['seed']) for r in repeats),
                               'eligible_count':len(repeats),'source_csv_lines':';'.join(str(r['source_csv_line']) for r in provenance),
                               'U_true_m_s':ref['U'],'display_offset_m_s':OFFSETS[seed] if seed is not None else 0.0,
                               'U_display_m_s':ref['U']+(OFFSETS[seed] if seed is not None else 0.0),
                               'F_exp_N':ref['F_exp'],'prediction_N':value,'value_N':value if quantity=='force_N' else value-ref['F_exp']})
    return points


def draw(points,configs):
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9,'axes.labelsize':9.5,'axes.titlesize':10,
                         'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9.5,'text.color':INK,'axes.labelcolor':INK,
                         'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#888888','axes.linewidth':0.6,'xtick.major.width':0.6,
                         'ytick.major.width':0.6,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
                         'grid.color':'#dedede','grid.linewidth':0.4,'grid.linestyle':'-','figure.facecolor':'white','axes.facecolor':'white',
                         'savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,'figure.dpi':144,'savefig.bbox':None})
    fig=plt.figure(figsize=(WIDTH/25.4,HEIGHT/25.4))
    def text(x,y,value,**kwargs):return fig.text(x/WIDTH,y/HEIGHT,value,**kwargs)
    text(WIDTH/2,174,'PVC: saved conventional test predictions',ha='center',va='top',fontsize=12)
    text(WIDTH/2,167,'All materials in training · Five overlapping splits · Original orientation labels',ha='center',va='center',fontsize=10)
    styles={'experiment':dict(marker='x',color='#000000',markersize=4.8,markeredgewidth=0.9),
            'matlab':dict(marker='o',color=BLUE,markerfacecolor='white',markersize=4.5,markeredgewidth=0.95),
            'modular':dict(marker='s',color=ORANGE,markeredgecolor='white',markersize=3.9,markeredgewidth=0.45)}
    handles=[Line2D([],[],linestyle='none',**styles[m],label=l) for m,l in [('experiment','Experiment (distinct rows)'),('matlab','MATLAB (distinct rows)'),('modular','Modular RBF (all held-out appearances)')]]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.52,159/HEIGHT),ncol=3,frameon=False,columnspacing=2.2)
    axes_checks=[];first={}
    for col,(width,label) in GEOMETRY.items():
        c=next(c for c in configs if (c['material'],c['width_mm'],c['orientation_label'])==('PVC',width,label))
        left=19+70*col
        text(left,151,f"({chr(97+col)}) PVC {width} mm · label {label}",ha='left',va='center',fontsize=10.5)
        text(left,145,f"RMSE gain {c['mean_paired_gain_N']:+.4f} N ({c['relative_gain_pct']:+.1f}%)",ha='left',va='center',fontsize=9)
        for row,quantity in enumerate(('force_N','residual_N')):
            bottom,height=(94,44) if row==0 else (41,42)
            ax=fig.add_axes((left/WIDTH,bottom/HEIGHT,63/WIDTH,height/HEIGHT))
            if col:ax.sharex(first[quantity]);ax.sharey(first[quantity])
            else:first[quantity]=ax
            subset=[p for p in points if p['geometry']==col and p['quantity']==quantity]
            for method in ('matlab','modular','experiment'):
                part=[p for p in subset if p['method']==method]
                if part:ax.plot([p['U_display_m_s'] for p in part],[p['value_N'] for p in part],linestyle='none',**styles[method],zorder=4 if method=='experiment' else 3)
            ax.set(xlim=LIMITS['U_display_m_s'],ylim=LIMITS[quantity],xticks=(.1,.2,.3,.4,.5))
            ax.set_yticks((0,1,2,3,4) if row==0 else (-.6,-.3,0,.3,.6))
            ax.tick_params(labelleft=col==0);ax.grid(axis='y')
            if row:
                ax.axhline(0,color=INK,linewidth=.9,zorder=1)
                ax.set_title(f"({chr(101+col)}) Signed residual",loc='left',pad=7,fontsize=10)
            else:
                ax.text(.025,.96,f"20 appearances / {c['unique_rows']} rows",transform=ax.transAxes,va='top',fontsize=8.5)
            if col==0:ax.set_ylabel('Drag force (N)' if row==0 else 'Prediction − experiment (N)',labelpad=6)
            for p in subset:
                require(LIMITS['U_display_m_s'][0]<p['U_display_m_s']<LIMITS['U_display_m_s'][1],'Clipped U')
                require(LIMITS[quantity][0]<p['value_N']<LIMITS[quantity][1],'Clipped value')
            axes_checks.append({'panel':chr(97+col+4*row),'quantity':quantity,'xlim':list(ax.get_xlim()),'ylim':list(ax.get_ylim()),'marks':len(subset),
                                'value_min':min(p['value_N'] for p in subset),'value_max':max(p['value_N'] for p in subset),'all_marks_contained':True})
    text(155,30,r'Current velocity, $U$ (m s$^{-1}$)',ha='center',va='center',fontsize=10)
    notes=[(22,'Each column: 4 held-out rows per split × 5 seeds (1, 7, 42, 123, 200); experiment and MATLAB drawn once per distinct row.'),
           (16,'Gains use five per-configuration RMSEs; % = 100 × (mean MATLAB RMSE − mean Modular RMSE) / mean MATLAB RMSE; positive favors Modular.'),
           (10,'Modular U offsets by seed: −0.008, −0.004, 0, +0.004, +0.008 m/s (display only). No lines, smoothing, or unsampled predictions.'),
           (4,'PVC: 80 test appearances of 51 distinct rows. Overlapping splits are not independent experiments; separation alone does not imply greater accuracy.')]
    for y,s in notes:text(WIDTH/2,y,s,ha='center',va='center',fontsize=8.5)
    fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.bbox
    boxes=[]
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text():
            b=t.get_window_extent(renderer)
            require(t.get_fontsize()>=8.5,'Small font')
            require(b.x0>=bounds.x0-.5 and b.y0>=bounds.y0-.5 and b.x1<=bounds.x1+.5 and b.y1<=bounds.y1+.5,'Text outside canvas: '+t.get_text())
            boxes.append({'text':t.get_text(),'font_pt':t.get_fontsize(),'bbox_px':list(map(float,b.extents))})
    collisions=[]
    for a,b in itertools.combinations(boxes,2):
        x0,y0,x1,y1=a['bbox_px'];u0,v0,u1,v1=b['bbox_px']
        if min(x1,u1)-max(x0,u0)>1 and min(y1,v1)-max(y0,v0)>1:collisions.append([a['text'],b['text']])
    require(not collisions,f'Text collisions: {collisions}')
    return fig,{'minimum_font_pt':min(b['font_pt'] for b in boxes),'text_inside_canvas':True,'text_overlap_count':len(collisions),'axes':axes_checks,'text_boxes':boxes}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--palette-validator',type=Path,required=True)
    parser.add_argument('--node',type=Path,required=True)
    args=parser.parse_args();source=args.source.resolve();output=args.output.absolute()
    if output.exists() or output.is_symlink():parser.error(f'Refusing existing output directory: {output}')
    refs=[PAPER/'PUBLICATION_REVIEW_CRITERIA.md',PAPER/'scripts/plot_method_differences.py']
    refs+=sorted(p for p in (PAPER/'figures/method_differences_20261012/revision_01').iterdir() if p.is_file())
    ref_hashes={str(p):sha(p.read_bytes()) for p in refs}
    raw,rows,configs,per_seed,row_stats,groups,rankings,comparisons,overlap,checks=analyze(source)
    points=plotted_points(rows)
    require(sum(p['method']=='modular' and p['quantity']=='force_N' for p in points)==80,'Missing Modular appearance')
    require(sum(p['method']=='experiment' for p in points)==51,'Baseline deduplication failure')
    validator=args.palette_validator.read_bytes()
    call='\nconst result=validate(["#2a78d6","#eb6834"],{mode:"light",surface:"#ffffff",pairs:"all"}); console.log(JSON.stringify(result)); if(!result.ok) process.exit(1);\n'
    result=subprocess.run([str(args.node),'--input-type=module'],input=validator.decode()+call,text=True,capture_output=True,check=True)
    palette={'colors':[BLUE,ORANGE],'surface':'#ffffff','secondary_encoding':'black experiment crosses, open MATLAB circles, filled Modular squares',
             'validation':json.loads(result.stdout),'validator_path':str(args.palette_validator),'validator_sha256':sha(validator)}
    fig,layout=draw(points,configs)
    output.mkdir(parents=True,exist_ok=False)
    script=output/'plot_pvc_comparison.py'
    with script.open('xb') as f:f.write(Path(__file__).read_bytes())
    write_csv(output/'configuration_metrics.csv',configs)
    write_csv(output/'configuration_per_seed.csv',per_seed)
    write_csv(output/'row_separation.csv',row_stats)
    write_csv(output/'six_group_verification.csv',groups)
    write_csv(output/'pvc_vs_guijiao20.csv',comparisons)
    write_csv(output/'plotted_points.csv',points)
    analysis={'scope':'Conventional tests with all materials in training; saved Modular RBF predictions; transfer excluded.',
              'orientation_labels':'Original labels 0/180 from geometry; no physical common-angle interpretation.',
              'seeds':list(SEEDS),'configurations':configs,'rankings':rankings,'pvc_vs_guijiao20':comparisons,'verified_six_groups':groups,
              'pairwise_test_overlap':overlap,'formulas':FORMULAS,
              'limitations':['Only existing held-out predictions; no dense curves or unsampled predictions.',
                             'Each configuration has 20 test appearances from overlapping splits, not 20 independent observations.',
                             'Row-balanced separation averages abs differences over eligible seeds per distinct row, then equally over rows. Baseline is deduplicated by row_id.',
                             'Appearance-weighted separation is also reported and labeled; it weights frequently held-out rows more heavily.',
                             'Force-normalized separation and matched-velocity comparisons are descriptive scale checks, not causal attribution or accuracy measures.',
                             'Partition SD is descriptive; no significance claims or confidence intervals.',
                             'PVC detail chosen to examine the user impression after test inspection; all 12 configurations retained in numeric companions.']}
    write_json(output/'configuration_metrics.json',analysis)
    write_json(output/'palette_validation.json',palette)
    write_json(output/'layout_checks.json',layout)
    name='pvc_force_residual'
    for ext in ('pdf','png'):
        with (output/f'{name}.{ext}').open('xb') as f:
            metadata={'Title':'PVC conventional test diagnostic','Creator':'plot_pvc_comparison.py'}
            if ext=='pdf':metadata.update(CreationDate=None,ModDate=None)
            fig.savefig(f,format=ext,dpi=DPI,bbox_inches=None,metadata=metadata)
    plt.close(fig)
    with Image.open(output/f'{name}.png') as image:
        dimensions={'physical_width_mm':WIDTH,'physical_height_mm':HEIGHT,'png_pixels':list(image.size),'png_dpi':list(image.info['dpi'])}
        preview=image.copy();preview.thumbnail((2000,1400),Image.Resampling.LANCZOS)
        with (output/f'{name}_preview.png').open('xb') as f:preview.save(f,format='PNG')
    render_cmd=[shutil.which('pdftoppm'),'-singlefile','-scale-to','2000','-png',str(output/f'{name}.pdf'),str(output/f'{name}_pdf_render')]
    require(render_cmd[0] is not None,'pdftoppm missing')
    subprocess.run(render_cmd,check=True,capture_output=True)
    fonts=subprocess.run([shutil.which('pdffonts'),str(output/f'{name}.pdf')],check=True,capture_output=True,text=True).stdout
    caption=('PVC diagnostic, conventional evaluation with all materials in training. Columns retain original labels: PVC20 label0, PVC20 label180, PVC10 label0, PVC10 label180. '
             'Upper panels show drag force; lower panels show prediction minus experiment with a zero reference. Force axes are common across columns, as are residual axes. '
             'Black crosses are experiment, blue open circles MATLAB, orange squares Modular RBF. All 80 eligible Modular test appearances are shown; 51 distinct experimental and MATLAB rows are drawn once each. '
             'Seeds 1,7,42,123,200 have display-only velocity offsets -0.008,-0.004,0,0.004,0.008 m/s. True velocities, row IDs, seeds and source lines are saved in plotted_points.csv. '
             'Each configuration contributes four held-out observations per seed; subtitle gains are computed from five configuration-specific RMSEs, with the ratio of means for percent gain. '
             'Positive gain favors Modular. The overlapping splits are not independent experiments. All twelve configurations, including unfavorable results, are retained in the metric companions. '
             'No transfer data, smoothing, connecting lines, or predictions at unsampled inputs are used. Standalone 300-mm diagnostic; not inserted into the manuscript.')
    write_json(output/'caption.json',{'pvc_force_residual':caption})
    for n,data in raw.items():require((source/n).read_bytes()==data,'Source changed')
    for p,digest in ref_hashes.items():require(sha(Path(p).read_bytes())==digest,'Read-only reference changed')
    checks.update(source_bytes_unchanged=True,read_only_reference_hashes_unchanged=True,pvc_unique_rows=51,pvc_appearances=80,
                  force_marks=sum(p['quantity']=='force_N' for p in points),residual_marks=sum(p['quantity']=='residual_N' for p in points))
    write_json(output/'numerical_checks.json',checks)
    metadata={'source_directory':str(source),'source_sha256':{n:sha(b) for n,b in raw.items()},'read_only_reference_sha256':ref_hashes,
              'script_path':str(script),'script_sha256':sha(script.read_bytes()),
              'reproduce_command':shlex.join([sys.executable,str(script),'--source',str(source),'--output',str(output.parent/'revision_02'),'--palette-validator',str(args.palette_validator),'--node',str(args.node)]),
              'overwrite_policy':'Reject existing output directory, even if empty; choose a fresh revision.',
              'runtime':{'python':platform.python_version(),'numpy':np.__version__,'matplotlib':matplotlib.__version__},
              'font':{'family':'STIXGeneral','path':font_manager.findfont('STIXGeneral'),'minimum_pt':layout['minimum_font_pt'],'pdf_fonttype':42},
              'pdffonts_output':fonts,'dimensions':dimensions,'display':{'seed_offsets_m_s':OFFSETS,'axis_limits':LIMITS,'line_connections':False},
              'geometry_mapping':{str(k):{'width_mm':v[0],'orientation_label':v[1]} for k,v in GEOMETRY.items()},
              'geometry_mapping_provenance':'Unchanged mapping read from reviewed plot_method_differences.py; labels are not reinterpreted angles.',
              'pdf_render_command':shlex.join(render_cmd),'formulas':FORMULAS,'scope':analysis['scope'],
              'protected_assets_unchanged':True,'not_performed':['training','inference','model loading','MATLAB','source edits','angle changes','manuscript edits','production plot edits']}
    write_json(output/'figure_metadata.json',metadata)
    write_json(output/'asset_sha256.json',{'algorithm':'sha256','excludes':['asset_sha256.json'],'assets':{p.name:sha(p.read_bytes()) for p in sorted(output.iterdir()) if p.is_file()}})
    print(json.dumps({'output':str(output),'numerical_checks':checks,'dimensions':dimensions,'minimum_font_pt':layout['minimum_font_pt'],'rankings':rankings},indent=2))


if __name__=='__main__':main()
