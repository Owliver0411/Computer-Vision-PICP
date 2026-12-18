"""Independent 3D sensitivity study for Computer-Vision-PICP (leon branch).
Place in repository root. No changes to existing algorithms.
"""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from experiment_3d import build_case, run_trial, evaluate_3d
from main import run_picp, compute_svd_transformation
from three_d_data import load_ply_xyz, normalize_cloud

BASE = dict(points=350, noise=0.005, outliers=0.1, overlap=1.0,
            rotation=(12., -9., 15.), translation_scale=1.)
SWEEPS = {
    'noise': [0., .005, .01, .02, .05],
    'rotation': [0., 5., 15., 30., 45., 60., 90.],
    'translation_scale': [0., .5, 1., 1.5, 2.],
    'outliers': [0., .1, .2, .3, .5],
    'overlap': [1., .9, .75, .6, .5],
    'points': [350, 600, 1000, 2000],
    'lambda': [1.05, 1.1, 1.2, 1.4, 1.6, 2.],
    'initial_variance_scale': [.025, .05, .1, .2, .4],
}
METRICS = ['direct_inlier_rmse', 'nn_all_rmse', 'nn_inlier_rmse',
           'rotation_error_deg', 'translation_error', 'runtime_s',
           'effective_samples', 'picp_weighted_rms', 'iterations']
LABELS = {'noise':'Gaussian noise standard deviation', 'rotation':'Z-axis rotation (degrees)',
          'translation_scale':'Translation multiplier', 'outliers':'Outlier fraction',
          'overlap':'Retained source fraction', 'points':'Number of target points',
          'lambda':'Annealing coefficient', 'initial_variance_scale':'Initial variance scale'}
SWEEP_DESCRIPTIONS = {
    'noise': 'Adds independent Gaussian noise to source coordinates; values are standard deviations in normalized object units.',
    'rotation': 'Changes the source rotation about Z only; the listed values are degrees.',
    'translation_scale': 'Multiplies the fixed translation vector; 0 removes translation and 1 is the baseline.',
    'outliers': 'Changes the fraction of source points displaced as outliers.',
    'overlap': 'Changes the fraction of the source surface retained; lower values remove more high-Z points.',
    'points': 'Changes how many points are sampled from the same object surface.',
    'lambda': 'Changes PICP\'s annealing coefficient while keeping its initial variance scale fixed.',
    'initial_variance_scale': 'Changes PICP\'s initial variance scale while keeping its annealing coefficient fixed.',
}
METRIC_LABELS = {
    'direct_inlier_rmse': 'Direct-inlier RMSE (normalized object units)',
    'nn_all_rmse': 'All-point nearest-neighbour RMSE (normalized object units)',
    'nn_inlier_rmse': 'Inlier nearest-neighbour RMSE (normalized object units)',
    'rotation_error_deg': 'Rotation error (degrees)',
    'translation_error': 'Translation error (normalized object units)',
    'runtime_s': 'Runtime (seconds)',
    'effective_samples': 'Effective sample size',
    'picp_weighted_rms': 'PICP weighted RMS (normalized object units)',
    'iterations': 'Iterations',
    'success_rate': 'Pose success rate (%)',
}


def audit():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 3))
    r = Rotation.from_euler('xyz', [12,-9,15], degrees=True).as_matrix()
    t = np.array([.18,-.1,.08])
    y = x @ r.T + t
    w = rng.uniform(.1, 1, len(x)); w /= w.sum()
    rr, tt = compute_svd_transformation(x, y, w)
    np.testing.assert_allclose(rr, r, atol=1e-10)
    np.testing.assert_allclose(tt, t, atol=1e-10)
    np.testing.assert_allclose(rr.T @ rr, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(rr), 1.)
    # Close pose: ICP-family algorithms are local methods.
    y = x @ Rotation.from_euler('z', 1, degrees=True).as_matrix().T + .002
    a, common, weighted, p = run_picp(x, y, max_iterations=60)
    assert np.isfinite(a).all() and np.isfinite(p).all()
    assert (p >= 0).all() and np.isclose(p.sum(), 1.)
    assert np.sqrt(np.mean(np.sum((a-y)**2,axis=1))) < 1e-5
    assert len(common) == len(weighted) > 0
    print('Audit passed: weighted SVD, proper rotation, probability normalization, clean local registration.')


def make_case(points, seed, cfg):
    case = build_case(points, seed, outlier_rate=cfg['outliers'], overlap=cfg['overlap'],
                      noise_std=cfg['noise'], rot_xyz_deg=cfg['rotation'])
    # Shift the already generated source; preserve exactly the same noise/outliers.
    delta = (cfg['translation_scale']-1.) * np.array([.18,-.10,.08])
    case['source'] = case['source'] + delta
    case['true_translation'] = case['true_translation'] - case['true_rotation'] @ delta
    return case


def single_picp(case, iterations, lam, scale):
    start = perf_counter()
    aligned, history, weighted, weights = run_picp(case['source'], case['target'],
        max_iterations=iterations, lambda_anneal=lam, initial_variance_scale=scale)
    duration = perf_counter()-start
    row = evaluate_3d(case, aligned, weights)
    row.update(method='PICP', runtime_s=duration, iterations=len(history),
               picp_weighted_rms=weighted[-1],
               pose_success=int(row['rotation_error_deg']<5 and row['translation_error']<.05))
    return [row]


def plots_and_summary(df, folder, sweep):
    g = df.groupby(['value','method'], sort=True)
    summary = g[METRICS].agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary['success_rate'] = g.pose_success.mean()
    summary['trials'] = g.size()
    summary = summary.reset_index()
    summary.to_csv(folder/'summary.csv',index=False)
    for metric in METRICS + ['success_rate']:
        fig, ax = plt.subplots(figsize=(8,5))
        plotted = False
        for method, data in summary.groupby('method'):
            data = data.sort_values('value')
            if metric == 'success_rate':
                ax.plot(data.value,100*data.success_rate,marker='o',label=method)
                ax.set_ylim(0,105); plotted=True
            else:
                y = data[metric+'_mean']
                if y.isna().all(): continue
                ax.errorbar(data.value,y,yerr=data[metric+'_std'].fillna(0),marker='o',capsize=3,label=method)
                plotted=True
        if plotted:
            ax.set(xlabel=LABELS[sweep],
                   ylabel=METRIC_LABELS[metric],
                   title=f'{LABELS[sweep]} sensitivity: {METRIC_LABELS[metric]}\nTest: {SWEEP_DESCRIPTIONS[sweep]}')
            ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
            fig.savefig(folder/f'{metric}.png',dpi=180)
        plt.close(fig)
    rmse_table=summary.pivot(index='value',columns='method',values='direct_inlier_rmse_mean')
    rmse_table.index.name=LABELS[sweep]
    print(f'\n{sweep} test: {SWEEP_DESCRIPTIONS[sweep]}',flush=True)
    print('Mean direct-inlier RMSE (normalized object units), by setting and method:',flush=True)
    print(rmse_table.to_string(float_format=lambda value: f'{value:.6f}'),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sweep', choices=['all', *SWEEPS], default='all')
    p.add_argument('--trials',type=int,default=10)
    p.add_argument('--iterations',type=int,default=35)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--dataset',default='bun_zipper.ply',help='PLY filename within data/3d')
    p.add_argument('--output',default='results/extended_study')
    p.add_argument('--pilot',action='store_true',help='One trial and two levels per sweep, separate output')
    p.add_argument('--audit-only',action='store_true')
    args=p.parse_args()
    audit()
    if args.audit_only: return
    if args.trials < 2 and not args.pilot: p.error('Use at least two trials for standard deviations')
    if args.iterations < 1: p.error('iterations must be positive')
    if Path(args.dataset).name != args.dataset: p.error('dataset must be a filename')
    cloud=normalize_cloud(load_ply_xyz(ROOT/'data'/'3d'/args.dataset))
    output=(ROOT/args.output).resolve()
    if ROOT not in output.parents: p.error('output must be inside the repository')
    if args.pilot: output=output/'pilot'
    sweeps=list(SWEEPS) if args.sweep=='all' else [args.sweep]
    for sweep in sweeps:
        values=SWEEPS[sweep]
        if args.pilot: values=[values[0],values[-1]]
        folder=output/Path(args.dataset).stem/sweep
        if folder.exists(): raise FileExistsError(f'{folder} already exists; choose a different --output to avoid overwriting')
        folder.mkdir(parents=True)
        config=dict(vars(args), sweep=sweep, sweep_description=SWEEP_DESCRIPTIONS[sweep],
                    values=values, baseline=BASE,
                    actual_trials=1 if args.pilot else args.trials,
                    fixed_lambda=1.4,fixed_initial_variance_scale=.20,
                    pose_success='rotation < 5 deg AND translation < 0.05 normalized units',
                    normalization='longest bbox side = 1; centered',
                    notes='Same sampled geometry and paired corruption seeds across conditions; not independent real scans. Rotation sweep is about Z only; translation sweep scales original vector. Hyperparameter sweeps exploratory.')
        (folder/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
        rows=[]
        for value in values:
            cfg=BASE.copy()
            if sweep=='rotation': cfg['rotation']=(0.,0.,float(value))
            elif sweep not in ('lambda','initial_variance_scale'): cfg[sweep]=value
            n=int(cfg['points'])
            if n>len(cloud): raise ValueError(f'Cloud has only {len(cloud)} points')
            # Nested subsets for the point-count sweep; same sampling for other levels.
            indices=np.random.default_rng(args.seed).permutation(len(cloud))[:n]
            points=cloud[indices]
            for trial in range(1 if args.pilot else args.trials):
                seed=args.seed+trial
                case=make_case(points,seed,cfg)
                if sweep in ('lambda','initial_variance_scale'):
                    result=single_picp(case,args.iterations,value if sweep=='lambda' else 1.4,
                                       value if sweep=='initial_variance_scale' else .2)
                else:
                    result,_,_=run_trial(case,iterations=args.iterations)
                for row in result:
                    rows.append(dict(sweep=sweep,value=value,trial=trial,seed=seed,**row))
            pd.DataFrame(rows).to_csv(folder/'trials.csv',index=False)
            print(f'{sweep}: {value} complete',flush=True)
        plots_and_summary(pd.DataFrame(rows),folder,sweep)
        print('Saved:',folder,flush=True)

if __name__=='__main__': main()
