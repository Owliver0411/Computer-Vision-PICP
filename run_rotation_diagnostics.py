"""Controlled rotation-failure diagnosis for Computer-Vision-PICP.
Place in repository root, next to run_extended_study.py and run_adaptive_ess.py.
No edits to the repository algorithms; ground truth is diagnostic only.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation
from run_extended_study import ROOT, BASE, make_case, evaluate_3d, load_ply_xyz, normalize_cloud
from main import run_picp, compute_svd_transformation
import matplotlib.pyplot as plt

DATASETS = ('bun_zipper.ply', 'dragon_vrip.ply')
PARAMS = {'slow': (1.1, .05), 'original': (1.4, .20)}
TOL = 1e-5
GROUP_DESCRIPTIONS = {
    'reproduction': 'Repeat the fixed-sample 60-degree Z-rotation cases for the slow and original PICP settings.',
    'angle': 'Vary the Z-axis rotation angle for both PICP settings.',
    'isolation': 'With a 60-degree Z rotation, test translation, noise, and outliers separately and together.',
    'convergence': 'Compare iteration limits and the usual weighted-RMS stopping rule for both PICP settings.',
    'axis': 'Compare 60-degree rotations about the X, Y, and Z axes.',
    'density': 'Vary the number of sampled points in the cloud.',
    'variance': 'Vary PICP initial variance scale, keeping the slow annealing coefficient.',
    'lambda': 'Vary PICP annealing coefficient, keeping the slow initial variance scale.',
}


def describe_condition(c):
    method = 'slow PICP' if c['method'] == 'slow' else 'original PICP'
    if c['group'] == 'reproduction':
        return f'fixed sample; {method}; 60-degree Z rotation'
    if c['group'] == 'angle':
        return f'{method}; {c["angle_deg"]:g}-degree Z rotation'
    if c['group'] == 'isolation':
        return (f'{method}; 60-degree Z rotation; translation scale={c["translation_scale"]:g}, '
                f'noise SD={c["noise"]:g}, outliers={c["outliers"]:.0%}')
    if c['group'] == 'convergence':
        stop = 'weighted-RMS stopping on' if c['rms_stopping'] else 'weighted-RMS stopping off'
        return f'{method}; iteration cap={c["budget"]}; {stop}'
    if c['group'] == 'axis':
        return f'60-degree rotation about {c["axis"].upper()} axis'
    if c['group'] == 'density':
        return f'{c["points"]} sampled points'
    if c['group'] == 'variance':
        return f'initial variance scale={c["initial_variance_scale"]:g}; lambda=1.1'
    if c['group'] == 'lambda':
        return f'lambda={c["lambda_anneal"]:g}; initial variance scale=0.05'
    return c['condition']


def conditions():
    out = []
    def add(group, label, *, axis='z', angle=60., points=350, noise=.005,
            outliers=.1, translation_scale=1., method='slow', lam=None,
            scale=None, budget=200, stop=True, sampling='resample'):
        l, s = PARAMS[method]
        out.append(dict(group=group, condition=label, axis=axis, angle_deg=float(angle),
            points=points, noise=noise, outliers=outliers, translation_scale=translation_scale,
            method=method, lambda_anneal=l if lam is None else lam,
            initial_variance_scale=s if scale is None else scale, budget=budget,
            rms_stopping=stop, sampling=sampling))
    # Exact sampling convention from run_adaptive_ess.py, seed 242 by default.
    for method in PARAMS:
        add('reproduction', 'z60_'+method, method=method, sampling='fixed')
    # All other sweeps use paired, independently resampled clouds across trials.
    for method in PARAMS:
        for angle in (0, 30, 35, 40, 45, 50, 55, 60, 75, 90):
            add('angle', f'{method}_{angle}', angle=angle, method=method)
        for label, t, n, o in [('clean',0,0,0), ('translation_only',1,0,0),
                              ('noise_only',0,.005,0), ('outliers_only',0,0,.1),
                              ('all_corruptions',1,.005,.1)]:
            add('isolation', f'{method}_{label}', translation_scale=t, noise=n,
                outliers=o, method=method)
        for b in (35,50,100,200):
            add('convergence', f'{method}_budget_{b}', budget=b, method=method)
        add('convergence', f'{method}_no_rms_stop', method=method, stop=False)
    for axis in 'xyz':
        add('axis', axis, axis=axis)
    for n in (350,600,1000,2000):
        add('density', str(n), points=n)
    for s in (.025,.05,.1,.2,.4,.8,1.):
        add('variance', str(s), scale=s)
    for l in (1.01,1.05,1.1,1.2,1.4):
        add('lambda', str(l), lam=l)
    return out


def create_case(cloud, c, seed, trial):
    # Reproduction uses exactly the fixed sample and corruption seeds of the
    # adaptive study. Other sweeps use independent samples, paired across conditions.
    n = c['points']
    if n > len(cloud):
        raise ValueError(f'Cannot sample {n} points from {len(cloud)} vertices')
    if c['sampling'] == 'fixed':
        idx = np.random.default_rng(seed).choice(len(cloud), n, replace=False)
    else:
        # A fixed max-size draw gives nested point subsets in the density sweep.
        idx = np.random.default_rng(np.random.SeedSequence([seed,trial,839])).choice(
            len(cloud), min(2000,len(cloud)), replace=False)[:n]
    angles = tuple(c['angle_deg'] if ax == c['axis'] else 0. for ax in 'xyz')
    cfg = dict(BASE, points=n, rotation=angles, noise=c['noise'],
               outliers=c['outliers'], translation_scale=c['translation_scale'], overlap=1.)
    return make_case(cloud[idx], seed+trial, cfg)


def instrument(case, c):
    """Same update order as the existing parity-checked tracked_picp.
    Only instrumentation added. The no-RMS-stop condition explicitly disables
    the ordinary RMS convergence test, leaving the budget as the stop rule.
    """
    source = np.asarray(case['source'], dtype=float)
    target = np.asarray(case['target'], dtype=float)
    truth = np.asarray(case['true_correspondence'])
    inliers = ~np.asarray(case['outlier_mask'], dtype=bool)
    n, dim = source.shape
    if not inliers.any(): raise ValueError('No inliers')
    tree = KDTree(target)
    aligned = source.copy()
    r, t = np.eye(dim), np.zeros(dim)
    variance = max(float(np.sum(np.ptp(target, axis=0)**2))*c['initial_variance_scale'], np.finfo(float).eps)
    weights = np.full(n,1./n)
    trace = []
    reason = 'budget'

    def record(k, idx_pre=None, weighted=np.nan, em=np.nan, dr=np.nan, dt=np.nan):
        d, idx = tree.query(aligned)
        correct = np.linalg.norm(target[idx]-truth,axis=1) < 1e-10
        rotation_error = float(np.rad2deg(Rotation.from_matrix(r @ case['true_rotation'].T).magnitude()))
        translation_error = float(np.linalg.norm(t-case['true_translation']))
        direct = float(np.sqrt(np.mean(np.sum((aligned[inliers]-truth[inliers])**2,axis=1))))
        if idx_pre is None:
            before = np.nan; mass = np.nan
        else:
            pre_correct = (np.linalg.norm(target[idx_pre]-truth,axis=1)<1e-10) & inliers
            before = float(pre_correct.sum()/inliers.sum())
            mass = float(weights[pre_correct].sum())
        ess = float(1/np.sum(weights**2))
        trace.append(dict(iteration=k, variance=variance, em_variance=em, ess=ess,
            relative_ess=ess/n, weighted_rms=weighted, nn_rmse=float(np.sqrt(np.mean(d*d))),
            median_nn=float(np.median(d)), direct_inlier_rmse=direct,
            rotation_error_deg=rotation_error, translation_error=translation_error,
            correct_nn_fraction=float(correct[inliers].mean()),
            pre_update_correct_fraction=before, weighted_correct_mass=mass,
            rotation_step_deg=dr, translation_step=dt,
            pose_success=int(rotation_error<5 and translation_error<.05)))

    record(0)
    for k in range(1,c['budget']+1):
        _, idx = tree.query(aligned)
        matched = target[idx]
        old_r, old_t = r, t
        r,t = compute_svd_transformation(source, matched, weights)
        aligned = source @ r.T + t
        sq = np.sum((aligned-matched)**2,axis=1)
        em = float(np.sum(weights*sq)/dim)
        cooled = variance/c['lambda_anneal']
        variance = cooled if cooled>em else max(em,1e-4)
        logw = -sq/(2*variance)
        weights = np.exp(logw-logw.max()); weights /= weights.sum()
        weighted = float(np.sqrt(np.sum(weights*sq)))
        dr = float(np.rad2deg(Rotation.from_matrix(r @ old_r.T).magnitude()))
        dt = float(np.linalg.norm(t-old_t))
        record(k,idx,weighted,em,dr,dt)
        if c['rms_stopping'] and k>1 and abs(trace[-2]['weighted_rms']-weighted)<TOL:
            reason = 'weighted_rms_convergence'; break
    return aligned,weights,trace,reason


def parity(case,c):
    a,h,w,p=run_picp(case['source'],case['target'],max_iterations=c['budget'],
        lambda_anneal=c['lambda_anneal'],initial_variance_scale=c['initial_variance_scale'])
    aa,pp,tr,_=instrument(case,c)
    np.testing.assert_allclose(aa,a,atol=1e-9,rtol=1e-8)
    np.testing.assert_allclose(pp,p,atol=1e-9,rtol=1e-8)
    np.testing.assert_allclose([r['nn_rmse'] for r in tr[1:]],h,atol=1e-9,rtol=1e-8)
    np.testing.assert_allclose([r['weighted_rms'] for r in tr[1:]],w,atol=1e-9,rtol=1e-8)
    assert len(tr)-1==len(h)


def oracle_check(case):
    # Diagnostic control ONLY: known inlier correspondences are not available
    # to PICP. Confirms the generated pose and metric are internally consistent.
    mask=~np.asarray(case['outlier_mask'],dtype=bool)
    x=case['source']; y=case['true_correspondence']
    r,t=compute_svd_transformation(x[mask],y[mask],np.full(mask.sum(),1/mask.sum()))
    return evaluate_3d(case,x @ r.T+t,None)


def plot_trace(trace,path,title):
    df=pd.DataFrame(trace)
    fig,axes=plt.subplots(3,2,figsize=(11,9),sharex=True)
    for ax,key in zip(axes.flat,('rotation_error_deg','translation_error','correct_nn_fraction',
                                'relative_ess','variance','direct_inlier_rmse')):
        ax.plot(df.iteration,df[key]); ax.set_ylabel(key); ax.grid(alpha=.25)
        if key=='variance': ax.set_yscale('log')
        if key=='rotation_error_deg': ax.axhline(5,ls='--',color='gray')
        if key=='translation_error': ax.axhline(.05,ls='--',color='gray')
    for ax in axes[-1]: ax.set_xlabel('Iteration')
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path,dpi=130); plt.close(fig)


def plot_cloud(case,aligned,path,title):
    fig=plt.figure(figsize=(12,5))
    for i,(name,src) in enumerate([('Initial source',case['source']),('Final aligned source',aligned)],1):
        ax=fig.add_subplot(1,2,i,projection='3d'); y=case['target']
        ax.scatter(*y.T,s=4,alpha=.55,label='Target')
        ax.scatter(*src.T,s=4,alpha=.55,label='Source')
        ax.set_title(name); ax.legend(fontsize=8); ax.set_box_aspect((1,1,1))
        lim=np.vstack([case['source'],aligned,y]); center=(lim.max(0)+lim.min(0))/2; half=np.ptp(lim,axis=0).max()/2
        for setter,m in zip((ax.set_xlim,ax.set_ylim,ax.set_zlim),center): setter(m-half,m+half)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path,dpi=130); plt.close(fig)


def summarize(df,folder):
    keys=['dataset','group','condition','axis','angle_deg','points','noise','outliers','translation_scale',
          'method','lambda_anneal','initial_variance_scale','budget','rms_stopping','sampling']
    metrics=['rotation_error_deg','translation_error','direct_inlier_rmse','nn_all_rmse','effective_samples',
             'initial_correct_nn_fraction','final_correct_nn_fraction','final_weighted_correct_mass',
             'initial_variance','final_variance','final_weighted_rms','iterations','min_rotation_error_deg',
             'oracle_rotation_error_deg','oracle_translation_error','runtime_diagnostic_s']
    # Use fresh single-Series groupbys, avoiding the selected-GroupBy
    # list-aggregation path that fails on some pandas versions.
    def grouped(column):
        return df.groupby(keys,sort=False,dropna=False)[column]
    columns={}
    for metric in metrics:
        columns[metric+'_mean']=grouped(metric).mean()
        columns[metric+'_std']=grouped(metric).std(ddof=1)
    for column,source in [('success_rate','pose_success'),('ever_success_rate','ever_pose_success'),
                          ('lost_success_rate','lost_pose_success'),('rms_stop_rate','rms_stopped')]:
        columns[column]=grouped(source).mean()
    columns['trials']=df.groupby(keys,sort=False,dropna=False).size()
    s=pd.DataFrame(columns).reset_index(); s.to_csv(folder/'summary.csv',index=False)
    d=df.groupby(['dataset','group','condition','stop_reason','failure_pattern'],sort=False).size().rename('count').reset_index()
    d.to_csv(folder/'diagnosis.csv',index=False)
    xkeys={'angle':'angle_deg','density':'points','variance':'initial_variance_scale','lambda':'lambda_anneal'}
    for group,xkey in xkeys.items():
        subset=s[s.group==group]
        if subset.empty: continue
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for (dataset,method),d in subset.groupby(['dataset','method']):
            d=d.sort_values(xkey)
            axes[0].plot(d[xkey],100*d.success_rate,marker='o',label=f'{dataset} {method}')
            axes[1].plot(d[xkey],d.rotation_error_deg_mean,marker='o',label=f'{dataset} {method}')
        for ax,yl in zip(axes,['Pose success (%)','Mean rotation error (degrees)']):
            ax.set(xlabel=xkey,ylabel=yl); ax.grid(alpha=.25); ax.legend(fontsize=8)
        axes[0].set_ylim(-3,103); fig.tight_layout(); fig.savefig(folder/f'{group}_sweep.png',dpi=150); plt.close(fig)
    return s



def recover_results(path=None):
    """Regenerate summaries from saved trial rows; never rerun registration."""
    from collections import Counter
    if path is None or path == 'latest':
        candidates=list((ROOT/'results'/'rotation_diagnostics').rglob('trials.csv'))
        if not candidates:
            raise FileNotFoundError('No saved diagnostic trials.csv found')
        folder=max(candidates,key=lambda p:p.stat().st_mtime).parent
    else:
        folder=Path(path).resolve()
    config=json.loads((folder/'config.json').read_text(encoding='utf-8'))
    df=pd.read_csv(folder/'trials.csv',dtype={'dataset':str,'group':str,'condition':str})
    expected=Counter((Path(dataset).stem,c['group'],str(c['condition']),trial)
                     for dataset in config['datasets'] for c in config['conditions']
                     for trial in range(config['actual_trials']))
    actual=Counter(df[['dataset','group','condition','trial']].itertuples(index=False,name=None))
    print(f'Recovering: {folder}',flush=True)
    print(f'Saved registrations: {len(df)} / {sum(expected.values())}',flush=True)
    if actual != expected:
        raise ValueError(f'Incomplete or duplicate trial data: {sum((expected-actual).values())} missing, '
                         f'{sum((actual-expected).values())} unexpected/duplicate. Original files retained.')
    s=summarize(df,folder)
    print(f'Recovery complete: {folder} ({len(df)} registrations, {len(s)} summary rows)',flush=True)
    return s


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('both',*DATASETS),default='both')
    p.add_argument('--trials',type=int,default=10)
    p.add_argument('--seed',type=int,default=242)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--group',choices=('all','reproduction','angle','isolation','axis','density','variance','lambda','convergence'),default='all')
    p.add_argument('--recover',nargs='?',const='latest',metavar='FOLDER',help='Regenerate summaries from saved trials; defaults to latest diagnostic run')
    a=p.parse_args()
    if a.recover is not None:
        recover_results(a.recover)
        return
    if a.trials<1 or a.seed<0: p.error('Positive trials and nonnegative seed required')
    selected=conditions()
    if a.group!='all': selected=[c for c in selected if c['group']==a.group]
    if a.pilot:
        # One or two representative conditions per group, including no-RMS-stop.
        keep={'reproduction':['z60_slow','z60_original'],'angle':['slow_30','slow_60'],
              'isolation':['slow_clean','slow_all_corruptions'],'axis':['x','y'],
              'density':['350','2000'],'variance':['0.05','1.0'],'lambda':['1.01','1.4'],
              'convergence':['slow_budget_35','slow_no_rms_stop']}
        selected=[c for c in selected if c['condition'] in keep[c['group']]]
    datasets=DATASETS if a.dataset=='both' else (a.dataset,)
    trials=1 if a.pilot else a.trials
    root=ROOT/'results'/'rotation_diagnostics'/f'seed_{a.seed}'/a.dataset.replace('.ply','')/a.group/('pilot' if a.pilot else 'full')
    folder=root; i=2
    while folder.exists(): folder=root.with_name(f'{root.name}_{i}'); i+=1
    # Validate all inputs and parity on representative cases before creating outputs.
    clouds={}
    for dataset in datasets:
        cloud=normalize_cloud(load_ply_xyz(ROOT/'data'/'3d'/dataset)); clouds[dataset]=cloud
        checks=[c for c in conditions() if (c['group'],c['condition']) in {
            ('reproduction','z60_slow'),('reproduction','z60_original'),('isolation','slow_clean'),
            ('angle','slow_30'),('variance','1.0'),('lambda','1.01')}]
        for c in checks: parity(create_case(cloud,c,a.seed,0),c)
        print(f'Parity check passed: {dataset} (6 controlled configurations)',flush=True)
        # Noise-free oracle tests independently check the known pose and metrics.
        c=next(c for c in conditions() if c['condition']=='slow_clean')
        oracle=oracle_check(create_case(cloud,c,a.seed,0))
        assert oracle['rotation_error_deg']<1e-4 and oracle['translation_error']<1e-8, oracle
        print(f'Known-correspondence clean control passed: {dataset}',flush=True)
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'figures').mkdir()
    config=dict(vars(a),actual_trials=trials,datasets=list(datasets),conditions=selected,
        tolerance=TOL,pose_success='rotation < 5 deg AND translation < 0.05 normalized units',
        notes=['Ground truth used only in diagnostics and known-correspondence control, never in PICP updates or stopping.',
               'Fixed sampling reproduction uses same geometry across trials; remaining conditions use paired resampled geometry.',
               'Only one corruption factor changed relative to the clean case in each isolation condition, plus a combined case.',
               'Density, axis, lambda, variance sweeps use slow configuration with one factor changed.',
               'Diagnostic runtime includes per-iteration metrics and is not a benchmark of uninstrumented PICP.',
               'Full runs exploratory; use independent seed for confirmation after selection.'])
    (folder/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(f'Running {len(datasets)*len(selected)*trials} registrations. Output: {folder}',flush=True)
    print('Group key: the first label (before /) names the type of test; the condition is the specific setting.',flush=True)
    print('Test groups:',flush=True)
    for group in dict.fromkeys(c['group'] for c in selected):
        print(f'  {group}: {GROUP_DESCRIPTIONS[group]}',flush=True)
    rows=[]; writer=None
    with gzip.open(folder/'iteration_trace.csv.gz','wt',newline='',encoding='utf-8') as f:
        for dataset,cloud in clouds.items():
            for j,c in enumerate(selected,1):
                plotted=False
                for trial in range(trials):
                    case=create_case(cloud,c,a.seed,trial)
                    start=perf_counter(); aligned,weights,trace,reason=instrument(case,c); elapsed=perf_counter()-start
                    metrics=evaluate_3d(case,aligned,weights)
                    last=trace[-1]; initial=trace[0]; ever=any(x['pose_success'] for x in trace)
                    success=int(metrics['rotation_error_deg']<5 and metrics['translation_error']<.05)
                    np.testing.assert_allclose([last['rotation_error_deg'],last['translation_error']],
                        [metrics['rotation_error_deg'],metrics['translation_error']],atol=1e-5,rtol=1e-6)
                    oracle=oracle_check(case)
                    pattern='success' if success else ('lost_success' if ever else 'never_reached_success')
                    row=dict(dataset=Path(dataset).stem,**c,trial=trial,corruption_seed=a.seed+trial,
                        **metrics,iterations=len(trace)-1,stop_reason=reason,rms_stopped=int(reason=='weighted_rms_convergence'),
                        pose_success=success,ever_pose_success=int(ever),lost_pose_success=int(ever and not success),
                        failure_pattern=pattern,initial_correct_nn_fraction=initial['correct_nn_fraction'],
                        final_correct_nn_fraction=last['correct_nn_fraction'],final_weighted_correct_mass=last['weighted_correct_mass'],
                        initial_variance=initial['variance'],final_variance=last['variance'],final_weighted_rms=last['weighted_rms'],
                        min_rotation_error_deg=min(x['rotation_error_deg'] for x in trace),
                        oracle_rotation_error_deg=oracle['rotation_error_deg'],oracle_translation_error=oracle['translation_error'],
                        runtime_diagnostic_s=elapsed)
                    rows.append(row)
                    for entry in trace:
                        tr=dict(dataset=Path(dataset).stem,group=c['group'],condition=c['condition'],trial=trial,**entry)
                        if writer is None: writer=csv.DictWriter(f,fieldnames=list(tr)); writer.writeheader()
                        writer.writerow(tr)
                    # Plot one failed example per selected condition of greatest interest.
                    if not plotted and c['group'] in ('reproduction','isolation','convergence') and (not success or trial==trials-1):
                        stem=f'{Path(dataset).stem}_{c["group"]}_{c["condition"]}_trial{trial}'
                        plot_trace(trace,folder/'figures'/f'{stem}_trace.png',stem)
                        if c['group'] in ('reproduction','isolation'):
                            plot_cloud(case,aligned,folder/'figures'/f'{stem}_alignment.png',stem)
                        plotted=True
                f.flush(); pd.DataFrame(rows).to_csv(folder/'trials.csv',index=False)
                print(f'{dataset} {j}/{len(selected)} {c["group"]}/{c["condition"]}: '
                      f'{describe_condition(c)} complete',flush=True)
    s=summarize(pd.DataFrame(rows),folder)
    print(
    '\n=== PICP Rotation Diagnostics Summary (not unit tests) ===\n'
    'Fixed at Z = 60° for all groups except `angle` (Z: 0°–90°) and `axis` (60° about X/Y/Z). ',
    flush=True,
)
    print(s[['dataset','group','condition','success_rate','rotation_error_deg_mean','ever_success_rate']].to_string(index=False),flush=True)
    print(f'Saved: {folder} ({len(rows)} registrations)',flush=True)

if __name__=='__main__': main()
