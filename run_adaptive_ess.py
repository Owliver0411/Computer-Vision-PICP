"""Experimental ESS-based stopping for the Leon PICP implementation.
Run from repository root; does not modify existing algorithms.
"""
import argparse
import json
from time import perf_counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation
from run_extended_study import (ROOT, BASE, METRICS, make_case, evaluate_3d,
                                load_ply_xyz, normalize_cloud)
from run_final_validation import SCENARIOS
from main import run_picp, compute_svd_transformation
import matplotlib.pyplot as plt


def tracked_picp(source, target, budget=200, threshold=None, lam=1.1,
                 scale=.05, tolerance=1e-5, warmup=20, patience=3, window=5):
    """Preserve Leon's updates; optionally stop and restore last ESS-safe pose.
    Guard: sustained low ESS AND (median NN error no longer improves OR pose
    increments are small). No ground truth, inlier mask or noise level used.
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    n, dim = source.shape
    tree = KDTree(target)
    aligned = source.copy()
    variance = max(float(np.sum(np.ptp(target, axis=0)**2))*scale, np.finfo(float).eps)
    weights = np.full(n, 1./n)
    old_r, old_t = np.eye(dim), np.zeros(dim)
    trace = []
    safe = None
    low_count = 0
    reason = 'budget'
    for k in range(1, budget+1):
        _, idx = tree.query(aligned)
        matched = target[idx]
        r, t = compute_svd_transformation(source, matched, weights)
        aligned = source @ r.T + t
        sq = np.sum((aligned-matched)**2, axis=1)
        em = float(np.sum(weights*sq)/dim)
        cooled = variance/lam
        variance = cooled if cooled > em else max(em, 1e-4)
        logw = -sq/(2*variance)
        weights = np.exp(logw-logw.max())
        weights /= weights.sum()
        weighted = float(np.sqrt(np.sum(weights*sq)))
        dist, _ = tree.query(aligned)
        rmse = float(np.sqrt(np.mean(dist**2)))
        median = float(np.median(dist))
        ess = float(1/np.sum(weights**2))
        dr = float(np.rad2deg(Rotation.from_matrix(r @ old_r.T).magnitude()))
        dt = float(np.linalg.norm(t-old_t))
        old_r, old_t = r, t
        trace.append(dict(iteration=k, variance=variance, ess=ess, relative_ess=ess/n,
                          nn_rmse=rmse, median_nn=median, weighted_rms=weighted,
                          rotation_step_deg=dr, translation_step=dt))
        if threshold is not None:
            if ess/n >= threshold:
                safe = (aligned.copy(), weights.copy(), k, weighted)
                low_count = 0
            else:
                low_count += 1
            if k >= max(warmup, window+1) and low_count >= patience and safe is not None:
                previous = trace[-window-1]['median_nn']
                improvement = (previous-median)/max(previous, 1e-12)
                stable_pose = dr < .1 and dt < .001
                if improvement < .01 or stable_pose:
                    reason = 'ess_guard'
                    return *safe, trace, reason
        if k > 1 and abs(trace[-2]['weighted_rms']-weighted) < tolerance:
            reason = 'weighted_rms_convergence'
            break
    return aligned, weights, k, weighted, trace, reason


def parity_check(case):
    """Compare instrumented unguarded algorithm to actual repository baseline."""
    x,y=case['source'],case['target']
    for budget in (35, 200):
        a,h,w,p=run_picp(x,y,max_iterations=budget,lambda_anneal=1.1,initial_variance_scale=.05)
        aa,pp,k,ww,tr,_=tracked_picp(x,y,budget=budget)
        np.testing.assert_allclose(aa,a,atol=1e-9,rtol=1e-8)
        np.testing.assert_allclose(pp,p,atol=1e-9,rtol=1e-8)
        np.testing.assert_allclose([r['nn_rmse'] for r in tr],h,atol=1e-9,rtol=1e-8)
        np.testing.assert_allclose([r['weighted_rms'] for r in tr],w,atol=1e-9,rtol=1e-8)
        assert k==len(h)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['bun_zipper.ply','dragon_vrip.ply'], default='bun_zipper.ply')
    p.add_argument('--trials',type=int,default=10)
    p.add_argument('--seed',type=int,default=242)
    p.add_argument('--points',type=int,default=350)
    p.add_argument('--thresholds',type=float,nargs='+',default=[.05,.10,.20,.30,.40])
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    if a.trials<1 or a.points<30 or any(not 0<x<1 for x in a.thresholds) or len(set(a.thresholds))!=len(a.thresholds): p.error('Invalid trial count, points or thresholds')
    cloud=normalize_cloud(load_ply_xyz(ROOT/'data'/'3d'/a.dataset))
    if a.points>len(cloud): p.error('Too many points')
    scenarios={k:SCENARIOS[k] for k in ('baseline','high_noise','outliers_50','rotation_45')} if a.pilot else SCENARIOS
    trials=1 if a.pilot else a.trials
    methods=[(f'Slow fixed {b}',b,None) for b in (35,50,200)] + [(f'Adaptive ESS {t:g}',200,t) for t in a.thresholds]
    folder=ROOT/'results'/'adaptive_ess'/Path(a.dataset).stem/f'seed_{a.seed}_points_{a.points}'/('pilot' if a.pilot else 'full')
    if folder.exists(): raise FileExistsError(f'Output already exists: {folder}. Rename it or use a new seed.')
    # Check parity before creating output directory.
    points=cloud[np.random.default_rng(a.seed).choice(len(cloud),a.points,replace=False)]
    for overrides in scenarios.values():
        parity_check(make_case(points,a.seed,dict(BASE,points=a.points,**overrides)))
    print('Parity check passed: unguarded traced PICP matches repository PICP.',flush=True)
    folder.mkdir(parents=True)
    (folder/'config.json').write_text(json.dumps(dict(vars(a),actual_trials=trials,scenarios=scenarios,
        methods=methods,lambda_anneal=1.1,initial_variance_scale=.05,warmup=20,patience=3,window=5,
        median_relative_improvement=.01,rotation_step_deg=.1,translation_step=.001,
        selection='last ESS-safe checkpoint; ground truth used only for evaluation; same sampled cloud within each dataset/run'),indent=2))
    rows=[]; traces=[]
    for scenario,overrides in scenarios.items():
        cfg=dict(BASE,points=a.points,**overrides)
        for trial in range(trials):
            seed=a.seed+trial
            case=make_case(points,seed,cfg)
            for method,budget,threshold in methods:
                start=perf_counter()
                aligned,w,selected,wr,trace,reason=tracked_picp(case['source'],case['target'],budget,threshold)
                elapsed=perf_counter()-start
                row=evaluate_3d(case,aligned,w)
                row.update(scenario=scenario,trial=trial,seed=seed,method=method,budget=budget,
                           threshold=threshold,iterations=len(trace),selected_iteration=selected,
                           stop_reason=reason,runtime_s=elapsed,picp_weighted_rms=wr,
                           pose_success=int(row['rotation_error_deg']<5 and row['translation_error']<.05))
                rows.append(row)
                traces.extend(dict(scenario=scenario,trial=trial,method=method,**r) for r in trace)
        print(scenario,'complete',flush=True)
        pd.DataFrame(rows).to_csv(folder/'trials.csv',index=False)
        pd.DataFrame(traces).to_csv(folder/'iteration_trace.csv',index=False)
    df=pd.DataFrame(rows)
    df['guard_triggered']=(df.stop_reason=='ess_guard').astype(int)
    g=df.groupby(['scenario','method'])
    s=g[METRICS+['selected_iteration']].agg(['mean','std']); s.columns=['_'.join(c) for c in s.columns]
    s['success_rate']=g.pose_success.mean(); s['trials']=g.size(); s['guard_rate']=g.guard_triggered.mean()
    s=s.reset_index(); s.to_csv(folder/'summary.csv',index=False)
    overall=df.groupby('method').agg(success_rate=('pose_success','mean'),rmse=('direct_inlier_rmse','mean'),iterations=('iterations','mean'),guard_rate=('guard_triggered','mean')).sort_values('success_rate',ascending=False)
    overall.to_csv(folder/'overall.csv'); print(overall.to_string(),flush=True)
    for metric in ('success_rate','direct_inlier_rmse_mean','effective_samples_mean'):
        ax=s.pivot(index='scenario',columns='method',values=metric).plot(kind='bar',figsize=(12,6))
        ax.set_ylabel(metric); ax.legend(fontsize=8); ax.figure.tight_layout(); ax.figure.savefig(folder/f'{metric}.png',dpi=150); plt.close(ax.figure)
    tr=pd.DataFrame(traces)
    for scenario in scenarios:
        fig,axes=plt.subplots(3,1,figsize=(10,10),sharex=True)
        subset=tr[(tr.scenario==scenario)&(tr.trial==0)]
        for method,d in subset.groupby('method'):
            for ax,metric in zip(axes,('relative_ess','variance','median_nn')):
                ax.plot(d.iteration,d[metric],label=method); ax.set_ylabel(metric)
        axes[1].set_yscale('log'); axes[-1].set_xlabel('Iteration'); axes[0].legend(fontsize=7,ncol=2)
        fig.tight_layout(); fig.savefig(folder/f'{scenario}_trace_trial0.png',dpi=150); plt.close(fig)
    print('Saved:',folder, 'with',len(df),'method results',flush=True)

if __name__=='__main__': main()
