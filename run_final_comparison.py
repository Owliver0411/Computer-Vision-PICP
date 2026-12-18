"""Paired comparison of existing ICP, simplified Soft-EM-ICP and PICP variants.

With --pilot, this compares 8 methods on 2 scenarios (baseline and a 60-degree
Z rotation) for each of 2 datasets (Stanford Bunny and Dragon): 2 x 2 x 8 = 32
registrations, or 4 cases per method. Without --pilot, the default is 10 trials
over all 8 scenarios and both datasets.

Checkpoints allow resuming the same command. This script does not change the
registration algorithms.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from run_extended_study import ROOT, audit, run_trial, evaluate_3d, load_ply_xyz, normalize_cloud, single_picp
from run_adaptive_ess import tracked_picp
from run_picp_parameter_search import DATASETS, SCENARIOS, case_for, atomic_csv
from main import run_picp

# Frozen before final validation. No parameter selection on these new results.
METHODS = {
    'ICP': (None, None, 35, None),
    'Soft-EM-ICP (simplified)': (None, None, 35, None),
    'PICP original': (1.4, .20, 35, None),
    'PICP slow 50': (1.1, .05, 50, None),
    'PICP slow 200': (1.1, .05, 200, None),
    'PICP adaptive ESS': (1.1, .05, 200, .40),
    'PICP tuned': (1.01, .40, 500, None),
    'PICP tuned adaptive ESS': (1.01, .40, 500, .40),
}
METHOD_DESCRIPTIONS = {
    'ICP': 'Hard nearest-neighbour matches; unweighted rigid SVD updates; 35-iteration cap.',
    'Soft-EM-ICP (simplified)': 'Gaussian soft assignments to target points, then rigid SVD updates; fixed variance cooling; simplified baseline, not full EM-ICP.',
    'PICP original': 'PICP probability-weighted rigid updates with the original comparison settings (lambda=1.4, variance scale=0.20; 35-iteration cap).',
    'PICP slow 50': 'PICP with slower annealing settings (lambda=1.1, variance scale=0.05; 50-iteration cap).',
    'PICP slow 200': 'Same slower PICP settings with a 200-iteration cap.',
    'PICP adaptive ESS': 'Slower PICP settings with an ESS-based early-stop guard at relative ESS 0.40; 200-iteration cap.',
    'PICP tuned': 'PICP using parameters selected before this validation (lambda=1.01, variance scale=0.40; 500-iteration cap).',
    'PICP tuned adaptive ESS': 'Tuned PICP settings with an ESS-based early-stop guard at relative ESS 0.40; 500-iteration cap.',
}
METRICS = ['direct_inlier_rmse','nn_all_rmse','nn_inlier_rmse','rotation_error_deg',
           'translation_error','runtime_s','iterations','selected_iteration','effective_samples',
           'picp_weighted_rms']
KEY = ['dataset','scenario','trial','method']
PAIRS = [('PICP tuned','PICP slow 50'), ('PICP tuned','PICP original'),
         ('PICP adaptive ESS','PICP slow 200'), ('PICP tuned adaptive ESS','PICP tuned'),
         ('PICP tuned adaptive ESS','Soft-EM-ICP (simplified)')]


def parity(case):
    """Verify native and unguarded instrumented PICP for every PICP configuration."""
    x,y=case['source'],case['target']
    configs={(lam,scale,b) for lam,scale,b,t in METHODS.values() if lam is not None}
    for lam,scale,b in sorted(configs):
        a,h,w,p=run_picp(x,y,max_iterations=b,lambda_anneal=lam,initial_variance_scale=scale)
        aa,pp,k,ww,tr,_=tracked_picp(x,y,budget=b,threshold=None,lam=lam,scale=scale)
        np.testing.assert_allclose(aa,a,atol=1e-9,rtol=1e-8)
        np.testing.assert_allclose(pp,p,atol=1e-9,rtol=1e-8)
        np.testing.assert_allclose([r['nn_rmse'] for r in tr],h,atol=1e-9,rtol=1e-8)
        np.testing.assert_allclose([r['weighted_rms'] for r in tr],w,atol=1e-9,rtol=1e-8)
        assert k==len(h)==len(tr)


def evaluate_method(case, method):
    lam,scale,budget,threshold=METHODS[method]
    if lam is None:
        raise ValueError('Baselines are evaluated together')
    if threshold is None:
        row=single_picp(case,budget,lam,scale)[0]
        row['selected_iteration']=row['iterations']
        row['stop_reason']='budget' if row['iterations']>=budget else 'weighted_rms_convergence'
    else:
        start=perf_counter()
        aligned,w,k,wr,trace,reason=tracked_picp(case['source'],case['target'],budget=budget,
                                                threshold=threshold,lam=lam,scale=scale)
        elapsed=perf_counter()-start
        row=evaluate_3d(case,aligned,w)
        row.update(runtime_s=elapsed,iterations=len(trace),selected_iteration=k,
                   picp_weighted_rms=wr,stop_reason=reason)
    row['method']=method
    return row


def enrich(row, dataset, scenario, trial, seed):
    row=dict(row)
    lam,scale,budget,threshold=METHODS[row['method']]
    row.setdefault('selected_iteration',row['iterations'])
    row.setdefault('stop_reason','budget' if row['iterations']>=budget else 'native_convergence')
    row.update(dataset=dataset,scenario=scenario,trial=trial,seed=seed+trial,
               lambda_anneal=lam,initial_variance_scale=scale,budget=budget,ess_threshold=threshold,
               pose_success=int(row['rotation_error_deg']<5 and row['translation_error']<.05),
               budget_reached=int(row['iterations']>=budget),guard_triggered=int(row['stop_reason']=='ess_guard'))
    for metric in ('direct_inlier_rmse','rotation_error_deg','translation_error','runtime_s','iterations'):
        if not np.isfinite(row[metric]): raise ValueError(f'Nonfinite {metric}: {dataset}, {scenario}, {trial}, {row["method"]}')
    return row


def summary(df, keys):
    # Separate SeriesGroupBy operations for compatibility with recent pandas.
    grouped=df.groupby(keys,sort=False,dropna=False)
    def g(c): return df.groupby(keys,sort=False,dropna=False)[c]
    data={'trials':grouped.size(),'successes':g('pose_success').sum(),'success_rate':g('pose_success').mean(),
          'budget_reached_rate':g('budget_reached').mean(),'guard_rate':g('guard_triggered').mean()}
    for m in METRICS:
        data[m+'_mean']=g(m).mean(); data[m+'_std']=g(m).std(ddof=1)
    return pd.DataFrame(data).reset_index()


def paired_comparisons(df):
    # Descriptive paired counts. Bootstrap whole trial blocks within each dataset,
    # preserving dependence across scenarios. Not a population-of-objects interval.
    pivot=df.pivot(index=['dataset','scenario','trial'],columns='method',values='pose_success')
    if pivot.isna().any().any(): raise ValueError('Unpaired results')
    rows=[]
    for candidate,reference in PAIRS:
        a,b=pivot[candidate],pivot[reference]
        delta=(a-b).rename('difference')
        blocks=delta.groupby(level=['dataset','trial']).mean()
        samples=[]
        rng=np.random.default_rng(20261206)
        for dataset,values in blocks.groupby(level='dataset'):
            v=values.to_numpy()
            samples.append(rng.choice(v,size=(10000,len(v)),replace=True).mean(axis=1))
        boot=np.mean(samples,axis=0)
        low,high=np.quantile(boot,[.025,.975]) if all(len(x)>1 for _,x in blocks.groupby(level='dataset')) else (np.nan,np.nan)
        rows.append(dict(candidate=candidate,reference=reference,paired_cases=len(a),
                         both_success=int(((a==1)&(b==1)).sum()),both_failure=int(((a==0)&(b==0)).sum()),
                         candidate_only=int(((a==1)&(b==0)).sum()),reference_only=int(((a==0)&(b==1)).sum()),
                         difference_pp=100*delta.mean(),bootstrap_low_pp=100*low,bootstrap_high_pp=100*high))
    return pd.DataFrame(rows)


def plots(folder, by_scenario, overall):
    for dataset,d in by_scenario.groupby('dataset',sort=False):
        for metric in ('success_rate','direct_inlier_rmse_mean','rotation_error_deg_mean','runtime_s_mean'):
            table=d.pivot(index='scenario',columns='method',values=metric)
            table=table.reindex(index=[s for s in SCENARIOS if s in table.index],columns=list(METHODS))
            if metric=='success_rate': table=100*table
            ax=table.plot.bar(figsize=(14,6),rot=25)
            ax.set_title(f'{dataset}: {metric.replace("_"," ")}'); ax.set_ylabel('Success (%)' if metric=='success_rate' else metric.replace('_',' '))
            ax.grid(axis='y',alpha=.25); ax.legend(fontsize=8,ncol=2)
            if metric=='success_rate': ax.set_ylim(0,105)
            ax.figure.tight_layout(); ax.figure.savefig(folder/f'{dataset}_{metric}.png',dpi=180); plt.close(ax.figure)
    fig,ax=plt.subplots(figsize=(9,5))
    for row in overall.itertuples():
        ax.scatter(row.runtime_s_mean,100*row.success_rate,label=row.method,s=55)
    ax.set(xscale='log',xlabel='Mean runtime (s; log scale)',ylabel='Pose success (%)',title='Accuracy–runtime trade-off')
    ax.grid(alpha=.25); ax.legend(fontsize=8,loc='best'); fig.tight_layout(); fig.savefig(folder/'accuracy_runtime.png',dpi=180); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trials',type=int,default=10)
    p.add_argument('--seed',type=int,default=442)
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    if a.trials<1 or a.seed<0: p.error('Positive trial count and nonnegative seed required')
    trials=1 if a.pilot else a.trials
    scenarios=['baseline','z60'] if a.pilot else list(SCENARIOS)
    folder=ROOT/'results'/'final_comparison'/f'seed_{a.seed}'/('pilot' if a.pilot else 'full')
    print(f"Scope: {len(scenarios)} scenarios x {len(DATASETS)} datasets x {trials} trial(s) x {len(METHODS)} methods = {len(scenarios)*len(DATASETS)*trials*len(METHODS)} registrations.",flush=True)
    if a.pilot:
        print('Pilot cases: baseline and z60 (60-degree Z rotation), on Stanford Bunny and Dragon; 4 cases per method, so success rates change in 25-point steps.',flush=True)
    print('Methods:',flush=True)
    for method, description in METHOD_DESCRIPTIONS.items():
        print(f'  {method}: {description}',flush=True)
    config=dict(version=1,seed=a.seed,trials=trials,scenarios=scenarios,datasets=DATASETS,methods=METHODS,
                method_descriptions=METHOD_DESCRIPTIONS,
                success='rotation error < 5 degrees AND translation error < 0.05 normalized object units',
                sampling='case_for from parameter search; paired geometry/corruption across methods, resampled per trial',
                runtime='Native methods timed inside repository wrappers; adaptive variants include tracking and guard overhead; excludes data loading and external metric evaluation. Baselines each capped at 35 iterations.',
                bootstrap='Resample trial blocks within each of the two fixed datasets, keeping all scenarios together; descriptive conditional uncertainty only.',
                guard='Existing tracked_picp defaults: warmup 20, patience 3, window 5; ESS threshold 0.4; no ground truth used for stopping.')
    folder.mkdir(parents=True,exist_ok=True)
    cp=folder/'config.json'
    if cp.exists() and json.loads(cp.read_text(encoding='utf8'))!=json.loads(json.dumps(config)):
        raise ValueError('Existing folder has a different config. Use another seed or rename folder.')
    cp.write_text(json.dumps(config,indent=2),encoding='utf8')
    audit()
    clouds={Path(d).stem:normalize_cloud(load_ply_xyz(ROOT/'data'/'3d'/d)) for d in DATASETS}
    for cloud in clouds.values():
        for scenario in ('baseline','z60'): parity(case_for(cloud,a.seed,0,scenario))
    print('Parity check passed for all PICP parameter configurations on both datasets.',flush=True)
    path=folder/'trials.csv'
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    expected={(d,s,t,m) for d in clouds for s in scenarios for t in range(trials) for m in METHODS}
    done={tuple(r[k] for k in KEY) for r in rows}
    if len(done)!=len(rows) or not done.issubset(expected): raise ValueError('Unexpected or duplicate checkpoint rows')
    if any(int(r['seed'])!=a.seed+int(r['trial']) for r in rows): raise ValueError('Checkpoint seed mismatch')
    print(f'Saved: {len(done)}/{len(expected)} registrations',flush=True)
    for dataset,cloud in clouds.items():
        for scenario in scenarios:
            for trial in range(trials):
                pending=[m for m in METHODS if (dataset,scenario,trial,m) not in done]
                if not pending: continue
                case=case_for(cloud,a.seed,trial,scenario)
                baseline_methods=[m for m in pending if METHODS[m][0] is None]
                if baseline_methods:
                    result,_,_=run_trial(case,iterations=35)
                    baselines={r['method']:r for r in result}
                    if not set(baseline_methods).issubset(baselines): raise ValueError('Baseline method names differ from repository')
                else: baselines={}
                for method in pending:
                    raw=baselines[method] if method in baseline_methods else evaluate_method(case,method)
                    rows.append(enrich(raw,dataset,scenario,trial,a.seed))
                    done.add((dataset,scenario,trial,method))
                atomic_csv(pd.DataFrame(rows),path)
                print(f'{len(done)}/{len(expected)} | {dataset} | {scenario} | trial {trial+1}/{trials}',flush=True)
    if done!=expected: raise RuntimeError('Incomplete study')
    df=pd.DataFrame(rows)
    s=summary(df,['dataset','scenario','method'])
    d=summary(df,['dataset','method'])
    o=summary(df,['method']).sort_values('success_rate',ascending=False)
    for name,value in [('summary',s),('dataset_summary',d),('overall',o),('paired_comparison',paired_comparisons(df))]:
        atomic_csv(value,folder/f'{name}.csv')
    plots(folder,s,o)
    print(o[['method','success_rate','direct_inlier_rmse_mean','runtime_s_mean','guard_rate']].to_string(index=False),flush=True)
    print(f'Complete: {folder} ({len(df)} registrations)',flush=True)

if __name__=='__main__': main()
