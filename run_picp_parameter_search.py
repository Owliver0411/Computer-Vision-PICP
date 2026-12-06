"""Progressive search of native PICP parameters; run from the project root.
No algorithm edits, no ground truth used in registration or stopping.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_extended_study import ROOT, BASE, audit, make_case, single_picp, load_ply_xyz, normalize_cloud

DATASETS = ('bun_zipper.ply', 'dragon_vrip.ply')
LAMBDAS = (1.005, 1.01, 1.02, 1.03, 1.05)
SCALES = (.05, .2, .4, .8, 1.)
BUDGETS = (200, 500, 1000)
SCENARIOS = {
    'baseline': {}, 'high_noise': {'noise': .05},
    'outliers_50': {'outliers': .5}, 'overlap_50': {'overlap': .5},
    'z45': {'rotation': (0.,0.,45.)}, 'z60': {'rotation': (0.,0.,60.)},
    'x60': {'rotation': (60.,0.,0.)}, 'y60': {'rotation': (0.,60.,0.)},
}
METRICS = ('direct_inlier_rmse','rotation_error_deg','translation_error','effective_samples',
           'runtime_s','iterations','picp_weighted_rms','nn_all_rmse','nn_inlier_rmse')
KEYS = ['dataset','scenario','method','lambda_anneal','initial_variance_scale','budget']


def atomic_csv(df, path):
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp,index=False)
    tmp.replace(path)


def case_for(cloud, seed, trial, scenario):
    # Match the diagnostic study's resampled geometry and paired corruption seeds.
    cfg = dict(BASE, **SCENARIOS[scenario]); cfg['points'] = 350
    n = cfg['points']
    if len(cloud)<n: raise ValueError(f'Cloud has only {len(cloud)} vertices')
    indices = np.random.default_rng(np.random.SeedSequence([seed,trial,839])).choice(
        len(cloud), min(2000,len(cloud)), replace=False)[:n]
    return make_case(cloud[indices], seed+trial, cfg)


def spec(lam, scale, budget, name='PICP search'):
    return (name, float(lam), float(scale), int(budget))


def summary(df, keys):
    # Independent SeriesGroupBy operations avoid the earlier pandas aggregation bug.
    def g(c): return df.groupby(keys,sort=False,dropna=False)[c]
    data = {'trials': df.groupby(keys,sort=False,dropna=False).size(),
            'successes':g('pose_success').sum(),'success_rate':g('pose_success').mean(),
            'budget_reached_rate':g('budget_reached').mean()}
    for metric in METRICS:
        data[metric+'_mean']=g(metric).mean()
        data[metric+'_std']=g(metric).std(ddof=1)
    return pd.DataFrame(data).reset_index()


def execute_stage(folder, stage, clouds, scenarios, configs, seed, trials):
    path=folder/f'{stage}_trials.csv'
    expected=[]
    for dataset in clouds:
        for scenario in scenarios:
            for name,lam,scale,budget in configs:
                for trial in range(trials):
                    expected.append((dataset,scenario,name,lam,scale,budget,trial))
    keycols=KEYS+['trial']
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    done={tuple(r[k] for k in keycols) for r in rows}
    if len(done)!=len(rows) or not done.issubset(set(expected)):
        raise ValueError(f'Unexpected or duplicate checkpoint rows in {path}')
    if any(int(r['seed'])!=seed+int(r['trial']) for r in rows):
        raise ValueError(f'Checkpoint seed mismatch in {path}')
    print(f'{stage}: {len(done)}/{len(expected)} already saved',flush=True)
    for dataset,cloud in clouds.items():
        for scenario in scenarios:
            cases=[case_for(cloud,seed,t,scenario) for t in range(trials)]
            for name,lam,scale,budget in configs:
                new=0
                for trial,case in enumerate(cases):
                    key=(dataset,scenario,name,lam,scale,budget,trial)
                    if key in done: continue
                    result=single_picp(case,budget,lam,scale)[0]
                    result.pop('method',None)
                    for metric in ('rotation_error_deg','translation_error','direct_inlier_rmse','effective_samples'):
                        if not np.isfinite(result[metric]): raise ValueError(f'Nonfinite {metric}: {key}')
                    rows.append(dict(zip(keycols,key),seed=seed+trial,**result,
                        budget_reached=int(result['iterations']>=budget)))
                    done.add(key); new+=1
                if new:
                    atomic_csv(pd.DataFrame(rows),path)
                    print(f'{stage}: {len(done)}/{len(expected)} | {dataset} {scenario} {name} lambda={lam} scale={scale} budget={budget}',flush=True)
    if done!=set(expected): raise RuntimeError(f'Incomplete {stage}')
    df=pd.DataFrame(rows)
    atomic_csv(summary(df,KEYS),folder/f'{stage}_summary.csv')
    return df


def ranking(df):
    keys=['lambda_anneal','initial_variance_scale','budget']
    by_dataset=summary(df,['dataset']+keys)
    pooled=summary(df,keys)
    worst=by_dataset.groupby(keys,sort=False)['success_rate'].min().rename('worst_dataset_success').reset_index()
    pooled=pooled.merge(worst,on=keys,validate='one_to_one')
    # Deterministic: equal weighting of both geometries (same trial counts).
    return pooled.sort_values(['success_rate','worst_dataset_success','rotation_error_deg_mean',
                              'direct_inlier_rmse_mean','iterations_mean','budget',
                              'lambda_anneal','initial_variance_scale'],
                             ascending=[False,False,True,True,True,True,True,True]).reset_index(drop=True)


def plots(folder,screen,validation):
    for dataset,d in screen.groupby('dataset'):
        pivot=d.pivot(index='initial_variance_scale',columns='lambda_anneal',values='success_rate')
        fig,ax=plt.subplots(figsize=(8,5)); im=ax.imshow(pivot.values*100,vmin=0,vmax=100,aspect='auto',cmap='viridis')
        ax.set_xticks(range(len(pivot.columns)),[str(x) for x in pivot.columns]); ax.set_yticks(range(len(pivot.index)),[str(x) for x in pivot.index])
        ax.set(xlabel='Lambda',ylabel='Initial variance scale',title=f'{dataset}: 500-iteration screening')
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                v=pivot.values[i,j]*100
                ax.text(j,i,f'{v:.0f}%',ha='center',va='center',color='black' if v>60 else 'white')
        fig.colorbar(im,ax=ax,label='Pose success (%)'); fig.tight_layout(); fig.savefig(folder/f'{dataset}_screening.png',dpi=150); plt.close(fig)
    for dataset,d in validation.groupby('dataset'):
        for metric in ('success_rate','rotation_error_deg_mean','runtime_s_mean'):
            table=d.pivot(index='scenario',columns='method',values=metric)
            if metric=='success_rate': table=100*table
            ax=table.plot.bar(figsize=(11,5),rot=25)
            ax.set_ylabel('Pose success (%)' if metric=='success_rate' else metric); ax.set_title(f'{dataset}: held-out validation'); ax.grid(axis='y',alpha=.25)
            if metric=='success_rate': ax.set_ylim(0,105)
            ax.figure.tight_layout(); ax.figure.savefig(folder/f'{dataset}_validation_{metric}.png',dpi=150); plt.close(ax.figure)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trials',type=int,default=10)
    p.add_argument('--screen-trials',type=int,default=5)
    p.add_argument('--seed',type=int,default=242)
    p.add_argument('--validation-seed',type=int,default=342)
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    if min(a.trials,a.screen_trials)<1 or min(a.seed,a.validation_seed)<0 or abs(a.seed-a.validation_seed)<max(a.trials,a.screen_trials):
        p.error('Positive trial counts and nonoverlapping nonnegative seed ranges required')
    trials=1 if a.pilot else a.trials; screen_trials=1 if a.pilot else a.screen_trials
    pairs=[(l,s) for l in LAMBDAS for s in SCALES] if not a.pilot else [(1.01,.05),(1.05,.4)]
    scenarios=list(SCENARIOS) if not a.pilot else ['baseline','z60']
    folder=ROOT/'results'/'picp_parameter_search'/f'seed_{a.seed}_validation_{a.validation_seed}'/('pilot' if a.pilot else 'full')
    config=dict(version=1,**vars(a),actual_trials=trials,actual_screen_trials=screen_trials,
                pairs=pairs,budgets=BUDGETS,datasets=DATASETS,scenarios=scenarios,baseline=BASE,
                pose_success='rotation < 5 deg AND translation < 0.05 normalized units',
                sampling='Paired across methods; resampled for each trial, identical to rotation diagnostics.',
                selection='Screen all pairs at 500, keep top five pooled and anchor (1.01,.05). Refine at 200,500,1000. Select one pooled winner before held-out validation.',
                notes='Native run_picp, ordinary convergence enabled; tuning restricted to Z60. No ESS stopping or new registration algorithm. Validation is not used for selection.')
    normalized=json.loads(json.dumps(config))
    folder.mkdir(parents=True,exist_ok=True)
    cp=folder/'config.json'
    if cp.exists() and json.loads(cp.read_text(encoding='utf-8'))!=normalized:
        raise ValueError('Existing folder has a different config. Use another seed or move existing folder.')
    cp.write_text(json.dumps(config,indent=2),encoding='utf-8')
    audit()
    clouds={Path(d).stem:normalize_cloud(load_ply_xyz(ROOT/'data'/'3d'/d)) for d in DATASETS}
    screen=execute_stage(folder,'screening',clouds,['z60'],[spec(l,s,500) for l,s in pairs],a.seed,screen_trials)
    ranked=ranking(screen); atomic_csv(ranked,folder/'screening_ranking.csv')
    shortlist=[(r.lambda_anneal,r.initial_variance_scale) for r in ranked.head(5).itertuples()]
    if (1.01,.05) not in shortlist: shortlist.append((1.01,.05))
    print('Shortlist:',shortlist,flush=True)
    refine=execute_stage(folder,'refinement',clouds,['z60'],[spec(l,s,b) for l,s in shortlist for b in BUDGETS],a.seed,trials)
    ranked=ranking(refine); atomic_csv(ranked,folder/'refinement_ranking.csv')
    best=ranked.iloc[0]; chosen=spec(best.lambda_anneal,best.initial_variance_scale,best.budget,'PICP tuned')
    selection=dict(lambda_anneal=chosen[1],initial_variance_scale=chosen[2],budget=chosen[3],
                   tuning_success_rate=float(best.success_rate),tuning_worst_dataset_success=float(best.worst_dataset_success))
    (folder/'selected_config.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    print('Selected before independent validation:',selection,flush=True)
    refs=[spec(1.4,.2,35,'PICP original 35'),spec(1.1,.05,50,'PICP slow 50'),spec(1.1,.05,200,'PICP slow 200'),chosen]
    val=execute_stage(folder,'validation',clouds,scenarios,refs,a.validation_seed,trials)
    val_summary=summary(val,KEYS); overall=summary(val,['method','lambda_anneal','initial_variance_scale','budget'])
    atomic_csv(overall,folder/'validation_overall.csv')
    plots(folder,summary(screen,KEYS),val_summary)
    print(overall[['method','success_rate','rotation_error_deg_mean','runtime_s_mean','iterations_mean']].to_string(index=False),flush=True)
    print(f'Complete: {folder} ({len(screen)+len(refine)+len(val)} registrations)',flush=True)

if __name__=='__main__': main()
