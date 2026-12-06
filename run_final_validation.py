"""Held-out pose validation and iteration-budget study. Run from repository root."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from run_extended_study import (ROOT, BASE, METRICS, audit, make_case, single_picp,
                                run_trial, load_ply_xyz, normalize_cloud)

SCENARIOS = {
    'baseline': {},
    'high_noise': {'noise': .05},
    'rotation_45': {'rotation': (0., 0., 45.)},
    'rotation_60': {'rotation': (0., 0., 60.)},
    'outliers_50': {'outliers': .5},
    'overlap_50': {'overlap': .5},
}
PARAMETERS = {'PICP original': (1.4, .20),
              'PICP slow annealing': (1.1, .05),
              'PICP candidate': (1.2, .05)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='bun_zipper.ply')
    p.add_argument('--trials', type=int, default=10)
    p.add_argument('--seed', type=int, default=142)
    p.add_argument('--output', default='results/final_validation')
    p.add_argument('--pilot', action='store_true')
    a = p.parse_args()
    if Path(a.dataset).name != a.dataset or a.trials < 2: p.error('Invalid dataset or trial count')
    audit()
    budgets = [35, 50, 100, 200] if not a.pilot else [35, 100]
    scenarios = SCENARIOS if not a.pilot else {'baseline': {}, 'high_noise': SCENARIOS['high_noise']}
    trials = 1 if a.pilot else a.trials
    cloud = normalize_cloud(load_ply_xyz(ROOT/'data'/'3d'/a.dataset))
    out = (ROOT/a.output).resolve()
    if ROOT not in out.parents: p.error('Output must be inside repository')
    folder = out/Path(a.dataset).stem
    if a.pilot: folder = folder/'pilot'
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'config.json').write_text(json.dumps(dict(vars(a), baseline=BASE, scenarios=scenarios,
        parameters=PARAMETERS, iteration_budgets=budgets, actual_trials=trials,
        note='Same sampled points and corruption seeds for all methods and budgets; new seed relative to exploratory study. One reconstructed mesh per dataset; synthetic corruption.'), indent=2))
    points = cloud[np.random.default_rng(a.seed).permutation(len(cloud))[:BASE['points']]]
    if len(points) != BASE['points']: raise ValueError('Dataset too small')
    rows = []
    for scenario, overrides in scenarios.items():
        cfg = dict(BASE, **overrides)
        for trial in range(trials):
            seed = a.seed + trial
            case = make_case(points, seed, cfg)
            for budget in budgets:
                for name, (lam, scale) in PARAMETERS.items():
                    row = single_picp(case, budget, lam, scale)[0]
                    row['method'] = name
                    rows.append(dict(scenario=scenario, budget=budget, trial=trial, seed=seed, **row))
            # Compare standard baselines at the original 35-iteration budget.
            result, _, _ = run_trial(case, iterations=35)
            for row in result:
                if row['method'] in ('ICP', 'Soft-EM-ICP (simplified)'):
                    rows.append(dict(scenario=scenario, budget=35, trial=trial, seed=seed, **row))
        pd.DataFrame(rows).to_csv(folder/'trials.csv', index=False)
        print(scenario, 'complete', flush=True)
    df = pd.DataFrame(rows)
    df['budget_reached'] = (df.iterations >= df.budget).astype(int)
    g = df.groupby(['scenario','budget','method'])
    s = g[METRICS].agg(['mean','std']); s.columns = ['_'.join(c) for c in s.columns]
    s['success_rate'] = g.pose_success.mean(); s['budget_reached_rate'] = g.budget_reached.mean(); s['trials'] = g.size()
    s = s.reset_index(); s.to_csv(folder/'summary.csv',index=False)
    for scenario in scenarios:
        data = s[s.scenario == scenario]
        for metric in ['direct_inlier_rmse_mean','rotation_error_deg_mean','translation_error_mean','success_rate','effective_samples_mean','runtime_s_mean','budget_reached_rate']:
            fig, ax = plt.subplots(figsize=(8,5))
            for method, d in data.groupby('method'):
                if d[metric].isna().all(): continue
                ax.plot(d.budget,d[metric],marker='o',label=method)
            ax.set(xlabel='Maximum iterations',ylabel=metric,title=scenario); ax.grid(alpha=.25); ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(folder/f'{scenario}_{metric}.png',dpi=150); plt.close(fig)
    print('Saved:', folder, 'with',len(df),'method results',flush=True)

if __name__ == '__main__': main()
