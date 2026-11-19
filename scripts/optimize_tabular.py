"""Train tabular models on the proposal's chronological 70/15/15 split.

Run: .venv/bin/python -u scripts/optimize_tabular.py --jobs 4 --output-dir outputs/tabular_next_run
The original validation split provides separate tuning and calibration periods.
The previous recent-holdout experiment is available via --recent-holdout.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def tune_quantiles(X, y, folds, point_params, jobs):
    import numpy as np
    import pandas as pd
    from joblib import Parallel, delayed
    from lightgbm import LGBMRegressor
    from src.models import LGB_BASE
    from src.tabular_optimization import pinball_loss
    from src import config
    specs = []
    for leaves in (15, 31):
        for child in (20, 50):
            for lr in (0.03, 0.1):
                specs.append(dict(num_leaves=leaves, min_child_samples=child, learning_rate=lr,
                                  subsample=0.8, colsample_bytree=0.8))
    reference = {k: v for k, v in point_params.items() if k != 'n_estimators'}
    if reference not in specs:
        specs.append(reference)

    def counts(p):
        return [int(round(n * 0.03 / p['learning_rate'])) for n in (300, 600, 1200)]

    def one(alpha, p, tr, va):
        ns = counts(p)
        print(f"Quantile CV fit: alpha={alpha}, {p}", flush=True)
        m = LGBMRegressor(objective='quantile', alpha=alpha, **LGB_BASE,
                          **p, n_estimators=max(ns)).fit(X[tr], y[tr])
        losses = []
        for n in ns:
            losses.append(pinball_loss(y[va], m.predict(X[va], num_iteration=n), alpha))
        return losses

    tasks = [(a, p, tr, va) for a in (0.1, 0.5, 0.9) for p in specs for tr, va in folds]
    values = Parallel(n_jobs=jobs)(delayed(one)(a, p, tr, va) for a, p, tr, va in tasks)
    rows = []; cursor = 0
    sizes = np.array([len(va) for _, va in folds])
    for a in (0.1, 0.5, 0.9):
        for p in specs:
            loss = np.array(values[cursor:cursor + len(folds)])
            cursor += len(folds)
            for j, n in enumerate(counts(p)):
                rows.append({'alpha': a, **p, 'n_estimators': n,
                             'cv_pinball': float(np.average(loss[:, j], weights=sizes)),
                             **{f'fold{k+1}_pinball': float(loss[k, j]) for k in range(len(folds))}})
    table = pd.DataFrame(rows)
    table.to_csv(config.ANALYSIS / 'search_quantile_pinball.csv', index=False)
    selected = {}
    for a in (0.1, 0.5, 0.9):
        best = table[table.alpha == a].sort_values('cv_pinball').iloc[0]
        selected[str(a)] = {k: (int(best[k]) if k in ('num_leaves', 'min_child_samples', 'n_estimators')
                               else float(best[k])) for k in specs[0] | {'n_estimators': 0}}
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--recent-holdout', action='store_true', help='Re-run the previous reallocated experiment')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('jobs must be positive')
    from src import config
    if config.RUN or not config.FEATURE_SELECTION:
        parser.error('Use the supplied main feature directory and selected_features.json')
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error('Use a new empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    config.N_JOBS = args.jobs
    config.OUTPUTS, config.PRED = out, out / 'predictions'
    config.ANALYSIS, config.FIG = out / 'analysis', out / 'figures'
    config.ANALYSIS.mkdir()
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.venv/matplotlib-cache'))

    import numpy as np
    import pandas as pd
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from src.features import feature_columns
    from src.models import LGB_BASE, cv_oof, linear_pipeline, load_feature_sets, save_search, xy
    from src.tabular_protocol import cv_search, partitions, run_point, run_quantile
    from src.tabular_optimization import (PROTOCOL as RECENT_PROTOCOL, recent_sets, calendar_folds, write_audit,
                                         blend_weights, voting_factory)
    from src.tabular_proposal import PROTOCOL, proposal_partitions, write_proposal_audit

    sources = ['scripts/optimize_tabular.py', 'src/tabular_optimization.py', 'src/tabular_protocol.py',
               'src/tabular_proposal.py', 'src/models.py', 'src/features.py', 'src/config.py', 'src/metrics.py', 'evaluate.py']
    inputs = list(config.FEATURES.glob('*_features.csv')) + [config.FEATURES / 'selected_features.json']
    def hashes(paths):
        return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol = RECENT_PROTOCOL if args.recent_holdout else PROTOCOL
    manifest = {'protocol': protocol, 'status': 'running', 'jobs': args.jobs, 'seed': config.SEED,
                'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'input_sha256': hashes(inputs), 'source_sha256': hashes([ROOT / n for n in sources]),
                'selection_rule': ('development calendar CV only' if args.recent_holdout else
                                   'early original validation only; late original validation reserved for calibration'),
                'python': sys.version, 'inflation': config.INFLATION}
    path = out / 'manifest.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    packages = sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions())
    (out / 'requirements-lock.txt').write_text('\n'.join(f'{n}=={v}' for n, v in packages) + '\n')
    start = time.perf_counter()
    try:
        original = load_feature_sets()
        fit_options = {}
        if args.recent_holdout:
            sets = recent_sets(original)
            dev, cal, _, _, _ = partitions(sets)
            evaluation_frame = dev
            folds = calendar_folds(dev)
            info = write_audit(sets, dev, cal, folds)
            extra = {'calibration_months': 24, 'cv_months': 24,
                     'val_output_scope': 'recent reserved holdout; excludes final fit rows'}
        else:
            sets = original
            plan = proposal_partitions(sets)
            dev, tuning, _, _, calibration_start, _, _ = plan
            evaluation_frame = pd.concat([dev, tuning], ignore_index=True)
            folds = [(np.arange(len(dev)), np.arange(len(dev), len(evaluation_frame)))]
            info = write_proposal_audit(sets, plan)
            fit_options = {'calibration_start': calibration_start}
            extra = {'calibration_start': info['calibration_start'], 'n_tuning': len(tuning),
                     'val_output_scope': 'all original validation films', 'fit_source': 'original train only'}
        print('Protocol:', info, flush=True)
        cols = feature_columns(dev)
        X, y = xy(evaluation_frame, cols)
        base_cols = ['log_budget', 'budget_missing', 'year', 'month', 'weekday'] + [c for c in dev if c.startswith('genre_')]
        make_ridge = lambda **p: linear_pipeline(Ridge(**p))
        make_rf = lambda **p: RandomForestRegressor(random_state=config.SEED, n_jobs=1, **p)
        make_lgb = lambda **p: LGBMRegressor(**LGB_BASE, **p)
        chosen = {}; cv_scores = {}
        def search(name, factory, grid, **kw):
            best, table, _ = cv_search(factory, grid, X, y, folds, n_jobs=args.jobs, **kw)
            save_search(name, table, best, [])
            return best, float(table.cv_RMSLE.min())

        chosen['ridge_tabular'], cv_scores['ridge_tabular'] = search('ridge_tabular', make_ridge,
                                                                   {'alpha': [10, 100, 1000, 10000]})
        chosen['rf_tabular'], cv_scores['rf_tabular'] = search('rf_tabular', make_rf,
            {'n_estimators': [300], 'min_samples_leaf': [2, 4, 8, 16],
             'max_features': [0.5, 0.8], 'max_depth': [None, 16]})
        counts = [200, 400, 600, 900, 1200, 1800]
        first, _ = search('lgbm_structure', make_lgb,
            {'num_leaves': [7, 15, 31, 63], 'min_child_samples': [20, 50, 100],
             'learning_rate': [0.03], 'subsample': [0.8], 'colsample_bytree': [0.8]},
            n_estimators=counts, max_rounds=1)
        chosen['lgbm_tabular'], cv_scores['lgbm_tabular'] = search('lgbm_sampling', make_lgb,
            {'num_leaves': [first['num_leaves']], 'min_child_samples': [first['min_child_samples']],
             'learning_rate': [0.01, 0.03, 0.1], 'subsample': [0.8, 1.0], 'colsample_bytree': [0.5, 0.8, 1.0]},
            n_estimators=counts, max_rounds=1)

        factories = {'ridge_tabular': make_ridge, 'rf_tabular': make_rf, 'lgbm_tabular': make_lgb}
        oof = {}; indices = None
        for name, factory in factories.items():
            p, target, idx = cv_oof(lambda: factory(**chosen[name]), X, y, folds, n_jobs=args.jobs)
            if indices is not None:
                np.testing.assert_array_equal(idx, indices)
            indices = idx
            oof[name] = p
        oof_frame = evaluation_frame.iloc[indices][['tmdb_id', 'release_date']].copy()
        for name, p in oof.items():
            oof_frame[name] = p
        oof_frame['y_log'] = target
        predictions_name = 'development_oof.csv' if args.recent_holdout else 'tuning_predictions.csv'
        oof_frame.to_csv(config.ANALYSIS / predictions_name, index=False)
        weights, blend_table = blend_weights(oof, target)
        blend_table.to_csv(config.ANALYSIS / 'search_ensemble_weights.csv', index=False)
        base_best = min(float(np.sqrt(np.mean((p - target)**2))) for p in oof.values())
        use_blend = float(blend_table.iloc[0].cv_RMSLE) + 0.001 < base_best
        qchosen = tune_quantiles(X, y, folds, chosen['lgbm_tabular'], args.jobs)

        # Freeze every choice BEFORE fitting final models or scoring test data.
        selection = {'point_params': chosen, 'cv_scores': cv_scores, 'ensemble_weights': weights,
                     'ensemble_selected': use_blend, 'ensemble_min_cv_gain': 0.001,
                     'quantile_params': qchosen, 'chosen_without_test_or_calibration_labels': True}
        (out / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n')
        print('All model choices locked; fitting and calibrating final models.', flush=True)
        extra['protocol'] = protocol
        run_point('lr_baseline', lambda: linear_pipeline(LinearRegression()), {}, sets, base_cols,
                  'tabular', extra_meta=extra, **fit_options)
        for name, factory in factories.items():
            run_point(name, factory, chosen[name], sets, cols, 'tabular', extra_meta=extra, **fit_options)
        if use_blend:
            run_point('ensemble_tabular', voting_factory(factories, chosen, weights), {}, sets, cols,
                      'tabular', extra_meta={**extra, 'ensemble_weights': weights, 'component_params': chosen},
                      **fit_options)
        def make_quantile(alpha, quantile_params):
            return LGBMRegressor(objective='quantile', alpha=alpha, **LGB_BASE, **quantile_params[str(alpha)])
        run_quantile('lgbm_quantile_tabular', make_quantile, {'quantile_params': qchosen}, sets, cols,
                     'tabular', extra_meta={**extra, 'quantile_tuning_metric': 'held-out tuning pinball loss'},
                     **fit_options)
        from evaluate import evaluate, to_markdown
        summary = evaluate(config.PRED)
        summary.to_csv(out / 'model_comparison.csv')
        (out / 'model_comparison.md').write_text(to_markdown(summary) + '\n')
        for bucket in ('input_sha256', 'source_sha256'):
            for name, h in manifest[bucket].items():
                if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != h:
                    raise RuntimeError(f'File changed during training: {name}')
        for name in ('selected_features.json', 'feature_manifest.json'):
            shutil.copy2(config.FEATURES / name, out / name)
        manifest['status'] = 'complete'
        print(to_markdown(summary), flush=True)
    except BaseException as exc:
        manifest.update(status='failed', error=repr(exc))
        raise
    finally:
        manifest['elapsed_seconds'] = time.perf_counter() - start
        path.write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
