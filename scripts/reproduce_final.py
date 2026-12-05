"""Refit the archived tabular models and verify their published predictions.

Run: python scripts/reproduce_final.py --output-dir outputs/tabular_reproduced
The archived bundle supplies the locked parameters and reference predictions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify_inputs(expected, root=ROOT):
    for name, digest in expected.items():
        path = root / name
        if not path.is_file():
            raise ValueError(f'Input snapshot mismatch: {name}. Use the feature snapshot recorded in the bundle.')
        content = path.read_bytes()
        hashes = {hashlib.sha256(content).hexdigest()}
        # Git may check text files out with CRLF when core.autocrlf=true.  The
        # release manifests record canonical LF blob bytes, so accept that
        # byte-equivalent checkout without weakening content verification.
        if path.suffix.lower() in {'.csv', '.json', '.md', '.txt', '.py'}:
            hashes.add(hashlib.sha256(content.replace(b'\r\n', b'\n')).hexdigest())
        if digest not in hashes:
            raise ValueError(f'Input snapshot mismatch: {name}. Use the feature snapshot recorded in the bundle.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=ROOT / 'outputs/tabular_legacy')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    bundle, out = args.bundle.resolve(), args.output_dir.resolve()
    if out == bundle or bundle in out.parents:
        parser.error('Use an output directory outside the read-only release bundle')
    if out.exists() and any(out.iterdir()):
        parser.error('Use a new empty output directory')
    release = json.loads((bundle / 'manifest.json').read_text())
    verify_inputs(release['input_sha256'])
    from src import config
    if config.RUN or not config.FEATURE_SELECTION or config.INFLATION != release['inflation']:
        parser.error('Use the default feature selection and inflation configuration')
    if config.SEED != release['seed']:
        parser.error('The random seed differs from the release bundle')
    config.N_JOBS = args.jobs
    config.OUTPUTS, config.PRED, config.ANALYSIS = out, out / 'predictions', out / 'analysis'
    out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import pandas as pd
    from joblib import dump
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from src.features import feature_columns
    from src.models import LGB_BASE, linear_pipeline, load_feature_sets
    from src.tabular_optimization import PROTOCOL, recent_sets, calendar_folds, write_audit
    from src.tabular_protocol import partitions, run_point, run_quantile
    from evaluate import evaluate, to_markdown

    selected = json.loads((bundle / 'selection.json').read_text())
    sets = recent_sets(load_feature_sets())
    dev, cal, *_ = partitions(sets)
    write_audit(sets, dev, cal, calendar_folds(dev))
    cols = feature_columns(dev)
    if cols != json.loads((bundle / 'selected_features.json').read_text())['columns']:
        raise ValueError('Selected feature order differs from the release')
    baseline = ['log_budget', 'budget_missing', 'year', 'month', 'weekday'] + [c for c in dev if c.startswith('genre_')]
    factories = {
        'lr_baseline': lambda **p: linear_pipeline(LinearRegression(**p)),
        'ridge_tabular': lambda **p: linear_pipeline(Ridge(**p)),
        'rf_tabular': lambda **p: RandomForestRegressor(random_state=config.SEED, n_jobs=1, **p),
        'lgbm_tabular': lambda **p: LGBMRegressor(**LGB_BASE, **p),
    }
    extra = {'protocol': PROTOCOL, 'calibration_months': 24, 'cv_months': 24,
             'val_output_scope': 'recent reserved holdout; excludes final fit rows',
             'reproduction': 'locked release parameters; no model selection'}
    start = time.perf_counter()
    status = {'status': 'running', 'release_bundle': str(bundle), 'input_sha256': release['input_sha256'],
              'protocol': PROTOCOL, 'seed': config.SEED,
              'commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()}
    try:
        for name, factory in factories.items():
            print(f'Refitting {name}', flush=True)
            params = {} if name == 'lr_baseline' else selected['point_params'][name]
            _, _, model = run_point(name, factory, params, sets, baseline if name == 'lr_baseline' else cols,
                                    'tabular', extra_meta=extra)
            if name == 'lgbm_tabular':
                (out / 'models').mkdir(exist_ok=True)
                dump(model, out / 'models/lgbm_tabular.joblib', compress=3)
        def make_quantile(alpha, quantile_params):
            return LGBMRegressor(objective='quantile', alpha=alpha, **LGB_BASE, **quantile_params[str(alpha)])
        run_quantile('lgbm_quantile_tabular', make_quantile, {'quantile_params': selected['quantile_params']},
                     sets, cols, 'tabular', extra_meta={**extra, 'quantile_tuning_metric': 'development CV pinball loss'})
        rows = []
        for p in sorted(config.PRED.glob('*.csv')):
            old = pd.read_csv(bundle / 'predictions' / p.name)
            new = pd.read_csv(p)
            if not old[['split','tmdb_id']].equals(new[['split','tmdb_id']]):
                raise ValueError(f'Prediction population differs: {p.name}')
            np.testing.assert_allclose(old.y_true, new.y_true, rtol=1e-12)
            np.testing.assert_allclose(old[['y_pred','lo','hi']], new[['y_pred','lo','hi']], rtol=1e-8, atol=1e-6)
            rows.append({'model': p.stem, 'n': len(new), 'predictions_match': True,
                         'max_abs_log_prediction_delta': float(np.max(np.abs(
                             np.log1p(old.y_pred.clip(lower=0)) - np.log1p(new.y_pred.clip(lower=0)))))})
        pd.DataFrame(rows).to_csv(out / 'reproduction_checks.csv', index=False)
        summary = evaluate(config.PRED)
        summary.to_csv(out / 'model_comparison.csv')
        (out / 'model_comparison.md').write_text(to_markdown(summary) + '\n')
        verify_inputs(release['input_sha256'])
        status.update(status='complete', n_models=len(rows), n_fit=len(dev), n_calibration=len(cal),
                      rtol=1e-8, atol=1e-6, all_predictions_match=True)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
    except BaseException as exc:
        status.update(status='failed', error=repr(exc))
        raise
    finally:
        status['elapsed_seconds'] = time.perf_counter() - start
        (out / 'reproduction.json').write_text(json.dumps(status, indent=2) + '\n')


if __name__ == '__main__':
    main()
