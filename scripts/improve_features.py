"""Build an isolated feature handoff under the official fit/tuning protocol.

No calibration/test labels are scored or used for feature selection here.
Run: python scripts/improve_features.py --output-dir outputs/features_v2 --jobs 4
Then set BOF_FEATURES_DIR to outputs/features_v2/features for stages 3 and 4.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config
from src.features import build_features, candidate_columns, groups_of, history_features
from src.models import load_feature_sets, make_lgb_analysis, xy
from src.schema import load_split
from src.tabular_proposal import proposal_partitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if args.jobs < 1 or (out.exists() and any(out.iterdir())):
        parser.error('Use positive jobs and a new empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    feature_dir = out / 'features'
    feature_dir.mkdir()
    old = load_feature_sets()
    fit, tuning, calibration, *boundaries = proposal_partitions(old)
    fit_ids, tune_ids = set(fit.tmdb_id), set(tuning.tmdb_id)
    assert not fit_ids & tune_ids
    assert not (fit_ids | tune_ids) & set(calibration.tmdb_id)
    raw = {s: load_split(config.SPLITS / f'{s}_raw.csv') for s in old}
    vocab_fit = raw['train'].loc[raw['train'].tmdb_id.isin(fit_ids)]
    sets, vocab = build_features(**raw, vocabulary_train=vocab_fit, include_support=True, shrinkage=5.0)
    fitted = sets['train'].loc[sets['train'].tmdb_id.isin(fit_ids)]
    tuned = sets['val'].loc[sets['val'].tmdb_id.isin(tune_ids)]
    base = candidate_columns(sets['train'])
    support = [c for c in base if c.endswith('_revenue_count') or c.endswith('_missing') and c.startswith('hist_')]
    shrunk = [c for c in base if c.endswith('_mean_shrunk')]
    ordinary = [c for c in base if c not in support + shrunk]
    variants = {'fit_vocab_baseline': ordinary,
                'history_support': ordinary + support,
                'history_support_shrink5': ordinary + support + shrunk}

    def score(cols):
        model = make_lgb_analysis().fit(*xy(fitted, cols))
        return float(np.sqrt(np.mean((model.predict(xy(tuned, cols)[0]) - tuned.log_revenue.to_numpy()) ** 2)))

    rows = []
    original_cols = json.loads((config.FEATURES / 'selected_features.json').read_text())['columns']
    oldfit = old['train'].loc[old['train'].tmdb_id.isin(fit_ids)]
    oldtune = old['val'].loc[old['val'].tmdb_id.isin(tune_ids)]
    reference = make_lgb_analysis().fit(*xy(oldfit, original_cols))
    ref_score = float(np.sqrt(np.mean((reference.predict(xy(oldtune, original_cols)[0]) - oldtune.log_revenue) ** 2)))
    rows.append({'variant': 'original_handoff_reference', 'n_features': len(original_cols), 'tuning_RMSLE': ref_score})
    for name, cols in variants.items():
        value = score(cols)
        rows.append({'variant': name, 'n_features': len(cols), 'tuning_RMSLE': value})
        print(f'{name}: {len(cols)} columns, tuning RMSLE {value:.6f}', flush=True)
    # Prefer fewer features unless the richer representation improves by >= 0.001.
    chosen = 'fit_vocab_baseline'
    best = rows[1]['tuning_RMSLE']
    for row in rows[2:]:
        if row['tuning_RMSLE'] < best - 0.001:
            chosen, best = row['variant'], row['tuning_RMSLE']
    selected = variants[chosen].copy()
    trial_rows, removed = [], []
    # Fixed bounded backward elimination; do not adjust this rule based on test scores.
    for step in range(3):
        groups = groups_of(selected)
        names = list(groups)
        designs = [[c for c in selected if c not in groups[g]] for g in names]
        values = Parallel(n_jobs=args.jobs)(delayed(score)(cols) for cols in designs)
        for g, value in zip(names, values):
            trial_rows.append({'round': step + 1, 'removed_group': g, 'tuning_RMSLE': value,
                               'delta_vs_current': value - best})
        winner = int(np.argmin(values))
        if values[winner] >= best - 0.001:
            break
        removed.append(names[winner])
        selected, best = designs[winner], values[winner]
        print(f'Remove {names[winner]}: tuning RMSLE {best:.6f}', flush=True)

    # Lock all decisions before any downstream calibration or test scoring.
    selection = {'columns': selected, 'selected_groups': list(groups_of(selected)),
                 'dropped_groups': removed, 'representation': chosen, 'tuning_RMSLE_selected': best,
                 'protocol': 'proposal_chronological_70_15_15',
                 'selection_rule': 'fit-only vocabulary; early tuning only; min gain 0.001; at most 3 group removals',
                 'n_fit': len(fitted), 'n_tuning': len(tuned),
                 'calibration_labels_used_for_selection': False, 'test_labels_used_for_selection': False}
    (feature_dir / 'selected_features.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    pd.DataFrame(rows).to_csv(out / 'feature_comparison.csv', index=False)
    pd.DataFrame(trial_rows).to_csv(out / 'group_ablation.csv', index=False)
    pd.concat([fitted[['tmdb_id', 'release_date']].assign(role='fit'),
               tuned[['tmdb_id', 'release_date']].assign(role='tuning')]).to_csv(out / 'selection_membership.csv', index=False)
    # Perturb unavailable revenue to check the added support/shrinkage features as well.
    allm = pd.concat(list(raw.values()), ignore_index=True)
    baseline = history_features(allm, include_support=True)
    audit = []
    for q in (0.3, 0.6, 0.95):
        cutoff = allm.release_date.quantile(q)
        changed = allm.copy()
        changed.loc[changed.release_date > cutoff - pd.Timedelta(days=180), 'revenue'] = 9e12
        recomputed = history_features(changed, include_support=True)
        keep = allm.release_date <= cutoff
        passed = np.allclose(baseline.loc[keep], recomputed.loc[keep], equal_nan=True)
        if not passed:
            raise RuntimeError('Extended history leakage check failed')
        audit.append({'cutoff': str(cutoff), 'n_checked': int(keep.sum()), 'features_unchanged': bool(passed)})
    pd.DataFrame(audit).to_csv(out / 'leakage_checks.csv', index=False)
    for s, d in sets.items():
        assert d.tmdb_id.tolist() == old[s].tmdb_id.tolist()
        d.to_csv(feature_dir / f'{s}_features.csv', index=False)
    manifest = {'feature_columns': base, 'selected_columns': selected, 'vocabulary_fit_count': len(vocab_fit),
                'vocabulary_fit_ids': sorted(int(i) for i in fit_ids), 'vocabulary': vocab,
                'labels': ['revenue', 'log_revenue'], 'history_lag_days': 180, 'shrinkage': 5.0,
                'support_count_unit': 'eligible entity-film appearances, summed across actors/entities',
                'history_mode': 'rolling; includes eligible earlier validation/test revenues',
                'selection_protocol': selection,
                'source_sha256': {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in
                                  ['scripts/improve_features.py', 'src/features.py', 'src/config.py']}}
    (feature_dir / 'feature_manifest.json').write_text(json.dumps(manifest, indent=2, default=str), encoding='utf-8')
    report = ['# Feature engineering v2', '',
              'Fit-only vocabularies (9,143 films); selection uses 791 early validation films. '
              'Late validation is reserved for calibration. Test labels were not scored during feature selection.', '',
              pd.DataFrame(rows).to_markdown(index=False), '',
              f'Locked representation: {chosen}. Selected {len(selected)} features; removed groups: {removed}. '
              f'Final tuning RMSLE: {best:.6f}.', '',
              'New candidates measure eligible historical revenue sample sizes/missingness and shrink entity means '
              'towards the eligible past-film global mean with a fixed pseudocount of 5. '
              'The prior obeys the same strict earlier-release and 180-day rules.', '',
              'All 3 extended-history perturbation checks passed. Budget handling remains log-budget plus missingness; '
              'no speculative budget imputation was introduced.', '',
              'These are tuning results, not independent generalization estimates. '
              'The existing test cohort has been inspected previously. Snapshot metadata limitations still apply.']
    (out / 'report.md').write_text('\n'.join(report), encoding='utf-8')
    print(f'Feature handoff saved to {feature_dir}', flush=True)


if __name__ == '__main__':
    main()
