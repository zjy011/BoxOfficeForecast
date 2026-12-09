"""Post-hoc paired inference from saved test predictions; never trains/selects models.

python scripts/statistical_comparison.py --output-dir outputs/statistical_comparison
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Fixed comparisons, declared before computing any inference results.
PAIRS = [('lr_baseline', 'ensemble_tabular'),
         ('ensemble_tabular', 'ensemble_within2x'),
         ('ensemble_within2x', 'ensemble_residual'),
         ('ensemble_tabular', 'ensemble_residual')]


def align_predictions(frames):
    """Align complete test cohorts by ID; reject silently intersected/dropped rows."""
    aligned, reference = {}, None
    for name, frame in frames.items():
        d = frame.loc[frame['split'].eq('test')].copy()
        if d.empty or d.tmdb_id.isna().any() or d.tmdb_id.duplicated().any():
            raise ValueError(f'{name}: missing/duplicate test IDs')
        d = d.sort_values('tmdb_id').reset_index(drop=True)
        values = d[['y_true', 'y_pred']].to_numpy(float)
        if not np.isfinite(values).all() or (values[:, 0] <= 0).any():
            raise ValueError(f'{name}: non-finite predictions or non-positive labels')
        d['release_date'] = pd.to_datetime(d.release_date, errors='raise')
        if d.release_date.isna().any():
            raise ValueError(f'{name}: missing dates')
        if reference is not None:
            if d.tmdb_id.tolist() != reference.tmdb_id.tolist():
                raise ValueError(f'{name}: test cohort differs')
            if not np.allclose(d.y_true, reference.y_true, rtol=1e-10, atol=1e-6):
                raise ValueError(f'{name}: true labels differ')
            if not d.release_date.equals(reference.release_date):
                raise ValueError(f'{name}: release dates differ')
        reference = d if reference is None else reference
        aligned[name] = d
    return aligned


def holm_adjust(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result


def wilson_interval(hits, n):
    z = 1.959963984540054
    p = hits / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return center-half, center+half


def paired_samples(sq_a, sq_b, hit_a, hit_b, groups, n_boot, seed):
    """Movie-paired bootstrap + whole-release-quarter cluster bootstrap sensitivity."""
    rng = np.random.default_rng(seed)
    n = len(sq_a)
    iid = np.empty((n_boot, 2))
    permutation_extreme = 0
    sq_delta = sq_b - sq_a
    observed = abs(sq_delta.mean())
    for start in range(0, n_boot, 128):
        stop = min(start+128, n_boot)
        idx = rng.integers(n, size=(stop-start, n))
        iid[start:stop, 0] = np.sqrt(sq_b[idx].mean(1))-np.sqrt(sq_a[idx].mean(1))
        iid[start:stop, 1] = (hit_b[idx]-hit_a[idx]).mean(1)
        signs = rng.integers(2, size=(stop-start, n), dtype=np.int8)*2-1
        permuted = (signs*sq_delta).mean(1)
        permutation_extreme += int((np.abs(permuted) >= observed-1e-14).sum())
    # Sample whole quarters with replacement, preserving all model pairs within each quarter.
    group_ids, inverse = np.unique(groups, return_inverse=True)
    ng = len(group_ids)
    count = np.bincount(inverse)
    a_sum = np.bincount(inverse, weights=sq_a)
    b_sum = np.bincount(inverse, weights=sq_b)
    hit_delta = np.bincount(inverse, weights=hit_b-hit_a)
    idx = rng.integers(ng, size=(n_boot, ng))
    denom = count[idx].sum(1)
    cluster = np.column_stack([np.sqrt(b_sum[idx].sum(1)/denom)-np.sqrt(a_sum[idx].sum(1)/denom),
                               hit_delta[idx].sum(1)/denom])
    p_rmsle = (permutation_extreme+1)/(n_boot+1)
    discordant = hit_b-hit_a
    wins, losses = int((discordant > 0).sum()), int((discordant < 0).sum())
    p_hit = binomtest(wins, wins+losses, p=0.5).pvalue if wins+losses else 1.0
    return iid, cluster, [p_rmsle, float(p_hit)], ng


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT/'outputs/stage4_residual/predictions')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resamples', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=441)
    args = parser.parse_args()
    if args.resamples < 1000 or (args.output_dir.exists() and any(args.output_dir.iterdir())):
        parser.error('Use >=1000 resamples and a new empty output directory')
    names = list(dict.fromkeys(n for pair in PAIRS for n in pair))
    paths = {n: args.input_dir/f'{n}.csv' for n in names}
    data = align_predictions({n: pd.read_csv(p) for n,p in paths.items()})
    reference = data[names[0]]
    canonical = pd.read_csv(ROOT/'data/splits/test_raw.csv').sort_values('tmdb_id').reset_index(drop=True)
    if canonical.tmdb_id.tolist() != reference.tmdb_id.tolist():
        raise ValueError('Predictions differ from the official test cohort')
    if not np.allclose(canonical.revenue_nominal, reference.y_true, rtol=1e-10, atol=1e-6):
        raise ValueError('Predictions use different target units/labels')
    groups = reference.release_date.dt.to_period('Q').astype(str).to_numpy()
    summaries, scores = [], {}
    for name,d in data.items():
        sq = (np.log1p(np.clip(d.y_pred.to_numpy(),0,None))-np.log1p(d.y_true.to_numpy()))**2
        hit = (np.abs(np.log(np.clip(d.y_pred.to_numpy(),1e-9,None)/d.y_true.to_numpy())) <= np.log(2)).astype(int)
        scores[name] = (sq,hit)
        lo,hi = wilson_interval(int(hit.sum()),len(hit))
        summaries.append({'model':name,'n_test':len(hit),'RMSLE':float(np.sqrt(sq.mean())),
                          'within_2x':float(hit.mean()),'within_2x_count':int(hit.sum()),
                          'within_2x_Wilson95_low':lo,'within_2x_Wilson95_high':hi})
    rows = []
    family_size = len(PAIRS)*2
    for pair_idx,(a,b) in enumerate(PAIRS):
        sq_a,hit_a = scores[a]
        sq_b,hit_b = scores[b]
        iid,cluster,pvalues,ng = paired_samples(sq_a,sq_b,hit_a,hit_b,groups,args.resamples,args.seed+pair_idx)
        for j,metric in enumerate(['RMSLE','within_2x']):
            diff = float(np.sqrt(sq_b.mean())-np.sqrt(sq_a.mean())) if j==0 else float((hit_b-hit_a).mean())
            low,high = np.quantile(iid[:,j],[0.025,0.975])
            clow,chigh = np.quantile(cluster[:,j],[0.025,0.975])
            flow,fhigh = np.quantile(iid[:,j],[0.025/family_size,1-0.025/family_size])
            rows.append({'reference':a,'candidate':b,'metric':metric,'difference_B_minus_A':diff,
                         'movie_bootstrap_95_low':low,'movie_bootstrap_95_high':high,
                         'quarter_bootstrap_95_low':clow,'quarter_bootstrap_95_high':chigh,
                         'movie_familywise95_low':flow,'movie_familywise95_high':fhigh,
                         'p_raw':pvalues[j], 'n_quarters':ng})
    result = pd.DataFrame(rows)
    result['p_Holm_8_tests'] = holm_adjust(result.p_raw)
    result['reject_after_Holm_0.05'] = result.p_Holm_8_tests < 0.05
    args.output_dir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(summaries).to_csv(args.output_dir/'model_metrics.csv',index=False)
    result.to_csv(args.output_dir/'paired_comparisons.csv',index=False)
    # Report percentage-point changes, while machine-readable CSVs use proportions.
    display = []
    for r in result.to_dict('records'):
        scale = 100 if r['metric']=='within_2x' else 1
        display.append({'A':r['reference'],'B':r['candidate'],'metric':r['metric']+(' (pp)' if scale==100 else ''),
                        'B-A':round(scale*r['difference_B_minus_A'],4),
                        'paired 95% CI':f"[{scale*r['movie_bootstrap_95_low']:.4f}, {scale*r['movie_bootstrap_95_high']:.4f}]",
                        'quarter 95% CI':f"[{scale*r['quarter_bootstrap_95_low']:.4f}, {scale*r['quarter_bootstrap_95_high']:.4f}]",
                        'Holm p':round(r['p_Holm_8_tests'],4)})
    lines=['# Statistical comparison of current final models','',
           f'Post-hoc analysis of {len(reference)} official test films using {args.resamples:,} resamples (seed {args.seed}). '
           'No models were retrained or reselected. Four model pairs and two metrics define one family of eight tests.','',
           '## Model scores','',pd.DataFrame(summaries).round(6).to_markdown(index=False),'',
           '## Paired differences','',
           'All differences are B minus A: negative RMSLE is better; positive within-2x is better. '
           'Within-2x changes below are percentage points (pp).', '',pd.DataFrame(display).to_markdown(index=False),'',
           '## Method and interpretation','',
           '- Align all films by test split and TMDB ID; reject differing IDs, dates, targets or non-finite values.',
           '- Resample the same movies jointly for both models; report percentile 95% confidence intervals.',
           '- RMSLE p-values use a two-sided Monte Carlo paired model-label swap test on squared log errors '
           'with the add-one correction. Within-2x uses the exact two-sided McNemar test via the discordant-pair binomial distribution.',
           '- Apply Holm correction jointly across all eight p-values. CSV also reports conservative '
           'Bonferroni familywise-95% bootstrap intervals; ordinary 95% intervals are unadjusted.',
           '- Whole-release-quarter cluster bootstrap intervals are a sensitivity analysis for dependence among '
           'movies released close together. They do not account for all franchise or cross-quarter dependence.',
           '- Individual within-2x proportions have Wilson 95% intervals, assuming independent films. '
           'A point estimate below 50% does not establish performance above the majority target.',
           '- These are conditional comparisons of already fitted models on a repeatedly inspected test cohort. '
           'They omit training/selection uncertainty, do not restore an untouched holdout, and are not causal feature-effect estimates. '
           'Cluster intervals and iid p-values use different assumptions; interpret both, not only a significance flag.','',
           '## Evidence-based conclusions','']
    for a,b in PAIRS:
        pair=result[(result.reference==a)&(result.candidate==b)]
        for r in pair.to_dict('records'):
            favorable = r['difference_B_minus_A']<0 if r['metric']=='RMSLE' else r['difference_B_minus_A']>0
            direction = 'improvement' if favorable else 'deterioration or no improvement'
            evidence = 'detectable after Holm correction under movie-level assumptions' if r['reject_after_Holm_0.05'] else 'not established after Holm correction'
            lines.append(f"- {b} vs {a}, {r['metric']}: observed {direction}; difference {r['difference_B_minus_A']:+.6f}; {evidence}.")
    (args.output_dir/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest={'n_test':len(reference),'resamples':args.resamples,'seed':args.seed,'pairs':PAIRS,
              'family_size':family_size,'analysis':'post-hoc; no model/feature selection',
              'inputs_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()},
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(pd.DataFrame(display).to_string(index=False))
    print(f'Report saved to {args.output_dir / "report.md"}')


if __name__=='__main__':
    main()
