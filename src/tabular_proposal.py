"""Keep the proposal's supplied splits and assign separate validation roles."""
import json

import pandas as pd

from . import config
from .tabular_protocol import _eligible, partitions

PROTOCOL = 'proposal_chronological_70_15_15'


def proposal_partitions(sets):
    val = sets['val']
    if val.empty:
        raise ValueError('The original validation split is required')
    # Keep complete release dates together at the midpoint of the original val.
    start = val.release_date.iloc[len(val) // 2]
    fit, calibration, fit_cutoff, test_cutoff, lag = partitions(sets, calibration_start=start)
    tuning = val.loc[_eligible(val, start, lag)].reset_index(drop=True)
    if tuning.empty:
        raise ValueError('No eligible tuning films before the calibration period')
    return fit, tuning, calibration, fit_cutoff, start, test_cutoff, lag


def write_proposal_audit(sets, plan):
    fit, tuning, calibration, fit_cutoff, start, test_cutoff, lag = plan
    rows = []
    for name, source, cutoff in [('fit_to_validation', fit, fit_cutoff),
                                 ('tuning_to_calibration', tuning, start),
                                 ('calibration_to_test', calibration, test_cutoff)]:
        violations = int((~_eligible(source, cutoff, lag)).sum())
        if violations:
            raise ValueError(f'Unavailable labels at {name}')
        rows.append({'boundary': name, 'n_source': len(source), 'latest_release': source.release_date.max(),
                     'cutoff': cutoff, 'unavailable_labels': violations})
    pd.DataFrame(rows).to_csv(config.OUTPUTS / 'time_audit.csv', index=False)
    members = pd.concat([sets[k][['tmdb_id', 'release_date']].assign(input_split=k)
                         for k in ('train', 'val', 'test')], ignore_index=True)
    members['role'] = 'excluded_label_unavailable'
    for role, frame in [('fit', fit), ('tuning', tuning), ('calibration', calibration), ('test', sets['test'])]:
        members.loc[members.tmdb_id.isin(frame.tmdb_id), 'role'] = role
    members.to_csv(config.OUTPUTS / 'split_membership.csv', index=False)
    info = {'protocol': PROTOCOL, 'original_sizes': {k: len(v) for k, v in sets.items()},
            'fit_count': len(fit), 'tuning_count': len(tuning), 'calibration_count': len(calibration),
            'fit_cutoff': str(fit_cutoff.date()), 'calibration_start': str(start.date()),
            'test_cutoff': str(test_cutoff.date()), 'label_lag_days': lag,
            'validation_output': 'all original validation films, including unavailable labels for retrospective reporting',
            'no_refit_after_calibration': True}
    (config.OUTPUTS / 'protocol.json').write_text(json.dumps(info, indent=2) + '\n')
    return info
