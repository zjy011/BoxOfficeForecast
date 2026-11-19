"""Integrity checks for the selected release and the evaluation handoff."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.reproduce_final import verify_inputs

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'outputs/tabular_legacy'


def test_release_inputs_and_selected_parameters_match():
    manifest = json.loads((BUNDLE / 'manifest.json').read_text())
    verify_inputs(manifest['input_sha256'])
    selection = json.loads((BUNDLE / 'selection.json').read_text())
    meta = json.loads((BUNDLE / 'predictions/lgbm_tabular.json').read_text())
    assert meta['params'] == selection['point_params']['lgbm_tabular']
    assert meta['protocol'] == 'recent_holdout_temporal_cv_v2'
    assert meta['model_refitted_after_calibration'] is False


def test_release_predictions_and_cohorts_are_consistent():
    membership = pd.read_csv(BUNDLE / 'split_membership.csv')
    fitting = set(membership[membership.role == 'development'].tmdb_id)
    calibration = set(membership[membership.role == 'calibration'].tmdb_id)
    assert len(fitting) == 10366 and len(calibration) == 651
    reference_keys = None
    for p in (BUNDLE / 'predictions').glob('*.csv'):
        d = pd.read_csv(p)
        assert d.groupby('split').size().to_dict() == {'test': 2007, 'val': 775}
        assert not d.duplicated(['split','tmdb_id']).any()
        assert np.isfinite(d[['y_true','y_pred','lo','hi']].to_numpy()).all()
        assert ((d.lo <= d.y_pred) & (d.y_pred <= d.hi)).all()
        assert fitting.isdisjoint(d.tmdb_id)
        keys = d[['split','tmdb_id']]
        if reference_keys is not None:
            pd.testing.assert_frame_equal(reference_keys, keys)
        reference_keys = keys
    assert reference_keys is not None


def test_time_audit_and_handoff_paths():
    audit = pd.read_csv(BUNDLE / 'time_audit.csv')
    assert not audit[['same_day_or_future_source','immature_source_labels']].to_numpy().any()
    handoff = json.loads((BUNDLE / 'handoff.json').read_text())
    assert handoff['primary_point_model'] == 'lgbm_tabular'
    for relative in handoff['required_artifacts']:
        assert (BUNDLE / relative).is_file(), relative


def test_input_mismatch_is_rejected_before_training(tmp_path):
    p = tmp_path / 'features.csv'
    p.write_text('original\n')
    expected = {'features.csv': hashlib.sha256(p.read_bytes()).hexdigest()}
    verify_inputs(expected, tmp_path)
    p.write_text('different\n')
    with pytest.raises(ValueError, match='Input snapshot mismatch'):
        verify_inputs(expected, tmp_path)
