"""Check pairing, inference edge cases and multiplicity correction."""
import numpy as np
import pandas as pd
import pytest

from scripts.statistical_comparison import align_predictions, holm_adjust, paired_samples, wilson_interval


def frame():
    return pd.DataFrame({'split':['test','test','val'],'tmdb_id':[1,2,3],
                         'y_true':[10.,20.,30.],'y_pred':[11.,21.,31.],
                         'release_date':['2022-01-01','2022-04-01','2020-01-01']})


def test_aligns_by_movie_id_and_excludes_validation():
    result=align_predictions({'a':frame(),'b':frame().iloc[::-1]})
    assert result['a'].tmdb_id.tolist()==[1,2]
    pd.testing.assert_frame_equal(result['a'],result['b'])


@pytest.mark.parametrize('problem',['missing','duplicate','label','date'])
def test_rejects_incomparable_prediction_files(problem):
    changed=frame()
    if problem=='missing': changed=changed.iloc[1:]
    if problem=='duplicate': changed.loc[1,'tmdb_id']=1
    if problem=='label': changed.loc[0,'y_true']=999.
    if problem=='date': changed.loc[0,'release_date']='2023-01-01'
    with pytest.raises(ValueError): align_predictions({'a':frame(),'b':changed})


def test_holm_adjustment_known_example():
    np.testing.assert_allclose(holm_adjust([.04,.01,.03]),[.06,.03,.06])


def test_perfect_improvement_and_identical_models():
    one=np.ones(40)
    zero=np.zeros(40)
    groups=np.repeat(np.arange(4),10)
    iid,cluster,p,ng=paired_samples(one,zero,zero,one,groups,1000,441)
    np.testing.assert_allclose(iid,np.tile([-1.,1.],(1000,1)))
    np.testing.assert_allclose(cluster,iid)
    assert ng==4 and p[0]<.01 and p[1]<.01
    iid,cluster,p,_=paired_samples(one,one,zero,zero,groups,1000,441)
    assert not iid.any() and not cluster.any() and p==[1.,1.]


def test_majority_not_established_near_half():
    low,high=wilson_interval(49,100)
    assert low<.49<.5<high
