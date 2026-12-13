import numpy as np
import pandas as pd
import pytest
from creditrisk.data import simulate, split, FEATURES
from creditrisk.woe import WOEEncoder
from creditrisk.metrics import evaluate, stability
from creditrisk.pipeline import run


def test_simulation_reproducible():
    a,b=simulate(1000),simulate(1000)
    pd.testing.assert_frame_equal(a,b)
    assert a.applicant_id.is_unique
    assert set(a.default_12m.unique())=={0,1}
    assert 'default_12m' not in FEATURES and 'applicant_id' not in FEATURES


def test_maturity_and_disjoint_splits():
    a,b,c=split(simulate())
    assert a.month.max()+12 < b.month.min()
    assert b.month.max()+12 < c.month.min()
    assert not set(a.applicant_id)&set(b.applicant_id)
    assert not set(b.applicant_id)&set(c.applicant_id)


def test_woe_missing_extreme_and_iv():
    x=pd.DataFrame({'a':[1,2,3,4,np.nan,6,7,8]})
    e=WOEEncoder().fit(x,[0,0,0,0,1,1,1,1])
    assert e.iv_['a']>=0
    assert np.isfinite(e.transform(pd.DataFrame({'a':[-100,100,np.nan]}))).all().all()
    with pytest.raises(ValueError): WOEEncoder().fit(x,[1]*8)


def test_woe_does_not_learn_from_transform():
    x=pd.DataFrame({'a':[1,2,3,4]})
    e=WOEEncoder().fit(x,[0,0,1,1]); before=e.edges_['a'].copy()
    e.transform(pd.DataFrame({'a':[999]}))
    np.testing.assert_array_equal(e.edges_['a'],before)


def test_metrics_known_answer():
    r=evaluate([0,0,1,1],[.1,.2,.8,.9],.5)
    assert r['roc_auc']==r['gini']==r['ks']==r['precision']==r['recall']==1
    assert r['brier']==pytest.approx(.025)


def test_stability():
    a=np.arange(100,dtype=float)
    assert stability(a,a)==pytest.approx(0)
    assert stability(a,a+100)>0
    assert np.isfinite(stability(a,np.r_[a,np.nan]))


def test_end_to_end(tmp_path):
    cfg=dict(n=5000,seed=42,train_months=12,calibration_months=6,threshold=.15)
    r=run(cfg,tmp_path,explain=False)
    assert r['champion']==max(r['selection_metrics'],key=lambda x:r['selection_metrics'][x]['roc_auc'])
    for f in ['metrics.json','woe_bins.csv','scorecard_points.csv','test_predictions.csv','validation.png']:
        assert (tmp_path/f).stat().st_size>0
    p=pd.read_csv(tmp_path/'test_predictions.csv')
    assert p.calibrated_pd.between(0,1).all()
    assert p.month.min()>=42
    assert p.applicant_id.is_unique
    assert 0<=r['champion_calibrated']['roc_auc']<=1
