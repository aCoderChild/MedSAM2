"""Numerical contracts that predate the shared research modules."""
import numpy as np
from experiments.representation.run_linear_probe import metrics, prepare_gt

def test_surface_conventions():
    truth=np.zeros((9,9),dtype=np.uint8)
    truth[3,3]=1
    pred=np.roll(truth,1,axis=0)
    scores=metrics(pred,truth,(3.,1.),prepared=prepare_gt(truth,(3.,1.)))
    assert scores["lv_cavity_hd95"]==3
    assert scores["lv_cavity_nsd"]==scores["lv_cavity_boundary_f1"]==0
    assert scores["myocardium_dice"]==1
    assert scores["myocardium_hd95"]==0
    assert scores["hard_background_fpr"]==0
    assert metrics(pred,truth,(2.,1.))["lv_cavity_nsd"]==1
    assert np.isnan(metrics(pred*0,truth,(3.,1.))["lv_epi_hd95"])
