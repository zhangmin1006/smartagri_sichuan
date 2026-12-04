"""Ensure validation verdicts test the quantities their labels describe."""
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smartagri import validate

@pytest.mark.parametrize("service,own,verdict", [(0.10,0.30,"WARN"),(0.04,0.01,"PASS")])
def test_service_dominance_compares_with_ownership(monkeypatch,service,own,verdict):
    frame=pd.DataFrame(dict(adopt_T1=[0.1,0.1],adopt_T2=[0.1,0.1],
        adopt_T3=[service+own]*2,service_T3=[service]*2,
        effective_use_rate=[0.1]*2,mean_wait_days=[0.1,2.0],
        mean_loss_fraction=[0.1]*2,exit_rate=[0.0]*2))
    class Model:
        def __init__(self,*args,**kwargs):pass
        def run(self):pass
        def to_dataframe(self):return frame
    monkeypatch.setattr(validate,"SmartAgriModel",Model)
    monkeypatch.setattr(validate,"RESULTS",[])
    validate.v7_face()
    row=next(r for r in validate.RESULTS if r["test"]=="service is the dominant access mode for T3")
    assert row["verdict"]==verdict

def test_peak_wait_uses_run_maximum(monkeypatch):
    frame=pd.DataFrame(dict(adopt_T1=[0.1]*3,adopt_T2=[0.1]*3,
        adopt_T3=[0.2]*3,service_T3=[0.18]*3,
        effective_use_rate=[0.1]*3,mean_wait_days=[0.1,0.2,2.0],
        mean_loss_fraction=[0.1]*3,exit_rate=[0.0]*3))
    class Model:
        def __init__(self,*args,**kwargs):pass
        def run(self):pass
        def to_dataframe(self):return frame
    monkeypatch.setattr(validate,"SmartAgriModel",Model)
    monkeypatch.setattr(validate,"RESULTS",[])
    validate.v7_face()
    row=next(r for r in validate.RESULTS if "run-maximum" in r["test"])
    assert row["observed"]=="2.0 days"
    assert row["verdict"]=="PASS"
