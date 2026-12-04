"""Regression tests for the trust-attribution and D1/D3 double-counting fixes."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smartagri.model import SmartAgriModel
from smartagri.shocks import ShockEvent, damage_fraction


def test_drought_and_compound_damage_are_not_added():
    """Where D1 and D3 hit the same county, only the larger damage counts."""
    m = SmartAgriModel("baseline", seed=5, n_farmers=40, seasons=1)
    for f in m.farmers:
        f.decide_adoption = lambda *args: None
        f.mode.update(T1="none", T2="none", T3="none")
    drawn = []
    original = m.shockgen.draw_season

    def capture(*args, **kwargs):
        drawn.extend(original(*args, **kwargs))
        return drawn

    m.shockgen.draw_season = capture
    m.step(1, force_shocks=["D1", "D3"])
    stage = m.cfg["params"]["loss"]["stage_vulnerability"]
    both = 0
    for f in m.farmers:
        d = {ev.shock_id: damage_fraction(
            ev, f.county, f.terrain, stage,
            m.disrupt_spec[ev.shock_id]["model"], float(f.irrigation))
            for ev in drawn}
        if d["D1"] > 0 and d["D3"] > 0:
            both += 1
            assert f.loss_history[-1] == pytest.approx(min(max(d["D1"], d["D3"]), 1.0))
    assert both > 0


def test_trust_penalties_apply_only_to_farmers_using_the_technology():
    m = SmartAgriModel("baseline", seed=3, n_farmers=12, seasons=1)
    m._pop_index = {g.uid: g for g in m.farmers}
    late_flood = [ShockEvent(shock_id="D2", name_en="flood",
                             family="hydro-meteorological", severity=0.5,
                             warning_lead_days=0.3)]
    non, user, t1 = m.farmers[:3]
    non.mode.update(T1="none", T2="none", T3="none")
    user.mode.update(T1="none", T2="none", T3="service")
    t1.mode.update(T1="service", T2="none", T3="none")
    for f in (non, user, t1):
        f.trust = 0.55
        m._update_beliefs(f, late_flood, 0.0)
    tr = m.cfg["params"]["behaviour"]["trust"]
    # a non-adopter has no service to fail and receives no warning
    assert non.trust == pytest.approx(0.55)
    assert user.trust == pytest.approx(0.55 - tr["loss_on_service_failure"])
    # only the T1 user also bears the late-warning penalty
    assert t1.trust < user.trust
