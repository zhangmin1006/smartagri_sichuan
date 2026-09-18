"""Checks for the two mechanisms added in 0.4.0 from the interview records.

The point of each test is that the mechanism is OFF by default, fires only
when a profile switches it on, and moves outcomes in the direction the
informants describe -- not that any particular magnitude is right.
"""
import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evidence.interview_calibration import profile_configs, write_configs
from smartagri.model import SmartAgriModel

TECHS = ("T1", "T2", "T3")


def context(model, verifiability=0.8):
    state = model.sd.interface()
    return model._context(model.gov.terms(state),
                          {t: .8 for t in TECHS},
                          {t: verifiability for t in TECHS},
                          {t: 0 for t in TECHS}, state)


# ---------------------------------------------------------------------------
# Disclosure cost of being monitored (I4 P26; I3 P149/P155/P186;
# I2 P207-P210; I1 P20/P329)
# ---------------------------------------------------------------------------

def test_disclosure_is_off_by_default():
    m = SmartAgriModel(seed=7, n_farmers=12, seasons=1)
    assert context(m)["disclosure"] == {}


def test_disclosure_lowers_adoption_value_and_scales_with_verifiability():
    m = SmartAgriModel(seed=7, n_farmers=24, seasons=1)
    f = max(m.farmers, key=lambda a: a.disclosure_sensitivity)
    base = context(m)
    on = context(m)
    on["disclosure"] = {"weight": 0.02, "regulatory_reuse": 1.0}
    low_v = context(m, verifiability=0.3)
    low_v["disclosure"] = {"weight": 0.02, "regulatory_reuse": 1.0}

    v_base = f.adoption_value("T3", "service", base)
    v_on = f.adoption_value("T3", "service", on)
    v_lowv = f.adoption_value("T3", "service", low_v)
    assert v_on < v_base, "disclosure must reduce the value of being monitored"
    # Less verifiable technology exposes less, so it costs less to accept.
    assert v_on < v_lowv


def test_disclosure_sensitivity_rises_with_capability_and_scale():
    """The interviews report the CAPABLE operators refusing, not the weakest."""
    m = SmartAgriModel(seed=11, n_farmers=200, seasons=1)
    lit = np.array([f.digital_literacy for f in m.farmers])
    area = np.array([np.log(max(f.area_mu, 1.0)) for f in m.farmers])
    sens = np.array([f.disclosure_sensitivity for f in m.farmers])
    assert np.corrcoef(lit, sens)[0, 1] > 0.3
    assert np.corrcoef(area, sens)[0, 1] > 0.1
    assert sens.min() >= 0.02 and sens.max() <= 0.98


def test_trusted_data_space_lowers_disclosure_without_touching_verifiability():
    """The remedy the informants ask for is not 'switch monitoring off'."""
    cfgs = profile_configs()
    central = cfgs["interview_central"]["params"]
    trusted = cfgs["central_trusted_data_space"]["params"]
    assert (trusted["interview_assumptions"]["disclosure"]["regulatory_reuse"]
            < central["interview_assumptions"]["disclosure"]["regulatory_reuse"])
    assert (trusted["interview_assumptions"]["disclosure"]["weight"]
            == central["interview_assumptions"]["disclosure"]["weight"])
    assert trusted["contract"]["verifiability"] == central["contract"]["verifiability"]


def test_disclosure_channel_reduces_adoption_in_a_full_run(tmp_path):
    on, off = tmp_path / "on", tmp_path / "off"
    cfgs = profile_configs()
    write_configs(cfgs["interview_central"], on)
    write_configs(cfgs["central_no_disclosure"], off)
    got = {}
    for label, path in (("on", on), ("off", off)):
        totals = []
        for seed in (31, 32, 33):
            m = SmartAgriModel("baseline", seed=seed, config_dir=path,
                               n_farmers=90, seasons=8)
            m.run()
            totals.append(float(m.to_dataframe().adopt_T1.mean()))
        got[label] = float(np.mean(totals))
    assert got["on"] < got["off"]


# ---------------------------------------------------------------------------
# Demand-driven provider entry (I2 P39/P40/P167; I1 P41/P139; I5 P31)
# ---------------------------------------------------------------------------

def test_market_entry_is_off_by_default():
    m = SmartAgriModel(seed=7, n_farmers=12, seasons=1)
    assert m._market_entry_units({c: 1e6 for c in m.counties},
                                 m.sd.interface()) == 0.0


def test_entry_requires_demand_above_the_viability_floor(tmp_path):
    write_configs(profile_configs()["interview_central"], tmp_path)
    m = SmartAgriModel(seed=7, n_farmers=150, seasons=1, config_dir=tmp_path)
    floor = 500.0 * m.pop_scale
    # Below the floor nothing enters however congested the market is.
    starved = {c: floor * 0.5 for c in m.counties}
    assert m._market_entry_units(starved, m.sd.interface()) == 0.0
    # Above it, a congested county attracts capacity.
    busy = {c: floor * 20.0 for c in m.counties}
    assert m._market_entry_units(busy, m.sd.interface()) > 0.0


def test_entry_is_credited_to_the_county_that_attracted_it(tmp_path):
    write_configs(profile_configs()["interview_low"], tmp_path)
    m = SmartAgriModel(seed=7, n_farmers=150, seasons=1, config_dir=tmp_path)
    target = list(m.counties)[0]
    before = {pr.uid: pr.capacity_weight for pr in m.providers}
    demand = {c: 0.0 for c in m.counties}
    demand[target] = 200.0 * m.pop_scale * 30.0
    assert m._market_entry_units(demand, m.sd.interface()) > 0.0
    for pr in m.providers:
        if pr.county == target:
            assert pr.capacity_weight > before[pr.uid]
        else:
            assert pr.capacity_weight == before[pr.uid]


def test_entry_adds_capacity(tmp_path):
    """Entry adds capacity. By v0.4.6 that is ALL it demonstrably does.

    This test has been narrowed twice, and the narrowing is the finding.

    v0.4.0, against a fleet that was misallocated and decaying, demand-driven
    entry was worth +0.049 of T3 adoption and -3.6 days of mean wait. Once
    the fleet was made mobile and replaced (v0.4.1) that fell to +0.012, and
    once it was also correctly sized and demand made seasonal (v0.4.2-0.4.5)
    the adoption effect became statistically indistinguishable from zero:
    -0.002 with a Monte Carlo interval of [-0.011, +0.006].

    In v0.4.6, with the settlement friction moved off the boundary of its
    feasible band, the queue effect went too: peak wait 3.68 days with entry
    against 3.58 without it, i.e. entry very slightly LENGTHENS the queue.
    That is not a contradiction. Entry adds capacity, the extra capacity
    shortens the wait, the shorter wait draws in more adoption, and the
    induced demand absorbs the capacity. The loop closes on itself.

    So the assertion is now limited to the direct mechanism, because that is
    the only claim the evidence still supports. The behavioural content of
    this channel lives in the two tests above -- entry must respect the
    viability floor, and it must be credited to the county that attracted it
    -- which are the parts I2 P39/P167 and I5 P31 actually describe.

    The wider lesson is worth keeping: three quarters of this mechanism's
    original apparent value was the defect it was being measured against.
    """
    on, off = tmp_path / "on", tmp_path / "off"
    cfgs = profile_configs()
    write_configs(cfgs["interview_central"], on)
    write_configs(cfgs["central_no_market_entry"], off)
    got = {}
    for label, path in (("on", on), ("off", off)):
        cap = []
        for seed in range(20260910, 20260916):
            m = SmartAgriModel("baseline", seed=seed, config_dir=path,
                               n_farmers=150, seasons=12)
            m.run()
            cap.append(m.sd.capacity_units)
        got[label] = float(np.mean(cap))
    assert got["on"] > got["off"], "entry must add capacity"


# ---------------------------------------------------------------------------
# The T3 labour-productivity recalibration (I2 P122)
# ---------------------------------------------------------------------------

def test_t3_labour_prior_profile_isolates_the_recalibration():
    cfgs = profile_configs()
    def t3(cfg):
        return next(b["model"]["routine_benefit_per_mu"]
                    for b in cfg["tech"]["bundles"] if b["id"] == "T3")
    assert t3(cfgs["fee_anchor"]) == pytest.approx(52.0)
    assert t3(cfgs["t3_labour_prior"]) == pytest.approx(22.0)
    assert t3(cfgs["pre_interview"]) == pytest.approx(22.0)
    # Nothing else about the bundle moved.
    a = copy.deepcopy(next(b for b in cfgs["fee_anchor"]["tech"]["bundles"]
                           if b["id"] == "T3"))
    b = copy.deepcopy(next(b for b in cfgs["t3_labour_prior"]["tech"]["bundles"]
                           if b["id"] == "T3"))
    a["model"].pop("routine_benefit_per_mu")
    b["model"].pop("routine_benefit_per_mu")
    assert a == b


def test_higher_labour_saving_raises_t3_uptake(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    cfgs = profile_configs()
    write_configs(cfgs["fee_anchor"], new)
    write_configs(cfgs["t3_labour_prior"], old)
    got = {}
    for label, path in (("new", new), ("old", old)):
        vals = []
        for seed in (51, 52, 53):
            m = SmartAgriModel("baseline", seed=seed, config_dir=path,
                               n_farmers=90, seasons=8)
            m.run()
            vals.append(float(m.to_dataframe().adopt_T3.mean()))
        got[label] = float(np.mean(vals))
    assert got["new"] > got["old"]
