from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evidence.interview_calibration import profile_configs, write_configs
from smartagri.agents import STATE_EFFECTIVE
from smartagri.model import SmartAgriModel


def context(model):
    state = model.sd.interface()
    return model._context(model.gov.terms(state),
                          {t: .8 for t in ("T1", "T2", "T3")},
                          {t: .8 for t in ("T1", "T2", "T3")},
                          {t: 0 for t in ("T1", "T2", "T3")}, state)


@pytest.mark.parametrize("seasons_per_year", [1, 2, 3, 4])
def test_annual_fee_is_not_multiplied_by_season_count(tmp_path, seasons_per_year):
    cfg = profile_configs()["fee_anchor"]
    cfg["params"]["meta"]["seasons_per_year"] = seasons_per_year
    write_configs(cfg, tmp_path)
    model = SmartAgriModel(config_dir=tmp_path, seed=19, n_farmers=12)
    assert context(model)["service_price"]["T1"] * seasons_per_year == pytest.approx(7.)


def test_fee_flows_into_actual_bill_once():
    model = SmartAgriModel(seed=20, n_farmers=12)
    for f in model.farmers:
        f.decide_adoption = lambda *args: None
        f.mode.update(T1="service", T2="none", T3="none")
        f.state["T1"] = STATE_EFFECTIVE
    model.step(1, force_shocks=[])
    served = [f for f in model.farmers if f.served["T1"]]
    assert served
    for f in served:
        assert f.service_paid == pytest.approx(f.area_mu * 3.5)


def test_settlement_friction_reduces_value_more_for_low_liquidity():
    model = SmartAgriModel(seed=21, n_farmers=12)
    f = model.farmers[0]
    ctx = context(model)
    constrained = dict(ctx, service_settlement={"upfront_share": {"T1": 1.},
                                               "liquidity_penalty": .5})
    penalties = []
    for liquidity in [.1, .9]:
        f.liquidity = liquidity
        penalties.append(f.adoption_value("T1", "service", ctx)
                         - f.adoption_value("T1", "service", constrained))
        assert f.adoption_value("T1", "none", ctx) == f.adoption_value("T1", "none", constrained)
    assert penalties[0] > penalties[1] > 0
    constrained["service_settlement"]["upfront_share"]["T1"] = 0
    assert f.adoption_value("T1", "service", constrained) == f.adoption_value("T1", "service", ctx)


def test_regional_factor_reaches_realised_mitigation_and_belief_attenuation():
    model = SmartAgriModel(seed=22, n_farmers=60)
    f = next(f for f in model.farmers if f.terrain == "mountain")
    f.mode.update(T1="none", T2="none", T3="service")
    f.state["T3"] = STATE_EFFECTIVE
    f.effort["T3"] = 1.
    event = model.shockgen.draw_season(1, 7, force=["D2"])[0]
    rho = {t: .8 for t in ("T1", "T2", "T3")}
    original = model._mitigation(f, event, 1., rho)
    original_atten = f._last_atten["T3"]
    model.cfg["params"]["interview_assumptions"] = {
        "terrain_reliability_multiplier": {"mountain": .7}}
    assert model._mitigation(f, event, 1., rho) == pytest.approx(original * .7)
    assert f._last_atten["T3"] == pytest.approx(original_atten * .7)
    assert context(model)["terrain_reliability_multiplier"]["mountain"] == .7


def test_profiles_do_not_fit_unidentified_risk_or_efficacy_parameters():
    profiles = profile_configs()
    base = profiles["fee_anchor"]
    for cfg in profiles.values():
        assert cfg["params"]["risk_attitude"] == base["params"]["risk_attitude"]
        assert cfg["params"]["population"] == base["params"]["population"]
        for tech, ref in zip(cfg["tech"]["bundles"], base["tech"]["bundles"]):
            for key, value in ref.get("model", {}).items():
                if key.startswith("eta_"):
                    assert tech["model"][key] == value


def test_neutral_structural_profile_matches_default(tmp_path):
    write_configs(profile_configs()["fee_anchor"], tmp_path)
    models = [SmartAgriModel(seed=24, n_farmers=12, seasons=2),
              SmartAgriModel(seed=24, n_farmers=12, seasons=2, config_dir=tmp_path)]
    for m in models:
        m.run()
    a, b = [m.to_dataframe().select_dtypes(include="number").to_numpy() for m in models]
    np.testing.assert_allclose(a, b, equal_nan=True)


def test_regional_factor_reaches_realised_routine_income():
    models = [SmartAgriModel(seed=25, n_farmers=12),
              SmartAgriModel(seed=25, n_farmers=12)]
    models[1].cfg["params"]["interview_assumptions"] = {
        "terrain_reliability_multiplier": {"plain": .7, "hill": .7, "mountain": .7}}
    for model in models:
        for f in model.farmers:
            f.decide_adoption = lambda *args: None
            f.mode.update(T1="service", T2="none", T3="none")
            f.state["T1"] = STATE_EFFECTIVE
        model.step(1, force_shocks=[])
    tm = models[0].tech_spec["T1"]["model"]
    rho = tm["availability_base"] * .9  # pre-step infrastructure stock
    checked = 0
    for a, b in zip(models[0].farmers, models[1].farmers):
        assert a.served == b.served
        if a.served["T1"]:
            benefit = tm["routine_benefit_per_mu"] * a.area_mu * tm["terrain_fit"][a.terrain] * rho
            assert a.last_income - b.last_income == pytest.approx(benefit * .3)
            checked += 1
    assert checked > 0


def test_web_schema_and_override_preserve_annual_units(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from webapp.runner import build_config_dir
    from webapp.schema import build_schema
    schema = build_schema()
    tech = next(t for t in schema["technologies"] if t["id"] == "T1")
    field = next(f for f in tech["fields"] if f["key"] == "T1.service_price_per_mu_annual")
    assert field["default"] == 7.
    path = build_config_dir({"technologies": {"T1": {"service_price_per_mu_annual": 10.}}}, tmp_path)
    model = SmartAgriModel(config_dir=path, seed=26, n_farmers=12)
    assert context(model)["service_price"]["T1"] == 5.
