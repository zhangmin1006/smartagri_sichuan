"""Regression coverage for the paired experiments behind the new workspaces."""

import pytest
import yaml

import runner
from platform_roles import classroom_preference, decision_spec, lesson_spec
from schema import build_schema


@pytest.mark.parametrize("role, group, changes", [
    ("farmer", "technologies", {"capex_own_per_unit": 9500}),
    ("provider", "technologies", {"capacity_mu_per_unit_per_day": 380}),
    ("cooperative", "cooperative", {"access_discount": 0.55, "literacy_bonus": 0.10}),
])
def test_decision_changes_only_scenario(role, group, changes, tmp_path):
    shared = {"overrides": {"population": {"n_farmers": 100, "seasons": 4}},
              "forced_shocks": {2: ["D2"]}, "seed": 7, "replicates": 3, "compare_baseline": True}
    spec = decision_spec(role, shared, changes, {})
    assert spec["baseline_overrides"] == shared["overrides"]
    assert spec["forced_shocks"] == shared["forced_shocks"]
    assert group not in shared["overrides"]
    cfg = runner.build_config_dir(spec["overrides"], tmp_path)
    if group == "cooperative":
        params = yaml.safe_load((cfg / "model_params.yaml").read_text(encoding="utf-8"))
        model_values = params["population"]["cooperative"]
    else:
        tech = yaml.safe_load((cfg / "technologies.yaml").read_text(encoding="utf-8"))
        model_values = next(bundle["model"] for bundle in tech["bundles"] if bundle["id"] == "T3")
    assert {key: model_values[key] for key in changes} == changes


def test_lesson_comparators():
    schema = build_schema()
    packages = {item["key"]: item["instruments"] for item in schema["presets"]}
    voucher = lesson_spec("voucher", 7, packages, 0.22)
    assert voucher["instruments"]["P2"] == voucher["baseline_instruments"]["P2"]
    assert set(voucher["instruments"]) - set(voucher["baseline_instruments"]) == {"P3"}
    assert voucher["forced_shocks"] == {2: ["D2"]}
    compound = lesson_spec("reliability", 7, packages, 0.22)
    assert compound["instruments"] == compound["baseline_instruments"] == {}
    assert compound["forced_shocks"] == {2: ["D3"]}
    assert compound["overrides"]["shocks"]["D3"]["tech_availability_multiplier"] == 0.61
    assert "shocks" not in compound["baseline_overrides"]
    repeated = lesson_spec("reliability", 7, packages, 0.22, value=0.8, repeat=True)
    assert repeated["forced_shocks"] == {2: ["D3"], 3: ["D3"]}
    assert repeated["overrides"]["shocks"]["D3"]["tech_availability_multiplier"] == 0.8
    monitoring = lesson_spec("monitoring", 7, packages, 0.22, value=0.95)
    assert monitoring["overrides"]["behaviour"] == {"t3_verifiability": 0.95}
    assert "behaviour" not in monitoring["baseline_overrides"]
    ownership = lesson_spec("ownership", 7, packages, 0.22)
    assert ownership["instruments"] == packages["voucher"]
    assert ownership["baseline_instruments"] == packages["subsidy"]


def test_hazard_assumptions_can_be_shared_or_compared_to_calibration(tmp_path):
    shared = {"overrides": {"population": {"n_farmers": 100}, "shocks": {"D2": {"yield_damage_max": 0.7}}},
              "forced_shocks": {2: ["D2"]}}
    presets = {"voucher": {"P2": {"voucher_value_per_mu": 6.0}}}
    choices = {"preset": "voucher", "comparator": "voucher"}
    matched = decision_spec("government", shared, choices, presets)
    assert matched["overrides"] == matched["baseline_overrides"]
    calibrated = decision_spec("government", shared, choices, presets, compare_default=True)
    assert calibrated["baseline_overrides"] == {"population": {"n_farmers": 100}}
    assert calibrated["instruments"] == calibrated["baseline_instruments"]
    assert calibrated["forced_shocks"] == {2: ["D2"]}
    config = runner.build_config_dir(calibrated["overrides"], tmp_path)
    shocks = yaml.safe_load((config / "disruptions.yaml").read_text(encoding="utf-8"))
    flood = next(event for event in shocks["tier1"] if event["id"] == "D2")
    assert flood["model"]["yield_damage_max"] == 0.7


def test_classroom_preference_uses_paired_uncertainty():
    comp = {"wait": {"diff": -0.25, "half95": 0.10}}
    assert classroom_preference(comp, "wait", "min") == 0
    assert classroom_preference(comp, "wait", "max") == 1
    assert classroom_preference({"wait": {"diff": -0.25, "half95": 0.25}}, "wait", "min") is None


def test_runner_passes_sample_size_to_the_model(tmp_path, monkeypatch):
    import pandas as pd
    import smartagri.model

    class ModelProbe:
        def __init__(self, *, n_farmers, **kwargs):
            assert n_farmers == 100

        def run(self, forced):
            pass

        def to_dataframe(self):
            return pd.DataFrame({"season": [1], "shocks": [""], "mitigation_rate": [0.1]})

    monkeypatch.setattr(smartagri.model, "SmartAgriModel", ModelProbe)
    cfg = runner.build_config_dir({"population": {"n_farmers": 100}}, tmp_path)
    result = runner.run_scenario(cfg, {}, 7, 1, {})
    assert result["summary"]["mitigation_rate"]["mean"] == 0.1
