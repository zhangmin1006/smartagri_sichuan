"""Regression coverage for the paired experiments behind the new workspaces."""

import pytest
import yaml

import runner
from platform_roles import decision_spec, lesson_spec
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
