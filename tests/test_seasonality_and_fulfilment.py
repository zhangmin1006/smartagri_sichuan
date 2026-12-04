"""Tests for the v0.4.2 changes: seasonal operational intensity, the
service-fulfilment output, and the separation of calibration from validation.

The point of the seasonality change is that V4 is a claim about a PATTERN
(shortage at the peak, idle in the slack season) which the model previously
could not express, because every season used critical_window_months[0]. A
model with no slack season can only satisfy a bound on the season-average by
being uniformly mediocre, which is passing for the wrong reason.
"""
from pathlib import Path
import copy
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evidence.interview_calibration import profile_configs, write_configs
from smartagri.model import SmartAgriModel

TECHS = ("T1", "T2", "T3")


# ---------------------------------------------------------------------------
# Seasonal operational intensity
# ---------------------------------------------------------------------------

def test_season_profile_alternates_with_the_crop_calendar():
    m = SmartAgriModel("baseline", seed=4, n_farmers=20, seasons=1)
    assert m.seasons_per_year == 2
    peak, slack = m._season_profile(1), m._season_profile(2)
    assert peak == pytest.approx(1.0)
    assert 0.0 < slack < peak
    # and it repeats
    assert m._season_profile(3) == pytest.approx(peak)
    assert m._season_profile(4) == pytest.approx(slack)


@pytest.mark.parametrize("seasons_per_year", [1, 3, 4])
def test_profile_is_inert_when_its_length_does_not_match(tmp_path, seasons_per_year):
    """Falls back to uniform 1.0 rather than silently misapplying the profile."""
    cfg = copy.deepcopy(profile_configs()["fee_anchor"])
    cfg["params"]["meta"]["seasons_per_year"] = seasons_per_year
    write_configs(cfg, tmp_path)
    m = SmartAgriModel("baseline", seed=4, n_farmers=20, seasons=1,
                       config_dir=tmp_path)
    assert all(m._season_profile(s) == pytest.approx(1.0)
               for s in range(1, 2 * seasons_per_year + 1))


def test_hazard_is_not_made_seasonal_by_the_intensity_profile():
    """The month passed to the shock generator must not vary by season.

    Annual shock probability is converted to per-season assuming every season
    is in-window, so giving the slack season a spring month would halve
    realised shock frequency and contaminate every resilience result.
    """
    m = SmartAgriModel("baseline", seed=4, n_farmers=20, seasons=1)
    seen = []
    original = m.shockgen.draw_season

    def spy(season, month, force=None):
        seen.append(month)
        return original(season, month, force=force)

    m.shockgen.draw_season = spy
    m.run(seasons=4)
    assert len(set(seen)) == 1, f"month varied across seasons: {seen}"


def test_service_demand_is_lower_in_the_slack_season():
    m = SmartAgriModel("baseline", seed=20260910, n_farmers=150, seasons=12)
    m.run()
    df = m.to_dataframe()
    peak = df[(df.service_intensity > 0.9) & (df.season > 1)]
    slack = df[df.service_intensity < 0.9]
    assert len(peak) and len(slack)
    assert slack.service_requested_mu.mean() < peak.service_requested_mu.mean()


def test_queue_binds_at_peak_and_clears_in_the_slack_season():
    """V4 as a pattern, which is what the interviews actually claim."""
    peaks, slacks = [], []
    for seed in range(20260910, 20260913):
        m = SmartAgriModel("baseline", seed=seed, n_farmers=150, seasons=12)
        m.run()
        df = m.to_dataframe()
        peaks.append(df[(df.service_intensity > 0.9)
                        & (df.season > 1)].mean_wait_days.mean())
        slacks.append(df[df.service_intensity < 0.9].mean_wait_days.mean())
    peak, slack = float(np.mean(peaks)), float(np.mean(slacks))
    assert peak > slack, "the peak must be the binding season"
    assert 0.5 < peak < 10.0, "but the peak must still be a service people buy"


# ---------------------------------------------------------------------------
# Fulfilment: the calibration anchor
# ---------------------------------------------------------------------------

def test_fulfilment_is_recorded_and_bounded():
    m = SmartAgriModel("baseline", seed=20260910, n_farmers=150, seasons=8)
    m.run()
    df = m.to_dataframe()
    for col in ("fulfilment_rate", "fulfilment_plain", "fulfilment_hill",
                "service_requested_mu", "service_served_mu"):
        assert col in df.columns
    got = df.fulfilment_rate.dropna()
    assert len(got) > 0
    assert (got >= 0.0).all() and (got <= 1.0 + 1e-9).all()


def test_fulfilment_equals_served_over_requested():
    m = SmartAgriModel("baseline", seed=20260910, n_farmers=150, seasons=6)
    m.run()
    df = m.to_dataframe()
    d = df[df.service_requested_mu > 0]
    assert len(d) > 0
    np.testing.assert_allclose(
        d.fulfilment_rate.to_numpy(),
        (d.service_served_mu / d.service_requested_mu).to_numpy(),
        rtol=1e-9)


def test_more_capacity_raises_fulfilment(tmp_path):
    """The calibration anchor must actually respond to the calibrated knob."""
    got = {}
    for cov in (0.60, 1.00):
        cfg = copy.deepcopy(profile_configs()["fee_anchor"])
        cfg["params"]["sd"]["stocks"]["service_capacity"][
            "initial_capacity_coverage"] = cov
        d = tmp_path / f"c{int(cov*100)}"
        write_configs(cfg, d)
        vals = []
        for seed in (20260910, 20260911):
            m = SmartAgriModel("baseline", seed=seed, config_dir=d,
                               n_farmers=150, seasons=12)
            m.run()
            df = m.to_dataframe()
            peak = df[(df.service_intensity > 0.9) & (df.season > 1)]
            vals.append(float(peak.fulfilment_plain.mean()))
        got[cov] = float(np.mean(vals))
    assert got[1.00] > got[0.60]


def test_plains_fulfilment_is_high_but_is_not_a_calibration_target():
    """Plains service delivery must be high. It must NOT be pinned to a point.

    Until v0.4.8 this asserted plains peak fulfilment equalled 0.94 within
    0.05, because coverage was calibrated against that figure. Sweeping the
    POPULATION SIZE as well as the parameter showed the target does not
    identify anything:

        plains peak fulfilment, by coverage and n_farmers
          coverage    n=150    n=300    n=500
              1.18    0.889    0.965    0.984
              1.30    0.919    0.997    0.997
              1.42    0.899    1.000    0.995

    At production scale it is saturated, so 0.94 is unreachable at any
    coverage in range; at the 150-farmer size used here it is non-monotonic,
    i.e. noise. Coverage is now set from an external machine count
    (I2 P11/P66) instead, and this test only guards the qualitative claim the
    mechanisation evidence actually supports: nearly all plains service
    requests are met.
    """
    vals = []
    for seed in range(20260910, 20260916):
        m = SmartAgriModel("baseline", seed=seed, n_farmers=150, seasons=12)
        m.run()
        df = m.to_dataframe()
        peak = df[(df.service_intensity > 0.9) & (df.season > 1)]
        vals.append(float(peak.fulfilment_plain.mean()))
    got = float(np.mean(vals))
    assert got >= 0.85, "plains delivery should be high (I2 P19/P135)"
    assert got <= 1.0


def test_billing_follows_seasonal_intensity_for_bought_operations(tmp_path):
    """T2/T3 bill on the area worked; T1 is an annual subscription."""
    m = SmartAgriModel("baseline", seed=7, n_farmers=40, seasons=1)
    m.step(1)
    intensity_peak = m._season_profile(1)
    m.step(2)
    intensity_slack = m._season_profile(2)
    assert intensity_slack < intensity_peak
    for f in m.farmers[:5]:
        assert f.service_area_mu == pytest.approx(f.area_mu * intensity_slack)


def test_ownership_capital_cost_is_spread_over_the_seasons_in_a_year():
    """Straight-line recovery is annual; one step is one of two seasons."""
    m = SmartAgriModel("baseline", seed=11, n_farmers=40, seasons=1,
                       instruments={"P1": {"subsidy_rate": 0.4}})
    assert m.seasons_per_year == 2
    for f in m.farmers:
        f.decide_adoption = lambda *args: None
        f.irrigation = True
        f.mode.update(T1="none", T2="own", T3="none")
    terms = {}
    original = m.gov.terms

    def capture(*args, **kwargs):
        out = original(*args, **kwargs)
        terms.update(out)
        return out

    m.gov.terms = capture
    rec = m.step(1, force_shocks=[])
    assert not any(f.exited for f in m.farmers)
    spec = m.tech_spec["T2"]["model"]
    subsidy = sum(min(spec["capex_per_mu"] * f.area_mu * terms["subsidy_rate"],
                      terms["subsidy_cap"]) for f in m.farmers)
    assert subsidy > 0
    assert rec.fiscal_spend == pytest.approx(
        subsidy / (spec["lifetime_years"] * m.seasons_per_year))
