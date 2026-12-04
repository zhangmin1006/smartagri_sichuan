"""Tests for the v0.4.9 changes, all of which came out of one audit finding:
configuration keys that were declared and never read.

Six keys had sat in the config files since the model was written without a
single line of code reading them, which means the files documented behaviour
the model did not have:

  failure_rate_annual       T2 0.18, T3 0.22 -- equipment never broke
  repair_delay_days_prior   T2 9 days        -- nothing was ever repaired
  requires_water_source     declared on T2   -- the gate was hardcoded to T2
  congestion_sensitive      declared on T3   -- the queue was hardcoded to
                                                ("T2", "T3"), so config and
                                                code disagreed about T2
  mountain_allocation_share P3, default 0.25 -- the instrument's own
                                                `equity_flag:
                                                depends_on_allocation` was a
                                                claim about a lever that did
                                                nothing
  false_alarm_penalty       P5, default 0.05 -- so the instrument bought
                                                lead time at no cost in
                                                precision

The first two are a mechanism the interviews describe in detail (I3 P18 and
P152 on corrosion and unmaintained equipment; I4 P30 on a lagging third-party
repair response in the busy season) and it is now implemented. The other four
are read from config now. These tests pin the behaviour so it cannot silently
lapse back into being unread -- which is how it was lost the first time.
"""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smartagri.agents import STATE_EFFECTIVE
from smartagri.model import SmartAgriModel

TECHS = ("T1", "T2", "T3")


# ---------------------------------------------------------------------------
# Equipment failure
# ---------------------------------------------------------------------------

def test_failure_config_is_actually_read():
    """The regression that started this: disabling the mechanism must matter.

    If `enabled: false` and `enabled: true` give the same trajectory then the
    block is decorative, which is the state every key in this module's
    docstring was in.
    """
    def downtime(enabled):
        # Summed over every season, not read off the last one: downtime is
        # redrawn each season, so a single season with no failure among the
        # handful of owners made this depend on one random draw.
        m = SmartAgriModel("baseline", seed=31, n_farmers=120, seasons=8)
        m.cfg["params"]["equipment_failure"]["enabled"] = enabled
        total = 0.0
        for s in range(1, 9):
            m.step(s)
            total += sum(f.failure_downtime[t] for f in m.farmers for t in TECHS)
        return total

    assert downtime(False) == 0.0
    assert downtime(True) > 0.0


def test_downtime_is_bounded_and_only_hits_adopters():
    m = SmartAgriModel("baseline", seed=32, n_farmers=120, seasons=6)
    m.run()
    for f in m.farmers:
        for t in TECHS:
            d = f.failure_downtime[t]
            assert 0.0 <= d <= 1.0, f"downtime {d} out of range"
            if d > 0.0:
                assert f.mode[t] != "none", (
                    "equipment broke for a farmer who has none")


def test_hill_sites_fail_more_often_than_plains():
    """I3 P18/P152: corrosion, humidity and unstable power hit upland hardest.

    Tested by driving `_draw_equipment_failures` directly over a synthetic
    population with terrain and mode controlled, rather than through a full
    run. Two earlier versions of this test went through `run()` and both were
    unsound. Real exposure is about 2.7 per cent of farmer-technology-seasons
    once failure is scoped to farmer-held equipment -- nobody owns T2 and T3
    is bought as a service by all but the largest holdings -- which is far too
    thin to read a gradient from. Trying to rescue it by forcing ownership
    after each step was worse: the draw had already run under the original
    modes, so the counts said one thing and the hits another, and the
    "gradient" it reported was an artefact of that mismatch.

    The terrain multiplier is a property of the hazard function. This tests
    the hazard function.
    """
    m = SmartAgriModel("baseline", seed=41, n_farmers=60, seasons=4)
    m.cfg["params"]["equipment_failure"]["unrepaired_share"] = 0.0

    hit = {"plain": 0, "hill": 0, "mountain": 0}
    exposed = {"plain": 0, "hill": 0, "mountain": 0}
    cohort = m.farmers[:60]
    for terrain in hit:
        for f in cohort:
            f.terrain = terrain
            for t in TECHS:
                f.mode[t] = "own" if t in ("T2", "T3") else "none"
                f.permanently_failed[t] = False
        for season in range(400):
            m._draw_equipment_failures(cohort, 1)
            for f in cohort:
                for t in ("T2", "T3"):
                    exposed[terrain] += 1
                    hit[terrain] += f.failure_downtime[t] > 0.0

    rate = {k: hit[k] / exposed[k] for k in hit}
    mult = m.cfg["params"]["equipment_failure"]["terrain_multiplier"]
    assert rate["hill"] > rate["plain"], f"no plain-to-hill gradient: {rate}"
    assert rate["mountain"] > rate["hill"], f"no hill-to-mountain gradient: {rate}"
    # The ratios should track the configured multipliers, not merely order.
    for terrain in ("hill", "mountain"):
        got = rate[terrain] / rate["plain"]
        want = mult[terrain] / mult["plain"]
        assert got == pytest.approx(want, rel=0.10), (
            f"{terrain}/plain failure ratio {got:.3f} does not track the "
            f"configured multiplier {want:.3f}")


def test_repairs_take_longer_at_the_peak():
    """I4 P30: the third party is slowest exactly when everyone needs them."""
    m = SmartAgriModel("baseline", seed=51, n_farmers=200, seasons=12)
    # Isolate the REPAIR DELAY. An abandoned machine sits at downtime 1.0 in
    # every season regardless of when it broke, which says nothing about
    # repair queues and would swamp the ratio this test measures.
    m.cfg["params"]["equipment_failure"]["unrepaired_share"] = 0.0
    peak, slack = [], []
    for s in range(1, 13):
        m.step(s)
        bucket = peak if m._season_profile(s) >= 1.0 - 1e-9 else slack
        bucket += [f.failure_downtime[t] for f in m.farmers for t in TECHS
                   if f.failure_downtime[t] > 0.0]
    assert peak and slack, "both season types must occur in 12 seasons"
    mult = m.cfg["params"]["equipment_failure"]["peak_repair_multiplier"]
    ratio = float(np.mean(peak)) / float(np.mean(slack))
    assert ratio == pytest.approx(mult, rel=0.15), (
        f"peak/slack downtime {ratio:.3f} does not reflect the "
        f"configured multiplier {mult}")


def test_a_permanently_broken_machine_is_never_effectively_used():
    """Downtime has to reach the ADOPTION STATE LADDER, not just the payoff.

    Until v0.4.9 downtime scaled delivered mitigation and routine benefit but
    promotion to STATE_EFFECTIVE tested realised effort and digital literacy
    only, so a device that was down all season could still count as
    effectively used. That made the ladder unable to represent the most-cited
    failure mode in the whole interview corpus -- I3 P152's device that works
    when installed, breaks after a period, and is then left unmaintained
    (I3 P18, 设备后期运维没人管). A farmer in that position is exactly
    acquired-but-not-effectively-used, which is the distinction the ladder
    exists to draw.

    Driven to the limit -- certain failure, a repair that eats the whole
    season -- so the assertion is exact rather than statistical. The
    aggregate, noisy version of this claim is deliberately NOT asserted; see
    test_failure_lowers_effective_use_on_average.
    """
    m = SmartAgriModel("baseline", seed=61, n_farmers=150, seasons=8)
    cfg = m.cfg["params"]["equipment_failure"]
    for t in ("T2", "T3"):
        m.tech_spec[t]["model"]["failure_rate_annual"] = 0.999
        m.tech_spec[t]["model"]["repair_delay_days_prior"] = cfg["season_days"]
    m.run()

    stuck = [(f.uid, t) for f in m.farmers for t in ("T2", "T3")
             if f.failure_downtime[t] >= 0.999
             and f.state[t] == STATE_EFFECTIVE]
    assert not stuck, (
        f"machines down for the whole season still counted as effectively "
        f"used: {stuck[:5]}")


def test_unrepaired_failures_never_recover():
    """I3 P18/P152: the interviews describe abandonment, not a repair.

    `repair_delay_days_prior` models a machine that comes back, and at the
    declared rates that costs 0.35 per cent of delivered value a season for
    both T2 and T3 -- negligible, and flatly at odds with the corpus the
    mechanism was built from. `unrepaired_share` of failures are therefore
    permanent: the device stays down until the farmer replaces it by dropping
    the bundle and taking it up again.

    Driven over a synthetic cohort with ownership forced, for the same reason
    test_hill_sites_fail_more_often_than_plains is: the property belongs to
    the hazard function, and routing the test through incidental adoption
    makes it depend on a sub-population that is thin by construction. The
    version before this one went through run() and broke in v0.5.1 with "no
    permanent failures occurred", because the cooperative access discount made
    service cheaper, pushed a few more farmers out of ownership, and emptied
    the 2.7 per cent of farmer-technology-seasons that hold farm-side kit at
    all (see 6C.6). Nothing was wrong with the mechanism; the test was
    sampling it through a channel the rest of the model is free to close.
    """
    m = SmartAgriModel("baseline", seed=71, n_farmers=60, seasons=4)
    m.cfg["params"]["equipment_failure"]["unrepaired_share"] = 1.0
    cohort = m.farmers[:60]
    for f in cohort:
        for t in TECHS:
            f.mode[t] = "own" if t in ("T2", "T3") else "none"
            f.permanently_failed[t] = False
            f.failure_downtime[t] = 0.0

    seen = set()
    for season in range(1, 25):
        m._draw_equipment_failures(cohort, season)
        for f in cohort:
            for t in ("T2", "T3"):
                if f.permanently_failed[t]:
                    seen.add((f.uid, t))
                    assert f.failure_downtime[t] == 1.0, (
                        "an abandoned machine partially recovered")
                # Nothing clears the flag while the farmer still owns the
                # machine -- least of all the passage of time. (Dropping the
                # bundle does, and so does moving to a dispatched service
                # where the machine is not theirs; ownership is pinned here
                # so neither path can fire.)
                if (f.uid, t) in seen:
                    assert f.permanently_failed[t], (
                        "an abandoned machine repaired itself while the "
                        "farmer still owned it")
    assert seen, "no permanent failures in 24 draws over 60 owners at share 1.0"


def test_abandonment_costs_far_more_than_the_repair_queue():
    """The magnitude claim, which is the whole reason the share exists.

    Asserted as a comparison between two configurations rather than against a
    threshold, so it tests the ordering the interviews support without
    pretending the corpus pins a number.
    """
    def lost(share, seed):
        m = SmartAgriModel("baseline", seed=seed, n_farmers=150, seasons=12)
        m.cfg["params"]["equipment_failure"]["unrepaired_share"] = share
        m.run()
        return float(np.mean([f.failure_downtime[t]
                              for f in m.farmers if not f.exited
                              for t in ("T2", "T3") if f.mode[t] != "none"]
                             or [0.0]))

    seeds = (81, 82, 83)
    repair_only = float(np.mean([lost(0.0, s) for s in seeds]))
    with_abandon = float(np.mean([lost(0.35, s) for s in seeds]))
    assert with_abandon > repair_only, (
        f"abandonment did not raise lost availability: "
        f"{repair_only:.4f} -> {with_abandon:.4f}")


# ---------------------------------------------------------------------------
# congestion_sensitive and requires_water_source
# ---------------------------------------------------------------------------

def test_queueing_bundles_are_declared_not_hardcoded():
    """Config is the authority on which bundles consume machinery capacity."""
    m = SmartAgriModel("baseline", seed=71, n_farmers=40, seasons=1)
    assert m._congestion_sensitive("T2") is True
    assert m._congestion_sensitive("T3") is True
    assert m._congestion_sensitive("T1") is False, (
        "information services do not consume machinery capacity")


def test_water_source_gate_follows_the_flag():
    """Clearing `requires_water_source` must open T2 to unirrigated farms.

    Before v0.4.9 the gate read `tech == "T2"` and the flag was inert, so this
    could not be expressed at all.
    """
    def unirrigated_t2_adopters(require_water):
        m = SmartAgriModel("subsidy", seed=81, n_farmers=200, seasons=8)
        m.tech_spec["T2"]["model"]["requires_water_source"] = require_water
        m.run()
        return sum(1 for f in m.farmers
                   if not f.irrigation and f.mode["T2"] != "none")

    assert unirrigated_t2_adopters(True) == 0, (
        "a farm with no water source cannot buy irrigation control")
    assert unirrigated_t2_adopters(False) > 0, (
        "the flag is not being read: clearing it changed nothing")


# ---------------------------------------------------------------------------
# mountain_allocation_share
# ---------------------------------------------------------------------------

def _upland_capacity_share(share, seed, mobility=None):
    m = SmartAgriModel(
        "voucher_plus_capacity", seed=seed, n_farmers=200, seasons=12,
        instruments={"P2": {"voucher_value_per_mu": 6.0},
                     "P3": {"coverage_added_per_year": 0.05,
                            "mountain_allocation_share": share}})
    if mobility is not None:
        (m.cfg["params"]["sd"]["stocks"]["service_capacity"]
         ["capacity_mobility"]) = mobility
    m.run()
    upland = [pr for pr in m.providers
              if m.counties[pr.county]["terrain"] in ("hill", "mountain")]
    total = sum(pr.units for pr in m.providers)
    return sum(pr.units for pr in upland) / max(total, 1e-9)


def test_mountain_allocation_moves_capacity_uphill():
    """P3's `equity_flag: depends_on_allocation` must be true of the code.

    Asserted with `capacity_mobility` at ZERO, which isolates the instrument
    from the market force that fights it. The first version of this test used
    a single seed at the configured mobility of 0.60 and was simply unsound:
    at that setting the effect is about half the seed standard deviation and
    holds in only 8 of 12 paired seeds, so a one-seed comparison can and did
    come out backwards. With mobility off it holds in 12 of 12.

    The interaction is not a nuisance to be tuned away -- it is measured in
    test_fleet_mobility_pulls_capacity_off_the_uplands below.
    """
    seeds = range(91, 97)
    wins = sum(_upland_capacity_share(0.6, s, mobility=0.0)
               > _upland_capacity_share(0.0, s, mobility=0.0)
               for s in seeds)
    assert wins == len(list(seeds)), (
        f"allocation raised upland capacity in only {wins} of "
        f"{len(list(seeds))} paired seeds with mobility off")


def test_fleet_mobility_pulls_capacity_off_the_uplands():
    """Why the allocation lever is weak in practice, as a measured claim.

    I2 P165 describes fleets driving to whichever province is in its busy
    season. `capacity_mobility` re-points that share of the fleet at recent
    demand every season, and demand is on the plains -- so a mobile fleet
    substantially undoes a policy that commissions capacity uphill. Over
    twelve paired seeds the pull is roughly 17 points of fleet share against
    the instrument's roughly 4 at its maximum setting.

    Asserted only as an ORDERING, because the magnitudes are a property of
    this population and scenario, not a calibrated quantity.
    """
    seeds = range(91, 97)
    mobile = float(np.mean([_upland_capacity_share(0.0, s) for s in seeds]))
    fixed = float(np.mean([_upland_capacity_share(0.0, s, mobility=0.0)
                           for s in seeds]))
    assert fixed > mobile, (
        f"a mobile fleet should sit less on the uplands than a fixed one: "
        f"fixed {fixed:.4f} vs mobile {mobile:.4f}")


def test_allocation_is_a_noop_without_capacity_spending():
    """No new units commissioned, nothing to allocate -- at any share."""
    m = SmartAgriModel("baseline", seed=92, n_farmers=60, seasons=1)
    assert m._allocate_capacity_uphill(0.0, 0.6) == 0.0
    assert m._allocate_capacity_uphill(5.0, 0.0) == 0.0


# ---------------------------------------------------------------------------
# false_alarm_penalty
# ---------------------------------------------------------------------------

def test_lead_time_is_not_bought_for_free():
    """P5's `false_alarm_penalty` must raise T1's false-alarm rate.

    Warning earlier is warning on weaker evidence. Until v0.4.9 the key was
    declared and unread, so P5 bought lead time at no cost in precision --
    the same shape of defect as an instrument with no fiscal cost, and in the
    same direction: it flatters the instrument.
    """
    def far(penalty):
        m = SmartAgriModel(
            "warning_response", seed=101, n_farmers=60, seasons=1,
            instruments={"P5": {"lead_time_gain_days": 1.0,
                                "reserved_capacity_share": 0.2,
                                "false_alarm_penalty": penalty}})
        m.run()
        return np.mean([m._false_alarm_rate(f) for f in m.farmers])

    base = far(0.0)
    assert far(0.05) == pytest.approx(base + 0.05, abs=5e-3)
    assert far(0.20) == pytest.approx(base + 0.20, abs=5e-3)


def test_degraded_equipment_raises_the_false_alarm_rate():
    """I3 P152 states the causal chain: corrosion damages the devices and
    therefore "AI识别的内容误报率比较高" -- the false-alarm rate rises."""
    m = SmartAgriModel("baseline", seed=102, n_farmers=60, seasons=1)
    f = m.farmers[0]
    for t in TECHS:
        f.failure_downtime[t] = 0.0
    clean = m._false_alarm_rate(f)
    f.failure_downtime["T2"] = 0.5
    assert m._false_alarm_rate(f) > clean, (
        "a half-season outage left the false-alarm rate unchanged")


def test_a_false_alarm_is_a_warning_that_does_not_verify():
    """The v0.4.9 repair: a false alarm must be able to occur in a season
    with NO shock, which is the canonical case.

    The pre-0.4.9 code only penalised a realised D2 whose warning came too
    late, i.e. a LATE warning rather than a WRONG one, and it sat behind an
    early return that fires whenever no event occurred. That definition also
    let P5 immunise itself: adding lead time to every warning made the
    `warning_lead_days < 0.6` condition unreachable.
    """
    m = SmartAgriModel("baseline", seed=103, n_farmers=40, seasons=1)
    f = m.farmers[0]
    f.mode["T1"] = "service"
    f.trust = 0.9
    m.tech_spec["T1"]["model"]["false_alarm_rate"] = 1.0   # certain
    m._update_beliefs(f, [], None)                          # no events at all
    assert f.trust < 0.9, (
        "a warning in a season with no shock did not erode trust")


# ---------------------------------------------------------------------------
# P6: insurance in the risk calculus (v0.4.9)
# ---------------------------------------------------------------------------

def _ctx_with_insurance(m):
    sd = m.sd.interface()
    return m._context(m.gov.terms(sd),
                      {t: 0.8 for t in TECHS},
                      {t: 0.5 for t in TECHS},
                      {t: 2.0 for t in TECHS}, sd)


def test_insurance_enters_the_certainty_equivalent():
    """P6 must change the RISK CALCULUS, not only the accounts.

    Until v0.4.9 `insurance_coverage` was placed in ctx and the certainty
    equivalent never read it, so insurance was a pure ex-post income transfer
    with no effect on adoption. Measured then, a five-fold change in coverage
    left effective use identical to four decimal places while claims scaled
    exactly as designed: the money moved and the decision did not. That is
    structurally incapable of representing what insurance is for, in a model
    whose whole core is a risk-averse agent valuing the truncation of a bad
    state.
    """
    m = SmartAgriModel(
        "baseline", seed=1, n_farmers=40, seasons=1,
        instruments={"P6": {"premium_subsidy_rate": 0.6, "payout_lag_days": 21,
                            "coverage_ratio": 1.0, "basis_risk": 0.15}})
    ctx = _ctx_with_insurance(m)
    assert ctx["policy"].get("insurance_coverage") == 1.0, (
        "government terms live under ctx['policy']; reading them off ctx "
        "directly is how the first version of this mechanism was dead on "
        "arrival")
    f = max(m.farmers, key=lambda x: x.area_mu)

    ctx["policy"]["insurance_coverage"] = 0.0
    off = f.adoption_value("T3", "service", ctx)
    ctx["policy"]["insurance_coverage"] = 1.0
    on = f.adoption_value("T3", "service", ctx)
    assert on != off, "coverage did not reach the certainty equivalent"


def test_insurance_crowds_out_protective_technology():
    """Insurance is population-wide, so it truncates the downside of NOT
    adopting as well as of adopting.

    The quantity that drives the softmax is the GAP between adopting and not,
    and that gap must narrow as coverage rises. This is the crowding-out
    result, and it is asserted rather than assumed: the mechanism was written
    so the model COULD express it, not so that it would. Levels are
    deliberately not asserted -- the premium moves every state, so V(adopt)
    alone is non-monotone while the gap is clean.
    """
    m = SmartAgriModel(
        "baseline", seed=1, n_farmers=40, seasons=1,
        instruments={"P6": {"premium_subsidy_rate": 0.6, "payout_lag_days": 21,
                            "coverage_ratio": 1.0, "basis_risk": 0.15}})
    ctx = _ctx_with_insurance(m)
    f = max(m.farmers, key=lambda x: x.area_mu)

    gaps = []
    for cov in (0.0, 0.2, 0.6, 1.0):
        ctx["policy"]["insurance_coverage"] = cov
        gaps.append(f.adoption_value("T3", "service", ctx)
                    - f.adoption_value("T3", "none", ctx))
    assert all(b < a for a, b in zip(gaps, gaps[1:])), (
        f"the incentive to adopt protective technology should fall as "
        f"insurance coverage rises, but the gaps were {gaps}")


def test_basis_risk_restores_the_incentive_to_self_protect():
    """Basis risk is insurance that does not pay when you actually lose.

    It should therefore push the adopt-versus-not gap back UP: the worse the
    index tracks the loss, the more a farmer is thrown back on protecting
    themselves. This is the same crowding-out mechanism read in reverse, and
    it is what makes `basis_risk` a policy-relevant lever rather than a
    number in a file -- I3 P40/P67 and I4 P23 all say index precision is the
    binding limit on these systems.
    """
    m = SmartAgriModel(
        "baseline", seed=1, n_farmers=40, seasons=1,
        instruments={"P6": {"premium_subsidy_rate": 0.6, "payout_lag_days": 21,
                            "coverage_ratio": 0.8, "basis_risk": 0.0}})
    ctx = _ctx_with_insurance(m)
    f = max(m.farmers, key=lambda x: x.area_mu)

    gaps = []
    for basis in (0.0, 0.2, 0.4):
        ctx["policy"]["insurance_basis_risk"] = basis
        gaps.append(f.adoption_value("T3", "service", ctx)
                    - f.adoption_value("T3", "none", ctx))
    assert all(b > a for a, b in zip(gaps, gaps[1:])), (
        f"worse basis risk should raise the value of self-protection, "
        f"but the gaps were {gaps}")
