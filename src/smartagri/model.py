"""
model.py
========
The coupled ABM + SD model.

Season loop
-----------
  1  SD -> ABM      budget, capacity, reliability, trust, training slots
  2  government     translate instruments into the terms farmers face
  3  adoption       each farmer chooses technology and access mode (RQ1a)
  4  shocks/dispatch correlated shocks realise; warned demand is matched locally
  5  contracting    for each matched pair solve Guo-Parlar-Zhang for e* (RQ1b)
  6  consequences   technology availability and infrastructure may drop
  7  outcomes       loss, mitigation, insurance, income, recovery (RQ2)
  8  learning       beliefs, trust, exit
  9  ABM -> SD      expenditure, demand, failures, effective use (RQ3)

Everything the three research questions need is recorded per season.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .agents import (STATE_ACQUIRED, STATE_EFFECTIVE, STATE_EXITED, STATE_USED,
                     TECHS, Cooperative, Farmer, Government, ServiceProvider)
from .shocks import (ShockGenerator, annual_to_period_probability,
                     damage_fraction)

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def load_configs(config_dir: Path | str = CONFIG_DIR) -> dict:
    cd = Path(config_dir)
    out = {}
    for key, name in (("params", "model_params.yaml"),
                      ("tech", "technologies.yaml"),
                      ("disrupt", "disruptions.yaml"),
                      ("policy", "policies.yaml")):
        with (cd / name).open(encoding="utf-8") as fh:
            out[key] = yaml.safe_load(fh)
    return out


# ===========================================================================
@dataclass
class SeasonRecord:
    season: int
    year: float
    shocks: list
    adoption_rate: dict
    service_share: dict
    effective_use_rate: float
    mean_effort: dict
    contract_mix: dict
    mean_wait_days: float
    backlog_mu: float
    mean_loss_fraction: float
    avoided_loss_fraction: float
    mitigation_rate: float
    mean_income: float
    income_p10: float
    gini_income: float
    exit_rate: float
    fiscal_spend: float
    fiscal_cumulative: float
    equity_gap: float
    mountain_gap: float
    capacity_units: float
    reliability: float
    trust: float
    capable_share: float
    # Service fulfilment: area actually worked as a share of area requested.
    # Added in v0.4.2 so capacity can be calibrated on delivery rather than
    # on wait days, which depend on the entirely unsourced coefficients in
    # SDState.wait_days_for_capacity. Fulfilment is the quantity the
    # mechanisation evidence speaks to (I2 P19/P135, I3 P106, I4 P17).
    service_requested_mu: float = 0.0
    service_served_mu: float = 0.0
    fulfilment_rate: float = float("nan")
    recovery_seasons_mean: float = float("nan")
    extras: dict = field(default_factory=dict)


def _require_softmax(rule: str) -> str:
    if str(rule).lower() != "softmax":
        raise ValueError(
            f"behaviour.choice_rule={rule!r} is configured but only 'softmax' "
            "is implemented. Implement the rule or correct the configuration.")
    return "softmax"


class SmartAgriModel:
    """Sichuan smart-agriculture adoption, resilience and policy model."""

    def __init__(self, scenario: str = "baseline", seed: int | None = None,
                 config_dir: Path | str = CONFIG_DIR,
                 instruments: dict | None = None,
                 n_farmers: int | None = None,
                 seasons: int | None = None) -> None:
        self.cfg = load_configs(config_dir)
        p = self.cfg["params"]
        self.seed = int(p["meta"]["seed"] if seed is None else seed)
        # Independent random streams keep policy comparisons paired.  A
        # policy that changes the number of behavioural draws must not also
        # change the weather path or every scenario contrast mixes policy
        # effects with random-number consumption.
        streams = np.random.SeedSequence(self.seed).spawn(3)
        self.rng = np.random.default_rng(streams[0])
        self.shock_rng = np.random.default_rng(streams[1])
        self.outcome_rng = np.random.default_rng(streams[2])
        self.scenario = scenario
        self.seasons_total = seasons or int(p["meta"]["seasons"])
        self.seasons_per_year = int(p["meta"]["seasons_per_year"])

        self.tech_spec = {b["id"]: b for b in self.cfg["tech"]["bundles"]}
        self.disrupt_spec = {d["id"]: d for d in self.cfg["disrupt"]["tier1"]}

        # policy instruments for this scenario
        if instruments is None:
            sc = {s["key"]: s for s in p["scenarios"]}
            instruments = dict(sc.get(scenario, {}).get("instruments", {}) or {})
        # A scenario names the instruments it switches ON and may override some
        # of their settings; any setting it does not name falls back to the
        # documented default in policies.yaml. Instruments the scenario does
        # NOT name stay off entirely. Without this merge a scenario that sets
        # only the premium subsidy leaves coverage at zero and the instrument
        # silently does nothing.
        self.instrument_defaults = {
            i["id"]: {k: v.get("default") for k, v in
                      (i.get("decision_variables") or {}).items()}
            for i in self.cfg["policy"].get("instruments", [])}
        merged = {}
        for iid, overrides in instruments.items():
            base = dict(self.instrument_defaults.get(iid, {}))
            base.update(overrides or {})
            merged[iid] = base
        self.instruments = merged
        self.gov = Government(c_risk=p["risk_attitude"]["government"]["c"],
                              instruments=self.instruments)

        from .sd import SDState
        self.sd = SDState.from_config(p)

        # The SD timestep is 1/seasons_per_year, passed to SDState.step, and
        # `meta.seasons_per_year` is its SOLE authority. `sd.dt_years` used to
        # sit in config duplicating it, unread, and came back inert in the
        # v0.5.0 structural audit for that reason. It has been deleted rather
        # than policed.
        #
        # The first attempt at this asserted that the two agreed, which broke
        # seven tests that legitimately vary `seasons_per_year` over {1, 3, 4}
        # while leaving the documentation key at its file value. That was the
        # wrong trade: an assertion that rejects valid parameter variation
        # costs more than the stale comment it guards against, and the real
        # defect was the duplication itself -- the same agrees-by-luck pattern
        # as the two copies of `unit_capacity_mu_per_day` and the two copies
        # of the stress-shift coefficients. Removing the second copy fixes it
        # at the root; every SD rate in the config is per YEAR, and a reader
        # needs `seasons_per_year` to interpret them, which is one lookup.

        self.counties = {c["id"]: c for c in p["population"]["counties"]}
        self._build_population(n_farmers)

        # Scale every capacity-like stock to the simulated population so that
        # runs at different n_farmers remain comparable. Without this, halving
        # the population silently doubles per-capita service capacity and the
        # queue mechanism -- the core of RQ3 -- disappears.
        cfg_n = sum(c["n_farmers"] for c in self.counties.values())
        self.pop_scale = len(self.farmers) / max(cfg_n, 1)
        self.sd.budget *= self.pop_scale
        self.sd.budget_inflow_annual *= self.pop_scale
        self.sd.training_throughput *= self.pop_scale

        # Service capacity is set from a coverage ratio on total modelled area
        # so that the queue binds at a realistic utilisation. An absolute unit
        # count calibrated for a province leaves a 500-farmer run with 50x more
        # capacity than demand, which silently removes the congestion feedback.
        self.total_area_mu = sum(f.area_mu for f in self.farmers)
        coverage = float(p["sd"]["stocks"]["service_capacity"].get(
            "initial_capacity_coverage", 0.55))
        per_unit = (self.sd.unit_capacity_mu_per_day * 12.0
                    * self.sd.utilisation_ceiling)
        # NOTE: capacity is deliberately continuous, not floored at one whole
        # unit. A max(1.0, ...) floor silently inflates capacity by up to 4x
        # for populations below ~460 farmers, which disables the queue and
        # makes the coverage ratio inert. Fractional units are the correct
        # reading here: one unit is a capacity quantum, not an indivisible
        # machine, and the simulated population is itself a sample.
        self.sd.capacity_units = max(
            1e-3, coverage * self.total_area_mu / max(per_unit, 1e-9))
        # Providers hold fractional units for the same reason the SD stock
        # does: rounding each of a dozen providers up to one whole unit
        # reconstitutes the capacity inflation the fix above removes, and
        # makes the reported per-provider utilisation disagree with the
        # capacity the queue is actually allocating from.
        self._sync_provider_capacity()
        self.shockgen = ShockGenerator(
            self.shock_rng, config_dir, list(self.counties.values()),
            seasons_per_year=self.seasons_per_year)
        self.records: list[SeasonRecord] = []
        self._baseline_income: float | None = None
        self._non_power_share = float(
            self.cfg["params"]["loss"].get("non_power_outage_share", 1.0))
        _bu = self.cfg["params"]["behaviour"]["belief_update"]
        self._hazard_lr = float(_bu.get("learning_rate_hazard", 0.15))
        self._hazard_prior = -1.0   # set once _context has been built
        _ss = self.cfg["params"]["risk_attitude"]["farmer"]["stress_shift"]
        _thr = _ss["severe_loss_threshold"]
        if str(_thr).lower() == "auto":
            # Same definition of "severe" as the adoption-side risk framing:
            # damage_mult_severe x mean damage given a shock, where the mean
            # is built the same way _context builds it.
            _rf = self.cfg["params"]["behaviour"]["risk_framing"]
            _nat = [d for d in self.disrupt_spec.values()
                    if d["id"] in ("D1", "D2", "D3")]
            _mean_dmg = float(np.mean(
                [d["model"]["yield_damage_max"] * 0.45 for d in _nat]))
            _thr = _mean_dmg * float(_rf["damage_mult_severe"])
        self._risk_stress_cfg = {
            "shift": float(_ss["recent_severe_loss"]),
            "threshold": float(_thr),
            "decay": float(_ss["stress_decay_per_season"]),
            "cap": float(_ss["stress_cap"]),
        }
        self._expected_effort: dict = {}   # adaptive, updated each season
        self._expected_service: dict = {}  # served / requested, per tech
        self._build_outcome_noise()
        self._apply_mountain_adaptation()

    def refresh_cached_params(self) -> None:
        """Re-read every configuration value that __init__ caches on self.

        Any parameter consumed once at construction and stored on the instance
        is invisible to code that mutates cfg afterwards -- the sensitivity
        harness does exactly that, and silently reported ZERO effect for three
        parameters that had simply never been applied. Rather than patch the
        harness once per parameter, every cached read is centralised here and
        the harness calls this after mutating cfg. Extend this method, not the
        harness, whenever a new cached parameter is introduced.
        """
        p = self.cfg["params"]
        self._non_power_share = float(
            p["loss"].get("non_power_outage_share", 1.0))
        self._hazard_lr = float(
            p["behaviour"]["belief_update"].get("learning_rate_hazard", 0.15))
        _ss = p["risk_attitude"]["farmer"]["stress_shift"]
        _thr = _ss["severe_loss_threshold"]
        if str(_thr).lower() == "auto":
            _rf = p["behaviour"]["risk_framing"]
            _nat = [d for d in self.disrupt_spec.values()
                    if d["id"] in ("D1", "D2", "D3")]
            _thr = (float(np.mean([d["model"]["yield_damage_max"] * 0.45
                                   for d in _nat]))
                    * float(_rf["damage_mult_severe"]))
        self._risk_stress_cfg = {
            "shift": float(_ss["recent_severe_loss"]),
            "threshold": float(_thr),
            "decay": float(_ss["stress_decay_per_season"]),
            "cap": float(_ss["stress_cap"]),
        }

    def _build_outcome_noise(self) -> None:
        """Common random numbers for idiosyncratic yield noise.

        The outcome stream exists so that a policy cannot change a farmer's
        idiosyncratic yield draw merely by changing how many BEHAVIOURAL
        random numbers were consumed before it. Drawing sequentially inside
        the season loop would not achieve that: exits and adoption differ by
        scenario, so the draw ORDER differs and the pairing is lost anyway.

        Indexing the matrix by (farmer uid, season) instead guarantees that
        farmer i in season t receives the same shock-free yield draw under
        every scenario, which is what makes a paired policy contrast estimate
        the policy effect rather than the difference of two noise paths.
        """
        cv = float(self.cfg["params"]["production"]["yield_cv"])
        n = len(self.farmers)
        horizon = max(int(self.seasons_total) + 4, 64)
        self._yield_noise = np.clip(
            self.outcome_rng.normal(1.0, cv, size=(n, horizon)), 0.3, 1.7)

    def _yield_noise_for(self, uid: int, season: int) -> float:
        """Idiosyncratic yield multiplier for one farmer in one season."""
        nz = getattr(self, "_yield_noise", None)
        if nz is None or uid >= nz.shape[0] or season >= nz.shape[1]:
            cv = float(self.cfg["params"]["production"]["yield_cv"])
            return float(np.clip(self.outcome_rng.normal(1.0, cv), 0.3, 1.7))
        return float(nz[uid, season])

    def _apply_mountain_adaptation(self) -> None:
        """Instrument P7: light equipment and remote service points.

        Terrain fit caps what any technology can achieve on slope land, so no
        amount of subsidy closes the spatial gap without this instrument. P7
        raises that cap (lighter, hill-suitable equipment) and shortens the
        effective distance to service (remote service points).
        """
        p7 = self.instruments.get("P7", {})
        light = float(p7.get("light_equipment_share", 0.0) or 0.0)
        points = float(p7.get("remote_service_points", 0.0) or 0.0)
        transport = float(p7.get("transport_support", 0.0) or 0.0)

        self.terrain_fit_bonus = {
            "plain": 1.0,
            "hill": 1.0 + 0.35 * light,
            "mountain": 1.0 + 0.80 * light,
        }
        if points > 0 or transport > 0:
            reach = min(1.0, points / 40.0) * 0.5 + transport * 0.2
            for f in self.farmers:
                if f.terrain in ("hill", "mountain"):
                    f.service_distance = float(max(0.0,
                                                   f.service_distance * (1.0 - reach)))

    def _congestion_sensitive(self, tech: str) -> bool:
        """Does this bundle consume dispatched machinery capacity?

        Read from technologies.yaml rather than hardcoded, so that adding a
        bundle does not require editing three call sites in model.step.
        """
        return bool(self.tech_spec[tech]["model"].get("congestion_sensitive",
                                                      False))

    def _sync_provider_capacity(self) -> None:
        """Distribute the SD capacity stock across heterogeneous providers.

        Provider fleet weights preserve cross-provider heterogeneity, while
        their capacities sum exactly to the SD layer's available stock.  This
        prevents both global pooling and accidental capacity inflation.

        Fleet weights alone are drawn at random and have no relation to where
        demand is, which produced the defect interview validation target V4
        caught: aggregate utilisation of 0.655, comfortably below the knee of
        the wait function, while individual providers sat at 1.67 and were
        capped at a 30-day wait and roughly a third of all capacity took no
        orders at all. Machinery is mobile. I2 P165 describes fleets from
        Anhui, Henan and Jiangsu driving to whichever province is in its busy
        season, with a repair convoy behind them; I2 P171 explains why only
        part of that fleet is reachable through any one platform. `mobility`
        is therefore partial: that share of capacity chases the previous
        season's orders, the rest stays with the incumbent local fleet.
        """
        if not getattr(self, "providers", None):
            return
        weights = np.array([max(pr.capacity_weight, 1e-9)
                            for pr in self.providers], dtype=float)
        share = weights / weights.sum()
        mobility = float(self.cfg["params"]["sd"]["stocks"]["service_capacity"]
                         .get("capacity_mobility", 0.0))
        if mobility > 0.0:
            recent = np.array([max(pr.demand_signal, 0.0)
                               for pr in self.providers], dtype=float)
            if recent.sum() > 0.0:
                share = (1.0 - mobility) * share + mobility * (recent / recent.sum())
        for pr, s in zip(self.providers, share):
            pr.units = max(1e-6, self.sd.capacity_units * float(s))

    def _provider_by_id(self, uid: int) -> ServiceProvider | None:
        return next((pr for pr in self.providers if pr.uid == uid), None)

    def _candidate_providers(self, f: Farmer) -> list[ServiceProvider]:
        reachable = [pr for pr in self.providers
                     if pr.county == f.county
                     or f.county in pr.service_radius_counties]
        return reachable or list(self.providers)

    def _assign_provider(self, f: Farmer, tech: str,
                         assigned_mu: dict[int, float]) -> ServiceProvider:
        """Load-balance a request inside the farmer's service market."""
        candidates = self._candidate_providers(f)
        # A stable tie-break spreads otherwise identical requests without
        # making assignment depend on Python object/list order.
        target = (f.uid * 37 + TECHS.index(tech) * 101) % max(len(self.providers), 1)
        return min(
            candidates,
            key=lambda pr: (
                assigned_mu.get(pr.uid, 0.0) / max(pr.season_capacity_mu, 1e-9)
                + (0.0 if pr.county == f.county
                   else 0.15 * (1.0 + f.service_distance)),
                abs(pr.uid - target),
                pr.uid,
            ),
        )

    # ------------------------------------------------------------------
    def _build_population(self, n_farmers_override: int | None) -> None:
        p = self.cfg["params"]
        ra = p["risk_attitude"]
        rng = self.rng
        # Cooperative penetration. Hardcoded as `0.28 + 0.25 * service_density`
        # until v0.5.1, so the one lever that actually controls how much of the
        # population is organised was invisible to both the unread-key test and
        # the structural audit, while `n_cooperatives` -- which is only a
        # presence gate -- sat in config doing nothing.
        _coop_cfg = (p["population"].get("cooperative", {}) or {})
        _coop_base = float(_coop_cfg.get("membership_base", 0.28))
        _coop_dens = float(_coop_cfg.get("membership_density_coef", 0.25))

        # -- farmers ---------------------------------------------------
        self.farmers: list[Farmer] = []
        uid = 0
        scale = 1.0
        if n_farmers_override:
            scale = n_farmers_override / sum(c["n_farmers"]
                                             for c in self.counties.values())
        for cid, c in self.counties.items():
            n = max(1, int(round(c["n_farmers"] * scale)))
            oe = p["population"].get("operating_entities", {}) or {}
            oe_on = bool(oe.get("enabled", False))
            oe_share = (float(oe.get("share_by_terrain", {})
                              .get(c["terrain"], 0.0)) if oe_on else 0.0)
            oe_mean = float(oe.get("mean_area_mu_by_terrain", {})
                            .get(c["terrain"], 0.0))
            for _ in range(n):
                # Bimodal by design: most decision units are households, a
                # minority are operating entities of the scale I2 P10/P65
                # reports. Guarded so that a disabled tail consumes no random
                # numbers and leaves every existing seeded result identical.
                is_entity = False
                if oe_share > 0.0 and oe_mean > 0.0:
                    is_entity = bool(rng.random() < oe_share)
                if is_entity:
                    area = float(np.clip(
                        rng.lognormal(np.log(oe_mean),
                                      float(oe.get("sigma", 0.75))),
                        1.0, float(oe.get("max_area_mu", 8000.0))))
                else:
                    area = float(np.clip(rng.lognormal(
                        np.log(max(c["mean_area_mu"], 0.5)), 0.55), 0.5, 400.0))
                edu = float(np.clip(rng.normal(7.5, 3.0), 0, 16))
                age = float(np.clip(rng.normal(52, 11), 20, 80))
                coop = bool(rng.random()
                            < _coop_base
                            + _coop_dens * c["service_density"])
                # The `+ 0.06 * coop` term that used to sit in this
                # expression was a cooperative literacy premium duplicating
                # `population.cooperative.literacy_bonus`, which was itself
                # dead. It is applied once, from config, after the draw.
                lit = float(np.clip(
                    rng.beta(2.2, 3.2) + 0.02 * (edu - 7.5),
                    0.02, 0.98))
                wealth = float(np.clip(rng.lognormal(np.log(40000 + 900 * area),
                                                     0.5), 4000, 5e6))
                liq = float(np.clip(rng.beta(2.0, 3.0), 0.02, 0.95))

                # ---- RISK ATTITUDE: trait + observable covariates -----
                base = float(rng.beta(*ra["farmer"]["params"]))
                lo, hi = ra["farmer"]["support"]
                c_risk = lo + base * (hi - lo)
                cov = ra["farmer"]["covariates"]
                # prior_loss_experience was DECLARED as a covariate but was
                # silently missing from this sum, so the one channel linking
                # risk attitude to hazard exposure never operated. It is
                # proxied by how exposed the county is: unirrigated land in
                # broken terrain has seen more loss. Centred so it shifts the
                # distribution's shape, not its mean.
                _plp = ra["farmer"]["prior_loss_proxy"]
                exposure = (1.0 - float(c["irrigation_share"])) * float(
                    _plp["terrain_weight"].get(c["terrain"], 1.0))
                prior_loss = float(np.clip(exposure, 0.0, 1.0))
                c_risk += (cov["log_area_mu"] * np.log(max(area, 1.0))
                           + cov["education_years"] * (edu - 7.5)
                           + cov["age_years"] * (age - 52)
                           + cov["cooperative_member"] * coop
                           + cov["liquidity_ratio"] * (liq - 0.5)
                           + cov["digital_literacy"] * (lit - 0.5)
                           + cov["prior_loss_experience"]
                           * (prior_loss - float(_plp["centre"])))
                c_risk = float(np.clip(c_risk, 0.08, 0.92))

                # ---- DISCLOSURE SENSITIVITY --------------------------
                # Who refuses to be observed, in the interview records:
                # operators with proprietary practice worth protecting
                # (I2 P207-P210, I1 P20), and larger operations with more
                # at stake in compliance verification (I4 P26, I3 P186).
                # Cooperative members already sit inside a shared-information
                # structure, so they are less exposed. Shape is a documented
                # prior; only the sign pattern comes from the interviews.
                # Deterministic in already-drawn attributes, so it consumes
                # no random numbers and leaves every existing seeded result
                # bit-identical when the channel is off.
                disclosure_sens = float(np.clip(
                    0.40 + 0.45 * (lit - 0.5)
                    + 0.10 * np.log(max(area, 1.0) / 10.0)
                    - 0.10 * coop, 0.02, 0.98))

                self.farmers.append(Farmer(
                    uid=uid, county=cid, terrain=c["terrain"], area_mu=area,
                    c_risk=c_risk, c_risk_base=c_risk,
                    prior_loss_experience=prior_loss,
                    wealth=wealth, liquidity=liq,
                    education_years=edu, age_years=age, coop_member=coop,
                    digital_literacy=lit,
                    disclosure_sensitivity=disclosure_sens,
                    service_area_mu=area,
                    irrigation=bool(rng.random() < c["irrigation_share"]),
                    service_distance=float(np.clip(
                        1.0 - c["service_density"] + rng.normal(0, 0.12),
                        0.0, 1.0)),
                    trust=float(p["behaviour"]["trust"]["initial"]),
                    belief_efficacy={t: float(np.clip(rng.normal(
                        p["behaviour"]["belief_update"]["prior_efficacy_mean"],
                        p["behaviour"]["belief_update"]["prior_efficacy_sd"]),
                        0.01, 0.8)) for t in TECHS},
                ))
                uid += 1

        self._wire_network()

        # -- providers -------------------------------------------------
        self.providers: list[ServiceProvider] = []
        cids = list(self.counties)
        n_prov = int(p["population"]["n_providers"])
        for j in range(n_prov):
            county_index = j % len(cids)
            cid = cids[county_index]
            base = float(rng.beta(*ra["provider"]["params"]))
            lo, hi = ra["provider"]["support"]
            c2 = lo + base * (hi - lo)
            fleet_weight = float(rng.integers(3, 12))
            # Provider risk attitude carried NO covariates until v0.4.7,
            # although four were declared, so c2 was a bare beta draw while
            # farmer c1 took seven. That asymmetry sat inside the (c1, c2)
            # pair the contract layer turns into contract form and effort.
            # fleet_size is applied because the fleet weight already exists
            # and already drives capacity; the other three declared
            # coefficients have no attribute and no evidence behind them and
            # stay explicitly not-implemented in config.
            prov_cov = ra["provider"].get("covariates", {})
            c2 += (float(prov_cov.get("fleet_size", 0.0))
                   * (fleet_weight - float(ra["provider"].get(
                       "fleet_size_centre", 7.0))))
            c2 = float(np.clip(c2, 0.06, 0.92))
            self.providers.append(ServiceProvider(
                uid=j, county=cid, c_risk=c2,
                units=fleet_weight, capacity_weight=fleet_weight,
                utilisation_ceiling=float(
                    p["sd"]["stocks"]["service_capacity"]["utilisation_ceiling"]),
                unit_capacity_mu_per_day=float(
                    self.tech_spec["T3"]["model"]["capacity_mu_per_unit_per_day"]),
                price_per_mu=float(
                    self.tech_spec["T3"]["model"]["service_price_per_mu"]),
                u_min_base=float(p["contract"]["u_min_provider_base"]),
                service_radius_counties=(
                    cids[(county_index - 1) % len(cids)],
                    cids[(county_index + 1) % len(cids)],
                ),
            ))

        # -- cooperatives ----------------------------------------------
        _co = (p["population"].get("cooperative", {}) or {})
        self.cooperatives = [
            Cooperative(uid=k, county=cids[k % len(cids)],
                        access_discount=float(_co.get("access_discount", 0.0)),
                        literacy_bonus=float(_co.get("literacy_bonus", 0.0)))
            for k in range(int(p["population"]["n_cooperatives"]))]
        # Extension training reaches cooperatives as a matter of routine
        # (I2 P181: 那些合作社...农业技术推广、培训都会做; I2 P46: many can
        # already fly drones themselves). Applied once, deterministically,
        # after the population draw, so it consumes no random numbers.
        _lit_bonus = float(_co.get("literacy_bonus", 0.0))
        if _lit_bonus > 0.0 and self.cooperatives:
            for f in self.farmers:
                if f.coop_member:
                    f.digital_literacy = float(np.clip(
                        f.digital_literacy + _lit_bonus, 0.0, 1.0))
        for f in self.farmers:
            if f.coop_member:
                for co in self.cooperatives:
                    if co.county == f.county:
                        co.members.append(f.uid)
                        break

    def _wire_network(self) -> None:
        """County-biased directed peer sets with local-tie rewiring.

        This is not a Watts-Strogatz ring lattice. The configured k is a
        target: removing self-links and duplicates can reduce realised degree.
        """
        p = self.cfg["params"]["behaviour"]["peer_network"]
        k, bias = int(p["k"]), float(p["within_county_bias"])
        # p_rewire was declared (type: watts_strogatz) but never read, so the
        # graph was a fixed county-biased random graph with no rewiring and
        # the documented small-world structure did not exist.
        p_rw = float(p.get("p_rewire", 0.0))
        by_county: dict[str, list[int]] = {}
        for f in self.farmers:
            by_county.setdefault(f.county, []).append(f.uid)
        all_ids = [f.uid for f in self.farmers]
        for f in self.farmers:
            same = by_county[f.county]
            n_in = int(round(k * bias))
            peers = set()
            if len(same) > 1:
                peers.update(self.rng.choice(
                    same, size=min(n_in, len(same) - 1), replace=False).tolist())
            peers.update(self.rng.choice(
                all_ids, size=max(0, k - n_in), replace=False).tolist())
            # rewire each local tie to a random global node with prob p_rewire
            if p_rw > 0 and peers:
                local = [q for q in peers if q in same]
                for q in local:
                    if self.rng.random() < p_rw:
                        peers.discard(q)
                        peers.add(int(self.rng.choice(all_ids)))
            peers.discard(f.uid)
            f.peers = sorted(peers)

    # ------------------------------------------------------------------
    # Season loop
    # ------------------------------------------------------------------
    def step(self, season: int, force_shocks: list[str] | None = None) -> SeasonRecord:
        p = self.cfg["params"]
        rng = self.rng
        month = p["production"]["crop_calendar"]["critical_window_months"][0]
        self._current_season = season
        intensity = self._season_profile(season)
        active = [f for f in self.farmers if not f.exited]
        for f in active:
            # Area needing a bought operation THIS season. Everything that
            # touches the queue, the bill for capacity-consuming services and
            # the realised routine benefit is measured on this, not on the
            # farm's full area.
            f.service_area_mu = f.area_mu * intensity
            f.service_paid = 0.0
            f.last_insurance_receipt = 0.0
            f.last_claim_amount = 0.0
            for t in TECHS:
                f.served[t] = False
                f.provider_id[t] = -1
            due = [amount for due_season, amount in f.pending_indemnities
                   if due_season <= season]
            f.pending_indemnities = [
                (due_season, amount)
                for due_season, amount in f.pending_indemnities
                if due_season > season
            ]
            f.last_insurance_receipt = float(sum(due))

        # -- 1. SD -> ABM ---------------------------------------------
        sd_state = self.sd.interface()
        gov_terms = self.gov.terms(sd_state)

        # -- 2. reliability and expected wait --------------------------
        p5 = self.instruments.get("P5", {})
        reserved = float(p5.get("reserved_capacity_share", 0.0))
        prior_demand = sum(f.area_mu for f in active) * 0.45
        wait_prior = self.sd.expected_wait_days(prior_demand, reserved)

        # device-level availability x system-level infrastructure reliability
        reliability = {t: float(np.clip(
            self.tech_spec[t]["model"]["availability_base"]
            * sd_state["reliability"], 0.1, 0.99)) for t in TECHS}

        # verifiability: monitoring technology is what makes the
        # first-best contract enforceable at all
        vcfg = p["contract"]["verifiability"]
        verifiability = {
            "T1": vcfg["with_T1_remote_sensing"],
            "T2": vcfg["with_T2_sensors"],
            "T3": vcfg["with_T3_telemetry"],
        }

        # -- 3. adoption ----------------------------------------------
        ctx = self._context(gov_terms, reliability, verifiability,
                            {t: wait_prior for t in TECHS}, sd_state)
        for f in active:
            f.decide_adoption(ctx, rng)

        # Draw the realised event before dispatch so P5's reserved emergency
        # capacity can actually respond to an actionable warning.  Adoption
        # still uses ex-ante beliefs because the draw occurs afterwards.
        # Equipment breaks BEFORE the shock is drawn, so a farmer whose
        # machine is down meets the season already degraded (I4 P30).
        self._equipment_failure_rate = self._draw_equipment_failures(active, season)

        events = self.shockgen.draw_season(season, month, force=force_shocks)
        lead_gain = float(p5.get("lead_time_gain_days", 0.0) or 0.0)
        if lead_gain > 0:
            for ev in events:
                if ev.warning_lead_days > 0:
                    ev.warning_lead_days += lead_gain

        def emergency_eligible(farmer: Farmer, tech: str) -> bool:
            if tech != "T3":
                return False
            return any(
                not ev.is_economic
                and ev.warning_lead_days > 0
                and ev.severity_for(farmer.county) > 0
                for ev in events
            )

        # -- 4. matching and queueing ---------------------------------
        self._sync_provider_capacity()
        for pr in self.providers:
            pr.reset_season()
        demand_mu = 0.0
        demand_by_county: dict[str, float] = {cid: 0.0 for cid in self.counties}
        requests: list[tuple[Farmer, str]] = []
        for f in active:
            for t in TECHS:
                # Which bundles consume machinery capacity is declared per
                # bundle now (`congestion_sensitive`); it used to be a
                # hardcoded ("T2", "T3") tuple while the flag sat unread.
                if f.mode[t] == "service" and self._congestion_sensitive(t):
                    demand_mu += f.service_area_mu
                    demand_by_county[f.county] = (
                        demand_by_county.get(f.county, 0.0) + f.service_area_mu)
                    requests.append((f, t))
        # First assign every request to a provider-specific market.  The same
        # provider ID is then used for capacity, effort, payment and revenue.
        assigned_mu = {pr.uid: 0.0 for pr in self.providers}
        provider_requests = {pr.uid: [] for pr in self.providers}
        rng.shuffle(requests)
        requests.sort(key=lambda r: (r[0].service_distance,
                                     -float(r[0].coop_member)))
        for f, t in requests:
            pr = self._assign_provider(f, t, assigned_mu)
            assigned_mu[pr.uid] += f.service_area_mu
            provider_requests[pr.uid].append((f, t))
            f.provider_id[t] = pr.uid

        # Remember where the work has been, so mobile capacity can follow it
        # next season (see _sync_provider_capacity). Exponentially smoothed:
        # a raw one-season signal makes the reallocation a lagged control
        # rule that oscillates against the convex wait function.
        alpha = float(self.cfg["params"]["sd"]["stocks"]["service_capacity"]
                      .get("demand_signal_smoothing", 1.0))
        for pr in self.providers:
            pr.demand_signal = (alpha * assigned_mu[pr.uid]
                                + (1.0 - alpha) * pr.demand_signal)

        wait_by_provider = {
            pr.uid: self.sd.wait_days_for_capacity(
                assigned_mu[pr.uid], pr.season_capacity_mu * (1.0 - reserved))
            for pr in self.providers
        }
        wait_days = (float(np.average(
            [wait_by_provider[pr.uid] for pr in self.providers],
            weights=[max(assigned_mu[pr.uid], 1e-9) for pr in self.providers]))
            if requests else 1.0)
        ctx["expected_wait_days"] = {t: wait_days for t in TECHS}
        ctx["demand_pressure"] = {
            pr.uid: assigned_mu[pr.uid] / max(pr.season_capacity_mu, 1e-9)
            for pr in self.providers
        }

        # Capacity is enforced separately for every provider.  Near and
        # cooperative farmers retain priority within each local queue.
        served_ids = set()
        for pr in self.providers:
            capacity_left = pr.season_capacity_mu * (1.0 - reserved)
            unserved = []
            for f, t in provider_requests[pr.uid]:
                if capacity_left >= f.service_area_mu:
                    capacity_left -= f.service_area_mu
                    pr.served_mu_season += f.service_area_mu
                    f.served[t] = True
                    served_ids.add((f.uid, t))
                else:
                    unserved.append((f, t))
            # P5 releases the reserved pool only for T3 requests in counties
            # hit by a warned event; unused reserve is not silently reassigned
            # to routine work.
            emergency_left = pr.season_capacity_mu * reserved
            still_unserved = []
            for f, t in unserved:
                if (emergency_eligible(f, t)
                        and emergency_left >= f.service_area_mu):
                    emergency_left -= f.service_area_mu
                    pr.served_mu_season += f.service_area_mu
                    f.served[t] = True
                    served_ids.add((f.uid, t))
                else:
                    still_unserved.append((f, t))
            for f, t in still_unserved:
                pr.backlog_mu += f.service_area_mu
        backlog = sum(pr.backlog_mu for pr in self.providers)
        requested_mu = demand_mu
        served_mu = sum(pr.served_mu_season for pr in self.providers)
        fulfilment = (served_mu / requested_mu) if requested_mu > 1e-9 else float("nan")
        fulfilment_by_terrain = {}
        for terrain in ("plain", "hill", "mountain"):
            req = sum(f.service_area_mu for f, t in requests if f.terrain == terrain)
            got = sum(f.service_area_mu for f, t in requests
                      if f.terrain == terrain and (f.uid, t) in served_ids)
            fulfilment_by_terrain[terrain] = (got / req) if req > 1e-9 else float("nan")

        # -- 5. contracting: the Guo-Parlar-Zhang layer ----------------
        contract_mix = {"linear": 0, "concave": 0, "convex": 0,
                        "self": 0, "infeasible": 0}
        effort_by_tech = {t: [] for t in TECHS}
        for f in active:
            for t in TECHS:
                mode = f.mode[t]
                if mode == "none":
                    f.effort[t] = 0.0
                    continue
                pr = (self._provider_by_id(f.provider_id[t])
                      if mode == "service" else None)
                if mode == "service" and not self._congestion_sensitive(t):
                    # Information services do not consume machinery capacity.
                    if pr is None:
                        pr = self._assign_provider(
                            f, t, {x.uid: x.served_mu_season for x in self.providers})
                        f.provider_id[t] = pr.uid
                    f.served[t] = True
                if (mode == "service" and self._congestion_sensitive(t)
                        and (f.uid, t) not in served_ids):
                    f.effort[t] = 0.0            # requested but never served
                    f.state[t] = STATE_ACQUIRED
                    continue
                (e_dem, form, anchor, expected_payment,
                 contract_c1, contract_c2) = f.contract_effort(t, pr, ctx)
                e_real = f.realised_effort(t, e_dem, ctx, mode)
                f.effort[t] = e_real
                f.contract_form[t] = form
                f.contract_anchor[t] = anchor
                f.contract_expected_payment[t] = expected_payment
                f.contract_c1[t] = contract_c1
                f.contract_c2[t] = contract_c2
                if pr is not None:
                    pr._effort_accum.append(e_real)
                    f.provider_id[t] = pr.uid
                if "infeasible" in form:
                    contract_mix["infeasible"] += 1
                    f.served[t] = False
                elif "self" in form:
                    contract_mix["self"] += 1
                elif form in contract_mix:
                    contract_mix[form] += 1
                if e_real > 0:
                    f.experience[t] = f.experience.get(t, 0) + 1
                    f.state[t] = STATE_USED
                    effort_by_tech[t].append(e_real)
                    # Effort applied to a machine that was actually working.
                    #
                    # v0.4.9. Until this version equipment downtime reduced
                    # delivered mitigation and routine benefit but could not
                    # touch the state ladder, because promotion tested
                    # realised effort and literacy only. That left the ladder
                    # unable to represent the single most-cited failure mode
                    # in the interview corpus: I3 P152's device that works
                    # when installed, breaks after a period, and is then left
                    # unmaintained (I3 P18, "设备后期运维没人管"). A farmer in
                    # that position is precisely ACQUIRED-but-not-effectively-
                    # used, which is the distinction the ladder exists to draw.
                    #
                    # Downtime scales the effort test rather than gating it,
                    # so no new threshold is invented; realised EFFORT itself
                    # is left alone, because effort is the agent's choice
                    # variable in the principal-agent core and multiplying it
                    # by an exogenous availability factor would conflate
                    # choosing to work with being able to.
                    applied = e_real * (1.0 - float(f.failure_downtime.get(t, 0.0)))
                    if applied >= 0.6 and f.digital_literacy >= self.tech_spec[t][
                            "model"]["digital_literacy_threshold"]:
                        f.state[t] = STATE_EFFECTIVE
        for pr in self.providers:
            pr.close_season()
        # roll the adaptive effort expectation forward
        for t in TECHS:
            vals = effort_by_tech.get(t) or []
            if vals:
                self._expected_effort[t] = float(np.mean(vals))
        # and the service fill rate: requested vs actually served
        for t in TECHS:
            req = [f for f in active if f.mode.get(t) == "service"]
            if req:
                self._expected_service[t] = float(
                    np.mean([1.0 if f.served.get(t) else 0.0 for f in req]))

        # -- 6. shock consequences ------------------------------------
        # Events were drawn immediately after adoption so dispatch could use
        # P5 warning lead time and emergency capacity.
        price_stress = 0.0
        tech_avail = 1.0
        infra_shock = 0.0
        for ev in events:
            if ev.is_economic:
                price_stress = max(price_stress, ev.price_multiplier - 1.0)
            tech_avail = min(tech_avail, ev.tech_availability)
            if ev.tech_availability < 0.9:
                infra_shock = max(infra_shock, ev.severity)

        # -- 7. outcomes ----------------------------------------------
        base_val = float(p["production"]["base_yield_value_per_mu"])
        stage_vuln = p["loss"]["stage_vulnerability"]
        cap_mit = float(p["loss"]["max_total_mitigation"])
        # Hazards that share one physical cause are not additive in a county.
        # D3 is defined as heat PLUS drought, so a dry spell that also meets
        # the D3 heat criterion triggers D1 as well; summing the two counted
        # the same drought twice. Within each group only the member with the
        # larger no-technology damage in the county is kept.
        overlap_groups = [set(g) for g in
                          (p["loss"].get("non_additive_hazards") or [])]
        losses, incomes, avoided = [], [], []
        delivered, failures = 0, 0

        for f in active:
            county = self.counties[f.county]
            gross = base_val * f.area_mu
            cost = float(p["production"]["input_cost_per_mu"]) * f.area_mu
            cost *= (1.0 + price_stress)

            dmg = 0.0
            mitig_total = 0.0
            # Reset ONCE per farmer, not once per event: `observed` below is
            # aggregated over the whole season, so the attenuation used to
            # normalise it must correspond to the season too. Resetting inside
            # the loop kept only the last event's factors.
            f._last_atten = {}
            best_mit = -1.0
            hazards = [(ev, damage_fraction(
                ev, f.county, f.terrain, stage_vuln,
                self.disrupt_spec[ev.shock_id].get("model", {}),
                float(f.irrigation))) for ev in events if not ev.is_economic]
            for group in overlap_groups:
                hit = [k for k, (ev, d0) in enumerate(hazards)
                       if ev.shock_id in group and d0 > 0.0]
                if len(hit) > 1:
                    keep = max(hit, key=lambda k: hazards[k][1])
                    hazards = [h for k, h in enumerate(hazards)
                               if k == keep or k not in hit]
            for ev, d in hazards:
                _pending = {}
                f._atten_sink = _pending
                mit = self._mitigation(f, ev, tech_avail, reliability)
                # keep the attenuation from the event that actually drove
                # the season's mitigation, which is the one `observed` reflects
                if mit > best_mit:
                    best_mit = mit
                    f._last_atten = dict(_pending)
                mitig_total = max(mitig_total, mit)
                dmg += d * (1.0 - min(mit, cap_mit))
            dmg_nomit = sum(d for _, d in hazards)
            dmg = float(np.clip(dmg, 0.0, 1.0))
            dmg_nomit = float(np.clip(dmg_nomit, 0.0, 1.0))

            yield_noise = self._yield_noise_for(f.uid, season)
            revenue = gross * (1.0 - dmg) * yield_noise
            outcome_fraction = float(np.clip((1.0 - dmg) * yield_noise,
                                             1e-6, 1.0))

            # technology cost actually paid
            paid = 0.0
            for t in TECHS:
                if f.mode[t] == "service":
                    if not f.served[t]:
                        continue
                    price = ctx["service_price"].get(t, 0.0)
                    # The outcome-contingent payment multiplier was removed
                    # after measurement: with a service bill of ~256 against
                    # gross output of ~26,700, even the full 0.25-2.50 swing
                    # moved income by ~1.5 per cent, and gini, p10 income and
                    # mitigation were all unchanged to three decimals. It
                    # added a moving part and a scale-matching failure mode
                    # without changing any reported quantity. Contract
                    # curvature still acts where it is identified: through
                    # b(e) and the effort level e*.
                    # T1 is an annual subscription levied on the whole farm
                    # whatever the season; T2/T3 are bought per operation, so
                    # they bill on the area actually worked.
                    bill_area = f.area_mu if t == "T1" else f.service_area_mu
                    gross_bill = price * bill_area
                    voucher = min(gov_terms["voucher_per_mu"], price) * min(
                        bill_area, gov_terms["voucher_max_mu"])
                    if gov_terms["voucher_targeting"] == "smallholder" and f.area_mu > 30:
                        voucher = 0.0
                    if gov_terms["voucher_targeting"] == "mountain" and f.terrain != "mountain":
                        voucher = 0.0
                    voucher = min(voucher, gross_bill)
                    farmer_bill = max(gross_bill - voucher, 0.0)
                    paid += farmer_bill
                    f.service_paid += farmer_bill
                    self.gov.spent_season += voucher
                    pr = self._provider_by_id(f.provider_id[t])
                    if pr is not None:
                        pr.revenue_season += gross_bill
                elif f.mode[t] == "own":
                    m = self.tech_spec[t]["model"]
                    # Selected by the capex key the bundle DECLARES, exactly
                    # as agents.adoption_value now does. This site still had
                    # the `t == "T2"` shorthand after that was fixed, and the
                    # two must agree: the decision rule and the accounting
                    # pricing the same machine differently is precisely the
                    # disagreement the routine-benefit comment above warns of.
                    capex = (m["capex_per_mu"] * f.area_mu
                             if "capex_per_mu" in m
                             else m.get("capex_own_per_unit", 0.0))
                    # Seasonal share of straight-line capital recovery, as in
                    # agents.adoption_value: lifetime is in years, the step is
                    # one season.
                    life = max(m.get("lifetime_years", 5), 1) * self.seasons_per_year
                    sub = min(capex * gov_terms["subsidy_rate"],
                              gov_terms["subsidy_cap"])
                    paid += (capex - sub) / life + m.get("opex_per_mu", 0.0) * f.area_mu
                    self.gov.spent_season += sub / life

            # insurance
            indemnity = f.last_insurance_receipt
            if gov_terms["insurance_coverage"] > 0:
                premium = (gross * 0.06 * (1 - gov_terms["insurance_premium_subsidy"]))
                paid += premium
                self.gov.spent_season += gross * 0.06 * gov_terms["insurance_premium_subsidy"]
                if dmg > 0.15:
                    basis = 1.0 - gov_terms["insurance_basis_risk"]
                    claim = gross * dmg * gov_terms["insurance_coverage"] * basis
                    f.last_claim_amount = claim
                    lag_days = max(float(gov_terms["insurance_payout_lag"]), 0.0)
                    season_days = 365.0 / max(self.seasons_per_year, 1)
                    lag_steps = int(np.ceil(lag_days / season_days)) if lag_days > 0 else 0
                    if lag_steps == 0:
                        indemnity += claim
                    else:
                        f.pending_indemnities.append((season + lag_steps, claim))
                        delay_penalty = p["behaviour"]["trust"][
                            "loss_on_payment_delay"] * min(lag_days / season_days, 1.0)
                        f.trust = max(0.05, f.trust - delay_penalty)

            # realised routine benefit, so that what a farmer receives matches
            # what adoption_value promised; without this the decision rule and
            # the accounting would disagree and income would be understated
            routine_realised = 0.0
            for t in TECHS:
                if f.state[t] not in (STATE_USED, STATE_EFFECTIVE):
                    continue
                if f.mode[t] == "service" and not f.served[t]:
                    continue
                tm = self.tech_spec[t]["model"]
                rb = float(tm.get("routine_benefit_per_mu", 0.0))
                if rb <= 0.0:
                    continue
                fit_t = min(1.0, float(tm["terrain_fit"].get(f.terrain, 1.0))
                            * float(getattr(self, "terrain_fit_bonus", {})
                                    .get(f.terrain, 1.0)))
                routine_realised += (rb * f.service_area_mu * fit_t
                                     * reliability[t]
                                     * self._terrain_reliability(f.terrain)
                                     * (1.0 - float(
                                         f.failure_downtime.get(t, 0.0))))

            income = revenue - cost - paid + indemnity + routine_realised
            f.last_income = income
            f.last_loss = dmg

            # ENDOGENOUS RISK ATTITUDE. A severe loss raises risk aversion;
            # the shift decays back toward the structural level over a few
            # calm seasons. The configuration declared this channel as
            # active ("only the loss-experience and low-liquidity channels
            # currently fire") but nothing implemented it, so c1 was a fixed
            # trait and the shock -> risk attitude -> adoption feedback that
            # the study is about could not operate.
            # learn about HAZARD FREQUENCY, not just efficacy: a farmer who
            # stops being hit should stop paying for protection
            f.update_hazard_belief(bool(dmg_nomit > 0.02),
                                   self._hazard_prior, self._hazard_lr)

            rs = self._risk_stress_cfg
            f.risk_stress *= (1.0 - rs["decay"])
            if dmg >= rs["threshold"]:
                f.risk_stress = min(f.risk_stress + rs["shift"], rs["cap"])
            f.c_risk = float(np.clip(f.c_risk_base + f.risk_stress, 0.08, 0.92))
            f.wealth = max(f.wealth + income - cost * 0.0, 1000.0)
            f.income_history.append(income)
            f.loss_history.append(dmg)
            losses.append(dmg)
            incomes.append(income)
            avoided.append(max(dmg_nomit - dmg, 0.0))

            if mitig_total > 0.05 and dmg_nomit > 0.05:
                delivered += 1
            served_but_late = any(
                f.mode[t] == "service" and f.effort[t] == 0.0 for t in TECHS)
            # A service failure needs a service: non-adopters with a large
            # unmitigated loss were counted here too, feeding institutional
            # trust the same artefact the individual trust update had.
            if served_but_late or (any(f.mode[t] != "none" for t in TECHS)
                                   and mitig_total <= 0.01 and dmg > 0.2):
                failures += 1

            # -- 8. learning, trust, exit ------------------------------
            f._last_observed = ((dmg_nomit - dmg) / max(dmg_nomit, 1e-6)
                                if dmg_nomit > 0.02 else None)
            if income < 0:
                f.bad_seasons += 1
            else:
                f.bad_seasons = max(0, f.bad_seasons - 1)
            ex = p["behaviour"]["exit_rule"]
            if (f.bad_seasons >= ex["consecutive_bad_seasons"]
                    and rng.random() < ex["exit_probability_when_triggered"]):
                f.exited = True
                for t in TECHS:
                    f.state[t] = STATE_EXITED

        # Beliefs update in a second pass so that peer signals reflect this
        # season's outcomes for everyone, not a within-season ordering.
        self._pop_index = {g.uid: g for g in active}
        for f in active:
            self._update_beliefs(f, events, getattr(f, "_last_observed", None))

        # recovery tracking
        if self._baseline_income is None:
            self._baseline_income = float(np.mean(incomes)) if incomes else 0.0
        self._track_recovery(active)

        # -- 9. ABM -> SD ---------------------------------------------
        eff_rate = self._effective_use_rate(active)
        n_active = max(len(active), 1)
        abm_feedback = {
            "expenditure": self.gov.spent_season,
            "requested": self.gov.spent_season * 1.15,
            "n_farmers": len(self.farmers),
            "effective_use_rate": eff_rate,
            "infrastructure_shock": infra_shock,
            "delivered_rate": delivered / n_active,
            "failure_rate": failures / n_active,
            "equipment_failure_rate": getattr(self, "_equipment_failure_rate", 0.0),
        }
        p3 = self.instruments.get("P3", {})
        p4 = self.instruments.get("P4", {})
        # P3 in COVERAGE units. `new_centres_per_year x units_per_centre` was
        # left over from the absolute-unit-count stock and added 120 units a
        # season to a stock of 1.85, i.e. unlimited capacity. See the P3 block
        # in policies.yaml.
        policy_units = (float(p3.get("coverage_added_per_year", 0.0))
                        * self.total_area_mu
                        / max(self.sd.unit_capacity_mu_per_day * 12.0
                              * self.sd.utilisation_ceiling, 1e-9)
                        / self.seasons_per_year)
        # P3 declares `mountain_allocation_share` and NOTHING read it, so the
        # instrument could not do the one thing its own `equity_flag:
        # depends_on_allocation` says it does -- direct new capacity uphill,
        # which is what I5 P31 says the mountains lack. That share of each
        # season's commissioned units is now credited to providers whose home
        # county is hill or mountain, in the same proportional-growth idiom
        # _market_entry_units uses, so the next _sync_provider_capacity
        # allocates the larger stock towards them.
        self._allocate_capacity_uphill(
            policy_units, float(p3.get("mountain_allocation_share", 0.0) or 0.0))
        # P4 as a share of the ACTIVE population, and capped at it: the SD
        # layer already caps delivery, so charging for the uncapped offer
        # billed for training nobody received.
        training_slots = min(
            float(p4.get("share_of_farmers_per_year", 0.0))
            * len(active) / self.seasons_per_year,
            float(len(active)))
        sd_policy = {
            "new_units_this_step": (policy_units
                                    + self._market_entry_units(demand_by_county,
                                                               sd_state)),
            "training_slots_this_step": training_slots,
            "skill_gain": p4.get("skill_gain", 0.12),
            "followup_support": p4.get("followup_support", False),
        }
        # Instruments P3, P4, P5 and P7 were free until v0.4.3, so four of the
        # seven appeared on the Pareto frontier by construction. The
        # interviews say operating and expansion money is the binding
        # constraint (I3 P21/P121, I5 P29), which is the opposite of
        # costless. Values come from policies.yaml `unit_costs` and are
        # documented priors, not costings.
        self.gov.spent_season += self._policy_delivery_cost(
            season, policy_units, training_slots, sd_state)
        self.gov.spent_total += self.gov.spent_season
        new_sd = self.sd.step(1.0 / self.seasons_per_year, abm_feedback, sd_policy)

        # -- SD -> ABM feedback (v0.5.0) -------------------------------
        # Until v0.5.0 the two stocks below were advanced here, recorded, and
        # read by nothing. See the `sd_coupling` block in model_params.yaml.
        _cpl = self.cfg["params"].get("sd_coupling", {}) or {}
        _pull = float(_cpl.get("institutional_trust_pull", 0.0) or 0.0)
        if _pull > 0.0:
            _anchor = float(new_sd["trust"])
            for f in active:
                f.trust = float(np.clip(
                    f.trust + _pull * (_anchor - f.trust), 0.05, 0.95))
        _ambient = float(_cpl.get("ambient_literacy_gain", 0.0) or 0.0)
        if _ambient > 0.0:
            _capable = float(new_sd["capable_share"])
            for f in active:
                # ONLY farmers who actually hold a technology.
                #
                # The first version of this applied the gain to every active
                # farmer, which contradicts the passage it was built from.
                # I3 P67 is about people who HAVE devices: 设备采了一大堆数据，
                # 没有专业的人来解读，变不成农事决策 -- the devices gather a
                # pile of data, nobody can interpret it, so it never becomes a
                # farming decision. A farmer with no equipment gains nothing
                # from ambient interpretive capacity because there is no data
                # to interpret.
                #
                # It also had a distributional side-effect the corpus does not
                # support. The `(1 - literacy)` term is gap-closing, so as
                # written it gave the largest boost to the least literate --
                # who are disproportionately non-adopters and cash-poor. That
                # compressed the liquidity gradient in adoption and, under the
                # near-saturated `fee_anchor` profile, inverted it: validation
                # target V7 went from passing to failing with the top
                # liquidity quartile above the bottom in only 3 of 10 paired
                # seeds. I2 P24/P145/P171 are explicit that liquidity
                # constrains adoption, so an equalising side-effect on that
                # gradient is an artefact of the functional form, not a result.
                if all(f.mode[t] == "none" for t in TECHS):
                    continue
                f.digital_literacy = float(np.clip(
                    f.digital_literacy
                    + _ambient * _capable * (1.0 - f.digital_literacy),
                    0.0, 1.0))

        # Training raises literacy of a sample of farmers, and that gain
        # DECAYS without follow-up support. P4 declares
        # `decay_rate_annual` and `followup_support` and states that "skill
        # decays without follow-up, so one-off training campaigns produce a
        # transient bump that the model will show fading" -- but neither key
        # was read, so every gain was permanent and a single campaign looked
        # like a durable capability increase. Decay is applied to the trained
        # increment only, so untrained farmers are unaffected.
        decay_a = float(p4.get("decay_rate_annual", 0.0))
        if decay_a > 0 and not p4.get("followup_support", False):
            per_season = 1.0 - (1.0 - decay_a) ** (1.0 / self.seasons_per_year)
            for f in active:
                gain = getattr(f, "trained_gain", 0.0)
                if gain > 1e-9:
                    lost = gain * per_season
                    f.digital_literacy = float(np.clip(
                        f.digital_literacy - lost, 0.0, 1.0))
                    f.trained_gain = gain - lost
        if sd_policy["training_slots_this_step"] > 0:
            n_tr = int(min(sd_policy["training_slots_this_step"], len(active)))
            for f in rng.choice(active, size=n_tr, replace=False):
                before = f.digital_literacy
                f.digital_literacy = float(np.clip(
                    f.digital_literacy + p4.get("skill_gain", 0.12), 0, 1))
                f.trained_gain = getattr(f, "trained_gain", 0.0) + (
                    f.digital_literacy - before)

        rec = self._record(season, events, active, losses, incomes, avoided,
                           contract_mix, effort_by_tech, wait_days, backlog,
                           new_sd, requested_mu, served_mu, fulfilment,
                           fulfilment_by_terrain)
        self.records.append(rec)
        self.gov.spent_season = 0.0
        return rec

    # ------------------------------------------------------------------
    def _context(self, gov_terms, reliability, verifiability, wait, sd_state):
        p = self.cfg["params"]
        nat = [d for d in self.disrupt_spec.values()
               if d.get("family") != "economic"]
        # probability that AT LEAST ONE natural shock occurs this season
        p_none = 1.0
        for d in nat:
            p_period = annual_to_period_probability(
                float(d["model"]["annual_probability_prior"]),
                self.seasons_per_year,
            )
            p_none *= (1.0 - p_period)
        shock_prob = 1.0 - p_none
        # expected damage CONDITIONAL on a shock, severity-weighted
        exp_damage_given = float(np.mean(
            [d["model"]["yield_damage_max"] * 0.45 for d in nat]))
        fr = p["behaviour"].get("frictions", {})
        bh = p["behaviour"].get("risk_framing", {})
        if self._hazard_prior < 0.0:
            self._hazard_prior = float(shock_prob)
        return {
            "shock_probability": shock_prob,
            "expected_damage_given_shock": exp_damage_given,
            "input_cost_per_mu": float(p["production"]["input_cost_per_mu"]),
            # Conditional damage distribution, as multiples of the mean.
            # Derived from the calibrated Beta severity parameters so
            # the tail a risk-averse farmer reacts to is preserved.
            "severe_share": float(bh.get("severe_share", 0.25)),
            "damage_mult_moderate": float(bh.get("damage_mult_moderate", 0.62)),
            "damage_mult_severe": float(bh.get("damage_mult_severe", 2.14)),
            "max_mitigation": float(p["loss"]["max_total_mitigation"]),
            "income_floor": float(p["behaviour"].get("frictions", {})
                                  .get("income_floor", 200.0)),
            "switch_share": float(fr.get("switching_cost_share", 0.25)),
            "switch_floor": float(fr.get("switching_cost_floor", 40.0)),
            "tech_spec": self.tech_spec,
            "policy": gov_terms,
            "population": {f.uid: f for f in self.farmers},
            "reliability": reliability,
            "terrain_reliability_multiplier": self._terrain_reliability_map(),
            "service_settlement": p.get("interview_assumptions", {}).get(
                "service_settlement", {}),
            "verifiability": verifiability,
            "expected_wait_days": wait,
            # ADAPTIVE EXPECTATIONS. This was a hard-coded 0.6 while providers
            # actually delivered about 0.73, so every farmer systematically
            # understated the benefit of adopting by roughly 22 per cent and
            # the model carried a permanent pessimism bias. Farmers now use
            # last season's realised mean effort, falling back to the prior
            # only in the first season when nothing has been observed yet.
            # Fraction of service requests actually filled last season. The
            # routine benefit is only received if the provider turns up, and
            # without this farmers valued it at 100 per cent while congestion
            # withheld about 19 per cent of it -- the decision rule and the
            # accounting disagreed by exactly the queue.
            "expected_service_rate": {t: self._expected_service.get(t, 1.0)
                                      for t in TECHS},
            "expected_effort": {(t, m): self._expected_effort.get(t, 0.6)
                                for t in TECHS
                                for m in ("own", "service")},
                        "base_value_per_mu": float(p["production"]["base_yield_value_per_mu"]),
            "service_price": {
                "T2": self.tech_spec["T2"]["model"]["opex_per_mu"] * 2.2,
                "T3": self.tech_spec["T3"]["model"]["service_price_per_mu"],
                "T1": (self.tech_spec["T1"]["model"].get("opex_per_mu", 0.0)
                       + self.tech_spec["T1"]["model"].get(
                           "service_price_per_mu_annual", 0.0) / self.seasons_per_year),
            },
            "terrain_fit_bonus": getattr(self, "terrain_fit_bonus", {}),
            "access_cost_scale": float(fr.get("access_cost_scale", 260.0)),
            "learning_scale": float(fr.get("learning_scale", 900.0)),
            "learning_decay": float(fr.get("learning_decay", 1.0)),
            "subsidy_salience": float(fr.get("subsidy_salience", 0.35)),
            "peer_weight": float(p["behaviour"]["social_learning_weight"]),
            # `choice_rule` was declared but never read, implying a
            # configurability that does not exist. Softmax is the only rule
            # implemented, so an unsupported value must fail loudly rather
            # than be silently ignored.
            "choice_rule": _require_softmax(p["behaviour"]["choice_rule"]),
            "softmax_temperature": float(p["behaviour"]["softmax_temperature"]),
            "quantise_step": float(p["contract"]["quantise_step"]),
            # I3 P83. Zero when there are no cooperatives, so the channel is
            # exactly neutral in a population without them.
            "coop_access_discount": (
                float((p["population"].get("cooperative", {}) or {})
                      .get("access_discount", 0.0))
                if getattr(self, "cooperatives", None) else 0.0),
            # Declared in risk_attitude.farmer.stress_shift and, until the
            # v0.5.0 structural audit, never passed to the function that
            # consumes them -- which carried literals of the same value.
            "stress_price_shift": float(
                p["risk_attitude"]["farmer"]["stress_shift"]
                .get("input_price_shock", 0.08)),
            "stress_loss_shift": float(
                p["risk_attitude"]["farmer"]["stress_shift"]
                .get("recent_severe_loss", 0.06)),
            "gamma_provider": float(p["contract"]["gamma_provider"]),
            "gamma_farmer_selfuse": float(p["contract"]["gamma_farmer_selfuse"]),
            "u_min_scaling_with_demand": float(
                p["contract"]["u_min_scaling_with_demand"]),
            "effort_max": float(p["contract"]["effort_max"]),
            "shirk_effort_multiplier": float(
                p["contract"]["verifiability"]["shirk_effort_multiplier"]),
            "base_verifiability": float(
                p["contract"]["verifiability"]["base_verifiability"]),
            "demand_pressure": {pr.uid: 0.0 for pr in self.providers},
            "price_stress": 0.0,
            # Disclosure cost of being monitored. Empty dict = channel off,
            # which reproduces every pre-0.4 result exactly.
            "disclosure": p.get("interview_assumptions", {}).get(
                "disclosure", {}),
            "service_intensity": self._season_profile(
                getattr(self, "_current_season", 1)),
            "seasons_per_year": self.seasons_per_year,
            "rng": self.rng,
        }

    def _policy_delivery_cost(self, season, policy_units, training_slots,
                              sd_state) -> float:
        """Fiscal cost of the instruments that were previously free.

        P3 capacity, P4 training, P5 reserved capacity and P7 mountain
        adaptation all had real effects and no budget line. Charging them is
        what makes the cost-effectiveness comparison mean anything: before
        this, "capacity expansion at one twelfth the cost of the subsidy"
        compared a costed subsidy against an uncosted capacity programme.
        """
        uc = self.cfg["policy"].get("unit_costs", {}) or {}
        cost = 0.0

        # ---- P3: capacity commissioned this season ---------------------
        if policy_units > 0:
            cost += (policy_units * float(uc.get("capacity_unit_cny", 0.0))
                     * float(uc.get("capacity_annualisation", 1.0)))

        # ---- P4: training places, and the follow-up nobody funds --------
        p4 = self.instruments.get("P4", {})
        if training_slots > 0:
            slot = float(uc.get("training_slot_cny", 0.0))
            cost += training_slots * slot
            if p4.get("followup_support", False):
                cost += (training_slots * slot
                         * float(uc.get("training_followup_multiplier", 0.0)))

        # ---- P5: standby retainer on capacity held in reserve -----------
        reserved = float(self.instruments.get("P5", {})
                         .get("reserved_capacity_share", 0.0) or 0.0)
        if reserved > 0:
            reserved_mu = float(sd_state.get("season_capacity_mu", 0.0)) * reserved
            price = float(self.tech_spec["T3"]["model"].get(
                "service_price_per_mu", 0.0))
            cost += (reserved_mu * price
                     * float(uc.get("reserved_capacity_retainer_share", 0.0)))

        # ---- P7: mountain adaptation, charged once in season 1 ----------
        p7 = self.instruments.get("P7", {})
        if p7 and season == 1:
            points = float(p7.get("remote_service_points", 0.0) or 0.0)
            cost += (points * self.pop_scale
                     * float(uc.get("remote_service_point_cny", 0.0))
                     * float(uc.get("remote_point_annualisation", 1.0)))
            light = float(p7.get("light_equipment_share", 0.0) or 0.0)
            if light > 0:
                upland = sum(f.area_mu for f in self.farmers
                             if f.terrain in ("hill", "mountain"))
                cost += (upland * light
                         * float(uc.get("light_equipment_cny_per_mu", 0.0)))
        return float(cost)

    def _draw_equipment_failures(self, active, season) -> float:
        """Break equipment, per farmer and technology, for this season.

        Returns the share of adopted technology-seasons that failed, which the
        SD layer already consumes as `device failure counts`.

        The hazard comes from `failure_rate_annual`, converted to this model's
        season length the same way shock hazards are, and raised on hill and
        mountain sites (I3 P18/P152). What a failure costs is the share of the
        season the repair eats, from `repair_delay_days_prior`, stretched at
        the peak because that is when the third party is slowest (I4 P30).
        """
        cfg = self.cfg["params"].get("equipment_failure", {}) or {}
        for f in active:
            for t in TECHS:
                f.failure_downtime[t] = 0.0
        if not cfg.get("enabled", False):
            return 0.0

        spy = max(int(self.seasons_per_year), 1)
        terrain_mult = cfg.get("terrain_multiplier", {}) or {}
        season_days = float(cfg.get("season_days", 120.0))
        default_repair = float(cfg.get("default_repair_days", 7.0))
        peak_mult = float(cfg.get("peak_repair_multiplier", 1.0))
        at_peak = self._season_profile(season) >= 1.0 - 1e-9

        unrepaired = float(cfg.get("unrepaired_share", 0.0) or 0.0)

        failures = exposed = 0
        for f in active:
            for t in TECHS:
                spec_m = self.tech_spec[t]["model"]
                if (f.mode[t] == "none"
                        or (f.mode[t] != "own"
                            and not spec_m.get("farm_installed", False))):
                    # Dropping the bundle -- or moving to a dispatched
                    # service, where the machine is not the farmer's -- is
                    # how abandoned equipment stops being the farmer's
                    # problem. Nothing else clears the flag.
                    f.permanently_failed[t] = False
                    f.failure_downtime[t] = 0.0
                    continue
                if f.permanently_failed[t]:
                    # Never repaired. It does not get re-drawn and it does
                    # not recover (I3 P18, I3 P180).
                    f.failure_downtime[t] = 1.0
                    exposed += 1
                    failures += 1
                    continue
                m = self.tech_spec[t]["model"]
                annual = float(m.get("failure_rate_annual", 0.0))
                if annual <= 0.0:
                    continue
                # Only equipment the FARMER holds can fail on the farmer's
                # side: kit they own, or kit installed at the farm whoever
                # operates it (T2 sensors -- I3 P18/P152). A dispatched
                # operating service is the provider's machine; if it breaks
                # the farmer books another, and that is provider capacity,
                # which the queue already models. Charging it here as well
                # would count one breakdown in two places.
                if f.mode[t] != "own" and not m.get("farm_installed", False):
                    continue
                exposed += 1
                p_season = 1.0 - (1.0 - min(annual, 0.999)) ** (1.0 / spy)
                p_season *= float(terrain_mult.get(f.terrain, 1.0))
                if self.rng.random() >= min(p_season, 0.95):
                    continue
                failures += 1
                if self.rng.random() < unrepaired:
                    f.permanently_failed[t] = True
                    f.failure_downtime[t] = 1.0
                    continue
                days = float(m.get("repair_delay_days_prior", default_repair))
                if at_peak:
                    days *= peak_mult
                f.failure_downtime[t] = float(np.clip(days / season_days,
                                                      0.0, 1.0))
        return float(failures / exposed) if exposed else 0.0

    def _season_profile(self, season: int) -> float:
        """Operational intensity for this season: share of area needing work.

        See the `season_profile` block in model_params.yaml. Returns 1.0 --
        pre-0.4.2 behaviour -- unless the profile is declared and its length
        matches seasons_per_year, so the seasons_per_year parametrisation in
        the fee tests is unaffected.

        The critical-window month is deliberately NOT varied here; doing so
        would halve realised shock frequency, because annual hazard is
        converted to per-season assuming every season is in-window.
        """
        cal = self.cfg["params"]["production"]["crop_calendar"]
        profile = cal.get("season_profile") or []
        if len(profile) != self.seasons_per_year:
            return 1.0
        entry = profile[(int(season) - 1) % len(profile)]
        return float(np.clip(entry.get("service_intensity", 1.0), 0.0, 1.0))

    def _terrain_reliability_map(self) -> dict:
        """Regional reliability multipliers, discounted for double counting.

        `terrain_fit` in technologies.yaml and the interview-derived
        `terrain_reliability_multiplier` were multiplied as though they were
        independent penalties. They are not. I3 P18 lists their causes in one
        breath -- fragmented plots, weak rural power and network, unstable
        signal in remote production areas -- and I5 P18/P40 does the same, so
        the slope and fragmentation already priced into terrain fit are part
        of why the signal is poor. The first calibration note flagged exactly
        this risk: "correlation between terrain fit and signal reliability is
        unmeasured and may make the combined high-constraint case too
        pessimistic". Interview validation target V9 turned that warning into
        a measurement -- hill adoption collapsed to 0.10-0.15 even after the
        queue was fixed.

        `terrain_penalty_overlap` is the share of the regional penalty
        already carried by terrain fit; the multiplier is raised to
        (1 - overlap) so that 0 reproduces the old independent product and 1
        removes the extra penalty entirely. It is an unmeasured structural
        assumption, not an estimate, and it is the honest place to put the
        uncertainty rather than leaving it implicit in a product.
        """
        assumptions = self.cfg["params"].get("interview_assumptions", {})
        raw = assumptions.get("terrain_reliability_multiplier", {}) or {}
        overlap = float(np.clip(
            assumptions.get("terrain_penalty_overlap", 0.0), 0.0, 1.0))
        if not raw or overlap <= 0.0:
            return dict(raw)
        return {k: float(max(v, 1e-9) ** (1.0 - overlap)) for k, v in raw.items()}

    def _terrain_reliability(self, terrain: str) -> float:
        return float(self._terrain_reliability_map().get(terrain, 1.0))

    def _allocate_capacity_uphill(self, policy_units: float,
                                  share: float) -> float:
        """Tilt P3's commissioned capacity towards hill and mountain counties.

        Returns the units redirected, for tests and reporting. `share` is the
        fraction of this season's new units credited to upland providers; the
        remainder is distributed by the existing weights. With share = 0 (or
        no upland providers) this is a no-op, which is the pre-v0.4.9
        behaviour.
        """
        if policy_units <= 0.0 or share <= 0.0:
            return 0.0
        if not getattr(self, "providers", None):
            return 0.0
        upland = [pr for pr in self.providers
                  if self.counties[pr.county]["terrain"] in ("hill", "mountain")]
        if not upland:
            return 0.0
        units = sum(max(pr.units, 0.0) for pr in upland)
        if units <= 0.0:
            return 0.0
        new = share * policy_units
        factor = (units + new) / units
        for pr in upland:
            pr.capacity_weight *= factor
        return float(new)

    def _market_entry_units(self, demand_by_county: dict, sd_state: dict) -> float:
        """Commercial capacity entering in response to demand, per season.

        Service capacity previously grew ONLY when policy P3 built it, so the
        model could not represent the mechanism every operator interview
        describes: capacity is a commercial entry decision that requires
        scale before it happens. I2 P39/P40/P167 states it directly -- fixed
        costs cannot be spread until volume arrives, so upstream and
        downstream service providers stay off the platform and the flexible
        machinery fleet stays in the offline market (I2 P41/P165/P171).
        I5 P31 gives the mirror image: in mountain terrain the cost of
        covering dispersed holdings keeps the service ecosystem thin, and
        tea income of 2000-3000 CNY/mu leaves nothing to pay with. I3 P189
        reports operators unwilling to tailor a solution before a project is
        certain.

        The rule below creates the reinforcing loop that implies -- adoption
        raises demand, demand draws in capacity, capacity shortens the queue,
        the shorter queue raises adoption -- together with the low-level trap
        that the interviews actually observe, because entry does nothing at
        all until demand clears a viability floor.

        Entry is evaluated PER COUNTY, not for the province as a whole, and
        the entering capacity is credited to the county that attracted it by
        raising its providers' share of the capacity stock. A single national
        floor cannot express what I5 P31 reports: it is precisely where
        holdings are dispersed and incomes are low that no provider appears,
        while the plains attract more than they need. Entry is gross of the
        depreciation the SD layer already applies.

        Every coefficient is an analyst-selected structural assumption. The
        interviews establish that the threshold EXISTS and where it binds,
        not its numerical value.
        """
        cfg = self.cfg["params"].get("interview_assumptions", {}).get(
            "provider_entry", {})
        rate = float(cfg.get("entry_rate", 0.0))
        if rate <= 0.0 or not getattr(self, "providers", None):
            return 0.0
        trigger = float(cfg.get("entry_trigger_utilisation", 0.85))
        floor = float(cfg.get("min_viable_demand_mu", 0.0)) * self.pop_scale
        share_cap = float(cfg.get("max_entry_share_per_season", 0.10))
        per_unit_mu = (self.sd.unit_capacity_mu_per_day * 12.0
                       * self.sd.utilisation_ceiling)

        home = {}
        for pr in self.providers:
            home.setdefault(pr.county, []).append(pr)

        total_new = 0.0
        for county, providers in home.items():
            demand = float(demand_by_county.get(county, 0.0))
            if demand < floor:
                continue          # thin market: nobody enters at any price
            units = sum(max(pr.units, 0.0) for pr in providers)
            capacity_mu = units * per_unit_mu
            if capacity_mu <= 0.0:
                continue
            utilisation = demand / capacity_mu
            if utilisation <= trigger:
                continue
            new = min(rate * units * (utilisation - trigger), share_cap * units)
            if new <= 0.0:
                continue
            total_new += new
            # Credit the entering capacity to this county's providers, so the
            # next _sync_provider_capacity allocates the larger stock towards
            # the market that attracted it rather than spreading it evenly.
            # Weights are shares, so the tilt has to be the PROPORTIONAL
            # growth of this county's fleet, not the absolute unit count:
            # the two quantities are on different scales.
            factor = (units + new) / units
            for pr in providers:
                pr.capacity_weight *= factor
        return float(total_new)

    def _nearest_provider(self, f: Farmer) -> ServiceProvider:
        """Compatibility helper returning a stable local provider.

        Service allocation uses :meth:`_assign_provider`, which also accounts
        for load.  This helper intentionally never selects the first county
        provider merely because of list order.
        """
        candidates = self._candidate_providers(f)
        target = f.uid % max(len(self.providers), 1)
        return min(candidates, key=lambda pr: (abs(pr.uid - target), pr.uid))

    def _mitigation(self, f: Farmer, ev, tech_avail: float, reliability) -> float:
        """Realised loss reduction: eta_k * effort * availability * terrain fit.

        Never a fixed percentage. The availability term is what makes D3
        expose the fragility of technology-based resilience claims.
        tech_avail is the province-wide seasonal minimum over all drawn events,
        including events other than the one currently being evaluated.
        """
        key = {"D1": "eta_drought", "D2": "eta_flood",
               "D3": "eta_compound"}.get(ev.shock_id, "eta_drought")
        total = 0.0
        for t in TECHS:
            if (f.state[t] not in (STATE_USED, STATE_EFFECTIVE)
                    or f.mode[t] == "none" or f.effort[t] <= 0):
                continue
            m = self.tech_spec[t]["model"]
            eta = float(m.get(key, 0.0))
            fit = float(m["terrain_fit"].get(f.terrain, 1.0)) * float(
                getattr(self, "terrain_fit_bonus", {}).get(f.terrain, 1.0))
            fit = min(fit, 1.0)
            # A machine under repair mitigates nothing while it is down.
            fit *= (1.0 - float(f.failure_downtime.get(t, 0.0)))
            # D3 cuts mains power and the mobile network. Equipment that
            # needs the grid stops; the rest degrades only through platform
            # downtime. `power_dependent` was declared per technology and
            # never read, so every technology failed identically.
            if m.get("power_dependent", False):
                avail_t = tech_avail
            else:
                avail_t = 1.0 - (1.0 - tech_avail) * self._non_power_share
            rho = reliability[t] * avail_t * self._terrain_reliability(f.terrain)
            if t == "T2" and not f.irrigation:
                continue
            contrib = eta * f.effort[t] * fit * rho
            # Record the attenuation actually applied, so belief updating can
            # divide it back out. What a farmer OBSERVES is the realised
            # mitigation fraction eta*fit*rho*e, but belief_efficacy is used
            # in adoption_value as the intrinsic eta and multiplied by
            # fit*rho*e again. Storing the observation raw applied the
            # attenuation TWICE and understated expected benefit by about
            # 45 per cent, which is a large part of why adoption value was
            # negative for nearly every farmer.
            atten = f.effort[t] * fit * rho
            if t == "T1":
                # warning is only worth something if it arrives before the
                # action window closes AND the farmer can act on it
                usable = min(1.0, ev.warning_lead_days / max(ev.action_window_days, 0.1))
                can_act = 1.0 if (f.mode["T3"] != "none" or f.mode["T2"] != "none") else 0.35
                # Realised action requires a held T2/T3 bundle. Adoption
                # forecasts additionally count irrigation (agents.py);
                # that optimistic forecast is not an ex-post response gate.
                contrib *= usable * can_act
                atten *= usable * can_act
            getattr(f, "_atten_sink", f._last_atten)[t] = float(atten)
            total += contrib
        return float(total)

    def _update_beliefs(self, f: Farmer, events, observed) -> None:
        """Own-experience and peer belief updating, plus trust.

        Called in a second pass over the population so that peer signals
        reflect the whole season's outcomes rather than a within-season
        iteration order.
        """
        b = self.cfg["params"]["behaviour"]
        lr = b["belief_update"]["learning_rate_own"]
        lr_peer = b["belief_update"].get("learning_rate_peer", 0.0)
        tr = b["trust"]

        # A FALSE ALARM is a warning that does not verify, so it belongs
        # BEFORE the no-events guard: the canonical false alarm is a warning
        # issued in a season where nothing then happens, and the guard below
        # returns early in exactly that case. Until v0.4.9 the only thing the
        # model called a false alarm was a REALISED D2 whose warning arrived
        # too late to act on, which is a late warning, not a wrong one -- and
        # because P5 adds lead time to every warning, switching P5 on removed
        # its own false-alarm cost. The instrument immunised itself against
        # the penalty declared for it.
        #
        # The interviews treat false alarms as a first-order problem, not an
        # edge case: I3 P40 (local breeds, few training samples, "识别准确率
        # 低，误报多"), I3 P152 (corroded devices raise the false-alarm rate),
        # I4 P23 (accuracy drops after a rotation switch so the warnings lose
        # their value), I3 P67 (dozens of citrus diseases that experts cannot
        # reliably separate).
        if f.mode["T1"] != "none":
            verified = any(ev.shock_id == "D2" for ev in events)
            if not verified and self.rng.random() < self._false_alarm_rate(f):
                f.trust = max(0.05, f.trust - tr["loss_on_false_alarm"])

        if not events:
            return
        atten_all = getattr(f, "_last_atten", {})
        for t in TECHS:
            if (f.state[t] in (STATE_USED, STATE_EFFECTIVE)
                    and f.mode[t] != "none" and observed is not None):
                # Heuristic attenuation-adjusted learning signal. Whole-farm
                # mitigation cannot identify each bundle's intrinsic efficacy
                # when several technologies contribute to the observation.
                # `observed` is the realised mitigation fraction, which
                # already carries effort, terrain fit and reliability;
                # belief_efficacy is consumed as eta and re-multiplied by
                # those same factors in adoption_value. Dividing the
                # attenuation back out is what makes the belief converge on
                # eta rather than on eta*fit*rho*e.
                at = float(atten_all.get(t, 0.0))
                if at <= 1e-3:
                    continue          # too little signal to attribute
                signal_eta = float(np.clip(observed / at, 0.01, 0.9))
                f.belief_efficacy[t] = float(np.clip(
                    (1 - lr) * f.belief_efficacy[t] + lr * signal_eta,
                    0.01, 0.9))
        # Audit finding M6: peer belief updating was declared in the
        # configuration but never implemented, so peers influenced the
        # adoption choice while carrying no information about efficacy.
        # A non-user learns about a technology only by observing peers.
        if lr_peer > 0 and f.peers:
            pop = self._pop_index
            for t in TECHS:
                seen = []
                for j in f.peers:
                    q = pop.get(j)
                    if (q is None or q.state.get(t, 0) not in
                            (STATE_USED, STATE_EFFECTIVE)
                            or q.mode.get(t) == "none"
                            or q._last_observed is None):
                        continue
                    at_q = float(getattr(q, "_last_atten", {}).get(t, 0.0))
                    if at_q <= 1e-3:
                        continue
                    seen.append(float(np.clip(
                        q._last_observed / at_q, 0.01, 0.9)))
                if not seen:
                    continue
                signal = float(np.mean(seen))
                f.belief_efficacy[t] = float(np.clip(
                    (1 - lr_peer) * f.belief_efficacy[t] + lr_peer * signal,
                    0.01, 0.9))
        # Protection and service failure are judgements on technology the
        # farmer actually relies on. Without this guard a non-adopter, whose
        # observed mitigation is zero by construction, lost trust as a
        # "service failure" after every damaging season. An unserved request
        # still counts: the farmer chose the technology and it did not arrive.
        uses_tech = any(f.mode[t] != "none" for t in TECHS)
        if uses_tech and observed is not None and observed > 0.15:
            f.trust = min(0.95, f.trust + tr["gain_on_success"])
        elif uses_tech and observed is not None and observed < 0.02:
            f.trust = max(0.05, f.trust - tr["loss_on_service_failure"])
        # A LATE warning: D2 arrived and the warning came too close to it to
        # act on. Distinct from the false alarm handled above -- this one is
        # about timeliness, that one about correctness -- but it draws on the
        # same configured coefficient, because the interviews give no basis
        # for a second one and inventing a number to fit a distinction the
        # data does not make would be worse than sharing this one. Scaled by
        # the false-alarm rate, since a system that is often wrong is trusted
        # less for being late as well. Only a T1 user receives the warning,
        # so only a T1 user can be let down by its timing.
        if f.mode["T1"] != "none" and any(
                ev.shock_id == "D2" and ev.warning_lead_days < 0.6 for ev in events):
            f.trust = max(0.05, f.trust
                          - tr["loss_on_false_alarm"] * self._false_alarm_rate(f))

    def _false_alarm_rate(self, farmer) -> float:
        """T1's false-alarm rate for THIS farmer this season.

        Three terms, in increasing order of how much the model had to invent:

        1. T1's declared `false_alarm_rate` (0.20). Already read.
        2. P5's `false_alarm_penalty` per day of lead time the instrument
           buys. Warning earlier is warning on weaker evidence. This was
           declared in policies.yaml and never read, so P5 bought lead time
           at no cost in precision -- which flatters the instrument in
           exactly the direction the interviews contradict. I3 P40 and P67
           and I4 P23 all say precision, not timeliness, is the binding
           limit.
        3. Degraded equipment. I3 P152 states the causal chain outright:
           corrosion and humidity damage the devices and therefore the
           false-alarm rate rises. Scaled by the share of the season the
           farmer's worst-affected bundle was down.

        Terms 2 and 3 are switched off by setting their coefficients to 0.
        """
        far = float(self.tech_spec["T1"]["model"].get("false_alarm_rate", 0.5))

        p5 = self.instruments.get("P5", {})
        far += (float(p5.get("false_alarm_penalty", 0.0) or 0.0)
                * float(p5.get("lead_time_gain_days", 0.0) or 0.0))

        gain = float(self.cfg["params"].get("equipment_failure", {})
                     .get("false_alarm_gain_per_downtime", 0.0) or 0.0)
        if gain > 0.0:
            downtime = max(farmer.failure_downtime.get(t, 0.0) for t in TECHS)
            far += gain * downtime

        return float(np.clip(far, 0.0, 0.95))

    def _track_recovery(self, active) -> None:
        base = self._baseline_income or 0.0
        thresh = 0.8 * base
        for f in active:
            if not f.income_history:
                continue
            if f.income_history[-1] < thresh:
                f.seasons_below_baseline += 1
            elif f.seasons_below_baseline > 0:
                f.recovery_seasons = float(f.seasons_below_baseline)
                f.seasons_below_baseline = 0

    def _effective_use_rate(self, active) -> float:
        if not active:
            return 0.0
        n = sum(1 for f in active
                if any(f.state[t] == STATE_EFFECTIVE and f.mode[t] != "none"
                       for t in TECHS))
        return n / len(active)

    # ------------------------------------------------------------------
    def _record(self, season, events, active, losses, incomes, avoided,
                contract_mix, effort_by_tech, wait_days, backlog, sd_state,
                requested_mu=0.0, served_mu=0.0, fulfilment=float("nan"),
                fulfilment_by_terrain=None):
        arr_inc = np.array(incomes) if incomes else np.array([0.0])
        adoption = {t: float(np.mean([
            f.mode[t] != "none"
            and f.state[t] in (STATE_ACQUIRED, STATE_USED, STATE_EFFECTIVE)
            for f in active])) if active else 0.0
                    for t in TECHS}
        service_share = {t: float(np.mean([f.mode[t] == "service"
                                           for f in active])) if active else 0.0
                         for t in TECHS}
        small = [f for f in active if f.area_mu <= np.percentile(
            [g.area_mu for g in active], 25)] if active else []
        large = [f for f in active if f.area_mu >= np.percentile(
            [g.area_mu for g in active], 75)] if active else []
        mtn = [f for f in active if f.terrain == "mountain"]
        pln = [f for f in active if f.terrain == "plain"]

        def _avoid(group):
            if not group:
                return 0.0
            idx = {f.uid for f in group}
            vals = [a for f, a in zip(active, avoided) if f.uid in idx]
            return float(np.mean(vals)) if vals else 0.0

        recs = [f.recovery_seasons for f in self.farmers
                if not np.isnan(f.recovery_seasons)]

        # Adoption and effective use BY TERRAIN, recorded EVERY season so that
        # validation can read a comparable season instead of whichever season
        # a run happens to end on. Once seasonal intensity exists, a terminal
        # reading taken after an even number of seasons is always a SLACK
        # season, which biases every terrain target downwards.
        adoption_by_terrain, effective_use_by_terrain = {}, {}
        for terr in ("plain", "hill", "mountain"):
            grp = [f for f in active if f.terrain == terr]
            adoption_by_terrain[terr] = (
                float(np.mean([any(f.mode[t] != "none" for t in TECHS) for f in grp]))
                if grp else float("nan"))
            effective_use_by_terrain[terr] = (
                self._effective_use_rate(grp) if grp else float("nan"))
        extras = {
            "fulfilment_by_terrain": dict(fulfilment_by_terrain or {}),
            "service_intensity": self._season_profile(season),
            "adoption_by_terrain": adoption_by_terrain,
            "effective_use_by_terrain": effective_use_by_terrain,
        }

        return SeasonRecord(
            season=season, year=season / self.seasons_per_year,
            shocks=[e.shock_id for e in events],
            adoption_rate=adoption, service_share=service_share,
            effective_use_rate=self._effective_use_rate(active),
            mean_effort={t: float(np.mean(v)) if v else 0.0
                         for t, v in effort_by_tech.items()},
            contract_mix=dict(contract_mix),
            mean_wait_days=float(wait_days), backlog_mu=float(backlog),
            service_requested_mu=float(requested_mu),
            service_served_mu=float(served_mu),
            fulfilment_rate=float(fulfilment),
            mean_loss_fraction=float(np.mean(losses)) if losses else 0.0,
            avoided_loss_fraction=float(np.mean(avoided)) if avoided else 0.0,
            mitigation_rate=_mitigation_rate(losses, avoided),
            mean_income=float(arr_inc.mean()),
            income_p10=float(np.percentile(arr_inc, 10)),
            gini_income=_gini(arr_inc),
            exit_rate=float(np.mean([f.exited for f in self.farmers])),
            fiscal_spend=float(self.gov.spent_season),
            fiscal_cumulative=float(self.gov.spent_total),
            equity_gap=float(_avoid(large) - _avoid(small)),
            mountain_gap=float(_avoid(pln) - _avoid(mtn)),
            capacity_units=float(sd_state["capacity_units"]),
            reliability=float(sd_state["reliability"]),
            trust=float(sd_state["trust"]),
            capable_share=float(sd_state["capable_share"]),
            recovery_seasons_mean=float(np.mean(recs)) if recs else float("nan"),
            extras=extras,
        )

    # ------------------------------------------------------------------
    def run(self, seasons: int | None = None,
            forced: dict[int, list[str]] | None = None) -> list[SeasonRecord]:
        n = seasons or self.seasons_total
        forced = forced or {}
        for s in range(1, n + 1):
            self.step(s, force_shocks=forced.get(s))
        return self.records

    def to_dataframe(self):
        import pandas as pd
        rows = []
        for r in self.records:
            row = {
                "season": r.season, "year": r.year,
                "shocks": "|".join(r.shocks),
                "effective_use_rate": r.effective_use_rate,
                "mean_wait_days": r.mean_wait_days, "backlog_mu": r.backlog_mu,
                "fulfilment_rate": r.fulfilment_rate,
                "service_requested_mu": r.service_requested_mu,
                "service_served_mu": r.service_served_mu,
                "fulfilment_plain": r.extras.get("fulfilment_by_terrain", {}).get("plain", float("nan")),
                "fulfilment_hill": r.extras.get("fulfilment_by_terrain", {}).get("hill", float("nan")),
                "fulfilment_mountain": r.extras.get("fulfilment_by_terrain", {}).get("mountain", float("nan")),
                "service_intensity": r.extras.get("service_intensity", float("nan")),
                "mean_loss_fraction": r.mean_loss_fraction,
                "avoided_loss_fraction": r.avoided_loss_fraction,
                "mitigation_rate": r.mitigation_rate,
                "mean_income": r.mean_income, "income_p10": r.income_p10,
                "gini_income": r.gini_income, "exit_rate": r.exit_rate,
                "fiscal_spend": r.fiscal_spend,
                "fiscal_cumulative": r.fiscal_cumulative,
                "equity_gap": r.equity_gap, "mountain_gap": r.mountain_gap,
                "capacity_units": r.capacity_units, "reliability": r.reliability,
                "trust": r.trust, "capable_share": r.capable_share,
                "recovery_seasons_mean": r.recovery_seasons_mean,
            }
            row.update({f"adopt_{k}": v for k, v in r.adoption_rate.items()})
            row.update({f"service_{k}": v for k, v in r.service_share.items()})
            row.update({f"effort_{k}": v for k, v in r.mean_effort.items()})
            row.update({f"contract_{k}": v for k, v in r.contract_mix.items()})
            rows.append(row)
        return pd.DataFrame(rows)


def _mitigation_rate(losses, avoided) -> float:
    """Share of POTENTIAL loss that technology actually removed.

    Reported alongside the absolute avoided-loss fraction because the
    absolute number is dominated by how often shocks occur, whereas this
    ratio isolates how well the technology performs when a shock does hit.
    """
    if not losses or not avoided:
        return 0.0
    realised = float(np.sum(losses))
    prevented = float(np.sum(avoided))
    denom = realised + prevented
    return float(prevented / denom) if denom > 1e-12 else 0.0


def _gini(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x - x.min() + 1e-9 if x.min() < 0 else x + 1e-9
    x = np.sort(x)
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))
