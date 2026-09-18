"""Update Sichuan_SmartAgri_Methodology_Section.docx in place."""
from __future__ import annotations

from collections import OrderedDict

from .common import insert_status_section, sensitivity_rows, stale_ranges
from .facts import num

LEVEL_TYPES = {
    "V1": "Theoretical verification", "V2": "Internal consistency",
    "V3": "Accounting conservation", "V4": "Input data validation",
    "V5": "Extreme conditions", "V6": "Behavioural response", "V7": "Face validity",
}


def update(E, F):
    vc = F.validation_counts()
    n_val = sum(vc.values())
    im = F.interview_manifest
    integ_ok = sum(1 for r in F.integrity if r["ok"])
    inert = sum(1 for r in F.levers if r["inert"])
    tests_passed, tests_failed = F.pytest_summary
    oe = F.p("population", "operating_entities")
    coop = F.p("population", "cooperative")

    insert_status_section(
        E, E.find("A hybrid agent-based and system dynamics model"), F,
        "For this section the changes that matter most are the interview-anchored "
        "parameter tier, the closed SD-ABM feedback loops, the seasonal execution "
        "schedule and the expanded verification protocol in Section 7.")

    E.set("The population comprises 250 farmer agents",
          f"The headline population comprises {F.p('population', 'n_farmers')} farmer agents "
          f"distributed over six county archetypes that differ in terrain, mean holding size, "
          f"irrigation share and service density. A minority are operating entities drawn at "
          f"scale ({100*oe['share_by_terrain']['plain']:.0f} per cent of plains and "
          f"{100*oe['share_by_terrain']['hill']:.0f} per cent of hill decision units, plains mean "
          f"{oe['mean_area_mu_by_terrain']['plain']:g} mu), following the interview record of "
          f"515 registered operating entities across 260,000 mu. There are "
          f"{F.p('population', 'n_providers')} service provider agents holding divisible "
          f"machinery capacity; {F.p('population', 'n_cooperatives')} cooperatives, whose members "
          f"receive a {100*coop['access_discount']:.0f} per cent access-cost discount on bought "
          f"services and a digital-literacy premium of {coop['literacy_bonus']:g}; and a single "
          f"government agent administering seven costed policy instruments. Three technology "
          f"bundles are modelled: T1 monitoring and early warning, T2 smart irrigation and "
          f"fertigation, and T3 drone and intelligent machinery services.")

    E.set("so that a severe loss raises risk aversion",
          "so that a severe loss raises risk aversion and the elevation decays over subsequent "
          "calm seasons. The severity threshold τ_severe is not set independently: it is "
          "derived from the same definition of a severe event used in the adoption-side risk "
          "framing, the severe-damage multiple of mean damage conditional on a shock, so the "
          "stress channel and the adoption lottery cannot disagree about what counts as severe.")
    r = F.risk_loss_correlation()
    stress = F.stress_active_share()
    E.set("Equation (3) makes risk attitude endogenous",
          f"Equation (3) makes risk attitude endogenous, which creates a simultaneity problem "
          f"for any study that measures risk attitude after a loss. How large that problem is "
          f"depends on how often the transient channel fires. In the current risk-design runs it "
          f"is elevated for {100*stress:.0f} per cent of farmer rows and realised risk aversion "
          f"correlates with realised loss at r = {r:+.2f}, so in this specification the bias is "
          f"latent rather than large. Version 0.2, with a more damaging shock set and no slack "
          f"season, gave r = +0.78. The structural component c_base,i is used as the identifying "
          f"regressor throughout, which is the right design whichever value the correlation takes.")

    t3 = F.tech["T3"]
    E.set("Expected benefit has two components.",
          f"Expected benefit has two components. The first is contingent loss mitigation, the "
          f"product of efficacy against the shock type, terrain suitability, platform and "
          f"equipment availability and delivered effort. The second is a routine benefit "
          f"accruing every season whether or not a shock occurs, representing displaced labour "
          f"and saved inputs, and scaled by the season's operational intensity. The routine "
          f"component is necessary for construct validity: one drone unit covers about "
          f"{t3['capacity_mu_per_unit_per_day']:g} mu per day while an operator interviewed in "
          f"Dayi reports manual spraying at two to three mu per person-day (I2 P122), which "
          f"sets the T3 routine benefit at {t3['routine_benefit_per_mu']:g} CNY/mu. Disaster "
          f"mitigation is a by-product rather than the purchase motive.")

    anchor = E.find("Service fill rate.")
    cpl = F.p("sd_coupling")
    ef = F.p("equipment_failure")
    E.insert_many(anchor, [
        ("Equipment availability. Farm-held T2 and T3 equipment fails at its annual hazard, "
         f"more often on hills (×{ef['terrain_multiplier']['hill']:g}) and mountains "
         f"(×{ef['terrain_multiplier']['mountain']:g}), is repaired more slowly in the peak "
         f"season (×{ef['peak_repair_multiplier']:g}), and a share of {ef['unrepaired_share']:g} "
         "of failures is never repaired. Equipment that is down cannot be in effective use, and "
         "degraded devices raise the false-alarm rate that erodes trust.", "List Bullet"),
        ("Institutional context. Each season every farmer's trust moves a fraction "
         f"{cpl['institutional_trust_pull']:g} of the way toward the SD institutional-trust "
         "stock, and technology holders gain digital literacy in proportion to the capable-"
         f"farmer stock (gain {cpl['ambient_literacy_gain']:g}), so aggregate reputation and "
         "local competence reach individual decisions.", "List Bullet"),
    ])

    cap = F.p("sd", "stocks", "service_capacity")
    E.set("Five stocks are owned by the SD layer",
          f"Five stocks are owned by the SD layer and updated once per season: fiscal budget, "
          f"service delivery capacity, the stock of capable farmers, platform reliability and "
          f"institutional trust. Since version 0.5.0 all five feed back into agent decisions. "
          f"Capacity is initialised at a coverage of {cap['initial_capacity_coverage']:g} of "
          f"modelled area, set from an external count of monitored machines rather than from "
          f"any model output; {100*cap['capacity_mobility']:.0f} per cent of it is mobile and "
          f"follows demand between seasons, and operators replace "
          f"{100*cap['fleet_replacement_share']:.0f} per cent of wear. Service waiting time is a "
          f"convex function of the ratio of requested to available machine-days, and demand "
          f"alternates between a main season (intensity 1.00) and a small season (0.45), so "
          f"the queue can bind at the peak and clear in the slack season.")

    E.fill_table(E.table_after(E.find("Table 2. Within-season execution schedule")),
                 ["Stage", "Process", "Direction"], [
        ["1", "SD state read: budget, capacity, reliability, institutional trust, capable share", "SD → ABM"],
        ["2", "Government sets instrument terms given available budget", "SD → ABM"],
        ["3", "Farmers choose technology and access mode; insurance terms enter the certainty equivalent", "ABM"],
        ["4", "Shocks drawn from the calibrated copula; equipment failures drawn", "ABM"],
        ["5", "Contracts solved; capacity allocated and service delivered", "ABM"],
        ["6", "Damage realised net of mitigation; warnings and false alarms", "ABM"],
        ["7", "Income, insurance settlement, learning, trust and exit", "ABM"],
        ["8", "Aggregates returned: requests, utilisation, spend, failures, effective use", "ABM → SD"],
        ["9", "SD step, then institutional-trust anchor and ambient skill diffusion applied to agents", "SD → ABM"],
    ])

    E.fill_table(E.table_after(E.find("Table 3. Parameter provenance tiers")),
                 ["Tier", "Basis", "Examples", "Treatment"], [
        ["I. Estimated", "Fitted to observational data with out-of-sample test",
         "shock probabilities, spatial correlation, severity distributions (ERA5 1991-2024)",
         "reported as estimates"],
        ["II. Literature- or interview-anchored",
         "Taken from published studies, official targets, or a quantity an interviewee stated directly",
         "technology efficacy priors, policy values, T1 fee 7 CNY/mu/year, T3 manual spraying rate, operating-entity mean area, machine count behind capacity coverage",
         "reported with source and paragraph locator"],
        ["III. Reasoned priors", "Derived by explicit argument, not measured",
         "routine benefit wage, learning scale and decay, outage share, stress decay, equipment failure shares, coupling strengths",
         "swept in sensitivity analysis; labelled as priors"],
        ["Profiles", "Mechanism direction supported by interviews, magnitude not",
         "terrain reliability penalty, settlement friction, disclosure cost, provider entry",
         "carried as low / central / high sensitivity profiles, never as defaults"],
    ])

    E.insert_after(E.find("Tier III parameters are the residual epistemic risk"),
        "Five stakeholder interviews recorded in July and August 2026 are used in two kept-"
        "apart ways. As calibration evidence they set a small number of parameters and bound "
        "the sensitivity profiles; as validation evidence different statements become ten "
        "pattern targets — terrain gradients, the effective-use gap, peak-versus-slack "
        "waiting, partial uptake despite a favourable return, scale and liquidity gradients, "
        "operating-entity scale and fiscal order of magnitude — that no parameter is tuned "
        "to reproduce. The procedure is set out in the companion Interview Calibration and "
        "Validation Guide.")

    E.set("We follow Sargent",
          f"We follow Sargent's (2013) distinction between verification and validation. The "
          f"automated protocol now has four layers: a seven-part technical suite of {n_val} "
          f"tests, a pattern-oriented validation against the interview record, an integrity "
          f"audit, and {tests_passed if tests_passed is not None else 'the'} unit and regression "
          f"tests, all re-executed after every modification.")

    groups = OrderedDict()
    for row in F.validation:
        groups.setdefault(row["level"], []).append(row)
    trows = []
    for lvl, rs in groups.items():
        npass = sum(1 for x in rs if x["verdict"] == "PASS")
        trows.append([lvl, LEVEL_TYPES.get(lvl, ""), "; ".join(x["test"] for x in rs),
                      f"{npass}/{len(rs)} pass"])
    trows += [
        ["Interview", "Pattern-oriented validation",
         f"{len(set(r['target'] for r in F.scorecard))} targets from five interviews scored on "
         f"{len(im['profiles'])} profiles; indeterminate inside one standard error of zero",
         f"{im['n_pass']} pass, {im['n_fail']} fail, {im['n_indeterminate']} indeterminate"],
        ["Integrity", "Structural audit",
         "reproducibility, accounting identities, population-scale invariance, monotonicity with guard-the-guard checks",
         f"{integ_ok}/{len(F.integrity)} pass"],
        ["Levers", "Policy lever audit",
         "every P1-P7 decision variable swept across its declared range", f"{len(F.levers)} swept, {inert} inert"],
        ["Tests", "Regression suite", "contract core, configuration coverage, coupling, mechanisms, citation locators",
         f"{tests_passed} passed, {tests_failed} failed" if tests_passed is not None else "see log"],
    ]
    E.fill_table(E.table_after(E.find("Table 4. Verification and validation protocol")),
                 ["Test", "Type", "Content", "Result"], trows)

    v1 = next((x for x in F.validation if x["level"] == "V1"), None)
    if v1:
        E.set("Theoretical verification is the strongest",
              f"Theoretical verification is the strongest of these. Because the decision core "
              f"instantiates a published analytical model, its implementation is checked against "
              f"results the source derives independently: {v1['observed']}. This converts a "
              f"component that would otherwise rest on assertion into one with an external "
              f"referent.")

    srows = sensitivity_rows(F)
    stale = stale_ranges(F)
    E.set("Twenty-one parameters spanning",
          f"{len(srows)} parameters spanning the technology, contract, behavioural, "
          f"system-dynamics, loss and risk modules are varied one at a time across low, base "
          f"and high values, and the proportional effect is recorded on six outputs. Parameters "
          f"are ranked on the four delivery outcomes — adoption, effort, effective use and "
          f"mitigation — with waiting time and income reported separately, because a ranking on "
          f"the largest change in any output is dominated by waiting time, whose base of a few "
          f"days turns a shift of a few days into hundreds of per cent. "
          f"The set includes every Tier III parameter, on the principle that a parameter "
          f"capable of moving a conclusion must be capable of being varied."
          + (f" {len(stale)} of the sweep ranges ({', '.join(x[1] for x in stale)}) were set "
             "before the interview recalibration and do not bracket the current value; they "
             "are flagged wherever the sensitivity results are reported." if stale else ""))

    a = F.risk_partial["adopt"]
    E.set("The choice of estimator matters materially",
          f"The choice of estimator matters materially and we report it explicitly. A "
          f"cross-sectional regression of adoption on risk aversion in the orthogonal design has "
          f"a slope standard error of {num(a['orth_se']):.3f}, so effects smaller than about "
          f"{2*num(a['orth_se']):.2f} are undetectable by that design and its point estimates must "
          f"not be read without their standard errors. Population-level manipulation under "
          f"common random numbers is the appropriately powered instrument.")

    st = F.stability
    rankings = {r["ranking_by_mitigation"] for r in st}
    last = st[-1]
    E.set("Replication adequacy is assessed",
          f"Replication adequacy is assessed in two ways. Re-estimating a three-scenario ranking "
          f"at increasing replication counts gives {len(rankings)} distinct ordering(s) across "
          f"1 to {last['n_reps']} replications, with a coefficient of variation on the leading "
          f"scenario of {num(last['cv_pct']):.1f} per cent at {last['n_reps']}. The paired Monte "
          f"Carlo design adds replications adaptively until the paired-difference intervals reach "
          f"a target relative precision; policy effects are reported from this design, under the "
          f"calibrated shock process, rather than from the fixed-replicate headline runs, whose "
          f"imposed shock mix serves as a stress test. A second stage draws influential parameters "
          f"across their audit envelopes by Latin hypercube and repeats paired runs within each draw. "
          f"Because runs within a draw share parameters, its intervals are computed across draws, "
          f"not across runs. Policy groupings are reported as robust and magnitudes only with "
          f"intervals attached.")

    E.set("Tier III parameters are reasoned rather than measured.",
          "Tier III parameters are reasoned rather than measured. Routine benefits, provider "
          "effort cost and reservation utility, and the equipment-failure and coupling shares "
          "drive adoption levels and require calibration against work orders, provider cost "
          "accounts and telemetry before adoption magnitudes are treated as predictive.")
    t2 = F.share_mode("T2")
    E.set("Smart irrigation and fertigation (T2)",
          f"Smart irrigation and fertigation (T2) is held by {100*t2:.1f} per cent of farmers at "
          f"the end of the headline run, consistent with informants' reports that grain growers "
          f"cannot self-fund such hardware, but it leaves the model uninformative about "
          f"fertigation-targeted instruments.")
    E.set("Policy magnitudes carry a coefficient",
          "Policy magnitudes vary materially with seeds and with the capacity parameters, and are "
          "reported as groupings rather than point predictions.")
    E.insert_after(E.find("The model is calibrated to six county archetypes"),
        "Interview evidence comes from five purposively selected stakeholder interviews. It "
        "can establish that a mechanism exists and its direction, not its size, so the "
        "interview-derived mechanisms are sensitivity profiles and two validation targets (V7 "
        "and V9) jointly bound one of them rather than validating it independently.",
        "List Bullet")

    E.set("The model is implemented in Python.",
          "The model is implemented in Python. All parameters are held in five external "
          "configuration files, including the interview sensitivity profiles, rather than in "
          "code. A regression test fails if any declared parameter is not read by the "
          "implementation, and a lever audit reports any policy decision variable that moves no "
          "outcome. The validation suites, sensitivity and stability analyses, risk designs, "
          "capacity sweep, Monte Carlo analysis and interview calibration are each executable as "
          "a single command, and all reported figures are regenerated from those commands.")
