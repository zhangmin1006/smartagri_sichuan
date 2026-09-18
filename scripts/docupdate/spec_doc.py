"""Update Sichuan_SmartAgri_ABM-SD_Model_Design_and_Technical_Specification_v0.2.docx."""
from __future__ import annotations

from .common import (mc_change, drop_pct, effort_drop_txt, eu_drop_txt, exit_txt, fiscal, naive_verdict, recovery_txt, replication_note, scenario_table_note, mc_best, mc_days, mc_design, mc_pct, t7_note, CHANGES, contract_table, insert_status_section, quartile_table,
                     resilience_table, scenario_table, verif_drop, verif_table)
from .detailed_doc import agent_rows, naive_rows, param_rows, replace_in
from .facts import LABELS, num, pct


def update(E, F):
    s, b = F.scen, F.scen["baseline"]
    meta = F.run_meta
    tau = F.p("behaviour", "softmax_temperature")
    cap = F.p("sd", "stocks", "service_capacity")
    im = F.interview_manifest

    replace_in(E, "Version:", "0.2.0", F.version)
    replace_in(E, "Version:", "25 August 2026", F.today)
    E.set("The contract core is validated against the published numerical results",
          "The contract core is validated against the published numerical results of the source "
          "paper, the shock module against a held-out decade of reanalysis, and the agent model "
          "against ten patterns taken from five stakeholder interviews. Everything downstream "
          "remains a conditional scenario rather than a calibrated prediction. Section 12 states "
          "precisely which components are validated and which are not.")
    insert_status_section(
        E, E.find("The contract core is validated against the published numerical results"), F,
        "In this specification Sections 2 to 4 (theory and solver) are unchanged. Sections 5 to "
        "9 are amended where the design changed, Section 10 is regenerated from current outputs, "
        "and Sections 12 to 14 record current validation status and revision history.")

    scope = E.table_with_header("Dimension")
    for row in scope.rows:
        c0 = row.cells[0].text.strip()
        if c0 == "Dimension":
            E._set_cell(row.cells[1], f"In scope (version {F.version})")
        elif c0 == "Time":
            E._set_cell(row.cells[1], f"Season (2 per year, main and small season), {F.p('meta', 'seasons')} seasons")
        elif c0 == "Agents":
            E._set_cell(row.cells[1], "Farmers (including operating entities), service providers, cooperatives, government")

    E.fill_table(E.table_with_header("Agent", "Count", "Role"),
                 ["Agent", "Count", "Role", "Contract role"], agent_rows(F))
    replace_in(E, "P(m) ∝ exp", "τ = 0.08", f"τ = {tau:g}")
    E.insert_after(E.find("Early warning is never owned"),
        "Insurance terms (coverage, basis risk, premium subsidy) enter the certainty equivalent "
        "of both the adopting and the non-adopting lottery, so insurance changes the adoption "
        "decision rather than acting only as an ex-post transfer.", "List Bullet")
    E.insert_after(E.find("9.  ABM → SD"),
        "Since version 0.4.9 equipment failures are drawn with the shocks, and since version "
        "0.5.0 an additional step after the SD update pulls every farmer's trust toward the "
        "institutional-trust stock and raises the literacy of technology holders in proportion "
        "to the capable-farmer stock.")
    E.set("Requests are sorted by service distance ascending",
          "Requests are sorted by service distance ascending, with cooperative members favoured, "
          f"and served until capacity is exhausted. Capacity is seasonal: demand scales with "
          f"operational intensity (1.00 main season, 0.45 small season), and "
          f"{100*cap['capacity_mobility']:.0f} per cent of it moves toward smoothed demand between "
          f"seasons. Remote farmers are still served last, which is what lets the model detect "
          f"that a demand-side instrument can widen the spatial gap it was meant to close.")

    # ---- shocks ---------------------------------------------------------
    shock = E.table_with_header("ID", "Shock", "Family")
    for row in shock.rows:
        hid = row.cells[0].text.strip()
        if hid in F.disrupt:
            E._set_cell(row.cells[3], f"{F.disrupt[hid]['model']['annual_probability_prior']:.3f}")
    E.set("Table 13. The modelled shock set",
          "Table 13. The modelled shock set is D1-D3; D4 is the deferred entry. Annual "
          "probabilities are estimated from ERA5 reanalysis 1991-2024 for the six archetypes and "
          "tested on the held-out decade 2015-2024; damage ceilings remain documented priors.")
    rho = ", ".join(f"{h} {F.disrupt[h]['model']['spatial_correlation']:g}" for h in ("D1", "D2", "D3"))
    E.insert_after(E.find("sevᶜ = clip"),
        f"Superseded in version 0.3: county occurrence is now drawn from a Gaussian copula with a "
        f"latent correlation estimated per hazard from the reanalysis panel by tetrachoric "
        f"correction ({rho}), and county probabilities differ by archetype. Equation (6.1) is kept "
        f"for the record.")

    # ---- SD --------------------------------------------------------------
    stock = E.table_with_header("Stock", "Inflows")
    for row in stock.rows:
        c0 = row.cells[0].text.strip()
        if c0 == "Service capacity":
            E._set_cell(row.cells[1], "Policy commissioning after a lag; mobile share following demand; fleet replacement")
        elif c0 == "Capable farmers":
            E._set_cell(row.cells[3], "Ambient literacy gain for technology holders (since v0.5.0)")
        elif c0 == "Institutional trust":
            E._set_cell(row.cells[3], "Anchor pulling every farmer's trust (since v0.5.0)")
    E.set("An absolute unit count calibrated for a province",
          f"An absolute unit count calibrated for a province would leave a small simulation with "
          f"far more capacity than demand, so capacity is a coverage ratio. Its current value, "
          f"{cap['initial_capacity_coverage']:g}, rests on an external count of 291 monitored "
          f"machines over 260,000 mu (I2 P11/P66, P10/P65) — not on waiting time, which validation "
          f"target V4 tests, and not on plains fulfilment, which saturates at production scale.")
    replace_in(E, "All stocks advance on a half-year step", "Δt = 0.5 years",
               "Δt = 1 / seasons_per_year = 0.5 years")

    flows = E.table_with_header("Direction", "Quantities passed")
    E.fill_table(flows, ["Direction", "Quantities passed"], [
        ["SD → ABM (start of season)", "Subsidy rate and remaining budget; available capacity and expected wait; platform and network reliability ρ"],
        ["SD → ABM (after the SD step)", "Institutional-trust anchor on every farmer's trust; ambient literacy gain from the capable-farmer share"],
        ["ABM → SD (end of season)", "Realised expenditure; service demand in mu; device failures; effective-use rate; delivered and failed outcomes"],
    ])

    # ---- 10 results ------------------------------------------------------
    E.set("All results below come from a run of 250 farmers",
          f"All results below come from model version {F.version}: {meta['n_farmers']} farmers over "
          f"{meta['seasons']} seasons with {meta['reps']} replicates and a {meta['contract_grid']} × "
          f"{meta['contract_grid']} contract map, using the ERA5-calibrated three-shock set.")
    h, r = quartile_table(F)
    E.fill_table(E.table_with_header("Risk quartile", "mean c₁"), h, r)
    q = F.quartiles
    E.set("Table 19.", "Table 19. Adoption, effective use and effort by risk quartile." + replication_note(F, "rq1quart"))
    E.set("One would expect risk-averse farmers to buy more protection",
          f"Adoption falls from {num(q[0]['adopt_any']):.3f} in the least risk-averse quartile to "
          f"{num(q[-1]['adopt_any']):.3f} in the most, but mean holding size falls from "
          f"{num(q[0]['area_mu']):.0f} to {num(q[-1]['area_mu']):.0f} mu across the same quartiles. "
          f"The raw gradient is dominated by scale and liquidity; holding those fixed, the "
          f"population sweep shows the direction the loss-truncation framing predicts.")
    h, r = contract_table(F)
    E.fill_table(E.table_with_header("Region", "Contract form"), h, r)
    cs = F.contract_summary
    if "concave" in cs and "convex" in cs:
        E.set("The convex region is where the source paper",
              f"The convex region is where the source paper's central result binds hardest: "
              f"{100*cs['convex']['interior']:.0f} per cent of optima are interior against "
              f"{100*cs['concave']['interior']:.0f} per cent in the concave region, and mean "
              f"demanded effort is {cs['convex']['e']:.3f} against {cs['concave']['e']:.3f}.")
    h, r = verif_table(F)
    E.fill_table(E.table_with_header("Monitoring regime"), h, r)
    drop, eu1, eu0 = verif_drop(F)
    E.set("Table 21.", f"Table 21. Removing monitoring cuts delivered effort by {effort_drop_txt(F)} "
          f"and effective use {eu_drop_txt(F)}." + replication_note(F, "rq1verif"))
    h, r = resilience_table(F)
    E.fill_table(E.table_with_header("Shock design"), h, r)
    R = F.resilience
    d2 = next(v for k, v in R.items() if k.startswith("D2 flood"))
    d3 = next(v for k, v in R.items() if k.startswith("D3 compound"))
    d1 = next(v for k, v in R.items() if k.startswith("D1 drought"))
    E.set("The compound shock produces",
          f"The compound shock cuts income by {drop_pct(d3)} against "
          f"{drop_pct(d1)} for drought and {drop_pct(d2)} for "
          f"flood, with causal mitigation {num(d3['causal_mitigation_rate']):.3f} against "
          f"{num(d2['causal_mitigation_rate']):.3f} under flood. Availability collapses when demand "
          f"peaks — the strongest argument for redundancy and reserved capability.")
    twice = next(v for k, v in R.items() if k.startswith("D3 twice"))
    E.set("All three two-season designs",
          f"A repeated compound shock takes {recovery_txt(twice)} to rejoin "
          f"the counterfactual path against {recovery_txt(d3)} for a single event. "
          f"What a repeated shock tests is recovery capacity — cash, replanting windows and service "
          f"availability — not resistance to the first blow.")
    E.fill_table(E.table_with_header("Shock", "Naive adopter effect"),
                 ["Shock", "Naive adopter effect", "Causal mitigation", "Selection inflation"],
                 naive_rows(F))
    E.set("Table 23.", "Table 23. Adopters are larger, flatter, better irrigated and closer to "
          "service, so a cross-sectional comparison mostly measures selection rather than "
          f"treatment; under the compound shock the {naive_verdict(d3)}." + replication_note(F, "rq2"))
    h, r = scenario_table(F)
    E.fill_table(E.table_with_header("Scenario", "mitig."), h, r)
    E.set("Every scenario faces the same shock sequence",
          f"Every scenario faces the same shock sequence within each replicate, so differences are "
          f"attributable to policy rather than to shock luck. The headline runs use an {t7_note(F)}. "
          f"Policy effects are taken from the {mc_design(F)}, which keeps the common-seed pairing.")
    E.set("Table 24.", f"Table 24. Policy comparison. {scenario_table_note(F)}")
    best = mc_best(F)
    E.set("Capacity is the binding constraint",
          "Delay, not delivery, is what capacity buys")
    E.set("The only two scenarios that materially improve mitigation",
          f"In the paired Monte Carlo {LABELS[best]} gives the largest mitigation gain, {mc_pct(F, best)}. "
          f"The voucher alone gains {mc_pct(F, 'voucher')}; adding capacity changes mitigation by a further "
          f"{mc_pct(F, 'voucher_plus_capacity', other='voucher')} and the mean wait by "
          f"{mc_days(F, 'voucher_plus_capacity', 'voucher')}: with capacity re-based on a machine count and "
          f"every instrument costed, capacity expansion mainly shortens waits. The earlier "
          f"statement that capacity dominated rested on a capacity instrument that was uncosted "
          f"and unbounded.")
    sub, war, ins = s["subsidy"], s["warning_response"], s["insurance"]
    E.set("Demand-side instruments convert money into queue.",
          f"Demand-side instruments.  The voucher changes mitigation by {mc_pct(F, 'voucher')} at "
          f"{fiscal(F, 'voucher'):,.0f} CNY. The equipment subsidy {mc_change(F, 'subsidy')} and "
          f"{mc_change(F, 'subsidy', 'effective_use_rate', 'effective use')} at "
          f"{fiscal(F, 'subsidy'):,.0f} CNY, and it is the only scenario with material exit "
          f"({exit_txt(F)}).")
    E.set("Supply-side instruments are the only ones",
          f"Combined packages.  The integrated package changes effective use from "
          f"{F.rep3('calibrated', 'baseline', 'effective_use_rate')[0]:.3f} to "
          f"{F.rep3('calibrated', 'integrated', 'effective_use_rate')[0]:.3f}. "
          f"Mountain adaptation changes mitigation by {mc_pct(F, 'mountain_equity')}.")
    E.set("Reserving capacity without expanding it is harmful.",
          f"Reserving capacity trades routine service for lead time.  The warning scenario changes "
          f"mitigation by {mc_pct(F, 'warning_response')} but the mean wait by "
          f"{mc_days(F, 'warning_response')}. Its lead-time lever is now wired through and pays "
          f"a false-alarm cost, so this is a fair test of the instrument as specified.")
    E.set("Its mitigation rate is indistinguishable from baseline",
          f"Insurance changes mitigation by {mc_pct(F, 'insurance')} at {fiscal(F, 'insurance'):,.0f} "
          f"CNY. Once coverage enters the certainty equivalent it truncates the downside of not "
          f"adopting as well as adopting, and crowds out protective technology. The 6 per cent premium "
          f"rate is hard-coded and no interview sets the instrument's parameters.")
    E.set("Baseline shows the LOWEST equity",
          f"Equity gaps are small wherever few are protected, so an equity objective minimised in "
          f"isolation tends to select for doing little. The current Pareto front on mitigation, "
          f"effective use, fiscal cost and equity gap, computed on the paired Monte Carlo means, is "
          f"{', '.join(LABELS[k] for k in F.pareto)}.")

    # ---- 11 software ------------------------------------------------------
    replace_in(E, "pip install -r requirements.txt",
               "python -m smartagri.experiments --full --reps 5",
               "python -m smartagri.experiments --full --reps 5\n\n"
               "# 4. validation, audits and interview evidence\n"
               "python -m smartagri.validate --all\n"
               "python -m smartagri.integrity_audit\n"
               "python -m smartagri.lever_audit\n"
               "python -m evidence.interview_calibration --reps 10\n"
               "python -m evidence.interview_validation --reps 10\n"
               "python -m smartagri.capacity_sensitivity --reps 3 --profile interview_central")
    E.set("The dominant cost is the contract solver",
          "The dominant cost is the contract solver. Three measures keep it tractable: the exact "
          "implicit solution removes ODE integration; vectorised bisection replaces per-node "
          "root-finding; and quantised memoisation collapses the population onto a few hundred "
          f"distinct solves. The full experiment suite ({meta['n_farmers']} farmers, {meta['seasons']} seasons, "
          f"{meta['reps']} replicates, {meta['contract_grid']} × {meta['contract_grid']} contract map) "
          f"completed in {meta['runtime_s']/60:.0f} minutes on one core in the version {F.version} "
          f"rerun. Replicates are independent and embarrassingly parallel.")

    # ---- 12 validation ----------------------------------------------------
    vc = F.validation_counts()
    E.fill_table(E.table_with_header("Validation level", "Status"),
                 ["Validation level", "Status", "What it would require"], [
        ["Contract core against published results", "Complete", "Done: Tables 2 and 3 reproduced, including the interior optimum"],
        ["Shock module against observations", "Complete", "ERA5 1991-2024 calibration with held-out decade 2015-2024"],
        ["Technical suite (invariants, accounting, extremes, behaviour, face)",
         f"{vc.get('PASS', 0)} of {sum(vc.values())} pass", "Re-executed after every change"],
        ["Structural validation", "Partial",
         f"Five stakeholder interviews coded; {im['n_pass']} pass, {im['n_fail']} fail, "
         f"{im['n_indeterminate']} indeterminate on the pattern suite; practitioner review of rules still to do"],
        ["Micro validation", "Not done", "Farmer panel plus platform and device logs"],
        ["Macro validation", "Not done", "County adoption, yield, loss, fiscal and service-volume series"],
        ["External validation", "Not done", "A held-out county or shock year excluded from calibration"],
    ])
    from .common import sensitivity_rows
    lead = [r[1] for r in sensitivity_rows(F, top=5)]
    E.set("Parameters carrying the most weight in the results",
          f"Ranked on delivery outcomes, the parameters carrying the most weight are "
          f"{', '.join(lead[:-1])} and {lead[-1]} (see the audit document's sensitivity table, "
          f"where effects on waiting time are shown separately). Parameter provenance "
          "is exported to parameters.csv; shock parameters are now grade B from reanalysis, and "
          "interview-anchored values carry paragraph locators in the evidence ledger.")

    # ---- 13 limitations ----------------------------------------------------
    E.set("Provider strategy.",
          "Provider strategy. Providers do not reprice strategically. Capacity changes through the "
          "SD stock, policy and a mobile share; demand-driven entry above a viability floor exists "
          "only in the interview sensitivity profiles.")
    E.set("Magnitudes.",
          "Magnitudes. Relative comparisons between policy groupings are the intended use; absolute "
          "avoided-loss figures and the order among the leading packages should not be quoted.")

    # ---- 14 revision history ----------------------------------------------
    defects = E.table_with_header("Defect", "Effect on results")
    E.fill_table(defects, ["Defect", "Effect on results (v0.2)", "Status at v" + F.version], [
        ["Warning lead-time lever (P5) never passed to the shock generator",
         "The warning half of P5 did nothing", "Fixed: lead time reaches the shock generator and pays a false-alarm cost"],
        ["Peer belief updating declared but not implemented",
         "Social learning weaker than designed", "Fixed: peer learning rate read and applied"],
        ["Device failure and repair delay not simulated",
         "No equipment-failure mechanism", "Fixed: failure, peak-season repair lag and unrepaired share implemented"],
        ["Provincial action-plan targets do not drive the SD capacity path",
         "Capacity grows from the policy lever alone", "Open by design: capacity is a coverage ratio, targets are context"],
        ["Instrument levers unimplemented (eligibility, voucher validity, training decay, mountain allocation)",
         "Decision variables changed nothing", f"Fixed except legacy levers; lever audit reports {sum(1 for r in F.levers if r['inert'])} inert of {len(F.levers)}"],
    ])
    E.set("Table 31.", "Table 31. Declared-but-unimplemented mechanisms found by the version 0.2 audit, "
          "and their status now.")
    anchor = E.find("Table 31.")
    E.insert_many(anchor, [
        (f"14.3  Versions 0.3.0 to {F.version} — September 2026", "Heading 2"),
        ("The changes below alter reported results. Each is documented in detail in the "
         "repository (docs/04 and docs/05) with before-and-after figures.", None),
        ("TABLE", ["Area", "Change"], [list(c) for c in CHANGES]),
    ])

    E.fill_table(E.table_with_header("Group", "Parameter", "Value"),
                 ["Group", "Parameter", "Value", "Note"], param_rows(F))
    E.set("All values below are documented priors requiring calibration",
          "Values are read from the version " + F.version + " configuration. Shock probabilities and "
          "correlations are estimates; interview-anchored values are marked; everything else is a "
          "documented prior. The complete list with evidence grades is exported to "
          "outputs/evidence/parameters.csv.")
