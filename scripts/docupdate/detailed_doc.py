"""Update Sichuan_SmartAgri_Detailed_Model_ABM_SD_CLD_Results.docx in place."""
from __future__ import annotations

from .common import (mc_change, drop_pct, effort_drop_txt, eu_drop_txt, exit_txt, fiscal, naive_verdict, recovery_txt, replication_note, scenario_table_note, mc_best, mc_days, mc_design, mc_pct, t7_note, contract_table, insert_status_section, quartile_table,
                     resilience_table, scenario_table, verif_drop, verif_table)
from .facts import LABELS, num, pct


def replace_in(E, prefix, old, new):
    par = E.find(prefix)
    if old in par.text:
        E.set(par, par.text.replace(old, new))
    return par


def set_row(E, table, first_cell, values):
    for row in table.rows:
        if row.cells[0].text.strip().startswith(first_cell):
            for i, v in enumerate(values, start=1):
                if v is not None:
                    E._set_cell(row.cells[i], v)
            return True
    return False


def agent_rows(F):
    coop = F.p("population", "cooperative")
    oe = F.p("population", "operating_entities")
    return [
        ["Farmer", f"{F.p('population', 'n_farmers')} (configurable)",
         f"Chooses bundle and access mode, contracts for service, bears loss, learns, may exit; "
         f"{100*oe['share_by_terrain']['plain']:.0f}% of plains units are operating entities",
         "Principal (c₁) in Layer S; agent (c₂) in Layer G"],
        ["Service provider", str(F.p("population", "n_providers")),
         "Supplies operations subject to capacity synchronised with the SD stock; mobile share follows demand",
         "Agent (c₂) in Layer S"],
        ["Cooperative", str(F.p("population", "n_cooperatives")),
         f"Members get a {100*coop['access_discount']:.0f}% access-cost discount on bought services and a "
         f"+{coop['literacy_bonus']:g} literacy premium; queue priority",
         "Intermediary"],
        ["Government", "1", "Translates seven costed instruments into the terms farmers face, rations against budget",
         "Principal (c₁) in Layer G"],
        ["Insurer / bank", "rule module",
         "Premium, coverage, basis risk and payout lag; coverage and basis risk enter the adoption certainty equivalent",
         "Not autonomous"],
    ]


def param_rows(F):
    c, v = F.p("contract"), F.p("contract", "verifiability")
    t1, t2, t3 = F.tech["T1"], F.tech["T2"], F.tech["T3"]
    cap = F.p("sd", "stocks", "service_capacity")
    beh = F.p("behaviour")
    ef = F.p("equipment_failure")
    cpl = F.p("sd_coupling")
    coop = F.p("population", "cooperative")
    return [
        ["Contract", "γ provider effort disutility", f"{c['gamma_provider']:g}", "Scales v(e) = γe²"],
        ["Contract", "γ farmer self-use", f"{c['gamma_farmer_selfuse']:g}", "Own-mode effort cost"],
        ["Contract", "U₀ provider reservation", f"{c['u_min_provider_base']:g}",
         f"Scaled by demand pressure, κ = {c['u_min_scaling_with_demand']:g}"],
        ["Contract", "Quantisation step", f"{c['quantise_step']:g}", "Solver cache granularity"],
        ["Verifiability", "T3 / T2 / T1",
         f"{v['with_T3_telemetry']:g} / {v['with_T2_sensors']:g} / {v['with_T1_remote_sensing']:g}",
         "Probability effort is enforceable"],
        ["Verifiability", "Shirking multiplier σ", f"{v['shirk_effort_multiplier']:g}", "Effort delivered when unenforceable"],
        *[["Efficacy η", f"{k}: drought / flood / compound",
           f"{t['eta_drought']:g} / {t['eta_flood']:g} / {t['eta_compound']:g}", note]
          for k, t, note in (("T1", t1, "Conditional on capacity to act"),
                             ("T2", t2, "Requires a water source"),
                             ("T3", t3, "Capacity-rationed"))],
        ["Technology", "T1 platform fee", f"{t1['service_price_per_mu_annual']:g} CNY/mu/year", "Interview-anchored (I2 P23/P131)"],
        ["Technology", "T3 routine benefit", f"{t3['routine_benefit_per_mu']:g} CNY/mu", "I2 P122 labour rate × wage prior"],
        ["Technology", "Failure rate T2 / T3", f"{t2['failure_rate_annual']:g} / {t3['failure_rate_annual']:g} per year",
         f"Unrepaired share {ef['unrepaired_share']:g}; peak repair ×{ef['peak_repair_multiplier']:g}"],
        ["Loss", "Maximum total mitigation M", f"{F.p('loss', 'max_total_mitigation'):g}", "Technology can never eliminate loss"],
        ["Behaviour", "Logit scale τ", f"{beh['softmax_temperature']:g}", "As a fraction of gross output value"],
        ["Behaviour", "Own / peer / hazard learning rate",
         f"{beh['belief_update']['learning_rate_own']:g} / {beh['belief_update']['learning_rate_peer']:g} / "
         f"{beh['belief_update']['learning_rate_hazard']:g}", ""],
        ["Behaviour", "Peer network k, within-county bias",
         f"{beh['peer_network']['k']}, {beh['peer_network']['within_county_bias']:g}", ""],
        ["Population", "Cooperative access discount / literacy premium",
         f"{coop['access_discount']:g} / {coop['literacy_bonus']:g}", "Interview-supported direction; magnitudes assumed"],
        ["SD", "Capacity coverage at t = 0", f"{cap['initial_capacity_coverage']:g}",
         "External machine count (I2 P11/P66)"],
        ["SD", "Mobile share / fleet replacement", f"{cap['capacity_mobility']:g} / {cap['fleet_replacement_share']:g}", ""],
        ["SD", "Depreciation / commissioning lag",
         f"{cap['depreciation_rate']:g} per year / {cap['commissioning_lag_years']:g} year", ""],
        ["SD", "Skill decay (halved with follow-up)", f"{F.p('sd', 'stocks', 'capable_farmers', 'skill_decay_rate'):g} per year", ""],
        ["SD", "Infrastructure shock damage", f"{F.p('sd', 'stocks', 'infrastructure_reliability', 'shock_damage'):g}", "Applied under D3"],
        ["SD coupling", "Trust anchor pull / ambient literacy gain",
         f"{cpl['institutional_trust_pull']:g} / {cpl['ambient_literacy_gain']:g}", "Closed in v0.5.0"],
        ["Shocks", "Annual probability D1 / D2 / D3",
         " / ".join(f"{F.disrupt[h]['model']['annual_probability_prior']:g}" for h in ("D1", "D2", "D3")),
         "ERA5 1991-2024"],
        ["Shocks", "Latent spatial correlation D1 / D2 / D3",
         " / ".join(f"{F.disrupt[h]['model']['spatial_correlation']:g}" for h in ("D1", "D2", "D3")),
         "Gaussian copula"],
        ["Production", "Base gross value per mu", f"{F.p('production', 'base_yield_value_per_mu'):g}", "CNY"],
        ["Production", "Yield coefficient of variation", f"{F.p('production', 'yield_cv'):g}", ""],
    ]


def naive_rows(F):
    out = []
    for k, r in F.resilience.items():
        if k.split(" ")[0] in ("D1", "D2", "D3") and " then " not in k and "twice" not in k:
            from .common import naive_verdict, pm
            h = lambda f: num(r.get(f + "_half"))
            out.append([k, pm(num(r["naive_adopter_effect"]), h("naive_adopter_effect"), "+.3f"),
                        pm(num(r["causal_mitigation_rate"]), h("causal_mitigation_rate")), naive_verdict(r)])
    return out


def update(E, F):
    s, b = F.scen, F.scen["baseline"]
    meta = F.run_meta
    tau = F.p("behaviour", "softmax_temperature")

    replace_in(E, "Software:", "0.2.0", F.version)
    replace_in(E, "Software:", "25 August 2026", F.today)
    insert_status_section(
        E, E.find("The contract core reproduces the published numerical results"), F,
        "In this document Sections 2 and 3 (the contract core) are unchanged. Sections 4, 6 "
        "and 8 carry the structural changes, Section 11 is fully regenerated, and Figures 1, "
        "3 and 4 remain the version 0.2 diagrams: they do not draw the two SD-to-agent "
        "feedback links added in version 0.5.0 (institutional trust anchor and ambient "
        "skill diffusion), which are described in Section 8.2.")

    notation = E.table_with_header("Symbol", "Meaning")
    set_row(E, notation, "τ", [None, f"{tau:g}"])
    set_row(E, notation, "Δt", [None, "0.5 years (seasons_per_year = 2)"])

    E.fill_table(E.table_with_header("Agent", "Count", "Role"),
                 ["Agent", "Count", "Role", "Contract role"], agent_rows(F))
    oe = F.p("population", "operating_entities")
    E.insert_after(E.find("Cooperative membership occurs with probability"),
        f"Since the third interview reading (versions 0.4.3-0.4.5) a minority of decision units are operating entities rather than "
        f"households: {100*oe['share_by_terrain']['plain']:.0f} per cent in the plains and "
        f"{100*oe['share_by_terrain']['hill']:.0f} per cent in the hills, with lognormal areas "
        f"(plains mean {oe['mean_area_mu_by_terrain']['plain']:g} mu, σ = {oe['sigma']:g}, capped "
        f"at {oe['max_area_mu']:g} mu). The interview record reports 515 registered operating "
        f"entities managing 260,000 mu in Dayi (I2 P10/P65); without this tail no modelled area "
        f"sat above 100 mu, yet adoption rises with holding size.")
    replace_in(E, "P(mᵢₖ = m) = exp", "τ = 0.08", f"τ = {tau:g}")

    cap = F.p("sd", "stocks", "service_capacity")
    E.insert_after(E.find("A farmer who requested service but was not reached"),
        f"Capacity in this loop is now seasonal and partly mobile. Demand scales with the "
        f"season's operational intensity (1.00 in the main season, 0.45 in the small one); "
        f"{100*cap['capacity_mobility']:.0f} per cent of capacity follows smoothed demand between "
        f"seasons, operators replace {100*cap['fleet_replacement_share']:.0f} per cent of wear "
        f"from revenue, and provider capacity is synchronised with the SD stock so the wait a "
        f"farmer perceives and whether the farmer is served come from the same quantity.")
    E.insert_after(E.find("9.  ABM → SD"),
        "Two further steps were added after version 0.2. Equipment failures are drawn with the "
        "shocks, so availability can collapse through breakdown as well as outage. After the "
        "SD step, every active farmer's trust is pulled toward the institutional-trust stock, "
        "and technology holders gain literacy in proportion to the capable-farmer stock.")

    E.set("An absolute unit count calibrated for a province",
          f"An absolute unit count calibrated for a province leaves a small simulation with far "
          f"more capacity than demand, so capacity is a coverage ratio. Its value, "
          f"{cap['initial_capacity_coverage']:g}, rests on an external count: 291 subsidised "
          f"machines under live monitoring across 260,000 mu (I2 P11/P66, P10/P65) imply about "
          f"88 mu per machine per day over the operating window. Earlier versions calibrated it "
          f"on waiting time (circular with validation target V4) and then on plains fulfilment "
          f"(saturated at production scale); both were retired. A capacity floor of one whole "
          f"unit, which inflated capacity up to fourfold in version 0.2, was removed long ago.")
    E.insert_after(E.find("Table 9. Seven loops."),
        "Until version 0.5.0 two of the five stocks closed no loop: institutional trust and "
        "capable farmers could be clamped at either extreme for a whole run with bit-identical "
        "agent outcomes. Both now feed back — trust through an anchor on individual trust, "
        "capability through ambient skill diffusion — so R2 and the institutional half of R1 "
        "operate as drawn.")

    E.fill_table(E.table_with_header("Direction", "Variable", "Enters at"),
                 ["Direction", "Variable", "Enters at", "Symbol"], [
        ["SD → ABM", "Subsidy rate after rationing", "adoption value (4.9)", "s(t)"],
        ["SD → ABM", "Expected waiting time", "access cost (4.9)", "W(ϱ)"],
        ["SD → ABM", "Available and mobile capacity", "service allocation (4.8)", "C(t)"],
        ["SD → ABM", "Infrastructure reliability", "availability (5.5)", "ρ ← ρ₀·R(t)"],
        ["SD → ABM", "Institutional trust", f"anchor on every farmer's trust, pull {F.p('sd_coupling', 'institutional_trust_pull'):g}", "T(t)"],
        ["SD → ABM", "Capable-farmer share", f"ambient literacy gain {F.p('sd_coupling', 'ambient_literacy_gain'):g} for technology holders", "K(t)"],
        ["ABM → SD", "Subsidy applications and realised spend", "budget outflow (6.1)", "S(t)"],
        ["ABM → SD", "Service demand in mu", "utilisation (6.5)", "D(t)"],
        ["ABM → SD", "Effective-use rate", "capable farmers (6.6)", "EU(t)"],
        ["ABM → SD", "Device failures and shock damage", "reliability (6.7)", "Ξ(t)"],
        ["ABM → SD", "Delivered and failed outcomes", "trust (6.8)", "—"],
    ])

    E.set("Replication was raised from 4 to 8",
          f"Headline policy runs use {meta['reps']} replicates of {meta['n_farmers']} farmers over "
          f"{meta['seasons']} seasons, which is too few to resolve policy differences. Policy effects "
          f"are taken from the {mc_design(F)}, which stops only when every policy-versus-baseline "
          f"interval reaches its precision target; rank stability is checked by the capacity sweep "
          f"and by drawing parameters across their audit envelopes.")
    rk = F.ranking_summary()
    E.set("At 8 replicates, differences smaller",
          f"Across the twelve-point capacity grid under the central interview profile the minimum "
          f"Spearman correlation with the reference ordering is {rk['min_spearman']:.3f}, and the "
          f"top-two set is unchanged at only {rk['top2']} of {rk['n']} points."
          + (f" With {rk['seeds']} paired seeds per point the best package is separated from the "
             f"runner-up at only {rk['separated']} of {rk['n']} points." if rk.get("seeds") else "")
          + " Differences between the leading packages should therefore not be treated as resolved.")
    E.fill_table(E.table_with_header("Family", "Design", "Answers"),
                 ["Family", "Design", "Answers"], [
        ["Adoption and effort", f"Baseline run of {meta['n_farmers']} farmers; a {meta['contract_grid']} × "
         f"{meta['contract_grid']} sweep of the (c₁, c₂) plane; three monitoring regimes",
         "Who adopts, in which mode, at what effort, under which contract"],
        ["Resilience", "Six controlled shock designs against a paired no-shock counterfactual",
         "Loss, recovery, and the gap between naive and causal effect estimates"],
        ["Policy", f"Paired Monte Carlo with adaptive replication and parameter envelopes (policy effects); "
         f"9 scenarios × {meta['reps']} replicates under an imposed shock mix (costs, exit, waits, Pareto "
         f"front); capacity sweep", "Which instruments work, at what cost, and how robust the grouping is"],
    ])

    E.set("All results come from 250 farmers",
          f"All results in this section come from model version {F.version}: {meta['n_farmers']} "
          f"farmers over {meta['seasons']} seasons, the ERA5-calibrated three-shock set and the "
          f"interview-anchored default specification.")

    h, r = quartile_table(F)
    E.fill_table(E.table_with_header("Risk quartile", "mean c₁"), h, r)
    q = F.quartiles
    mono = all(num(q[i]["adopt_any"]) >= num(q[i + 1]["adopt_any"]) for i in range(len(q) - 1))
    E.set("Table 12.", "Table 12. Adoption, effective use and effort by risk quartile"
          + (" — monotone decline in adoption." if mono else ".") + replication_note(F, "rq1quart"))
    E.set("One would expect risk-averse farmers",
          f"Adoption falls from {num(q[0]['adopt_any']):.3f} in the least risk-averse quartile to "
          f"{num(q[-1]['adopt_any']):.3f} in the most. The raw gradient is heavily confounded: mean "
          f"holding size falls from {num(q[0]['area_mu']):.0f} to {num(q[-1]['area_mu']):.0f} mu "
          f"across the same quartiles, because risk aversion is correlated with small holdings and "
          f"low liquidity through (4.6). The population sweep in the Results document separates "
          f"the two channels.")

    h, r = contract_table(F)
    E.fill_table(E.table_with_header("Region", "Contract form"), h, r)
    cs = F.contract_summary
    if "concave" in cs and "convex" in cs:
        E.set("The convex region is where the source paper",
              f"The convex region is where the source paper's central result binds hardest: "
              f"{100*cs['convex']['interior']:.0f} per cent of optima are interior against "
              f"{100*cs['concave']['interior']:.0f} per cent in the concave region. Mean demanded "
              f"effort is {cs['convex']['e']:.3f} in the convex region against "
              f"{cs['concave']['e']:.3f} in the concave one, and the expected payment "
              f"{cs['convex']['pay']/cs['concave']['pay']:.1f} times higher.")

    h, r = verif_table(F)
    E.fill_table(E.table_with_header("Monitoring regime"), h, r)
    drop, eu1, eu0 = verif_drop(F)
    E.set("Table 13.", f"Table 13. Removing monitoring cuts delivered effort by {effort_drop_txt(F)} "
          f"and effective use {eu_drop_txt(F)}." + replication_note(F, "rq1verif"))

    h, r = resilience_table(F)
    E.fill_table(E.table_with_header("Shock design"), h, r)
    R = F.resilience
    d1 = next(v for k, v in R.items() if k.startswith("D1 drought"))
    d2 = next(v for k, v in R.items() if k.startswith("D2 flood"))
    d3 = next(v for k, v in R.items() if k.startswith("D3 compound"))
    E.set("The compound shock produces",
          f"The compound shock cuts income by {drop_pct(d3)} against "
          f"{drop_pct(d1)} for drought and {drop_pct(d2)} for "
          f"flood, while causal mitigation is {num(d3['causal_mitigation_rate']):.3f} against "
          f"{num(d2['causal_mitigation_rate']):.3f} under flood. Availability ρ in (5.5) collapses "
          f"when demand for the technology peaks.")
    twice = next(v for k, v in R.items() if k.startswith("D3 twice"))
    E.set("Every repeated shock doubles recovery time",
          f"A repeated compound shock takes {recovery_txt(twice)} to rejoin "
          f"the counterfactual income path against {recovery_txt(d3)} for a single "
          f"event, and cumulative loss area rises from {num(d3['cumulative_loss_area']):.3f} to "
          f"{num(twice['cumulative_loss_area']):.3f}. "
          + ("Single drought and flood events cut income by less than two per cent in this design, "
             "so income stays on the counterfactual path. "
             if max(num(d1['income_drop_pct']), num(d2['income_drop_pct'])) < 2 else
             f"Drought recovers in {recovery_txt(d1)} and flood in {recovery_txt(d2)}. ")
          + "What a repeated shock tests is recovery capacity, not resistance to the first blow.")
    E.set("The flood result deserves separate emphasis",
          "Naive estimates are wrong in size and can be wrong in sign")
    replace_in(E, "Cross-sectional comparisons are unreliable.", "in Table 23", "in Section 11.5")

    E.fill_table(E.table_with_header("Shock", "Naive adopter effect"),
                 ["Shock", "Naive adopter effect (5.8)", "Causal mitigation (5.9)", "Inflation"],
                 naive_rows(F))
    E.set("Under D2 the naive cross-sectional estimate",
          f"The naive cross-sectional estimate is {num(d1['naive_adopter_effect']):+.3f} under drought, "
          f"{num(d2['naive_adopter_effect']):+.3f} under flood and "
          f"{num(d3['naive_adopter_effect']):+.3f} under the compound event, against causal "
          f"mitigation of {num(d1['causal_mitigation_rate']):.3f}, {num(d2['causal_mitigation_rate']):.3f} "
          f"and {num(d3['causal_mitigation_rate']):.3f}. Adopters are larger, flatter, better "
          f"irrigated and closer to service, so the cross-section mostly measures selection; under "
          f"the compound event the {naive_verdict(d3)}. An observational study would "
          f"mis-state the technology effect by a factor that depends on the shock and cannot be "
          f"predicted in advance.")

    fig = E.find("Figure 5.")
    E.remove_drawings_before(fig)
    E.set(fig, "Figure 5 of version 0.2 has been removed: it charted results that no longer hold. "
               "Table 14 gives the current comparison.")
    h, r = scenario_table(F)
    E.fill_table(E.table_with_header("Scenario", "mitig."), h, r)
    E.set("Table 14.", f"Table 14. Policy comparison. {scenario_table_note(F)}")

    best = mc_best(F)
    E.fill_table(E.table_with_header("Result", "Loop", "Mechanism"),
                 ["Result (paired Monte Carlo)", "Loop", "Mechanism"], [
        [f"{LABELS[best]} gives the largest mitigation gain, {mc_pct(F, best)}", "R1, R2, B1",
         "Voucher lowers the access price; training raises the capable stock; capacity shortens delay"],
        [f"Voucher alone {mc_pct(F, 'voucher')}; adding capacity changes mitigation by a further "
         f"{mc_pct(F, 'voucher_plus_capacity', other='voucher')} and the mean wait by "
         f"{mc_days(F, 'voucher_plus_capacity', 'voucher')}",
         "B1 + B5", "At calibrated coverage capacity mainly shortens delay, which reaches adoption only through access cost"],
        [f"Warning plus reserved capacity {mc_pct(F, 'warning_response')}, mean wait "
         f"{mc_days(F, 'warning_response')}", "B1",
         "Lead time protects more of those who act on warnings, but reserved capacity is withheld from routine use"],
        [f"Insurance {mc_pct(F, 'insurance')}; effective use {mc_pct(F, 'insurance', 'effective_use_rate')}", "R1",
         "Coverage truncates the downside of not adopting, narrowing the value gap that drives adoption"],
        [f"Equipment subsidy: {mc_change(F, 'subsidy')}; {mc_change(F, 'subsidy', 'effective_use_rate', 'effective use')}; "
         f"exit rate {exit_txt(F)}", "R1 (vicious)",
         "Marginal farmers move into ownership whose running costs they cannot sustain"],
        [f"Mountain adaptation {mc_pct(F, 'mountain_equity')}", "R1, B1",
         "Raises terrain fit for hill and mountain agents"],
    ])
    eq = sorted(s, key=lambda k: F.mc_gain(k, "equity_gap")["ref"] if k == "baseline"
                else F.mc_gain(k, "equity_gap")["ref"] + F.mc_gain(k, "equity_gap")["diff"])
    E.set("Baseline shows the LOWEST equity",
          f"In the paired Monte Carlo the scenario with the smallest equity gap is {LABELS[eq[0]]} and "
          f"the largest {LABELS[eq[-1]]}. Gaps are small wherever few are protected, so an equity objective "
          f"minimised in isolation tends to select for doing little, which is why the model "
          f"reports a Pareto front on mitigation, effective use, fiscal cost and equity gap (currently, "
          f"on Monte Carlo means, {', '.join(LABELS[k] for k in F.pareto)}) rather than a single "
          f"weighted score.")

    E.set("Capacity is the binding constraint, not willingness.",
          f"Effective use, not capacity, is the binding constraint at production scale. With "
          f"coverage re-based on a machine count, plains requests are almost all met and capacity "
          f"expansion mainly shortens delay. In the paired Monte Carlo, adding capacity to the voucher "
          f"changes mitigation by {mc_pct(F, 'voucher_plus_capacity', other='voucher')} but the mean "
          f"wait by {mc_days(F, 'voucher_plus_capacity', 'voucher')}. Capacity still matters where "
          f"coverage is genuinely short, in the hills and mountains.")
    E.set("The same instrument has opposite signs",
          "The same instrument can have opposite signs in different regimes. Because the "
          "waiting-time function is convex above ϱ = 0.85, a voucher is harmless where capacity "
          "is slack and damaging where it binds, so appraisal must be conditional on the state "
          "of the local service market.")
    E.set("Reserving is not the same as providing.",
          f"Reserving is not the same as providing. The warning scenario, which holds capacity "
          f"back for emergencies, raises mitigation by {mc_pct(F, 'warning_response')} but lengthens "
          f"the mean wait by {mc_days(F, 'warning_response')} in the paired Monte Carlo: lead time "
          f"is bought with routine service.")
    E.set("Target effective use, not adoption counts.",
          f"Target effective use, not adoption counts. Baseline effective use is "
          f"{F.mc_gain('voucher', 'effective_use_rate')['ref']:.3f}; programmes evaluated on equipment counts or "
          f"registrations measure ladder states 1 and 2 while outcomes depend on 3 and 4.")
    E.set("Spatial equity needs a spatial instrument.",
          f"Spatial equity needs a spatial instrument. Terrain fit caps achievable efficacy "
          f"regardless of subsidy. Mountain adaptation changes mitigation by "
          f"{mc_pct(F, 'mountain_equity')}; the equity-efficiency trade-off is a political choice.")
    E.set("Insurance is a recovery instrument.",
          f"Insurance is a recovery instrument, and in this model an expensive one that crowds out "
          f"protection: a universal untargeted scheme changes mitigation by "
          f"{mc_pct(F, 'insurance')} and effective use by {mc_pct(F, 'insurance', 'effective_use_rate')}. "
          f"The premium rate is hard-coded at 6 per cent of gross output and the corpus sets none "
          f"of the instrument's parameters, so this is a reason to target the instrument and "
          f"measure its terms, not a verdict on agricultural insurance.")
    E.set("Cross-sectional comparisons are unreliable.",
          "Cross-sectional comparisons are unreliable. The naive adopter-versus-non-adopter "
          "comparison in Section 11.5 overstates the causal effect by a large and shock-dependent "
          "factor under drought and flood, and under the compound shock carries no information at all; "
          "the size of the error cannot be predicted without the causal counterfactual.")
    E.set("Monitoring is contract infrastructure.",
          f"Monitoring is contract infrastructure. Without verifiability delivered effort falls "
          f"by {effort_drop_txt(F)} and effective use {eu_drop_txt(F)}. This reframes "
          f"agricultural monitoring as a contract-enabling institution rather than a productivity input.")

    E.fill_table(E.table_with_header("If this were true instead"),
                 ["If this were true instead", "Which conclusion would change"], [
        [f"Service capacity is far scarcer than the {cap['initial_capacity_coverage']:g} coverage implies",
         "Congestion becomes first-order again and capacity-containing packages gain relative to the voucher alone"],
        ["Providers are as risk-averse as farmers, or more so",
         "The contract map shifts to the concave region, effort rises, and the effort-erosion loop B2 weakens"],
        [f"Technology availability under compound shocks is much higher than {F.disrupt['D3']['model']['tech_availability_multiplier']:g}",
         "The D3 result softens and the case for redundancy investment weakens"],
        [f"The logit scale τ is much smaller than {tau:g}",
         "Adoption becomes more sharply determined by economics; policy effects would be larger"],
        ["The interview profile magnitudes are at their high end",
         "Hill adoption falls below the interview-derived floor (V9 fails under interview_high)"],
    ])

    E.set("Provider strategy.",
          "Provider strategy. Providers do not reprice strategically. Capacity changes through "
          "the SD stock, policy, a mobile share that follows demand, and — in the interview "
          "profiles only — demand-driven entry above a viability floor.")
    E.set("P5 is incomplete.",
          "P5 is now complete. The warning lead-time lever reaches the shock generator and is "
          "charged a false-alarm cost per day of lead time, so the scenario is a fair test.")
    E.set("Two mechanisms unimplemented.",
          "Declared mechanisms are implemented. Peer belief updating and equipment failure with "
          "slow and incomplete repair are live, and a regression test fails if any configuration "
          "key has no reader.")
    im = F.interview_manifest
    E.set("Validation status.",
          f"Validation status. The contract core is validated against published results; the "
          f"technical suite covers invariants, accounting, shock calibration with a held-out "
          f"decade, extreme conditions, behavioural response and face validity; and a pattern "
          f"suite built from five interviews scores {im['n_pass']} pass, {im['n_fail']} fail, "
          f"{im['n_indeterminate']} indeterminate. Micro, macro and external validation still "
          f"require a linkable farmer-use-exposure-loss-recovery data chain.")

    E.fill_table(E.table_with_header("Group", "Parameter", "Value"),
                 ["Group", "Parameter", "Value", "Note"], param_rows(F))
