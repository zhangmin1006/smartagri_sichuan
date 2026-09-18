"""Update Sichuan_SmartAgri_Results_and_Implications.docx in place."""
from __future__ import annotations

from .common import (mc_change, pooled_txt, sensitivity_regime_txt, crosscheck_txt, drop_pct, effort_drop_txt, eu_drop_txt, exit_txt, fiscal, pm, regime_txt, replication_note, scenario_table_note, capacity_robustness_txt, mc_days, mc_design, mc_pct, t7_note, insert_status_section, scenario_table, sensitivity_rows,
                     stale_ranges, verif_drop)
from .facts import LABELS, num, pct


def _rank_of(F, label):
    for i, r in enumerate(F.sensitivity_delivery, start=1):
        if r["parameter"] == label:
            return i
    return None


def _ordinal(n):
    return {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth",
            7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}.get(n, f"{n}th")


def _risk_sweep_txt(F, d_adopt, d_eu, d_mit, d_loss):
    ci = F.risk_sweep_ci
    names = {"adopt": "adoption", "effective_use": "effective use", "effort_T3": "delivered T3 effort",
             "mitigation": "mitigation", "loss": "mean loss"}
    if not ci:
        return (f"Adoption changes by {d_adopt:+.4f}, effective use by {d_eu:+.4f} and mitigation by "
                f"{d_mit:+.4f}, while mean loss changes by {d_loss:+.4f}.")
    def fmt(m):
        d, share = num(ci[m]["diff"]), num(ci[m]["positive_share"])
        moved = share if d > 0 else 1 - share
        return (f"{names[m]} {d:+.4f} ± {num(ci[m]['half95']):.4f} "
                f"({'higher' if d > 0 else 'lower'} in {100*moved:.0f} per cent of seeds)")
    txt = (f"Paired across {F.risk_sweep_seeds} seeds, the changes from the least to the most "
           "risk-averse end of the sweep are: " + ", ".join(fmt(m) for m in
           ("adopt", "effective_use", "effort_T3", "mitigation")) + f", and {fmt('loss')}. ")
    up = [m for m in ("adopt", "effective_use", "mitigation")
          if ci[m]["separated"].lower() == "true" and num(ci[m]["diff"]) > 0]
    down = [m for m in ("adopt", "effective_use", "mitigation")
            if ci[m]["separated"].lower() == "true" and num(ci[m]["diff"]) < 0]
    if len(up) == 3:
        txt += ("The direction is the one the principal–agent core predicts once protection is framed as a "
                "truncation of downside loss: more risk-averse populations adopt and use more.")
    elif down:
        txt += (f"The response is not uniformly positive: {', '.join(names[m] for m in down)} falls, "
                "which is reported as found.")
    else:
        unresolved = [names[m] for m in ("adopt", "effective_use", "mitigation") if m not in up]
        txt += ("More risk-averse populations deliver more effort"
                + (f" and {', '.join(names[m] for m in up)} rises" if up else "")
                + f"; the change in {', '.join(unresolved)} is not distinguishable from zero, so the "
                  "loss-truncation prediction is supported only for "
                + ("effort." if not up else "those outcomes."))
    return txt


def update(E, F):
    s, b = F.scen, F.scen["baseline"]
    meta = F.run_meta
    vc = F.validation_counts()
    n_val = sum(vc.values())

    insert_status_section(
        E, E.find("Simulation results for smart agricultural"), F,
        "In this document the v0.3 tables of adoption value by experience and of "
        "exogenously imposed adoption have been removed, because they came from "
        "analyses that were never archived as code and cannot be regenerated. "
        "They are replaced by the reproducible risk sweep and capacity sweep.")

    E.set("All results are generated from",
          f"Headline results are generated from a population of {meta['n_farmers']} farmer "
          f"agents across six county archetypes, including a minority of operating "
          f"entities, over {meta['seasons']} production seasons (two per year), with "
          f"{meta['reps']} replicates per policy scenario under an imposed shock mix. Policy "
          f"effects are taken from a {mc_design(F)}, because five replicates cannot resolve them. "
          f"Supporting analyses use smaller populations and say so. Every figure below was "
          f"regenerated from model version {F.version} after the technical validation suite "
          f"returned {vc.get('PASS', 0)} of {n_val} passes.")

    n3 = F.replication_seeds.get("rq3")
    E.set("Table 1. Baseline population outcomes",
          f"Table 1. Baseline outcomes, {meta['n_farmers']} farmers over {meta['seasons']} seasons. The first "
          f"value column is the headline experiment ({meta['reps']} replicates, imposed shock mix); the "
          f"second is {n3} paired seeds under the calibrated shock process, mean ± 95% half-width, where "
          f"that run records the measure.")
    t1 = E.table_after(E.find("Table 1. Baseline"))
    adopt_any = sum(num(q["adopt_any"]) for q in F.quartiles) / max(len(F.quartiles), 1)
    cal = lambda m, fmt: pm(*F.rep3("calibrated", "baseline", m), fmt)
    E.fill_table(t1, ["Measure", "Imposed shocks", "Calibrated shocks", "Interpretation"], [
        ["Adoption rate, any technology (end of run)", "—",
         pm(adopt_any, float("nan")) + f" ({F.replication_seeds.get('rq1quart')} seeds)",
         "share of farmers holding at least one bundle"],
        ["Adoption rate, T3 machinery services", f"{num(b['adopt_T3']):.3f}", "—", "the dominant technology"],
        ["Service share of T3", f"{num(b['service_T3']):.3f}", "—", "bought service, not ownership"],
        ["Effective use rate", f"{num(b['effective_use_rate']):.3f}", cal("effective_use_rate", ".3f"),
         "correct, timely, sustained use that changes a production action"],
        ["Mitigation rate", f"{num(b['mitigation_rate']):.4f}", cal("mitigation_rate", ".4f"),
         "share of potential loss removed by technology"],
        ["Mean seasonal loss fraction", f"{num(b['mean_loss']):.4f}", "—", "within the plausible observed range"],
        ["Mean service waiting time (days)", f"{num(b['mean_wait_days']):.2f}", cal("mean_wait_days", ".2f"),
         "seasonal peak and slack"],
        ["Peak service waiting time (days)", f"{num(b['peak_wait_days']):.2f}", cal("peak_wait_days", ".2f"), ""],
        ["Tenth-percentile income (CNY per season)", f"{num(b['income_p10']):,.0f}", cal("income_p10", ",.0f"),
         "downside outcome"],
    ])
    E.set("Two features of the baseline",
          f"Two features of the baseline matter for what follows. First, adoption is "
          f"partial and effective use stays well below it, the pattern the interviews "
          f"describe and which the model reproduces without being fitted to it. Second, "
          f"waiting times are short: a mean of {F.rep3('calibrated', 'baseline', 'mean_wait_days')[0]:.1f} and "
          f"a peak of {F.rep3('calibrated', 'baseline', 'peak_wait_days')[0]:.1f} days under calibrated shocks. Since service capacity was re-based on an "
          f"external machine count and a slack season was added, the service market at "
          f"production scale delivers almost everything requested in the plains; what "
          f"capacity buys is shorter delay rather than more delivery. Earlier versions "
          f"reported a queue binding every season, which was an artefact.")

    # ---- 2.1 learning trap: no reproducible producer ------------------------
    E.set("The value of adopting is strongly conditional",
          "The value of adopting is conditional on prior experience. One-off learning "
          "and switching costs fall entirely in the first season of use and decay with "
          "accumulated experience, while the routine and protective benefits recur.")
    cap = E.find("Table 2. Value of adoption")
    E.delete_table(E.table_after(cap))
    E.delete(cap)
    E.delete(E.find("Note: values are certainty equivalents"))
    E.set("The gap between the first row",
          "This structure creates a learning-by-doing adoption trap: the costs of first "
          "adoption are concentrated in one season while the returns accrue afterwards, "
          "so a farmer must adopt to discover that adoption is worthwhile. The v0.3 table "
          "that quantified the gap came from an unarchived calculation and has been "
          "removed rather than carried forward unverified; the mechanism is unchanged in "
          "the code and provides the rationale for time-limited adoption support.")

    # ---- 2.2 risk sweep ------------------------------------------------------
    sw = F.risk_sweep
    lo, hi = sw[0], sw[-1]
    d_adopt = num(hi["adopt"]) - num(lo["adopt"])
    d_eu = num(hi["effective_use"]) - num(lo["effective_use"])
    d_mit = num(hi["mitigation"]) - num(lo["mitigation"])
    d_loss = num(hi["loss"]) - num(lo["loss"])
    E.set("Shifting the population",
          f"Shifting the whole population's risk-aversion distribution, holding every "
          f"other attribute fixed, moves realised mean c₁ from {num(lo['realised_mean_c1']):.2f} "
          f"to {num(hi['realised_mean_c1']):.2f}. " + _risk_sweep_txt(F, d_adopt, d_eu, d_mit, d_loss))
    E.set("Table 3. Paired contrast", "Table 3. Population risk-aversion sweep "
          f"(250 farmers, 10 seasons, mean over {F.risk_sweep_seeds} paired seeds).")
    E.fill_table(E.table_after(E.find("Table 3. Population risk-aversion sweep")),
                 ["Target mean c₁", "Realised mean c₁", "Adoption", "Effective use",
                  "Effort T3", "Mitigation", "Loss", "Income p10"],
                 [[f"{num(r['target_mean_c1']):.2f}", f"{num(r['realised_mean_c1']):.3f}",
                   f"{num(r['adopt']):.4f}", f"{num(r['effective_use']):.4f}",
                   f"{num(r['effort_T3']):.4f}", f"{num(r['mitigation']):.4f}",
                   f"{num(r['loss']):.4f}", f"{num(r['income_p10']):,.0f}"] for r in sw])
    E.set("Note: common random numbers, five seeds",
          "Note: the realised mean exceeds the target at the low end because c₁ is "
          "clipped to [0.08, 0.92]. Common random numbers across sweep points; "
          f"{F.risk_sweep_seeds} seeds per point. Read against the realised mean.")
    E.set("The behavioural chain therefore operates",
          "Risk attitude therefore changes what farmers do by more than it changes what "
          "happens to them: the loss column barely moves across the sweep. Section 3 "
          "shows why — aggregate mitigation is small because protection is limited by "
          "effective use, availability and terrain, not by willingness.")

    # ---- 2.3 slopes ----------------------------------------------------------
    a = F.risk_partial["adopt"]
    E.fill_table(E.table_after(E.find("Table 4. Estimated slope")),
                 ["Design", "Slope (SE)", "Interpretation"],
                 [["Raw population gradient", f"{num(a['raw']):+.3f} ({num(a['raw_se']):.3f})",
                   "what a field survey of this population would report"],
                  ["Controlling for size, liquidity, literacy, irrigation",
                   f"{num(a['controls']):+.3f} ({num(a['ctl_se']):.3f})",
                   "the partial effect a regression with controls recovers"],
                  ["Orthogonal design (risk redrawn independently)",
                   f"{num(a['orthogonal']):+.3f} ({num(a['orth_se']):.3f})"
                   + ("" if a["sig"] == "yes" else " n.s."),
                   "significant" if a["sig"] == "yes" else "underpowered; not distinguishable from zero"]])
    E.set("Note: the orthogonal cross-sectional estimate",
          f"Note: standard errors from OLS on pooled farmer rows. The orthogonal design has "
          f"a slope standard error of {num(a['orth_se']):.3f}, so effects smaller than about "
          f"{2*num(a['orth_se']):.2f} cannot be resolved; the powered evidence is the "
          f"population sweep in Table 3.")
    flips = (num(a["raw"]) < 0) != (num(a["controls"]) < 0)
    E.set("2.3 Confounding reverses the observed sign",
          "2.3 Confounding dominates the observed gradient"
          if not flips else "2.3 Confounding reverses the observed sign")
    E.set("Because risk aversion is correlated with holding size",
          f"Because risk aversion is correlated with holding size, liquidity and education in "
          f"the modelled population, the relationship an observational study would recover "
          f"differs sharply from the relationship that actually operates: the raw gradient of "
          f"{num(a['raw']):+.3f} collapses to {num(a['controls']):+.3f} once farm "
          f"characteristics are controlled"
          + (", and the two differ in sign." if flips else ", a change of a factor of "
             f"{abs(num(a['raw'])/num(a['controls'])):.0f} in magnitude."))
    E.set("The sign reversal between the first two rows",
          ("The sign reversal between the first two rows is a substantive result. "
           if flips else
           "Almost the whole observed gradient is confounding. "
           "The raw slope is an artefact of scale and liquidity rather than a risk effect, "
           "and within scale strata almost nothing of it survives. ")
          + "Risk aversion is correlated with small holdings and low liquidity, which act "
          "on adoption in the opposite direction to risk attitude, so a survey that does "
          "not control for scale misreads the role of risk in adoption of protective "
          "technology.")

    # ---- 2.4 sensitivity -----------------------------------------------------
    srows = sensitivity_rows(F)
    from .common import SENS_HEADER, largest_wait_effect
    E.set("Table 5. Sensitivity of model outcomes",
          f"Table 5. Sensitivity of model outcomes to {len(srows)} parameters, ranked by the "
          f"largest proportional effect on adoption, effort, effective use or mitigation "
          f"(per cent), with the effect on mean waiting time shown separately.")
    E.fill_table(E.table_after(E.find("Table 5. Sensitivity")), SENS_HEADER, srows)
    stale = stale_ranges(F)
    E.set("Note: Tier III denotes",
          "Note: one-at-a-time sweeps, 150 farmers, 6 seasons, 2 replicates, a fixed shock "
          "design, low and high values roughly ±50 per cent of the base in the sweep "
          "specification."
          + (f" {len(stale)} parameters are swept around values that predate the interview "
             "recalibration (see the range note); their effects describe the older "
             "neighbourhood and should be re-run around current values." if stale else ""))
    top = [r[1] for r in srows[:4]]
    pr, fr = _rank_of(F, "provider risk mean"), _rank_of(F, "farmer risk mean")
    wname, wpct, wrank, wdel = largest_wait_effect(F)
    E.set("Four readings follow.",
          f"On delivery outcomes the leading determinants are {', '.join(top[:-1])} and {top[-1]}. "
          f"Waiting time is ranked apart deliberately: {wname} moves it by {wpct:.0f} per cent "
          f"from a base of a few days, yet moves delivery by at most {wdel:.1f} per cent and ranks "
          f"{_ordinal(wrank)} on it — a ranking on any output would put it first on the "
          f"denominator alone. "
          f"Provider risk aversion ranks {_ordinal(pr) if pr else 'n/a'} and farmer risk "
          f"aversion {_ordinal(fr) if fr else 'n/a'}: the agent's risk attitude governs "
          f"delivered effort while the principal's mainly shapes the curvature of the "
          f"payment schedule, which is the asymmetry the contract theory predicts."
          + sensitivity_regime_txt(F))
    E.set("Fourth, and most consequential",
          "The principal epistemic limitation is that several leading parameters are "
          "reasoned priors rather than measurements — the provider effort cost and "
          "reservation utility, the logit scale and the routine benefits among them. The "
          "qualitative results below are robust to varying them, but adoption levels are "
          "not predictive until they are measured from service work orders, provider "
          "cost accounts and a choice experiment.")

    # ---- 3.1 capacity sweep --------------------------------------------------
    E.set("3.1 Resilience responds to adoption", "3.1 Capacity and the resilience return")
    E.set("To isolate the adoption–resilience relationship",
          "The v0.3 experiment that imposed adoption exogenously was not archived as code "
          "and has been replaced by the reproducible capacity sweep, which varies initial "
          "service coverage and leaves the adoption decision free. Three scenarios are "
          "shown at the calibrated small-season intensity of 0.45.")
    E.set("Table 6. Loss and mitigation", "Table 6. Mitigation, effective use and waiting "
          "by service coverage (default specification, 150 farmers, 12 seasons, 3 seeds).")
    cd = [r for r in F.capacity_default if abs(num(r["intensity"]) - 0.45) < 1e-9
          and r["scenario"] in ("baseline", "voucher", "voucher_plus_capacity")]
    cd.sort(key=lambda r: (num(r["coverage"]), r["scenario"]))
    E.fill_table(E.table_after(E.find("Table 6. Mitigation")),
                 ["Coverage", "Scenario", "Peak wait (d)", "Plains fulfilment",
                  "Effective use", "Mitigation"],
                 [[f"{num(r['coverage']):.2f}", LABELS[r["scenario"]], f"{num(r['peak_wait_days']):.2f}",
                   f"{num(r['fulfilment_plain']):.3f}", f"{num(r['effective_use_rate']):.3f}",
                   f"{num(r['mitigation_rate']):.4f}"] for r in cd])
    base_cd = [r for r in cd if r["scenario"] == "baseline"]
    E.set("Note: adoption imposed through the valuation function",
          "Note: coverage 1.18 is the model's reference value. Plains fulfilment at "
          "150 farmers is noise-dominated and is shown as a diagnostic.")
    if base_cd:
        w0, w1 = num(base_cd[0]["peak_wait_days"]), num(base_cd[-1]["peak_wait_days"])
        m0, m1 = num(base_cd[0]["mitigation_rate"]), num(base_cd[-1]["mitigation_rate"])
        E.set("Loss falls monotonically with adoption",
              f"Raising coverage from {num(base_cd[0]['coverage']):.2f} to "
              f"{num(base_cd[-1]['coverage']):.2f} shortens the baseline peak wait from "
              f"{w0:.1f} to {w1:.1f} days and changes mitigation from {m0:.4f} to {m1:.4f}. "
              f"Delay responds strongly to capacity; delivered protection much less, because "
              f"delay reaches adoption only through the access-cost term.")

    E.set("Capacity expansion therefore approximately doubles",
          f"In the paired Monte Carlo the voucher alone changes mitigation by {mc_pct(F, 'voucher')}, "
          f"and adding capacity expansion changes it by a further "
          f"{mc_pct(F, 'voucher_plus_capacity', other='voucher')}. The earlier statement that "
          f"capacity doubles the resilience return rested on a queue that bound every "
          f"season and on a capacity instrument that was uncosted and unbounded; neither "
          f"holds in the current model.")
    E.set("The mechanism is confirmed directly",
          "The congestion mechanism remains in the model — waiting time is convex in "
          "utilisation and congestion raises the provider's reservation utility, lowering "
          "contracted effort — but at the calibrated coverage the peak season rarely enters "
          "the steep part of the waiting-time curve, so congestion is a second-order "
          "constraint at production scale. It becomes first-order in the capacity-starved "
          "corner of Table 6 and in the extreme-condition tests.")

    # ---- 3.3 compound shocks -------------------------------------------------
    ex = {r["test"]: r for r in F.extreme}
    d3 = ex.get("Every season D3", {})
    res_d3 = next((r for k, r in F.resilience.items() if k.startswith("D3 compound")), None)
    res_d2 = next((r for k, r in F.resilience.items() if k.startswith("D2 flood")), None)
    txt = ("The compound heat–drought event with power and network interruption is the "
           "condition under which technology-based resilience claims are most vulnerable, "
           "because the equipment depends on the infrastructure the event disrupts. ")
    if d3:
        txt += (f"When the compound event occurs every season, mitigation is "
                f"{num(d3['mitigation']):.4f} while loss rises to {num(d3['loss']):.3f}. ")
    if res_d3 and res_d2:
        txt += (f"In the controlled single-shock design the compound event cuts income by "
                f"{drop_pct(res_d3)} against "
                f"{drop_pct(res_d2)} for flood, with causal mitigation of "
                f"{num(res_d3['causal_mitigation_rate']):.3f} against "
                f"{num(res_d2['causal_mitigation_rate']):.3f}. ")
    txt += "Technology-based resilience is weakest where the hazard is most severe."
    E.set("The compound heat–drought event", txt)

    # ---- 4 policy ------------------------------------------------------------
    def _epistemic_txt(F):
        e = F.mc_epistemic
        if not e:
            return ""
        n, sc = e["n_draws"], e["scenarios"]
        order = sorted(sc, key=lambda k: -sc[k]["mean"])
        allpos = [LABELS[k] for k in order if sc[k]["positive"] == n]
        best = ", ".join(f"{LABELS[k]} {v}" for k, v in sorted(e["best"].items(), key=lambda kv: -kv[1]))
        sub, ins = sc.get("subsidy"), sc.get("insurance")
        txt = (f" When twelve influential parameters are also drawn across their audit envelopes "
               f"({n} Latin-hypercube draws, {e['inner']} replicates each, intervals computed across draws), "
               f"{' , '.join(allpos) if len(allpos) < 2 else ', '.join(allpos[:-1]) + ' and ' + allpos[-1]} "
               f"raise mitigation in every draw, insurance lowers it in {n - ins['positive']} of {n}, and the "
               f"draws in which each package ranks first are: {best}.")
        if sub:
            txt += (f" The equipment subsidy gains {sub['mean']:+.4f} ± {sub['half']:.4f} on average but is "
                    f"positive in only {sub['positive']} of {n} draws; its effect rises with {sub['driver']} "
                    f"(r = {sub['driver_r']:+.2f} across draws), consistent with costly provider effort "
                    f"weakening service contracts and so favouring ownership.")
        return txt

    E.set("Policy scenarios were evaluated",
          f"Nine policy scenarios were evaluated in two designs. The policy results come from a "
          f"{mc_design(F)}, with adaptive replication and a second stage that also draws twelve "
          f"influential parameters. The headline experiment supplies fiscal cost, exit and peak "
          f"waits; it uses an {t7_note(F)}.")
    E.set("Table 7. Policy scenario ranking", "Table 7. Policy scenarios, ranked by Monte Carlo "
          f"mitigation gain over baseline. {scenario_table_note(F)}")
    h, r7 = scenario_table(F)
    E.fill_table(E.table_after(E.find("Table 7. Policy scenarios")), h, r7)
    prob = {r["scenario"]: num(r["probability_best"]) for r in F.mc_rank
            if r["metric"] == "mitigation_rate"}
    nrank = next((r["n_rankings"] for r in F.mc_rank if r["metric"] == "mitigation_rate"), "?")
    ptxt = ", ".join(f"{LABELS[k]} {v:.2f}" for k, v in sorted(prob.items(), key=lambda kv: -kv[1]) if v > 0)
    rk = F.ranking_summary()
    mcst = F.mc_meta.get("status", {})
    mit = sorted((r for r in F.mc_paired if r["metric"] == "mitigation_rate"),
                 key=lambda r: -num(r["mean_difference"]))
    ci_txt = "; ".join(
        f"{LABELS[r['scenario']]} {num(r['mean_difference']):+.4f} "
        f"[{num(r['ci_low']):+.4f}, {num(r['ci_high']):+.4f}]" for r in mit)
    zero = [LABELS[r["scenario"]] for r in mit
            if num(r["ci_low"]) <= 0 <= num(r["ci_high"])]
    mccfg = F.mc_meta.get("config", {})
    design = f"{mccfg.get('n_farmers')} farmers over {mccfg.get('seasons')} seasons"
    conv = (f"The paired Monte Carlo ({design}) converged at {mcst.get('stop_reps')} paired "
            f"replications, with every policy-versus-baseline interval inside its tolerance. "
            if mcst.get("converged") else
            f"The paired Monte Carlo ({design}) did not converge within {nrank} paired replications. ")
    E.set("The ordering is stable from a single replication",
          f"{conv}Mitigation differences from baseline with 95 per cent intervals: {ci_txt}."
          + (f" The intervals for {' and '.join(zero)} include zero." if zero else "")
          + f" The probability of ranking first on mitigation is: {ptxt}."
          + _epistemic_txt(F)
          + pooled_txt(F)
          + crosscheck_txt(F)
          + regime_txt(F)
          + capacity_robustness_txt(F)
          + " The grouping is robust; which leading package comes first, and every magnitude, is not.")
    ins, sub = s["insurance"], s["subsidy"]
    E.set("The combined voucher-and-capacity instrument",
          f"Four results are worth carrying. Packages containing a service voucher lead "
          f"the table. Precision insurance changes mitigation by {mc_pct(F, 'insurance')} and "
          f"effective use by {mc_pct(F, 'insurance', 'effective_use_rate')} at a fiscal cost of "
          f"{fiscal(F, 'insurance'):,.0f} CNY: once coverage enters the certainty equivalent it "
          f"truncates the downside of not adopting as well as of adopting, and so crowds out "
          f"protective technology. The equipment subsidy {mc_change(F, 'subsidy')} "
          f"but {mc_change(F, 'subsidy', 'effective_use_rate', 'effective use')}; it is the only scenario "
          f"with material exit ({exit_txt(F)}) and it lowers tenth-percentile income by "
          f"{-100*F.rep3_contrast('calibrated', 'subsidy', metric='income_p10')['rel']:.0f} per cent, because it "
          f"moves marginal farmers into ownership whose running costs they cannot sustain. The warning "
          f"package raises mitigation by {mc_pct(F, 'warning_response')} but lengthens the mean wait by "
          f"{mc_days(F, 'warning_response')}: reserved capacity buys lead time with routine service.")
    nm = next((r for r in F.validation if r["test"].startswith("no monitoring")), None)
    zb = next((r for r in F.validation if r["test"].startswith("zero budget")), None)
    nc = next((r for r in F.validation if r["test"].startswith("no capacity")), None)
    E.set("Structural tests confirm",
          "Structural tests confirm that the instruments act through their intended "
          "channels. "
          + (f"Setting the fiscal budget to zero rations the subsidy to a fiscal cost of {zb['observed']}. " if zb else "")
          + (f"Removing monitoring cuts delivered effort by {nm['observed']}, confirming that "
             f"verifiability makes the effort contract enforceable. " if nm else "")
          + (f"Removing service capacity gives {nc['observed']}." if nc else ""))

    # ---- 5 implications ------------------------------------------------------
    E.set("Risk attitude operates asymmetrically",
          f"Risk attitude operates asymmetrically across the contracting pair. The service "
          f"provider's risk aversion ranks {_ordinal(pr) if pr else 'n/a'} among the swept "
          f"parameters and the farmer's {_ordinal(fr) if fr else 'n/a'}. Research that "
          f"elicits only the adopter's risk preferences measures the less consequential "
          f"side of the relationship.")
    r = F.risk_loss_correlation()
    stress = F.stress_active_share()
    E.set("Endogenous risk attitude creates a simultaneity problem",
          f"Endogenous risk attitude creates a simultaneity problem for empirical work, but how "
          f"large it is depends on how often severe losses actually occur. The transient stress "
          f"term is elevated for {100*stress:.0f} per cent of farmer rows in the risk-design runs "
          f"and measured risk aversion correlates with realised loss at r = {r:+.2f}, against "
          f"r = +0.78 in version 0.2, whose shock set was more damaging. The mechanism is in the "
          f"model and the design implication is unchanged — post-disaster elicitation cannot be "
          f"treated as a treatment variable — but in this specification the bias is latent rather "
          f"than large, and that is a statement about the calibration, not about the world.")
    E.set("Demand-side subsidy without supply-side capacity",
          f"Demand-side support and supply-side capacity are not the lever pair earlier "
          f"versions suggested. At the calibrated coverage the voucher alone gains "
          f"{mc_pct(F, 'voucher')}; adding capacity changes mitigation by a further "
          f"{mc_pct(F, 'voucher_plus_capacity', other='voucher')} but the mean wait by "
          f"{mc_days(F, 'voucher_plus_capacity', 'voucher')}, so capacity mainly shortens delay. "
          f"Capacity matters where coverage is genuinely short — the hills and mountains and "
          f"the low-coverage corner of the sweep.")
    E.set("The binding constraint on provincial resilience",
          f"The binding constraint on provincial resilience is effective use, not adoption "
          f"counts. Baseline effective use is {F.mc_gain('voucher', 'effective_use_rate')['ref']:.3f} and "
          f"aggregate mitigation {F.mc_gain('voucher')['ref']:.4f} under the calibrated shock process; "
          f"the interviews describe the same gap "
          f"between systems installed and systems used.")
    drop, eu1, eu0 = verif_drop(F)
    E.set("Monitoring infrastructure is a precondition",
          f"Monitoring infrastructure is a precondition, not a complement. Without verifiable "
          f"effort delivered effort falls by {effort_drop_txt(F)} and effective use "
          f"{eu_drop_txt(F)}, which no level of subsidy recovers.")
    E.set("Cross-sectional estimation is underpowered",
          f"Cross-sectional estimation is underpowered for this class of question. The "
          f"orthogonal slope of adoption on risk aversion has a standard error of "
          f"{num(a['orth_se']):.3f}; population-level manipulation under common random numbers "
          f"is the appropriately powered design.")
    E.set("Declared but unimplemented mechanisms",
          "Declared but unimplemented mechanisms are a systematic risk in configuration-driven "
          "models. Five were found in this model — peer belief updating, the warning lead "
          "time, equipment failure, insurance terms in the adoption decision and the "
          "cooperative — and all are now implemented, with a test that fails if any "
          "configuration key has no reader and a sweep that reports any policy lever that "
          "moves nothing.")
    t2 = F.share_mode("T2")
    E.set("Three limits should be attached",
          f"Four limits attach to these results. First, adoption levels depend on reasoned "
          f"priors — routine benefits, provider effort cost and the logit scale — and are not "
          f"predictive until measured. Second, smart irrigation and fertigation is held by "
          f"{100*t2:.1f} per cent of farmers at the end of the headline run, so the model says "
          f"little about fertigation-targeted instruments. Third, the interview-derived "
          f"mechanisms are carried as analyst-selected profiles, not estimates. Fourth, "
          f"policy magnitudes are reported as groupings; the grouping is robust, the point "
          f"estimates are not.")
