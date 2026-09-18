"""Update Sichuan_SmartAgri_Data_and_Model_Audit_and_Data_Needs.docx in place."""
from __future__ import annotations

from collections import Counter

from .common import (sensitivity_regime_txt, SENS_HEADER, insert_status_section, largest_wait_effect,
                     sensitivity_rows, stale_ranges)
from .detailed_doc import replace_in
from .facts import num

IDENTIFIED_BY = {
    "capacity coverage": ("Work orders: completed area per unit per window; provider fleet counts", "6.3, 6.5"),
    "logit scale tau": ("Discrete choice experiment; revealed adoption with prices", "4.12"),
    "gamma provider": ("Provider cost accounting; job acceptance choices", "2.13, 4.8"),
    "provider risk mean": ("Risk-preference elicitation on providers", "2.10, 2.12"),
    "U_min provider": ("Minimum acceptable price by job type and distance", "4.8, 2.13"),
    "eta T3 flood": ("Linked work orders, exposure and yield outcomes", "5.5"),
    "T3 service price": ("Provider price lists and invoices", "4.9"),
    "eta T1 flood": ("Warning issuance timestamps linked to action and outcome", "5.6"),
    "social learning": ("Network name generators plus adoption panel", "4.9"),
    "verifiability T3": ("Telemetry completeness; disputes and re-work rates", "3.1"),
    "farmer risk mean": ("Risk-preference elicitation on farmers", "4.6, 2.10"),
    "T2 capex per mu": ("Installation invoices and subsidy records", "4.9"),
    "routine benefit T3": ("Farm labour budgets; service work orders", "4.9"),
    "routine benefit T2": ("Irrigation labour and input records", "4.9"),
    "shirk multiplier": ("Telemetry plus re-work and dispute records", "3.1"),
    "hazard learning rate": ("Repeated subjective-probability elicitation across a shock season", "4.13"),
    "non-power outage share": ("Outage records by cause during compound events", "5.5"),
    "learning decay": ("Training records with follow-up use", "4.9"),
    "stress decay": ("Risk elicitation repeated after a severe loss", "(3)"),
    "max mitigation": ("Not identifiable while it does not bind", "5.5"),
    "eta T2 drought": ("Linked irrigation telemetry, exposure and yield", "5.5"),
}
PROVIDER_SIDE = {"gamma provider", "provider risk mean", "U_min provider", "shirk multiplier",
                 "verifiability T3", "T3 service price"}


def update(E, F):
    grades = Counter(r["evidence_grade"] for r in F.parameters)
    n_par = len(F.parameters)
    a1 = F.config_coverage
    unread = sum(1 for r in a1 if r["read_by_code"].lower() != "true")
    a2 = F.hardcoded
    srows = sensitivity_rows(F)
    stale = stale_ranges(F)
    vc = F.validation_counts()
    im = F.interview_manifest
    inert = sum(1 for r in F.levers if r["inert"])
    integ_ok = sum(1 for r in F.integrity if r["ok"])

    replace_in(E, "Model audited:", "smartagri_sichuan v0.2.0, three-shock configuration",
               f"smartagri_sichuan v{F.version}, three-shock configuration (first audit v0.2.0)")
    replace_in(E, "Audit date:", "25 August 2026", f"25 August 2026; regenerated {F.today}")
    replace_in(E, "Checks run:", "source access",
               "source access; since v0.4: unread-configuration test, policy lever audit, "
               "integrity audit, interview pattern validation")
    E.set("All 84 model parameters exported for calibration are evidence grade C.",
          f"Of the {n_par} model parameters exported for calibration, {grades.get('A', 0)} are "
          f"grade A, {grades.get('B', 0)} grade B and {grades.get('C', 0)} grade C. The grade-B "
          f"values are the shock parameters estimated from reanalysis; the behavioural, contract "
          f"and technology parameters remain documented priors, with five stakeholder interviews "
          f"supporting mechanisms and a handful of values but identifying no distribution. The "
          f"model is an internally verified structure with a largely unvalidated parameterisation, "
          f"so results are conditional scenarios and comparative statics.")
    insert_status_section(
        E, E.find("Of the " + str(n_par) + " model parameters exported"), F,
        "In this audit the findings register now carries each finding's status at the current "
        "version, the sensitivity, stability and extreme-condition tables are regenerated, and "
        "Figure 1 (a chart of the version 0.2 sensitivity run) has been replaced by a table. "
        "The source-access probe (section 4.3) was not re-run: the rerun was done offline.")

    top = [r[1] for r in srows[:3]]
    E.fill_table(E.table_with_header("ID", "Finding", "Severity"),
                 ["ID", "Finding", "Severity", f"Status at v{F.version}"], [
        ["M1", "Service capacity floored at one whole unit, disabling the queue feedback", "Critical", "Fixed in v0.2"],
        ["M2", "Audit harness applied overrides after construction, reporting false zero sensitivity", "High",
         "Fixed; cached parameters now refreshed centrally"],
        ["M3", "Adoption insensitive to economic fundamentals", "High",
         f"Resolved for the behavioural test: V6 (adoption ordered by true efficacy) passes; the logit scale is now {F.p('behaviour', 'softmax_temperature'):g}"],
        ["M4", "Most influential parameters lack an empirical basis", "High",
         f"Open. Leading parameters now: {', '.join(top)}. Capacity coverage rests on an external machine count"],
        ["M5", "Warning lead-time lever never reached the shock generator", "Medium", "Fixed in v0.4.9, with a false-alarm cost"],
        ["M6", "Peer belief updating and device failure not implemented", "Medium", "Fixed: both implemented"],
        ["M7", "Substantive configuration keys never read", "Medium",
         "Fixed: a regression test fails on any unread substantive key; documentation keys are allow-listed"],
        ["M8", "Scenario ranking unstable at low replication", "Medium",
         "Mitigated: paired Monte Carlo with adaptive replication; groupings reported, not ranks"],
        ["M9", "Numeric literals in behavioural code", "Low", f"Open: {len(a2)} literals flagged by the scan (includes defaults and tolerances)"],
        ["M10", "Sensitivity sweep ranges predating the interview recalibration", "Medium",
         ("Open: " + ", ".join(x[1] for x in stale)) if stale else
         f"Fixed in the v{F.version} rerun: capacity coverage (base 0.55 → 1.18) and T3 routine "
         "benefit (22 → 52) re-centred; every sweep now brackets the value in use"],
        ["M11", "Extreme-condition test 'no capacity' pooled service and own-equipment effort", "Medium",
         "Fixed in the v" + F.version + " rerun: the technical suite had not been rerun since August; once "
         "operating entities could own T3, one owner at effort 0.25 held the pooled mean at 0.246 while "
         "every service user delivered zero. The test now scores service-mode effort"],
        ["D1", "Calibration parameters mostly grade C", "Critical",
         f"Partly addressed: {grades.get('B', 0)} grade B from reanalysis; {grades.get('C', 0)} still C"],
        ["D2", "Official data sources unreachable from the audit machine", "Medium", "Not re-probed in the offline rerun"],
        ["D3", "No linkable farmer-policy-use-loss-recovery record chain", "Critical", "Open — the central data requirement"],
    ])

    E.set("Of 273 declared configuration keys",
          f"The configuration scan now lists {len(a1)} declared keys, of which {unread} are not "
          f"matched by a reader in the source. Those remaining are documentation, provenance or "
          f"metadata fields; the regression test tests/test_no_unread_configuration.py allow-lists "
          f"them explicitly and fails if any substantive key loses its reader. The three groups "
          f"found in version 0.2 have all been resolved:")
    grp = E.table_with_header("Group", "Examples", "Consequence")
    E.fill_table(grp, ["Group", "Examples", "Status"], [
        ["Declared mechanisms that did not exist", "learning_rate_peer, lead_time_gain_days, failure_rate_annual, repair_delay_days_prior",
         "All implemented and read"],
        ["Instrument levers with no effect", "eligibility_min_area_mu, decay_rate_annual, mountain_allocation_share, false_alarm_penalty",
         f"Read; the lever audit sweeps {len(F.levers)} levers and reports {inert} inert (legacy levers kept for reference)"],
        ["Superseded or dormant", "dt_years, provider covariates, input_price_shock",
         "dt_years deleted; unimplemented covariates moved under covariates_not_implemented; input_price_shock marked dormant"],
    ])
    E.set("Two of these change how results should be read",
          "Both scenario-invalidating gaps are closed")
    E.set("The warning lead-time lever of instrument P5 never reaches",
          "The warning lead-time lever of instrument P5 now reaches the shock generator and is "
          "charged a false-alarm cost, and device failure with slow peak-season repair and a share "
          "never repaired is simulated. The warning scenario is therefore a fair test of its "
          "instrument. The training scenario is training with skills follow-up; no maintenance "
          "guarantee is modelled.")
    E.set("135 numeric literals sit in behavioural code",
          f"The literal scan flags {len(a2)} numeric literals in source. Many are dataclass "
          f"defaults overwritten from configuration, loop bounds or tolerances. Behavioural "
          f"constants that matter — access-cost and learning-cost scalers, subsidy salience, "
          f"cooperative effects, coupling strengths, equipment-failure shares — have been moved "
          f"into configuration. The insurance premium rate (6 per cent of gross output) remains "
          f"hard-coded and should be moved into policies.yaml.")

    E.set("Fifteen parameters spanning",
          f"{len(srows)} parameters spanning the technology, contract, behavioural, risk, loss and "
          f"SD modules were varied one at a time, with {F.sensitivity_seeds} paired seeds per point and a common shock "
          f"sequence. The reported statistic is the maximum absolute percentage change in any of "
          f"six outputs.")
    fig = E.find("Figure 1. Parameter influence")
    E.remove_drawings_before(fig)
    E.set(fig, "Table 1a. Parameter influence at version " + F.version + " (replaces Figure 1), "
               "ranked on delivery outcomes — adoption, effort, effective use and mitigation — "
               "with the effect on mean waiting time shown separately.")
    E.insert_table_after(fig, SENS_HEADER, srows)
    E.set("The two most influential parameters are the two least defensible",
          "The most influential parameters remain the least measured")
    wname, wpct, wrank, wdel = largest_wait_effect(F)
    E.set("Service capacity coverage (164.5 per cent)",
          f"On delivery outcomes the three most influential parameters are {srows[0][1]} "
          f"({srows[0][3]} per cent on {srows[0][4]}), {srows[1][1]} ({srows[1][3]}) and "
          f"{srows[2][1]} ({srows[2][3]}). None is measured. The ranking deliberately excludes "
          f"waiting time: its base is a few days, so {wname} moves it by {wpct:.1f} per cent while "
          f"moving delivery by at most {wdel:.1f} per cent (rank {wrank}). Ranked on the largest "
          f"change in any output, as earlier versions of this audit did, that denominator effect "
          f"alone would put {wname} first."
          + sensitivity_regime_txt(F)
          + (f" {len(stale)} sweep ranges were set before the interview recalibration and do not "
             f"bracket the current value ({', '.join(x[1] for x in stale)})." if stale else ""))

    zeros = [r for r in F.sensitivity_delivery if r["any_output"] < 1.0]
    E.fill_table(E.table_with_header("Parameter", "Effect", "Why"),
                 ["Parameter", "Largest effect on any output", "Reading"],
                 [[r["parameter"], f"{r['any_output']:.1f}%", "Moves no output by more than one per cent across "
                   "its sweep range; treat as decorative in this regime and check whether it binds elsewhere"]
                  for r in zeros]
                 or [["—", "—", "No parameter is below one per cent in the current sweep"]])
    E.set("3.2  The two genuine zeros", f"3.2  Parameters with negligible effect ({len(zeros)})")

    st = F.stability
    E.fill_table(E.table_with_header("Replicates", "Ranking by mitigation"),
                 ["Replicates", "Ranking by mitigation", "CV of leading scenario"],
                 [[r["n_reps"], r["ranking_by_mitigation"],
                   "—" if not r["cv_pct"] else f"{num(r['cv_pct']):.1f}%"] for r in st])
    rankings = {r["ranking_by_mitigation"] for r in st}
    E.set("Table 2. The ranking inverts",
          (f"Table 2. The same ordering holds at every count from 1 to {st[-1]['n_reps']} replicates."
           if len(rankings) == 1 else
           f"Table 2. {len(rankings)} different orderings appear between 1 and {st[-1]['n_reps']} replicates."))
    n_prov5 = sum(1 for r in srows[:5] if r[1] in PROVIDER_SIDE)
    E.set("Behavioural, provider side.",
          f"Behavioural, provider side. Risk-preference elicitation and cost accounting on the "
          f"PROVIDER side of the market, which {n_prov5} of the top five parameters depend on and "
          f"which almost no agricultural technology study collects.")
    E.set("At eight replicates the coefficient of variation",
          f"At {st[-1]['n_reps']} replicates the coefficient of variation on the leading scenario is "
          f"{num(st[-1]['cv_pct']):.1f} per cent, so differences of less than roughly twice that "
          f"between scenarios should not be treated as resolved.")

    v5 = [r for r in F.validation if r["level"] in ("V5", "V6")]
    E.fill_table(E.table_with_header("Test", "Expected", "Observed"),
                 ["Test", "Expected", "Observed", "Verdict"],
                 [[r["test"], r["expected"], r["observed"], r["verdict"]] for r in v5])
    E.set("3.5  M3 — diagnosis of the two failures", "3.5  M3 — how the two failures were resolved")
    E.set("Both failures point at the same mechanism",
          "The version 0.2 failures (zero efficacy barely moved adoption; free technology barely "
          "raised it) had two causes. Adoption responded to beliefs that only update after "
          "observed shocks, so a five-season test could not see the response; and the logit scale "
          "was large relative to the value differences between alternatives.")
    E.set("P(m) ∝ exp",
          f"The logit scale is now τ = {F.p('behaviour', 'softmax_temperature'):g} of gross output, "
          f"and the behavioural test runs 24 seasons with a shock every season.")
    v6 = next((r for r in F.validation if r["level"] == "V6"), None)
    E.set("The certainty-equivalent differences between adopting",
          "With a routine benefit added, zero shock efficacy should reduce mitigation to zero but "
          "not collapse adoption, because a drone that saves labour is worth hiring in a calm "
          "season. "
          + (f"Steady-state adoption is now ordered by true efficacy ({v6['observed']})." if v6 else ""))
    E.set("τ is not a free modelling choice",
          "τ is still not a free modelling choice. In a random-utility model it is the scale of "
          "unobserved heterogeneity and is identified only jointly with the utility coefficients, "
          "from choice data; it remains set by judgement, which is why the discrete choice "
          "experiment stays at the top of the behavioural priorities.")

    cats = Counter()
    for r in F.parameters:
        cats[(r["category"], r["evidence_grade"])] += 1
    cat_names = sorted({c for c, _ in cats})
    E.fill_table(E.table_with_header("Category", "Parameters"),
                 ["Category", "Parameters", "Grade A", "Grade B", "Grade C", "Flagged for verification"],
                 [[c, str(sum(v for (cc, _), v in cats.items() if cc == c)), str(cats[(c, 'A')]),
                   str(cats[(c, 'B')]), str(cats[(c, 'C')]),
                   str(sum(1 for r in F.parameters if r['category'] == c and r['verify'].lower() == 'true'))]
                  for c in cat_names] +
                 [["TOTAL", str(n_par), str(grades.get("A", 0)), str(grades.get("B", 0)), str(grades.get("C", 0)),
                   str(sum(1 for r in F.parameters if r['verify'].lower() == 'true'))]])

    ident = []
    for r in srows[:12]:
        idb, eq = IDENTIFIED_BY.get(r[1], ("See section 5", "—"))
        ident.append([r[0], r[1], f"{r[3]}%", idb, eq])
    E.fill_table(E.table_with_header("Rank", "Parameter", "Effect"),
                 ["Rank", "Parameter", "Effect on delivery", "Identified by", "Equation"], ident)
    n_prov = sum(1 for r in srows[:5] if r[1] in PROVIDER_SIDE)
    E.set("Three of the top five parameters",
          f"{n_prov} of the top five parameters are PROVIDER-side quantities. A conventional "
          f"agricultural technology study surveys farmers and treats the service market as a black "
          f"box; this model says much of the uncertainty lives in the service market. A provider "
          f"survey is comparatively cheap: perhaps 60 to 120 organisations in a six-county study "
          f"area, against 800 to 1,200 farmers.")

    anchor = E.find(f"{n_prov} of the top five parameters")
    E.insert_many(anchor, [
        ("4.5  What the September 2026 interviews added", "Heading 2"),
        (f"Five stakeholder interviews (Dayi county, the Jishiyu platform, Neijiang, Yongfeng park "
         f"and a Mingshan tea garden) were coded into a hashed evidence ledger. They set the T1 "
         f"platform fee, revise the T3 labour saving, supply the machine count behind capacity "
         f"coverage and the operating-entity scale, and provide ten validation patterns that the "
         f"model meets at {im['n_pass']} pass, {im['n_fail']} fail and {im['n_indeterminate']} "
         f"indeterminate across three profiles. They do not identify risk distributions, "
         f"efficacies or provider costs, so they sharpen the data programme below rather than "
         f"replace it: platform invoices and settlement records, platform opt-in records, provider "
         f"registrations by county and telemetry uptime join the operational priorities. The "
         f"method is set out in the Interview Calibration and Validation Guide.", None),
    ])

    E.set("Close the two gaps that invalidate scenarios.",
          "Close the two gaps that invalidated scenarios.  Done: the P5 lead-time lever and device "
          "failure and repair are implemented (M5, M6).")
    E.set("Resolve the 70 unread configuration keys.",
          "Resolve unread configuration keys.  Done and enforced by a regression test (M7).")
    E.set("Promote behavioural constants out of code.",
          "Promote behavioural constants out of code.  Largely done; the insurance premium rate "
          "remains hard-coded (M9).")
    E.set("Make the resolution floor explicit in outputs.",
          "Make the resolution floor explicit in outputs.  Done through the paired Monte Carlo "
          "design and the capacity-grid ranking sweep (M8).")
    E.set("Extend the extreme-condition suite.",
          f"Extend the extreme-condition suite.  Done: infinite and zero capacity, no monitoring and "
          f"zero budget are automated, and the integrity audit adds reproducibility, accounting, "
          f"scale and monotonicity checks ({integ_ok} of {len(F.integrity)} pass). Next: re-centre "
          f"the {len(stale)} stale sensitivity ranges on current values (M10).")

    E.set("python -m smartagri.audit --all --n-farmers",
          "python -m smartagri.audit --all --n-farmers 150 --seasons 6 --reps 20\n"
          "python -m smartagri.integrity_audit\n"
          "python -m smartagri.lever_audit\n\n"
          f"outputs/audit/a1_config_coverage.csv     {len(a1)} keys, read/unread flag\n"
          f"outputs/audit/a2_hardcoded.csv           {len(a2)} literals with context\n"
          "outputs/audit/a3_sensitivity_raw.csv     per-parameter, per-output\n"
          f"outputs/audit/a3_sensitivity_summary.csv {len(srows)} parameters, ranked\n"
          "outputs/audit/a4_stability.csv           ranking vs replicate count\n"
          f"outputs/audit/a5_extreme.csv             {len(F.extreme)} limit cases\n"
          f"outputs/audit/integrity_audit.json       {len(F.integrity)} integrity checks\n"
          f"outputs/audit/lever_audit.json           {len(F.levers)} policy levers\n"
          f"outputs/evidence/parameters.csv          {n_par} parameters, evidence grade\n"
          f"outputs/evidence/data_gaps.csv           {len(F.data_gaps)} gaps, ranked 1-3")
