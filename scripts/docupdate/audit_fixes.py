"""Round-11 fixes to the Audit document.

The data programme in sections 5-9 cites parameters by their v0.2 rank
("resolves the single most influential parameter", "ranked 4th"). Those
ranks are now computed from the current delivery-outcome ranking.
"""
from __future__ import annotations

from collections import Counter

from .detailed_doc import set_row
from .ranks import ordinal, rank, rank_list, ranked

W0_PARAMS = ["capacity coverage", "T3 service price", "T2 capex per mu"]
W1_PARAMS = ["logit scale tau", "gamma provider", "provider risk mean", "U_min provider",
             "social learning", "farmer risk mean", "shirk multiplier", "verifiability T3"]
PROVIDER_SURVEY = ["gamma provider", "provider risk mean", "U_min provider"]
# what would measure each parameter that can reach the top of the ranking
WHO = {
    "gamma provider": "is a provider-side effort cost that a short provider survey would measure",
    "provider risk mean": "is provider risk aversion, which the same provider survey would elicit",
    "U_min provider": "is the provider's reservation utility, also a provider-survey quantity",
    "routine benefit T3": "is a labour-saving value resting on one interview statement and a wage prior that farm labour budgets would settle",
    "eta T3 flood": "is the flood efficacy of machinery services, which requires same-season exposure, use and yield records for the same farmers",
    "shirk multiplier": "is the effort delivered when effort cannot be verified, which telemetry against work orders would identify",
    "verifiability T3": "is how much of T3 effort is observable, which device telemetry would identify",
    "capacity coverage": "rests on a machine count and would be settled by service work orders",
    "logit scale tau": "is the choice-model scale, which only a discrete choice experiment recovers",
}


def _table_with_identifies(E, prefix):
    for t in E.doc.tables:
        for row in t.rows[1:3]:
            if row.cells[0].text.strip() == "Identifies" and row.cells[1].text.strip().startswith(prefix):
                return t
    raise KeyError(prefix)


def update(E, F):
    par = E.find("Two sensitivity parameters were being written to the configuration AFTER")
    E.set(par, par.text.replace("to be the MOST influential parameter in the entire model",
                                "to be the most influential parameter in the version 0.2 model"))
    n = len(F.sensitivity_delivery)
    top3 = [r["parameter"] for r in F.sensitivity_delivery[:3]]
    top5 = [r["parameter"] for r in F.sensitivity_delivery[:5]]
    grades = Counter(r["evidence_grade"] for r in F.parameters)
    vc = F.validation_counts()

    E.set(f"{n} parameters spanning",
          f"{n} parameters spanning the technology, contract, behavioural, risk, loss and SD modules were "
          f"varied one at a time, with {F.sensitivity_seeds} paired seeds per point and a common shock sequence. Effects are "
          f"recorded on six outputs; parameters are ranked on the largest change in adoption, effort, "
          f"effective use or mitigation, with waiting time reported separately.")
    E.set("It does NOT mean the model is worthless.",
          f"It does NOT mean the model is worthless. The structure is internally validated: the contract "
          f"core reproduces the published results of the source paper to three decimals, all "
          f"{sum(vc.values())} technical validation tests pass including every extreme condition, and the "
          f"feedback structure is explicit and auditable. What it means is that most NUMBERS the model "
          f"produces are conditional on judgement, so it can support comparative statements about "
          f"mechanisms and policy groupings, and cannot support magnitude claims, cost-benefit figures or "
          f"forecasts.")
    E.set("Value of information is the product",
          f"Value of information is the product of how much a parameter moves the results and how "
          f"uncertain it currently is. Apart from the {grades.get('B', 0)} reanalysis-based shock "
          f"parameters, every parameter is grade C, so the second term is nearly constant and priority "
          f"reduces largely to influence, adjusted for cost of acquisition:")

    set_row(E, _table_with_identifies(E, "c₁ distribution"), "Why providers",
            [f"Provider risk aversion is {ranked(F, 'provider risk mean')} and is almost never collected in "
             "this literature. Without it, the overlap of the two distributions — which sets contract form "
             "through Proposition 1 — remains a guess"])
    E.set("This is the instrument that addresses finding M3",
          f"This is the instrument that addresses finding M3. It identifies the logit scale "
          f"({ranked(F, 'logit scale tau')}) jointly with the attribute weights, which is the only way "
          f"either can be recovered.")
    set_row(E, _table_with_identifies(E, "γ effort disutility"), "Identifies",
            [f"γ effort disutility (eq. 2.13, {ordinal(rank(F, 'gamma provider'))}); Uₘᵢₙ reservation "
             f"utility and its response to demand pressure (eq. 4.8, {ordinal(rank(F, 'U_min provider'))})"])
    set_row(E, _table_with_identifies(E, "Social learning weight"), "Identifies",
            [f"Social learning weight ({ordinal(rank(F, 'social learning'))}) and the network structure "
             "assumed in the model (k = 6, 85 per cent within-county)"])

    ops = E.table_with_header("Dataset", "Fields required")
    set_row(E, ops, "Service work orders",
            [None, f"Capacity coverage ({ordinal(rank(F, 'capacity coverage'))} on delivery, largest effect on "
                   "waiting time), the waiting-time function (6.4), queue priority rules, and whether adopters "
                   "were actually reached"])
    set_row(E, ops, "Device and machinery telemetry",
            [None, "Availability ρ, verifiability ν, and the failure, repair-lag and abandonment shares now "
                   "implemented from interview evidence but still analyst-selected"])
    set_row(E, ops, "Provider price lists", [None, f"T3 service price ({ordinal(rank(F, 'T3 service price'))})"])
    E.set("It requires no fieldwork, no respondent burden",
          "It requires no fieldwork, no respondent burden and no sampling design — only a data-sharing "
          "agreement with two or three service organisations. It pins down the capacity and queue "
          "parameters that govern waiting time, and it is the only source that can distinguish 'the "
          "technology did not work' from 'the service never arrived' — a distinction the results in "
          "Section 3 show can change the apparent effect of an entire technology.")

    naive = {k.split(" ")[0]: v for k, v in F.resilience.items()
             if k.split(" ")[0] in ("D1", "D2", "D3") and " then " not in k and "twice" not in k}
    from .common import naive_verdict
    parts = []
    for h in ("D1", "D2", "D3"):
        r = naive.get(h)
        if r is None:
            continue
        parts.append(f"{h} {naive_verdict(r)}")
    E.set("Technology efficacy η. Requires the same farmer",
          "Technology efficacy η. Requires the same farmer's exposure, use record and yield in the same "
          "season. In the model, cross-sectional adopter comparisons misstate it by a shock-dependent "
          f"factor ({'; '.join(parts)}).")

    waves = E.table_with_header("Wave", "Timing")
    set_row(E, waves, "W0", [None, None, None, f"Ranked {rank_list(F, W0_PARAMS)}; shock frequency and severity"])
    set_row(E, waves, "W1", [None, None, None, f"Ranked {rank_list(F, W1_PARAMS)}; Proposition 1 test"])
    set_row(E, E.table_with_header("Risk", "Consequence if unmanaged"), "Service organisations decline",
            ["The capacity and queue parameters stay uncalibrated and the waiting-time results remain illustrative"])

    stale = [r for r in F.sensitivity_delivery]  # ranges are checked in common.stale_ranges
    from .common import stale_ranges
    n_stale = len(stale_ranges(F))
    integ_ok = sum(1 for r in F.integrity if r["ok"])
    E.set("Extend the extreme-condition suite.",
          f"Extend the extreme-condition suite.  Done: infinite and zero capacity, no monitoring and zero "
          f"budget are automated, and the integrity audit adds reproducibility, accounting, scale and "
          f"monotonicity checks ({integ_ok} of {len(F.integrity)} pass). "
          + (f"Next: re-centre the {n_stale} stale sensitivity ranges (M10)." if n_stale else
             "Every sensitivity range now brackets the value in use (M10). Next: a global sensitivity "
             "analysis, since one-at-a-time sweeps miss interactions."))
    E.set("Open data conversations this quarter.",
          "Open data conversations this quarter.  Two or three service organisations, work orders with "
          "timestamps. Settles the capacity and queue parameters behind every waiting-time result and "
          "requires no fieldwork.")
    covered = [p for p in top5 if p in PROVIDER_SURVEY + ["logit scale tau", "shirk multiplier"]]
    E.set("Design W1 around the two behavioural instruments.",
          f"Design W1 around the two behavioural instruments.  Protect the discrete choice experiment and "
          f"the provider survey in the budget. The provider survey alone addresses "
          f"{sum(1 for p in top5 if p in PROVIDER_SURVEY)} of the top five parameters on delivery outcomes "
          f"({', '.join(p for p in top5 if p in PROVIDER_SURVEY)}), and it is the cheapest high-value "
          f"item in the programme.")
    E.set("Two of the three most influential quantities",
          f"On delivery outcomes the three most influential quantities are {top3[0]}, {top3[1]} and "
          f"{top3[2]}. " + " ".join(f"{p[0].upper() + p[1:]} {WHO.get(p, 'is a reasoned prior')}." for p in top3)
          + f" None is exotic. A programme that delivers a "
          f"provider survey, a discrete choice experiment and service work orders would move the model "
          f"from illustrative to calibratable at a cost that is modest relative to the decisions it is "
          f"meant to inform.")
