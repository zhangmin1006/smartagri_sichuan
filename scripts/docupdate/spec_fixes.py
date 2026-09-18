"""Round-11 fixes to the Specification: legacy v0.2 text the first pass missed."""
from __future__ import annotations

from .detailed_doc import replace_in, set_row

SEQUENCE = [
    ("1.  SD → ABM", "1.  SD → ABM  —  Read budget, capacity, reliability, institutional trust and the capable-farmer share from the SD layer."),
    ("4.  Matching", "4.  Failures and shocks  —  Farm-held equipment failures are drawn, then correlated shocks realise; technology availability may collapse. Drawing the event before dispatch lets P5's reserved capacity respond to a warning."),
    ("5.  Contracting", "5.  Matching  —  Service demand is aggregated, requests are assigned to provider markets, and capacity is allocated by priority."),
    ("6.  Shocks", "6.  Contracting  —  For each matched pair, solve Guo–Parlar–Zhang for e*, contract form and b(e*) (RQ1b)."),
]

INSTRUMENT_VARS = {
    "P2": "value per mu, max mu per farm (validity days declared but inert)",
    "P3": "coverage added per year, mountain allocation share (legacy centre counts inert)",
    "P4": "share of farmers per year, follow-up support, skill gain, decay (legacy slot count inert)",
}

MODULE_MAP = """smartagri_sichuan/
├── config/                        human-readable scope and parameters
│   ├── disruptions.yaml               shock set, ERA5-calibrated hazards
│   ├── technologies.yaml              bundles, efficacies, failure rates
│   ├── policies.yaml                  documents, 7 instruments, unit costs
│   ├── model_params.yaml              population, risk, SD stocks, coupling
│   └── interview_profiles.yaml        low / central / high sensitivity profiles
├── src/smartagri/                 the model
│   ├── contract.py                    Guo-Parlar-Zhang solver (validated)
│   ├── agents.py / model.py / sd.py   agents, season loop, SD stocks
│   ├── shocks.py / calibrate_shocks.py  copula shock generator, ERA5 calibration
│   ├── experiments.py / risk_analysis.py  RQ1-RQ3 analyses, risk designs
│   ├── monte_carlo.py / capacity_sensitivity.py  paired Monte Carlo, ranking sweep
│   └── validate.py / audit.py / integrity_audit.py / lever_audit.py  V&V
├── src/evidence/                  evidence and interview programme
│   ├── collect.py / harvesters.py     evidence inventory, literature harvest
│   ├── interview_calibration.py       coded ledger, profiles, paired runs
│   └── interview_validation.py        pattern-oriented validation targets
├── scripts/                       Word deliverable generators
├── tests/                         111 regression tests
└── outputs/                       generated evidence and results"""


def update(E, F):
    for prefix, text in SEQUENCE:
        E.set(prefix, text)
    E.set("Since version 0.4.9 equipment failures are drawn",
          "Since version 0.5.0 a further step follows the SD update: every farmer's trust is pulled "
          "toward the institutional-trust stock, and technology holders gain literacy in proportion "
          "to the capable-farmer stock.")
    replace_in(E, "C(t+Δt) = max( 1,", "max( 1,", "max( 10⁻³,")
    E.set("with ϱ = demand / (capacity",
          "with ϱ = demand / (capacity · (1 − reserved share)). This convexity is the most "
          "policy-relevant non-linearity in the model: a demand-side voucher issued where capacity is "
          "short can lengthen waits for everyone. At the calibrated coverage of "
          f"{F.p('sd', 'stocks', 'service_capacity', 'initial_capacity_coverage'):g} the peak season "
          "rarely reaches the steep part of the curve, so the effect is concentrated in capacity-short "
          "regions and in the low-coverage corner of the sensitivity sweep.")
    E.set("The ABM runs on a seasonal step and the SD layer",
          "The ABM runs on a seasonal step and the SD layer on the same step with Δt = 0.5 years, so "
          "the two advance in lockstep and no interpolation is required. Within a season the ABM reads "
          "the SD state before any agent acts and the SD layer advances only after every agent outcome "
          "is resolved. Policy flows specified annually — P3's coverage points added per year, P4's "
          "share of farmers trained per year — are divided by the number of seasons per year and "
          "expressed relative to the simulated population.")
    tbl = E.table_with_header("ID", "Instrument", "Decision variables", "Acts on")
    for pid, text in INSTRUMENT_VARS.items():
        set_row(E, tbl, pid, [None, text])
    E.set("smartagri_sichuan/", MODULE_MAP)
    E.fill_table(E.table_with_header("File", "Content"), ["File", "Content"], [
        ["experiments/rq1_*.csv, rq2_resilience.csv", "Adoption by risk quartile, contract map, verifiability regimes, resilience designs"],
        ["experiments/rq3_scenarios.csv, rq3_pareto.csv", "Policy comparison and non-dominated set"],
        ["validation/validation_results.csv", "Technical suite V1-V7"],
        ["audit/a1-a5, integrity_audit.json, lever_audit.json", "Configuration coverage, literals, sensitivity, stability, extremes, integrity, levers"],
        ["capacity_sensitivity/interview_central/", "Policy ranking robustness across coverage and slack intensity"],
        ["monte_carlo/stochastic_*.csv, epistemic_*.csv", "Paired Monte Carlo and parameter-envelope analysis"],
        ["interview_calibration/, interview_validation/", "Evidence ledger, profiles, paired differences, pattern scorecard"],
        ["calibration/shock_parameters.csv", "ERA5-calibrated hazard parameters"],
        ["evidence/parameters.csv, data_gaps.csv", "Parameter provenance and ranked data gaps"],
    ])
    E.set("Table 25.", "Table 25. Generated outputs, all under outputs/.")
    E.fill_table(E.table_with_header("Stage", "Work", "Gate"), ["Stage", "Work", "Gate"], [
        ["Done", "Contract core, ABM, coupled SD, costed policy scenarios, ERA5 shock calibration, five coded interviews, technical and pattern validation, integrity and lever audits",
         "Contract core reproduces published tables; 25/25 technical tests; interview patterns scored"],
        ["Next", "Practitioner review of rules; provider survey and discrete choice experiment; global (not one-at-a-time) sensitivity analysis",
         "Agents, rules and feedbacks confirmed by practitioners"],
        ["Then", "Farmer panel and log acquisition; estimate adoption, exit and effective-use rules; calibrate queue parameters from work orders",
         "Micro validation passes on a held-out sample"],
        ["Then", "Multi-objective optimisation over the instrument space",
         "Stable Pareto fronts under converged Monte Carlo replication"],
        ["Later", "Decision-support prototype with Observed / Estimated / Simulated labelling",
         "External validation on a county or shock year held out of calibration"],
    ])
    par = E.find("The evidence collection program probed seven official sources.")
    E.set(par, "Version 0.2 probe, not re-run since: " + par.text)
