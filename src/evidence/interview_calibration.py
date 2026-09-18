"""Reproducible interview coding, configuration profiles and paired checks.

Run from src: python -m evidence.interview_calibration --reps 10
The outputs are a conditional sensitivity analysis, not a fitted posterior.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
from pathlib import Path
import re
import time
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import yaml

from smartagri.model import CONFIG_DIR, SmartAgriModel, load_configs

ROOT = CONFIG_DIR.parent
OUT = ROOT / "outputs" / "interview_calibration"
FILES = {"params": "model_params.yaml", "tech": "technologies.yaml",
         "disrupt": "disruptions.yaml", "policy": "policies.yaml"}
METRICS = ["adopt_T1", "adopt_T2", "adopt_T3", "effective_use_rate",
           "mean_wait_days", "mean_income", "mean_loss_fraction", "mitigation_rate"]

# One coded claim per row; summaries and their transcripts are NOT independent
# observations. Paragraph locators refer to all w:p nodes, including blanks.
CLAIMS = [
 ("I1", [18, 19, 63], "cost_and_skills", "qualitative", "Liquidity and skills constrain adoption", "Existing cost/learning channels supported; no risk coefficient fitted"),
 ("I1", [13, 14, 61, 62], "coverage_not_use", "context", "167 farms; 2307 base stations; 42000 training attendances", "Do not fit adoption or capable share; denominators differ"),
 ("I1", [29, 75], "conflicting_area", "conflict", "Eel site area: summary 10 mu, transcript 110 mu", "Exclude both; aquaculture is also outside crop model"),
 ("I2", [130, 131, 133, 152], "platform_tariff", "reported_numeric_proxy", "Operator: 7 CNY/mu/year; mapping 1-3 CNY/mu/year; inclusion ambiguous", "T1 annual fee proxy 7; no extra mapping charge; no invoice verification"),
 ("I2", [16, 105, 128, 129, 130], "platform_benefit", "reported_aggregate", "100-150 CNY/mu/year across platform services", "Do not assign to T1 efficacy or sum onto T1/T2/T3 benefits"),
 ("I2", [24, 145, 171], "settlement", "qualitative", "Offline trade credit versus immediate online settlement", "Add sensitivity-only liquidity-related willingness-to-pay penalty"),
 ("I2", [19, 41, 63, 66], "capacity_and_scope", "qualitative_and_context", "94% mechanisation; peak local machinery shortage; >95% grain/oil service", "Keep crop scope and queue; do not treat mechanisation as digital adoption"),
 ("I2", [193, 194, 195, 196, 197, 198, 199, 200], "large_operator", "selected_case", "7500+ mu operator also supplies agricultural services", "Do not overwrite smallholder area distribution with selected case"),
 ("I3", [13], "informatization", "reported_aggregate", "29.7% overall; 37.1% scaled operators", "Not a T1/T2/T3 verified-use rate; no adoption target"),
 ("I3", [18, 19, 20, 48], "regional_fit", "qualitative", "Fragmented hills; unstable infrastructure; display projects; little crop AI", "Regional reliability envelope; retain unestimated terrain-fit and efficacy priors"),
 ("I3", [32], "target_not_outcome", "target", "Pilot aims at 20% yield improvement", "Exclude as observed yield effect"),
 ("I4", [17, 19, 20, 24, 28], "demonstration_selection", "selected_case", "98% mechanisation; 100% drone coverage; water/fertiliser >30% savings", "Do not extrapolate selected demonstration to provincial crop loss efficacy"),
 ("I4", [23, 26, 30], "rotation_and_operations", "qualitative", "Rotation mismatch; data reluctance; delayed repairs", "Crop rotation and data consent remain unmodelled; delayed repairs corroborate the equipment repair-delay channel"),
 ("I5", [12, 13, 14, 18, 19], "mountain_scope", "selected_case", "2000 mu tea demo; solar sensors; one probe/100 mu; tea-dominated terrain", "No provincial weights, crop income, or grid-failure calibration from tea demo"),
 ("I5", [25, 26, 31, 37, 40], "mountain_constraints", "qualitative", "Weak service ecosystem; signal problems; crop mismatch", "Regional reliability sensitivity; no numeric multiplier claimed as measured"),
 # ---- added in 0.4.0: second coding pass over the same five records -------
 ("I2", [116, 118, 122, 124], "labour_productivity", "reported_numeric", "Manual spraying 2-3 mu/person-day; drone sortie 50-60 mu on a 20-minute battery", "Raise T3 routine_benefit_per_mu from 22 to 52 at the unchanged wage prior"),
 ("I3", [102, 103], "drone_throughput", "reported_numeric", "500 mu/day wheat sowing; fertilising 1 mu/minute; 2000 kg/hour transport", "Corroborates the existing 300 mu/unit/day T3 capacity; value left unchanged"),
 ("I2", [27, 105, 137, 138], "monitoring_cost", "reported_numeric", "Drone patrol removes over 70% of manual field-inspection cost; county flown weekly", "Supports the verifiability channel qualitatively; no theta value fitted"),
 ("I4", [26, 27], "surveillance_participation", "qualitative", "One platform serves both agronomic advice and non-grain/area compliance checks, so growers will not upload all plots", "Primary evidence for the new disclosure cost; magnitude is a profile assumption"),
 ("I3", [149, 155, 186], "surveillance_participation", "qualitative", "Farms refuse the monitoring platform over data security; weighing and counting removes an existing insurance rent", "Same disclosure channel from the regulated party's side"),
 ("I2", [207, 208, 209, 210], "surveillance_participation", "qualitative", "Technically capable operators decline to connect: data would expose method, suppliers and buyers", "Disclosure sensitivity rises with capability, not falls"),
 ("I1", [20, 329, 332, 334], "surveillance_participation", "qualitative", "Production data withheld as commercial secret; county asks for a provincial trusted-data space", "Same channel; the requested remedy is de-identification, which the model does not represent"),
 ("I2", [39, 40, 41, 165, 167, 171], "provider_entry", "qualitative", "Suppliers and mobile machinery stay off-platform until volume spreads fixed cost; local fleet short at peak", "Primary evidence for demand-driven capacity entry above a viability floor"),
 ("I1", [41, 139], "provider_entry", "qualitative", "No supplier will develop for a niche until demand is at scale", "Same threshold mechanism, stated from the technology-supply side"),
 ("I5", [31], "provider_entry", "reported_numeric_context", "Thin mountain service ecosystem, high coverage cost; tea income only 2000-3000 CNY/mu/year", "Motivates a viability floor that mountain demand does not clear; income not used to set crop value"),
 ("I3", [179, 180], "effective_use_gap", "reported_numeric", "13 of 25 built modules unused; park screens opened for visits and closed afterwards", "Validation target V3, not a fitted parameter: effective use must stay well below adoption"),
 ("I3", [164, 165], "effective_use_gap", "selected_case", "Operators stopped entering data and the installation lapsed; a graduate-run 5 mu holding used its system and saved labour", "Supports the literacy screen and use decay; single cases, no efficacy fitted"),
 ("I2", [83, 84, 197, 199, 201, 204, 205], "advice_is_reference", "qualitative", "Platform advice treated as reference only; GPS used for work-tracking not agronomy; new methods trialled on a small area first; the largest grower pays nothing", "Validation targets V3 and V5; also qualitative support for the risk-aversion core"),
 ("I2", [23, 131, 133], "fee_composition", "reported_numeric", "7 CNY/mu/year includes a 2 CNY mapping component; mapping quoted 3/2/1 CNY for plain/hill/mountain", "Resolves the earlier ambiguity: mapping is INSIDE the 7, so nothing is added. Terrain gradient recorded, not implemented"),
 ("I3", [118], "scale_threshold", "reported_numeric", "Fish holdings of 30-50 mu cannot justify monitoring equipment costing several hundred thousand CNY", "Validation target V6, adoption rising in area; aquaculture stays out of the crop model"),
 ("I4", [23], "rotation_mismatch", "qualitative", "Rice-vegetable-medicinal triple rotation degrades recognition and warning models at each changeover", "Recorded as an unmodelled mechanism; would attenuate T1 efficacy in rotation-intensive counties"),
 ("I3", [40, 150, 152, 200], "detection_accuracy", "qualitative", "Local breeds and varieties have few training samples; corrosion and humidity raise false-alarm rates; drones cannot reach leaf undersides", "Supports the existing T1 false_alarm_rate and the T3 efficacy ceiling; no value re-estimated"),
 ("I4", [28], "external_validity", "qualitative", "Models trained on controlled trial plots lose accuracy on ordinary fields", "Reason the demonstration-park figures are not used as efficacy estimates"),
 ("I4", [16], "sensor_density", "reported_numeric", "Sensors on a 500 m grid, about one per 375 mu, in the core demonstration area", "Context for T2 capital intensity; with I5 P12 gives a 100-375 mu/sensor range"),
 ("I2", [10, 65, 66], "population_structure", "reported_numeric_context", "260,000 mu, 515 registered operating entities, 291 subsidised machines, 167 digital farms", "Denominator differs from the modelled farm population; not used to reset the area distribution"),
 # ---- added in 0.5.2: evidence for mechanisms added in 0.4.9-0.5.1, which had no ledger rows ----
 ("I3", [18, 152], "equipment_failure", "qualitative", "Heat, humidity and ammonia corrode devices; equipment works when installed and fails later; nobody maintains it afterwards", "Farm-held equipment failure with an unrepaired share; magnitudes analyst-selected"),
 ("I4", [30], "repair_lag", "qualitative", "Faults beyond simple ones need a third party whose response lags, and a busy-season breakdown delays farm work", "Peak-season repair multiplier; magnitude analyst-selected"),
 ("I3", [67], "interpretation_gap", "qualitative", "Devices gather data that nobody is qualified to interpret, so it never becomes a farming decision; dozens of citrus diseases defeat recognition", "Ambient skill diffusion for technology holders; supports T1 false-alarm cost; no value fitted"),
 ("I3", [83], "cooperative_access", "qualitative", "Socialised service organisations lower the smallholder threshold through unified trusteeship and pay-as-needed access", "Cooperative member access-cost discount; magnitude analyst-selected"),
 ("I2", [46, 181], "cooperative_capability", "qualitative", "Cooperatives and large growers already fly drones; extension training routinely reaches cooperatives", "Cooperative literacy premium; magnitude analyst-selected"),
 ("I3", [18, 107], "cooperative_prevalence", "qualitative", "Smallholders, family farms and specialised cooperatives dominate in the hills", "Cooperative membership represented; membership rate analyst-selected"),
 ("I3", [44, 155], "institutional_trust", "qualitative", "Unclear data rules and rights make enterprises unwilling to participate", "Institutional-trust anchor on individual trust; coupling strength analyst-selected"),
 ("I2", [144], "advice_credibility", "qualitative", "Farmers will not pay much for advice they can largely judge themselves; AI needs expert teams alongside it", "Qualitative support for the trust anchor and ambient skill diffusion; no value fitted"),
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract_sources(source_dir, out):
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    sources = {}
    dest = out / "source_extracts"
    dest.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(source_dir).rglob("*.docx")):
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        match = re.search(r"1-([1-5])", path.name)
        if not match:
            continue
        sid = "I" + match.group(1)
        if sid in sources:
            raise ValueError(f"Duplicate source identifier: {sid}")
        with ZipFile(path) as archive:
            root = ET.fromstring(archive.read("word/document.xml"))
        paras = ["".join(t.text or "" for t in p.findall(".//w:t", ns))
                 for p in root.findall(".//w:p", ns)]
        sources[sid] = {"path": str(path.resolve()), "title": paras[0],
                        "sha256": digest(path), "paragraphs": paras}
        (dest / f"interview_{match.group(1)}.txt").write_text(
            "SOURCE: " + str(path.resolve()) + "\n" + "\n".join(
                f"P{i}: {p}" for i, p in enumerate(paras, 1)), encoding="utf-8")
    if set(sources) != {f"I{i}" for i in range(1, 6)}:
        raise ValueError("Expected the five interview DOCX records (attachments 1-1 to 1-5)")
    rows = []
    for sid, locators, key, kind, finding, action in CLAIMS:
        src = sources[sid]
        rows.append(dict(source_id=sid, source_title=src["title"],
                         source_path=src["path"], source_sha256=src["sha256"],
                         paragraphs=",".join(map(str, locators)), claim=key,
                         evidence_type=kind, finding=finding, calibration_action=action,
                         source_text="\n".join(f"P{i}: {src['paragraphs'][i-1]}" for i in locators)))
    pd.DataFrame(rows).to_csv(out / "evidence_ledger.csv", index=False, encoding="utf-8-sig")
    (out / "source_manifest.json").write_text(json.dumps(
        {k: {a: b for a, b in v.items() if a != "paragraphs"} for k, v in sources.items()},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return sources


def profile_configs(config_dir=CONFIG_DIR):
    current = load_configs(config_dir)
    profiles = yaml.safe_load((Path(config_dir) / "interview_profiles.yaml").read_text(
        encoding="utf-8"))["profiles"]
    result = {}
    # Reconstruct prior tariff, retaining neutral structural defaults. Snapshot
    # of the original four YAML files also accompanies the delivered run.
    legacy = copy.deepcopy(current)
    t1 = next(b["model"] for b in legacy["tech"]["bundles"] if b["id"] == "T1")
    t1.pop("service_price_per_mu_annual", None)
    t1["opex_per_mu"] = 2.0
    # The pre-interview baseline also predates the I2 P122 labour-productivity
    # correction to T3, so it keeps the value that correction replaced.
    _apply_tech_overrides(legacy, {"T3": {"routine_benefit_per_mu": 22.0}})
    legacy["params"].pop("interview_assumptions", None)
    result["pre_interview"] = legacy
    for name, assumptions in profiles.items():
        cfg = copy.deepcopy(current)
        assumptions = copy.deepcopy(assumptions)
        _apply_tech_overrides(cfg, assumptions.pop("technology_overrides", {}))
        cfg["params"]["interview_assumptions"] = assumptions
        result[name] = cfg
    # Single-mechanism ablations against the central profile. Each one removes
    # exactly one interview-supported channel, so its contribution is read as
    # a paired difference rather than inferred from the bundle.
    for name, key in [("central_no_settlement", "service_settlement"),
                      ("central_no_regional_penalty", "terrain_reliability_multiplier"),
                      ("central_no_disclosure", "disclosure"),
                      ("central_no_market_entry", "provider_entry")]:
        cfg = copy.deepcopy(result["interview_central"])
        cfg["params"]["interview_assumptions"].pop(key, None)
        result[name] = cfg
    # The remedy every informant actually asks for: a trusted data space that
    # de-identifies the feed and separates its regulatory reuse from its
    # production use (I1 P47/P332-P334, I2 P37, I4 P35, I3 P82, I5 P22). It
    # is NOT the same counterfactual as removing monitoring: verifiability,
    # and therefore enforceable effort, is unchanged; only the disclosure
    # cost falls. 0.3 is an analyst-selected residual, not an estimate of how
    # much reuse such an arrangement would actually remove, and the fiscal
    # and institutional cost of building it is unmodelled, so the profile
    # cannot be ranked for cost effectiveness against the others.
    cfg = copy.deepcopy(result["interview_central"])
    disclosure = cfg["params"]["interview_assumptions"].get("disclosure")
    if disclosure:
        cfg["params"]["interview_assumptions"]["disclosure"] = dict(
            disclosure, regulatory_reuse=0.3)
        result["central_trusted_data_space"] = cfg
    return result


def _apply_tech_overrides(cfg, overrides):
    """Write per-bundle model-parameter overrides into a config copy."""
    for tech_id, fields in (overrides or {}).items():
        bundle = next((b for b in cfg["tech"]["bundles"] if b["id"] == tech_id), None)
        if bundle is None:
            raise KeyError(f"Unknown technology bundle in override: {tech_id}")
        bundle["model"].update(fields)


def write_configs(cfg, path):
    path.mkdir(parents=True, exist_ok=True)
    for key, filename in FILES.items():
        (path / filename).write_text(yaml.safe_dump(cfg[key], allow_unicode=True,
                                                   sort_keys=False), encoding="utf-8")


def paired_summary(raw, left, right, group="profile"):
    keys = ["seed", "scenario"] if group == "profile" else ["seed", "profile"]
    a = raw[raw[group] == left].set_index(keys)
    b = raw[raw[group] == right].set_index(keys)
    common = a.index.intersection(b.index)
    delta = a.loc[common, METRICS] - b.loc[common, METRICS]
    rows = []
    subgroup = "scenario" if group == "profile" else "profile"
    for label, sub in delta.groupby(level=subgroup):
        for metric in METRICS:
            values = sub[metric].to_numpy()
            n = len(values)
            half = (float(student_t.ppf(.975, n - 1)) * values.std(ddof=1) / np.sqrt(n)
                    if n > 1 else float("nan"))
            rows.append(dict(comparison=f"{left} minus {right}", group=subgroup,
                             subgroup=label, metric=metric, n_pairs=n,
                             mean_difference=values.mean(),
                             mc95_low=values.mean()-half, mc95_high=values.mean()+half))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--farmers", type=int, default=150)
    ap.add_argument("--seasons", type=int, default=12)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--source-dir", type=Path, default=ROOT.parent / "调研记录")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if args.reps < 2 or args.farmers < 6 or args.seasons < 1:
        ap.error("Require reps >= 2, farmers >= 6 and seasons >= 1")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sources = extract_sources(args.source_dir, out)
    profiles = profile_configs()
    paths = {}
    for name, cfg in profiles.items():
        paths[name] = out / "profiles" / name
        write_configs(cfg, paths[name])
    if args.prepare_only:
        print(f"Prepared evidence and {len(paths)} profiles in {out}")
        return
    # Reuse the existing local pure-solver cache when available. No solver
    # resolution or parameter quantisation is changed by this calibration.
    import sys
    sys.path.insert(0, str(ROOT))
    from webapp.contract_cache import install
    install()
    seeds = [20260909 + i for i in range(args.reps)]
    rows, series, terrain_rows = [], [], []
    started = time.time()
    manifest = dict(status="running", seeds=seeds, n_farmers=args.farmers,
                    seasons=args.seasons, python=platform.python_version(),
                    source_hashes={k: v["sha256"] for k, v in sources.items()},
                    config_hashes={str(p.relative_to(out)): digest(p)
                                   for d in paths.values() for p in d.glob("*.yaml")},
                    code_hashes={str(p.relative_to(ROOT)): digest(p)
                                 for p in list((ROOT / "src").rglob("*.py"))
                                 + [ROOT / "webapp" / "contract_cache.py"]},
                    interpretation="Conditional sensitivity; MC intervals reflect seeds only, not empirical uncertainty")
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name, path in paths.items():
        policies = (["baseline", "voucher", "voucher_plus_capacity", "training_maintenance"]
                    if name in {"fee_anchor", "interview_central"} else ["baseline"])
        for scenario in policies:
            for seed in seeds:
                model = SmartAgriModel(scenario, seed=seed, config_dir=path,
                                       n_farmers=args.farmers, seasons=args.seasons)
                model.run()
                df = model.to_dataframe()
                row = dict(profile=name, scenario=scenario, seed=seed)
                row.update({k: float(df[k].mean()) for k in METRICS})
                row["terminal_reliability"] = float(df.reliability.iloc[-1])
                row["fiscal_cumulative"] = float(df.fiscal_cumulative.iloc[-1])
                rows.append(row)
                for terrain in ("plain", "hill", "mountain"):
                    farmers = [f for f in model.farmers if f.terrain == terrain]
                    active = [f for f in farmers if not f.exited]
                    terrain_rows.append(dict(profile=name, scenario=scenario, seed=seed,
                        terrain=terrain, original_n=len(farmers), active_n=len(active),
                        terminal_effective_use_active=model._effective_use_rate(active),
                        terminal_T1_adoption_active=float(np.mean([f.mode['T1'] != 'none' for f in active])) if active else np.nan))
                series.extend(df.assign(profile=name, scenario=scenario, seed=seed).to_dict("records"))
            print(f"Completed {name}/{scenario}: {len(rows)} runs, {time.time()-started:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(out / "run_summary.csv", index=False)
    raw = pd.DataFrame(rows)
    raw.groupby(["profile", "scenario"])[METRICS + ["terminal_reliability", "fiscal_cumulative"]].mean().to_csv(out / "profile_summary.csv")
    pd.DataFrame(series).to_csv(out / "season_series.csv", index=False)
    pd.DataFrame(terrain_rows).to_csv(out / "terrain_summary.csv", index=False)
    comparisons = []
    for name in profiles:
        if name != "pre_interview":
            comparisons.extend(paired_summary(raw, name, "pre_interview"))
    for name in ["central_no_settlement", "central_no_regional_penalty",
                 "central_no_disclosure",
                 "central_no_market_entry", "central_trusted_data_space"]:
        comparisons.extend(paired_summary(raw, name, "interview_central"))
    for scenario in ["voucher", "voucher_plus_capacity", "training_maintenance"]:
        comparisons.extend(paired_summary(raw, scenario, "baseline", group="scenario"))
    pd.DataFrame(comparisons).to_csv(out / "paired_differences.csv", index=False)
    manifest.update(status="complete", runs=len(rows), elapsed_seconds=time.time()-started,
                    convergence_assessed=False, decision_grade=False)
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved paired comparison to {out}")


if __name__ == "__main__":
    main()
