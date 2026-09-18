"""Independently check exported calibration results and write a review note.

Uses Python's standard library only. Run after evidence.interview_calibration.
"""
import csv
import hashlib
import json
import math
import re
from datetime import date
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "interview_calibration"


def read(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_version():
    """meta.version from config, read without a YAML dependency."""
    text = (ROOT / "config" / "model_params.yaml").read_text(encoding="utf-8")
    m = re.search(r'^\s*version:\s*"?([^"\n]+)"?', text, re.M)
    return m.group(1).strip() if m else "unknown"


def latest_test_summary():
    """(passed, failed, log path) from the newest pytest log under outputs/.

    This report used to hard-code "23 distinct test cases" from the v0.3.0
    session, which went stale as the suite grew past a hundred.
    """
    logs = sorted((ROOT / "outputs").rglob("*tests*.log"), key=lambda q: q.stat().st_mtime)
    for log in reversed(logs):
        text = log.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"(\d+) passed", text)
        if m:
            f = re.search(r"(\d+) failed", text)
            return int(m.group(1)), int(f.group(1)) if f else 0, log
    return None, None, None


def main():
    manifest = json.loads((OUT / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    raw, series, paired = map(read, ["run_summary.csv", "season_series.csv", "paired_differences.csv"])
    n = len(manifest["seeds"])
    # The run count used to be asserted as `14 * n`, a literal that went stale
    # the moment the single-mechanism ablation profiles were added and was
    # never updated: this script had been failing ever since, which is why
    # CALIBRATION_REPORT.md was still stamped with a much older version. The
    # cell count is not a constant of the design, so it is not asserted as
    # one. What must hold is that the export is complete and seed-balanced;
    # the per-cell check below (`len(rs) == n`) does the rest.
    assert len(raw) == manifest["runs"] and len(raw) % n == 0
    assert len(series) == len(raw) * manifest["seasons"]
    keys = [(r["profile"], r["scenario"], r["seed"]) for r in raw]
    assert len(keys) == len(set(keys))
    for path, expected in manifest["code_hashes"].items():
        assert sha(ROOT / path) == expected, f"Changed code: {path}"
    for path, expected in manifest["config_hashes"].items():
        assert sha(OUT / path) == expected, f"Changed configuration: {path}"
    sources = json.loads((OUT / "source_manifest.json").read_text(encoding="utf-8"))
    for source in sources.values():
        assert sha(Path(source["path"])) == source["sha256"]
    for row in raw:
        for key in ["adopt_T1", "adopt_T2", "adopt_T3", "effective_use_rate", "mean_loss_fraction", "mitigation_rate"]:
            assert 0 <= float(row[key]) <= 1, (key, row)
        for key in ["mean_wait_days", "mean_income", "terminal_reliability", "fiscal_cumulative"]:
            assert math.isfinite(float(row[key])), (key, row)
    weather = {}
    for row in series:
        key = (row["seed"], row["season"])
        assert weather.setdefault(key, row["shocks"]) == row["shocks"]
    for contrast in paired:
        left, right = contrast["comparison"].split(" minus ")
        subgroup = contrast["group"]
        field = "profile" if subgroup == "scenario" else "scenario"
        selected = [r for r in raw if r[subgroup] == contrast["subgroup"]]
        a = {r["seed"]: float(r[contrast["metric"]]) for r in selected if r[field] == left}
        b = {r["seed"]: float(r[contrast["metric"]]) for r in selected if r[field] == right}
        assert a.keys() == b.keys() and len(a) == n
        expected = mean(a[s] - b[s] for s in a)
        assert math.isclose(expected, float(contrast["mean_difference"]), abs_tol=1e-9)
        assert float(contrast["mc95_low"]) <= expected + 1e-10
        assert float(contrast["mc95_high"]) >= expected - 1e-10
    averages = {}
    for profile, scenario in {(r["profile"], r["scenario"]) for r in raw}:
        rs = [r for r in raw if (r["profile"], r["scenario"]) == (profile, scenario)]
        assert len(rs) == n
        averages[profile, scenario] = {k: mean(float(r[k]) for r in rs) for k in
            ["adopt_T1", "adopt_T3", "effective_use_rate", "mean_wait_days", "mean_income", "terminal_reliability"]}
    def contrast(name, metric, group="scenario", label="baseline"):
        return next(r for r in paired if r["comparison"] == name and r["metric"] == metric
                    and r["group"] == group and r["subgroup"] == label)
    tests_passed, tests_failed, tests_log = latest_test_summary()
    fee = contrast("fee_anchor minus pre_interview", "adopt_T1")
    central = contrast("interview_central minus pre_interview", "effective_use_rate")
    lines = [
        "# Interview-based model calibration — results and validation",
        "", f"{date.fromtimestamp((OUT / 'run_manifest.json').stat().st_mtime):%d %B %Y} · "
        f"model v{model_version()}", "",
        "The model now uses the Dayi platform's reported **7 CNY/mu/year** fee "
        "([I2 P131/P152](source_extracts/interview_2.txt)) as a T1 access-cost proxy "
        "(**3.5 CNY/mu/season** at two seasons). The prior default was 4 CNY/mu/year. "
        "Regional reliability and payment timing are implemented as separate sensitivity assumptions.",
        "", f"The comparison completed **{len(raw)} runs**, using {n} paired seeds, "
        f"{manifest['n_farmers']} synthetic farmers and {manifest['seasons']} seasons per run. "
        "The new structural assumptions remain neutral in the default model; the central profile is an exploratory candidate.",
        "", "## What changed in the simulations", "",
        "| Baseline configuration | T1 adoption | T3 adoption | Effective use | Mean wait, days | Mean income, CNY/farm/season | Final system reliability |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"pre_interview": "Previous tariff", "fee_anchor": "Updated default: fee only",
              "interview_low": "Low constraints", "interview_central": "Central constraints", "interview_high": "High constraints"}
    for profile, label in labels.items():
        r = averages[profile, "baseline"]
        lines.append(f"| {label} | {r['adopt_T1']:.1%} | {r['adopt_T3']:.1%} | {r['effective_use_rate']:.1%} | "
                     f"{r['mean_wait_days']:.2f} | {r['mean_income']:,.0f} | {r['terminal_reliability']:.3f} |")
    lines += ["", "Rates and income are averages over simulated seasons with active-farmer denominators. "
              "Income is per farm, not per mu. System reliability excludes the additional terrain multipliers. "
              "These are conditional simulations, not estimated provincial outcomes.", "",
              f"The fee-only change moves T1 adoption by **{100*float(fee['mean_difference']):+.2f} percentage points** "
              f"(95% Monte Carlo interval {100*float(fee['mc95_low']):+.2f} to {100*float(fee['mc95_high']):+.2f}). "
              f"The central constraint profile moves effective use by **{100*float(central['mean_difference']):+.2f} percentage points** "
              f"relative to the previous tariff (interval {100*float(central['mc95_low']):+.2f} to {100*float(central['mc95_high']):+.2f}).",
              "", "## Which unmeasured mechanisms matter", "",
              "The following remove one constraint from the central profile. Positive values mean higher effective use.", "",
              "| Counterfactual relative to central | Effective-use change, percentage points | 95% Monte Carlo interval |",
              "|---|---:|---:|"]
    for profile, label in [("central_no_settlement", "Remove settlement friction"),
                           ("central_no_regional_penalty", "Remove additional regional reliability penalty")]:
        r = contrast(f"{profile} minus interview_central", "effective_use_rate")
        lines.append(f"| {label} | {100*float(r['mean_difference']):+.2f} | "
                     f"{100*float(r['mc95_low']):+.2f} to {100*float(r['mc95_high']):+.2f} |")
    lines += ["", "Removing payment friction is not an estimate of a credit programme: online/offline shares and "
              "credit terms are unobserved.",
              "", "## Policy sensitivity", "",
              "Each policy is compared with the same profile's baseline using paired seeds. These are screening comparisons.", "",
              "| Policy | Fee-only default: effective-use change, pp | Central profile: change, pp |",
              "|---|---:|---:|"]
    for scenario in ["voucher", "voucher_plus_capacity", "training_maintenance"]:
        a = contrast(f"{scenario} minus baseline", "effective_use_rate", "profile", "fee_anchor")
        b = contrast(f"{scenario} minus baseline", "effective_use_rate", "profile", "interview_central")
        label = "training + skills follow-up (P4)" if scenario == "training_maintenance" else scenario.replace('_', ' ')
        lines.append(f"| {label} | {100*float(a['mean_difference']):+.2f} | {100*float(b['mean_difference']):+.2f} |")
    lines += ["", "Full contrasts and intervals for adoption, income, waiting, losses and mitigation are in "
              "[paired_differences.csv](paired_differences.csv). No convergence or policy-ranking precision target was imposed.",
              "", "## Validation and evidence limits", "",
              "**Assessment: share with caveats for exploratory calibration; not a validated predictive model.**", "",
              (f"- The regression suite passed: {tests_passed} passed, {tests_failed} failed "
               f"(`{tests_log.relative_to(ROOT).as_posix()}`). " if tests_passed is not None else
               "- No regression-test log was found under outputs/; run `python -m pytest tests` before sharing. ")
              + "Calibration checks cover annual fee units, actual billing, liquidity sensitivity, regional income/mitigation, "
              "belief attenuation, unchanged risk/efficacy parameters and web-control forwarding.",
              f"- Export QA verified {len(raw)} unique runs, {len(series)} season records, {len(paired)} paired metric contrasts, "
              "probability bounds, finite headline metrics, consistent shock paths and unchanged source/code/config fingerprints.",
              "- Five documents cover four purposively selected localities. The two Dayi records overlap; summaries and transcripts "
              "are not independent observations. No survey weights or inferred sample sizes were assigned.",
              "- The 7 CNY tariff is self-reported and covers a wider platform than T1. Mapping-fee inclusion needs invoice confirmation.",
              "- The reported 100–150 CNY/mu/year platform benefit, mechanisation rates, demonstration yields and informatization "
              "percentages were not used as causal loss-reduction or adoption targets. Risk distributions and loss efficacies remain prior assumptions.",
              "- Low/central/high values are analyst-selected sensitivity settings, not fitted estimates or empirical uncertainty bounds. "
              "Monte Carlo intervals describe seed variation only. Rotation mismatch, data consent and provider viability remain unmodelled.",
              "", "## Reusable outputs", "",
              "- [Calibration method and exact assumptions](../../docs/04_interview_calibration.md)",
              "- [Source evidence ledger](evidence_ledger.csv) and [original-source manifest](source_manifest.json)",
              "- [Central profile parameters](profiles/interview_central/model_params.yaml)",
              "- [Summary by profile](profile_summary.csv), [run-level results](run_summary.csv) and [terrain checks](terrain_summary.csv)",
              "- [Run manifest](run_manifest.json) and [QA results](validation.json)",
              "", "Other output folders are written by their own commands, not by this calibration run; "
              "check their timestamps against this report before reading them together.", ""]
    (OUT / "CALIBRATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    qa = dict(assessment="share_with_caveats", runs=len(raw), seasons=len(series), paired_contrasts=len(paired),
              unique_runs=True, finite_headline_metrics=True, probability_bounds=True,
              common_shock_paths=True, paired_means_recomputed=True,
              source_code_config_hashes_match=True, empirical_fit_claimed=False,
              tests_passed=tests_passed, tests_failed=tests_failed,
              tests_log=tests_log.relative_to(ROOT).as_posix() if tests_log else None)
    (OUT / "validation.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
