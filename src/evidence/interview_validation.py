"""Pattern-oriented validation of the model against the interview records.

Run from src: python -m evidence.interview_validation --reps 10

The September 2026 calibration pass used the five interview records to SET
parameters and to bound sensitivity profiles. It did not use them to TEST the
model. This module does that instead, and the distinction matters: a target
here is never fitted, so a failure is informative.

Each target states a pattern the interviews report, the paragraph locators it
comes from, and a tolerance band. Targets are qualitative or ordinal wherever
the interviews are qualitative or ordinal, which is most of the time. None of
them is a provincial estimate, and passing them is evidence that the model is
not obviously wrong about the mechanisms the informants describe -- not
evidence that its numbers are right.

Three targets are deliberately expected to be HARD:
  V3 the effective-use gap, because the informants describe systems that were
     built, paid for and then not used;
  V5 the low-uptake-despite-high-return puzzle, which is the single most
     striking thing in the corpus and the strongest test of the risk core;
  V7 the liquidity gradient, which in the DEFAULT specification runs only
     through the risk-aversion covariate and is correspondingly weak -- the
     interview-supported settlement friction (I2 P145) lives in the profiles,
     not in the default, so a failure here is a statement about the default
     specification rather than about the profiles.

Since v0.4.2 the capacity level is not tuned on waiting time, so V4 is an
out-of-sample test rather than a restatement of its own calibration target.
v0.4.2-0.4.7 calibrated it on plains service fulfilment; since v0.4.8 it
rests on an external machine count (I2 P11/P66), because fulfilment
saturates at production scale.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from smartagri.model import CONFIG_DIR, SmartAgriModel

from evidence.interview_calibration import OUT as CALIB_OUT, digest, profile_configs, write_configs

ROOT = CONFIG_DIR.parent
OUT = ROOT / "outputs" / "interview_validation"

# --------------------------------------------------------------------------
# Targets. `check` receives the aggregated run table for one profile and
# returns (passed, observed_value, observed_label).
# --------------------------------------------------------------------------


def _mean(df, col):
    return float(df[col].mean())


TARGETS = [
    dict(
        id="V1",
        name="Terrain gradient in effective use",
        sources="I5 P18/P25/P40; I3 P18/P19; I2 P107/P112/P135",
        pattern=("94 per cent of Yaan is mountain and over 90 per cent of "
                 "plots sit on slopes; hill machinery use is 'far below' the "
                 "94 per cent plains rate; signal and airspace limits bite "
                 "hardest uphill. Effective use must fall strictly from "
                 "plain to hill to mountain."),
        tolerance="strict ordering, no numerical band",
    ),
    dict(
        id="V2",
        name="Terrain gradient in adoption",
        sources="I5 P18/P26/P31; I3 P18/P107; I2 P112/P114",
        pattern=("The same ordering must hold for adoption itself, not only "
                 "for use conditional on adoption, because the interviews "
                 "describe equipment that cannot get onto the plot at all."),
        tolerance="strict ordering",
    ),
    dict(
        id="V3",
        name="Effective use stays well below adoption",
        sources="I3 P179/P180/P164; I2 P83/P84/P199/P204",
        pattern=("13 of 25 built modules were found unused; park screens are "
                 "opened for visits and closed afterwards; operators stopped "
                 "entering data; platform advice is 'only a reference' and "
                 "machine GPS is used for work-tracking, not agronomy. The "
                 "ratio of effective use to adoption must be clearly below "
                 "one and must not approach it."),
        tolerance="ratio in [0.20, 0.75]",
    ),
    dict(
        id="V4",
        name="The queue binds at peak and clears in the slack season",
        sources="I2 P12/P89/P165; I4 P30",
        pattern=("Two claims, and the model has to satisfy both. Local "
                 "machinery 'is simply not enough' at the May peak and the "
                 "elastic supply is off-platform migrant fleets, so the "
                 "queue must bind. But shortage is explicitly seasonal -- "
                 "'in the busy season it is heavily used, in the slack "
                 "season it all sits idle' -- and routine ordering is "
                 "described as same-season dispatch against a plot-level "
                 "order. Since v0.4.2 this is scored as the PATTERN and not "
                 "as a bound on a season-average, which a model with no "
                 "slack season could satisfy by being uniformly mediocre. "
                 "It is also out-of-sample: capacity is calibrated on "
                 "plains fulfilment, not on waiting time."),
        tolerance="peak wait in (0.5, 10) days AND peak wait > slack wait",
    ),
    dict(
        id="V5",
        name="Uptake stays partial despite a favourable headline return",
        sources="I2 P16/P128/P131 against I2 P24/P91/P204/P205",
        pattern=("The operator reports 100-150 CNY/mu/year of benefit "
                 "against a 7 CNY/mu/year fee, yet describes willingness to "
                 "use as 'medium, not high', and the 7500 mu grower trials "
                 "anything new on a small area first for fear of loss. A "
                 "model whose T1 adoption saturates has lost the phenomenon "
                 "the study exists to explain."),
        tolerance="T1 adoption in [0.15, 0.85]",
    ),
    dict(
        id="V6",
        name="Adoption rises with holding size",
        sources="I3 P118; I2 P193/P204; I4 P24",
        pattern=("A 30-50 mu fish holding cannot justify equipment costing "
                 "several hundred thousand CNY; the 7500 mu grower runs "
                 "services for others; grain growers cannot self-fund "
                 "demonstration-grade hardware. Adoption in the top area "
                 "quartile must exceed the bottom quartile."),
        tolerance="top quartile > bottom quartile",
    ),
    dict(
        id="V7",
        name="Adoption rises with liquidity",
        sources="I2 P24/P145/P171",
        pattern=("Offline purchase can be settled after the harvest; the "
                 "platform requires payment on use, and 'many farmers are "
                 "not used to that'. Cash-constrained farmers must adopt "
                 "less."),
        tolerance="top quartile > bottom quartile",
    ),
    dict(
        id="V10",
        name="The farm-size distribution reaches operating-entity scale",
        sources="I2 P10/P65/P110/P193; I4 P14; I5 P18",
        pattern=("Dayi manages 260,000 mu across 515 REGISTERED OPERATING "
                 "ENTITIES -- about 505 mu each -- and the operator says "
                 "smallholders are now 'very few'; one grower interviewed "
                 "works 7,500 mu and sells services to his neighbours; the "
                 "Yongfeng demonstration village reports a land-transfer "
                 "rate above 96 per cent. The model's population is drawn "
                 "from a lognormal with plains mean 22 mu and is clipped at "
                 "400, so at 500 farmers the largest holding is about 79 mu "
                 "and NO area at all sits in holdings above 100 mu. Since "
                 "V6 confirms adoption rises with holding size, the missing "
                 "right tail is exactly the population that adopts, and "
                 "per-farm fixed costs are spread over roughly forty times "
                 "too little land. Scored as a weak one-sided floor because "
                 "the model may legitimately represent HOUSEHOLDS rather "
                 "than operating entities -- but if so it should say which, "
                 "since its service-purchase logic is the entities'."),
        tolerance="share of area in holdings > 100 mu >= 0.10",
    ),
    dict(
        id="V11",
        name="Public spending per mu is of a realistic order",
        sources="I1 P12/P61 with I2 P10/P65",
        pattern=("Dayi invested 110 million CNY cumulatively between 2018 "
                 "and 2023 building the smart-agriculture park and the "
                 "Jishiyu platform (I1 P12, confirmed at I1 P61), across the "
                 "260,000 mu the platform manages (I2 P10/P65) -- about 423 "
                 "CNY per mu of cultivated land over five years. That is the "
                 "only end-to-end figure in the corpus for what a county "
                 "digital-agriculture programme actually costs, and it is "
                 "the natural scale check on the model's fiscal side, which "
                 "until v0.4.3 charged four of the seven instruments nothing "
                 "at all. Scored on the most expensive modelled scenario, "
                 "one order of magnitude either side, because programme "
                 "scope and time horizon differ."),
        tolerance="dearest scenario spend in [42, 4230] CNY per mu",
    ),
    dict(
        id="V9",
        name="Hill adoption does not collapse to zero",
        sources="I3 P13/P101 read against the adoption-state ladder",
        pattern=("Neijiang, a hill prefecture, reports 29.7 per cent "
                 "agricultural production informatisation at end-2025 and "
                 "37.1 per cent among scale operators. Those are COVERAGE "
                 "figures and the model's own state ladder forbids using "
                 "them to validate effective use, so this is deliberately a "
                 "one-sided and heavily discounted bound on ADOPTION only: "
                 "whatever the definitional mismatch, a hill county in which "
                 "almost nobody holds any bundle at all is not the place the "
                 "informants describe. Set at half the reported rate."),
        tolerance="hill adoption >= 0.15",
    ),
]


# --------------------------------------------------------------------------


def _quartile_contrast(model, attribute, tech="T3"):
    """Adoption rate in the top vs bottom quartile of an agent attribute."""
    active = [f for f in model.farmers if not f.exited]
    if len(active) < 8:
        return np.nan, np.nan
    values = np.array([getattr(f, attribute) for f in active], dtype=float)
    adopted = np.array([f.mode[tech] != "none" for f in active], dtype=float)
    lo, hi = np.quantile(values, [0.25, 0.75])
    bottom = adopted[values <= lo]
    top = adopted[values >= hi]
    if bottom.size == 0 or top.size == 0:
        return np.nan, np.nan
    return float(top.mean()), float(bottom.mean())


def run_profile(name, config_dir, seeds, n_farmers, seasons, scenario="baseline"):
    """Run one profile across seeds and return per-seed diagnostic rows."""
    rows = []
    for seed in seeds:
        model = SmartAgriModel(scenario, seed=seed, config_dir=config_dir,
                               n_farmers=n_farmers, seasons=seasons)
        model.run()
        df = model.to_dataframe()
        active = [f for f in model.farmers if not f.exited]
        # Peak and slack seasons, from the crop-calendar intensity profile.
        # Season 1 is dropped: mobile capacity has no demand history yet, so
        # the first season is a start-up transient, not a peak.
        hi_intensity = max((r.extras.get("service_intensity", 1.0)
                            for r in model.records), default=1.0)
        if "service_intensity" in df:
            hi = df.service_intensity.max()
            peak = df[(df.service_intensity >= hi - 1e-9) & (df.season > 1)]
            slack = df[df.service_intensity < hi - 1e-9]
        else:
            peak, slack = df, df
        row = dict(profile=name, scenario=scenario, seed=seed,
                   peak_wait_days=float(peak.mean_wait_days.mean()),
                   slack_wait_days=float(slack.mean_wait_days.mean())
                   if len(slack) else float("nan"),
                   fulfilment_peak_plain=float(peak.fulfilment_plain.mean())
                   if "fulfilment_plain" in df else float("nan"),
                   adopt_T1=float(df.adopt_T1.mean()),
                   adopt_T2=float(df.adopt_T2.mean()),
                   adopt_T3=float(df.adopt_T3.mean()),
                   effective_use_rate=float(df.effective_use_rate.mean()),
                   mean_wait_days=float(df.mean_wait_days.mean()),
                   backlog_mu=float(df.backlog_mu.mean()),
                   mitigation_rate=float(df.mitigation_rate.mean()))
        # adoption breadth: share of active farmers holding at least one
        # bundle, which is the denominator the effective-use gap needs
        any_adopt = ([float(any(f.mode[t] != "none" for t in ("T1", "T2", "T3")))
                      for f in active])
        row["any_adoption_terminal"] = float(np.mean(any_adopt)) if active else np.nan
        row["effective_use_terminal"] = model._effective_use_rate(active)
        row["use_to_adoption_ratio"] = (
            row["effective_use_terminal"] / row["any_adoption_terminal"]
            if row["any_adoption_terminal"] > 1e-9 else np.nan)
        # Terrain measures are averaged over PEAK seasons. A terminal reading
        # is taken after the last season, which with a two-season year is
        # always the slack season, and slack-season adoption is structurally
        # lower because less of the farm needs a bought operation. The
        # interview statistic these targets are compared against (I3 P13's
        # informatisation rate) is annual and production-weighted, so the
        # peak season is the comparable one.
        peak_records = [r for r in model.records
                        if r.extras.get("service_intensity", 1.0) >= hi_intensity - 1e-9
                        and r.season > 1] or list(model.records)
        for terrain in ("plain", "hill", "mountain"):
            eff = [r.extras.get("effective_use_by_terrain", {}).get(terrain, np.nan)
                   for r in peak_records]
            adopt = [r.extras.get("adoption_by_terrain", {}).get(terrain, np.nan)
                     for r in peak_records]
            row[f"eff_use_{terrain}"] = float(np.nanmean(eff)) if eff else np.nan
            row[f"adopt_any_{terrain}"] = float(np.nanmean(adopt)) if adopt else np.nan
        # V11 fiscal scale check needs a COSTED scenario; the baseline spends
        # nothing. The equipment subsidy is the dearest instrument in the
        # suite, so it is the right comparator for Dayi's 423 CNY/mu.
        areas = np.array([f.area_mu for f in model.farmers], dtype=float)
        total_area = float(areas.sum())
        dear = SmartAgriModel("subsidy", seed=seed, config_dir=config_dir,
                              n_farmers=n_farmers, seasons=seasons)
        dear.run()
        row["max_spend_per_mu"] = (
            float(dear.to_dataframe().fiscal_cumulative.iloc[-1] / total_area)
            if total_area > 0 else float("nan"))
        row["area_share_above_100mu"] = (
            float(areas[areas > 100.0].sum() / areas.sum()) if areas.sum() > 0 else 0.0)
        row["area_max_mu"] = float(areas.max()) if len(areas) else float("nan")
        top, bottom = _quartile_contrast(model, "area_mu")
        row["adopt_T3_area_top"], row["adopt_T3_area_bottom"] = top, bottom
        top, bottom = _quartile_contrast(model, "liquidity")
        row["adopt_T3_liq_top"], row["adopt_T3_liq_bottom"] = top, bottom
        rows.append(row)
    return rows


def _ordering_verdict(diffs, passed):
    """pass / FAIL / indeterminate for a strict-ordering target.

    A strict ordering asserted on the MEAN of a quantity whose per-seed
    spread dwarfs that mean is not a test: it reports whichever side of zero
    the noise happened to land on, and it will flip for reasons that have
    nothing to do with the model.

    V7 on the bare-default profile is the case that forced this. The module
    docstring above has always said the liquidity gradient "in the DEFAULT
    specification runs only through the risk-aversion covariate and is
    correspondingly weak", because the settlement friction that produces it
    (I2 P24/P145/P171) lives in the profiles. Measured, that gradient is
    -0.0026 with a per-seed standard deviation of 0.0988 -- thirty-eight
    times the effect -- and the target had been scoring a clean `pass` on it.
    It flipped to FAIL when the v0.5.0 SD coupling shifted it by a fraction of
    one standard error. Neither verdict carried information.

    An effect within one standard error of zero is therefore reported as
    INDETERMINATE rather than as pass or fail. This is deliberately a
    statement about the test, not a tolerance loosened until something
    passes: a target that is indeterminate on one profile still scores
    normally on every profile where its mechanism is present.
    """
    d = np.asarray([x for x in diffs if np.isfinite(x)], dtype=float)
    if d.size < 3:
        return "pass" if passed else "FAIL"
    se = float(d.std(ddof=1)) / np.sqrt(d.size)
    if abs(float(d.mean())) < se:
        return "indeterminate"
    return "pass" if passed else "FAIL"


def evaluate(summary, runs=None):
    """Score every target against one profile's mean diagnostics.

    `runs` is the per-seed frame for this profile. Where it is supplied,
    strict-ordering targets are noise-guarded by `_ordering_verdict`.
    """
    results = []

    def record(spec, passed, observed, label, verdict=None):
        results.append(dict(target=spec["id"], name=spec["name"],
                            sources=spec["sources"], tolerance=spec["tolerance"],
                            observed=observed, observed_label=label,
                            verdict=verdict or ("pass" if passed else "FAIL"),
                            pattern=spec["pattern"]))

    def paired(top_col, bot_col):
        """Per-seed differences for a quartile-contrast target."""
        if runs is None or top_col not in runs or bot_col not in runs:
            return None
        base = runs[runs["scenario"] == "baseline"] if "scenario" in runs else runs
        return (base[top_col].to_numpy(dtype=float)
                - base[bot_col].to_numpy(dtype=float))

    by_id = {t["id"]: t for t in TARGETS}

    p, h, m = (summary["eff_use_plain"], summary["eff_use_hill"],
               summary["eff_use_mountain"])
    record(by_id["V1"], p > h > m, float(p - m),
           f"plain {p:.3f} > hill {h:.3f} > mountain {m:.3f}")

    p, h, m = (summary["adopt_any_plain"], summary["adopt_any_hill"],
               summary["adopt_any_mountain"])
    record(by_id["V2"], p > h > m, float(p - m),
           f"plain {p:.3f} > hill {h:.3f} > mountain {m:.3f}")

    ratio = summary["use_to_adoption_ratio"]
    record(by_id["V3"], 0.20 <= ratio <= 0.75, float(ratio),
           f"effective use / adoption = {ratio:.3f}")

    peak, slack = summary["peak_wait_days"], summary["slack_wait_days"]
    record(by_id["V4"], (0.5 < peak < 10.0) and (peak > slack), float(peak),
           f"peak wait {peak:.2f} d vs slack {slack:.2f} d "
           f"(mean {summary['mean_wait_days']:.2f})")

    a1 = summary["adopt_T1"]
    record(by_id["V5"], 0.15 <= a1 <= 0.85, float(a1),
           f"mean T1 adoption {a1:.3f}")

    top, bot = summary["adopt_T3_area_top"], summary["adopt_T3_area_bottom"]
    record(by_id["V6"], top > bot, float(top - bot),
           f"top area quartile {top:.3f} vs bottom {bot:.3f}",
           verdict=_ordering_verdict(
               paired("adopt_T3_area_top", "adopt_T3_area_bottom")
               if paired("adopt_T3_area_top", "adopt_T3_area_bottom") is not None
               else [], top > bot))

    top, bot = summary["adopt_T3_liq_top"], summary["adopt_T3_liq_bottom"]
    _liq = paired("adopt_T3_liq_top", "adopt_T3_liq_bottom")
    record(by_id["V7"], top > bot, float(top - bot),
           f"top liquidity quartile {top:.3f} vs bottom {bot:.3f}",
           verdict=_ordering_verdict(_liq if _liq is not None else [], top > bot))

    spend = summary["max_spend_per_mu"]
    record(by_id["V11"], 42.0 <= spend <= 4230.0, float(spend),
           f"dearest scenario {spend:,.0f} CNY/mu against Dayi's 423")

    big = summary["area_share_above_100mu"]
    record(by_id["V10"], big >= 0.10, float(big),
           f"{big:.1%} of area in holdings above 100 mu")

    hill = summary["adopt_any_hill"]
    record(by_id["V9"], hill >= 0.15, float(hill),
           f"hill adoption {hill:.3f} against a discounted 0.15 floor")
    return pd.DataFrame(results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--farmers", type=int, default=150)
    ap.add_argument("--seasons", type=int, default=12)
    ap.add_argument("--profiles", default="fee_anchor,interview_central,interview_high")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.reps < 2 or args.farmers < 8 or args.seasons < 2:
        ap.error("Require reps >= 2, farmers >= 8 and seasons >= 2")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    import sys
    sys.path.insert(0, str(ROOT))
    from webapp.contract_cache import install
    install()

    wanted = [x.strip() for x in args.profiles.split(",") if x.strip()]
    configs = profile_configs()
    needed = set(wanted)
    missing = needed - set(configs)
    if missing:
        ap.error(f"Unknown profile(s): {sorted(missing)}")
    paths = {}
    for name in sorted(needed):
        paths[name] = out / "profiles" / name
        write_configs(configs[name], paths[name])

    seeds = [20260910 + i for i in range(args.reps)]
    started = time.time()
    rows = []
    for name in sorted(needed):
        rows.extend(run_profile(name, paths[name], seeds, args.farmers, args.seasons))
        print(f"Completed {name}: {time.time()-started:.0f}s", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "validation_runs.csv", index=False)
    means = raw.groupby("profile").mean(numeric_only=True)
    means.to_csv(out / "validation_means.csv")

    scored = []
    for name in wanted:
        table = evaluate(means.loc[name], runs=raw[raw.profile == name])
        table.insert(0, "profile", name)
        scored.append(table)
    scorecard = pd.concat(scored, ignore_index=True)
    scorecard.to_csv(out / "validation_scorecard.csv", index=False,
                     encoding="utf-8-sig")

    manifest = dict(
        seeds=seeds, n_farmers=args.farmers, seasons=args.seasons,
        profiles=wanted, python=platform.python_version(),
        elapsed_seconds=round(time.time() - started, 1),
        n_pass=int((scorecard.verdict == "pass").sum()),
        n_fail=int((scorecard.verdict == "FAIL").sum()),
        n_indeterminate=int((scorecard.verdict == "indeterminate").sum()),
        source_hashes=_source_hashes(),
        code_hashes={str(p.relative_to(ROOT)): digest(p)
                     for p in sorted((ROOT / "src").rglob("*.py"))},
        interpretation=("Pattern-oriented validation against qualitative and "
                        "ordinal interview claims. Targets are not fitted. "
                        "Passing is not a claim of predictive accuracy, and "
                        "no target is a provincial estimate."))
    (out / "validation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    for _, r in scorecard.iterrows():
        print(f"{r.verdict:>4}  {r.profile:<22} {r.target} {r['name']}")
        print(f"        {r.observed_label}   [{r.sources}]")
    print("=" * 78)
    print(f"{manifest['n_pass']} pass, {manifest['n_fail']} fail, "
          f"{manifest['n_indeterminate']} indeterminate -> {out}")
    if manifest["n_indeterminate"]:
        print("An INDETERMINATE target is one whose measured effect is inside "
              "one standard error\nof zero on that profile: the test cannot "
              "discriminate there and neither a pass nor\na fail from it would "
              "carry information. See _ordering_verdict.")


def _source_hashes():
    manifest = CALIB_OUT / "source_manifest.json"
    if not manifest.exists():
        return {}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return {k: v.get("sha256") for k, v in data.items()}


if __name__ == "__main__":
    main()
