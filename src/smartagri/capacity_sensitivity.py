"""Is the policy RANKING robust to the two least-anchored capacity numbers?

Run from src: python -m smartagri.capacity_sensitivity --reps 3

`initial_capacity_coverage` and the small-season `service_intensity` are the
two weakest numbers in model_params.yaml. Coverage is calibrated on an
inference (plains mechanisation ~= 94 per cent implies high fulfilment on
bought services) rather than a measurement; the slack-season intensity is
analyst-selected between "all sits idle" and parity.

The decision-relevant question is NOT whether the levels move -- they will,
and a sweep that only reported levels would be answering the easy question.
It is whether the ORDERING of policy scenarios survives, because the ordering
is what the model is used to say. If capacity expansion ranks first across
the whole plausible range, the weak calibration does not threaten the
conclusion and that can be stated. If the ordering flips, the conclusion is
conditional on a number nobody measured, and that has to be stated instead.

Reports, per grid point:
  * Spearman rank correlation of scenario mitigation against the reference
    specification's ranking;
  * whether the top-2 scenarios are the same set as the reference;
  * the levels, so the magnitude sensitivity is visible alongside.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from smartagri.model import CONFIG_DIR, SmartAgriModel, load_configs

ROOT = CONFIG_DIR.parent
OUT = ROOT / "outputs" / "capacity_sensitivity"

SCENARIOS = ["baseline", "subsidy", "voucher", "voucher_plus_capacity",
             "training_maintenance", "warning_response", "insurance",
             "mountain_equity", "integrated"]

REFERENCE = (1.18, 0.45)          # the calibrated specification (v0.4.4)


def _write(cfg, path):
    import yaml
    path.mkdir(parents=True, exist_ok=True)
    for key, name in (("params", "model_params.yaml"), ("tech", "technologies.yaml"),
                      ("disrupt", "disruptions.yaml"), ("policy", "policies.yaml")):
        (path / name).write_text(
            yaml.safe_dump(cfg[key], allow_unicode=True, sort_keys=False),
            encoding="utf-8")


def run_point(base, coverage, intensity, seeds, n_farmers, seasons, tmp):
    cfg = copy.deepcopy(base)
    cfg["params"]["sd"]["stocks"]["service_capacity"][
        "initial_capacity_coverage"] = float(coverage)
    profile = cfg["params"]["production"]["crop_calendar"].get("season_profile")
    if profile and len(profile) > 1:
        # the peak season stays at 1.0; every other season takes the swept value
        for entry in profile[1:]:
            entry["service_intensity"] = float(intensity)
    path = tmp / f"c{int(coverage*100)}_i{int(intensity*100)}"
    _write(cfg, path)
    rows, per_seed = [], []
    for scenario in SCENARIOS:
        vals = []
        for seed in seeds:
            m = SmartAgriModel(scenario, seed=seed, config_dir=path,
                               n_farmers=n_farmers, seasons=seasons)
            m.run()
            df = m.to_dataframe()
            hi = df.service_intensity.max() if "service_intensity" in df else 1.0
            peak = df[(df.service_intensity >= hi - 1e-9) & (df.season > 1)] \
                if "service_intensity" in df else df
            vals.append(dict(
                mitigation_rate=float(df.mitigation_rate.mean()),
                effective_use_rate=float(df.effective_use_rate.mean()),
                peak_wait_days=float(peak.mean_wait_days.mean()),
                fulfilment_plain=float(peak.fulfilment_plain.mean())
                if "fulfilment_plain" in df else float("nan"),
            ))
            per_seed.append(dict(vals[-1], coverage=coverage, intensity=intensity,
                                 scenario=scenario, seed=seed))
        row = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
        row.update(coverage=coverage, intensity=intensity, scenario=scenario)
        rows.append(row)
    return rows, per_seed


VOUCHER_PACKAGES = {"voucher", "voucher_plus_capacity", "integrated"}


def seed_level_robustness(raw: pd.DataFrame, best: str, runner_up: str) -> dict:
    """Per grid point, how much of the ordering survives seed noise.

    Scenarios share seeds, so the comparison is paired. Reports the share of
    seeds on which a voucher-containing package is best, and the paired
    best-minus-runner-up mitigation difference with a normal 95% interval."""
    wide = raw.pivot_table(index="seed", columns="scenario", values="mitigation_rate")
    winners = wide.idxmax(axis=1)
    diff = wide[best] - wide[runner_up]
    n = len(diff)
    half = 1.96 * diff.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return dict(seeds=n,
                voucher_best_share=round(float(winners.isin(VOUCHER_PACKAGES).mean()), 3),
                best_share=round(float((winners == best).mean()), 3),
                runner_up=runner_up,
                best_minus_runner_up=round(float(diff.mean()), 5),
                best_minus_runner_up_half95=round(float(half), 5),
                best_separated=bool(n > 1 and diff.mean() - half > 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--farmers", type=int, default=150)
    ap.add_argument("--seasons", type=int, default=12)
    ap.add_argument("--coverage", default="0.85,1.00,1.18,1.40")
    ap.add_argument("--intensity", default="0.25,0.45,0.70")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--profile", default=None,
                    help="interview profile to sweep under; default is the "
                         "bare default specification, which carries NO "
                         "settlement friction, disclosure cost or provider "
                         "entry. Since the settlement friction is the largest "
                         "mechanism in the model, a ranking established on "
                         "the default is not evidence about the ranking under "
                         "a profile.")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(ROOT))
    from webapp.contract_cache import install
    install()

    out = args.out.resolve()
    if args.profile:
        out = out / args.profile
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    base = load_configs(CONFIG_DIR)
    if args.profile:
        from evidence.interview_calibration import profile_configs
        got = profile_configs()
        if args.profile not in got:
            raise SystemExit("unknown profile: " + args.profile)
        base = got[args.profile]
        print("sweeping under profile:", args.profile)
    else:
        print("sweeping under the DEFAULT specification (no interview "
              "mechanisms active)")
    seeds = [20260910 + i for i in range(args.reps)]
    coverages = [float(x) for x in args.coverage.split(",")]
    intensities = [float(x) for x in args.intensity.split(",")]

    started = time.time()
    rows, raw_rows = [], []
    for cov, inten in itertools.product(coverages, intensities):
        point, point_raw = run_point(base, cov, inten, seeds, args.farmers,
                                     args.seasons, tmp)
        rows.extend(point)
        raw_rows.extend(point_raw)
        print(f"  done coverage={cov} intensity={inten} "
              f"({time.time()-started:.0f}s)", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / "capacity_sensitivity.csv", index=False)
    raw = pd.DataFrame(raw_rows)
    raw.to_csv(out / "capacity_sensitivity_raw.csv", index=False)

    ref = d[(d.coverage == REFERENCE[0]) & (d.intensity == REFERENCE[1])]
    if ref.empty:
        raise SystemExit(f"Reference point {REFERENCE} not in the sweep")
    ref = ref.set_index("scenario").mitigation_rate
    ref_rank = ref.rank(ascending=False)
    ref_top2 = set(ref.sort_values(ascending=False).head(2).index)

    summary = []
    for (cov, inten), grp in d.groupby(["coverage", "intensity"]):
        g = grp.set_index("scenario").mitigation_rate.reindex(ref.index)
        rho = spearmanr(g.values, ref.values).statistic
        top2 = set(g.sort_values(ascending=False).head(2).index)
        base_m = grp[grp.scenario == "baseline"].mitigation_rate.iloc[0]
        ordered = g.sort_values(ascending=False).index
        best = ordered[0]
        point_raw = raw[(raw.coverage == cov) & (raw.intensity == inten)]
        summary.append(dict(
            coverage=cov, intensity=inten,
            spearman_vs_reference=round(float(rho), 4),
            top2_same_as_reference=(top2 == ref_top2),
            best_scenario=best,
            baseline_mitigation=round(base_m, 5),
            best_gain_pct=round(100 * (g.max() / base_m - 1), 1),
            peak_wait_baseline=round(float(
                grp[grp.scenario == "baseline"].peak_wait_days.iloc[0]), 2),
            fulfilment_plain_baseline=round(float(
                grp[grp.scenario == "baseline"].fulfilment_plain.iloc[0]), 3),
            **seed_level_robustness(point_raw, best, ordered[1]),
        ))
    s = pd.DataFrame(summary).sort_values(["coverage", "intensity"])
    s.to_csv(out / "ranking_robustness.csv", index=False)

    n_same = int(s.top2_same_as_reference.sum())
    manifest = dict(
        reference=dict(coverage=REFERENCE[0], intensity=REFERENCE[1]),
        profile=args.profile or "default specification",
        seeds=seeds, n_farmers=args.farmers, seasons=args.seasons,
        grid_points=len(s), top2_invariant_points=n_same,
        min_spearman=float(s.spearman_vs_reference.min()),
        voucher_best_points=int(s.best_scenario.isin(VOUCHER_PACKAGES).sum()),
        best_separated_points=int(s.best_separated.sum()),
        min_voucher_best_share=float(s.voucher_best_share.min()),
        elapsed_seconds=round(time.time() - started, 1),
        interpretation=("Rank robustness of the policy ordering to the two "
                        "least-anchored capacity parameters. Levels are "
                        "expected to move; the question is the ordering."))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                       encoding="utf-8")

    print("\n" + "=" * 78)
    print(s.to_string(index=False))
    print("=" * 78)
    print(f"top-2 set unchanged at {n_same}/{len(s)} grid points; "
          f"minimum Spearman vs reference {s.spearman_vs_reference.min():.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
