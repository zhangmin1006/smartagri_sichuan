"""Audit round 13: replication adequacy of the single-design analyses.

Round 12 found that the headline policy table (five replicates, imposed shock
mix) could not resolve any of its mitigation contrasts. This driver asks the
same question of the other analyses the documents quote, by rerunning each
with many paired seeds and reporting intervals:

  sensitivity  A3 one-at-a-time sensitivity (2 seeds, one imposed shock
               sequence): are the parameter RANKS stable across seeds?
  rq1          risk-quartile adoption gradient and the verifiability
               experiment (one seed each)
  rq2          controlled-shock resilience: income drop, recovery, naive
               versus causal effect (one seed)
  rq3          policy scenarios under BOTH shock regimes on the same seeds:
               intervals for exit, peak wait and income p10, which the
               Monte Carlo does not record, and a regime-by-policy
               interaction test for the warning package

It calls the model's own experiment functions with different seeds and writes
per-seed rows to outputs/replication_audit/<part>_<first seed>.csv, so parts
and seed chunks can run in parallel. `--summarise` combines them.

    python -m smartagri.replication --all --workers 13     # every part, in parallel
    python -m smartagri.replication --part rq3 --seed-start 0 --seed-count 10
    python -m smartagri.replication --summarise

Audit round 14 moved this from scripts/ into the package and added three parts:

  sensitivitycal  the A3 design under the calibrated shock process instead of
                  the imposed sequence, because round 13 found policy effects
                  depend on the shock regime and the ranking sets data priorities
  risksweep       the population risk-aversion sweep (3 seeds before)
  mcext           200 further calibrated-shock seeds for every policy scenario,
                  a third independent sample for the Monte Carlo cross-check

`smartagri.experiments` still writes single-seed RQ1/RQ2 and five-replicate RQ3
files quickly for development; the replicated results the documents report
come from here.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import OUTPUTS, SENSITIVITY_SPEC, _run_once, _shock_design
from .experiments import rq1_adoption_and_effort, rq1_verifiability_experiment, rq2_resilience
from .model import CONFIG_DIR, SmartAgriModel
from .risk_analysis import sweep_rows

ROOT = CONFIG_DIR.parent

OUT = ROOT / "outputs" / "replication_audit"
DELIVERY = ("adopt_any", "effort_T3", "effective_use_rate", "mitigation_rate")


# ---------------------------------------------------------------------------
def part_sensitivity(seeds, n_farmers=150, seasons=6, calibrated=False):
    """The A3 design exactly (imposed sequence seed 99, 150 x 6), one row per
    seed x parameter x direction, so only the seed varies."""
    design = None if calibrated else _shock_design(seasons)
    name = "sensitivitycal" if calibrated else "sensitivity"
    rows = []
    for seed in seeds:
        base = _run_once([], n_farmers, seasons, 41 + seed, design)
        for label, path, lo, mid, hi, module in SENSITIVITY_SPEC:
            for tag, val in (("low", lo), ("high", hi)):
                res = _run_once([(path, val)], n_farmers, seasons, 41 + seed, design)
                for out in OUTPUTS:
                    b = base[out]
                    rows.append(dict(seed=seed, parameter=label, module=module, direction=tag,
                                     output=out, base=b, value=res[out],
                                     pct_change_out=100 * (res[out] - b) / abs(b) if abs(b) > 1e-9 else np.nan))
        print(f"{name} seed {seed} done", flush=True)
    return pd.DataFrame(rows)


def part_rq1(seeds, n_farmers=500, seasons=12):
    q, v = [], []
    for seed in seeds:
        r1 = rq1_adoption_and_effort(n_farmers, seasons, seed=11 + seed * 7919)
        q.append(r1["by_risk"].assign(seed=seed))
        v.append(rq1_verifiability_experiment(n_farmers, seasons, seed=13 + seed * 7919).assign(seed=seed))
        print(f"rq1 seed {seed} done", flush=True)
    quart = pd.concat(q, ignore_index=True)
    quart["risk_quartile"] = quart["risk_quartile"].astype(str)
    return quart, pd.concat(v, ignore_index=True)


def part_rq2(seeds, n_farmers=500):
    out = []
    for seed in seeds:
        out.append(rq2_resilience(n_farmers, seed=17 + seed * 7919)["summary"].assign(seed=seed))
        print(f"rq2 seed {seed} done", flush=True)
    return pd.concat(out, ignore_index=True)


def _imposed_design(seasons, seed):
    """rq3_policies' imposed mix (D1 25%, D2 28%, D3 9%), one sequence per seed."""
    rng = np.random.default_rng(101 + seed)
    d = {}
    for s in range(1, seasons + 1):
        r = rng.random()
        d[s] = ["D1"] if r < 0.25 else ["D2"] if r < 0.53 else ["D3"] if r < 0.62 else []
    return d


def part_rq3(seeds, n_farmers=500, seasons=12):
    scenarios = [s["key"] for s in SmartAgriModel("baseline", n_farmers=4, seasons=1).cfg["params"]["scenarios"]]
    rows = []
    for seed in seeds:
        for regime in ("imposed", "calibrated"):
            forced = _imposed_design(seasons, seed) if regime == "imposed" else None
            for sc in scenarios:
                m = SmartAgriModel(sc, seed=90001 + seed, n_farmers=n_farmers, seasons=seasons)
                m.run(forced=forced)
                df = m.to_dataframe()
                rows.append(dict(seed=seed, regime=regime, scenario=sc,
                                 mitigation_rate=df["mitigation_rate"].mean(),
                                 effective_use_rate=df["effective_use_rate"].mean(),
                                 mean_wait_days=df["mean_wait_days"].mean(),
                                 peak_wait_days=df["mean_wait_days"].max(),
                                 income_p10=df["income_p10"].mean(),
                                 exit_rate=df["exit_rate"].iloc[-1],
                                 fiscal_cost=df["fiscal_cumulative"].iloc[-1],
                                 equity_gap=df["equity_gap"].mean()))
        print(f"rq3 seed {seed} done", flush=True)
    return pd.DataFrame(rows)


def part_sensitivitycal(seeds, n_farmers=150, seasons=6):
    """part_sensitivity under the calibrated shock process (no forced sequence).
    Same seeds, so the two regimes are paired."""
    return part_sensitivity(seeds, n_farmers, seasons, calibrated=True)


def part_risksweep(seeds, n_farmers=250, seasons=10):
    """risk_analysis.sweep's rows; seed 0-2 reproduce its three original seeds."""
    return sweep_rows(n_farmers, seasons, [11 + s for s in seeds]).assign(
        seed_index=lambda d: d.seed - 11)


MCEXT_SEED0 = 70001


def part_mcext(seeds, n_farmers=500, seasons=12):
    """Further calibrated-shock seeds for every scenario, the Monte Carlo design
    exactly (smartagri.monte_carlo._run_one) on a disjoint seed range."""
    from .monte_carlo import _run_one, _scenario_keys
    rows = []
    for seed in seeds:
        for sc in _scenario_keys():
            rows.append(dict(seed=seed, scenario=sc, **_run_one(sc, MCEXT_SEED0 + seed, n_farmers, seasons)))
        print(f"mcext seed {seed} done", flush=True)
    return pd.DataFrame(rows)


PARTS = {
    "sensitivity": (part_sensitivity, 20), "sensitivitycal": (part_sensitivitycal, 20),
    "rq1": (part_rq1, 20), "rq2": (part_rq2, 20), "rq3": (part_rq3, 40),
    "risksweep": (part_risksweep, 20), "mcext": (part_mcext, 200),
}


def run_chunk(part, seed_start, seed_count):
    """Run one seed chunk of one part and write its CSV(s). Returns the part name."""
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = list(range(seed_start, seed_start + seed_count))
    tag = f"{seed_start:03d}"
    t0 = time.time()
    if part == "rq1":
        quart, verif = part_rq1(seeds)
        quart.to_csv(OUT / f"rq1quart_{tag}.csv", index=False)
        verif.to_csv(OUT / f"rq1verif_{tag}.csv", index=False)
    else:
        PARTS[part][0](seeds).to_csv(OUT / f"{part}_{tag}.csv", index=False)
    return f"{part} seeds {seeds[0]}-{seeds[-1]} done in {(time.time() - t0) / 60:.1f} min"


def run_parallel(parts, workers, chunk=None):
    """Split each part's seeds into chunks and run them on a process pool."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    tasks = []
    for part in parts:
        total = PARTS[part][1]
        # more chunks than workers: the pool queues them, so no part starves another
        size = chunk or max(1, math.ceil(total / workers))
        tasks += [(part, s, min(size, total - s)) for s in range(0, total, size)]
    failed = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_chunk, *t): t for t in tasks}
        for f in as_completed(futures):
            try:
                print(f.result(), flush=True)
            except Exception as exc:          # report and keep the other chunks
                failed += 1
                print(f"FAILED {futures[f]}: {exc!r}", flush=True)
    return failed


# ---------------------------------------------------------------------------
def write_a3(s):
    """Write outputs/audit/a3_sensitivity_{raw,summary}.csv exactly as
    `python -m smartagri.audit --sensitivity --reps N` would, from the per-seed
    rows (seeds 41..41+N-1, the audit's own seeds and shock sequence). Seeds 0
    and 1 reproduce the 2-seed audit to 1e-11. The 2-seed files are kept
    alongside as *_2seeds.csv the first time this runs."""
    audit = ROOT / "outputs" / "audit"
    for name in ("a3_sensitivity_raw", "a3_sensitivity_summary"):
        keep = OUT / f"{name}_2seeds.csv"
        if not keep.exists():
            keep.write_bytes((audit / f"{name}.csv").read_bytes())
    raw, summary = a3_frames(s)
    raw.to_csv(audit / "a3_sensitivity_raw.csv", index=False)
    summary.to_csv(audit / "a3_sensitivity_summary.csv", index=False)
    (audit / "a3_sensitivity_manifest.json").write_text(json.dumps(dict(
        seeds=int(s.seed.nunique()), audit_seeds=[41 + int(x) for x in sorted(s.seed.unique())],
        n_farmers=150, seasons=6, shock_sequence="audit._shock_design(6, seed=99)",
        source="smartagri.replication (audit rounds 13-14), equivalent to smartagri.audit --sensitivity "
               f"--reps {int(s.seed.nunique())}"), indent=2), encoding="utf-8")


def a3_frames(s):
    """(raw, summary) in the audit's own format from per-seed sensitivity rows."""
    from .audit import summarise_sensitivity
    spec = {lab: (lo, mid, hi) for lab, _p, lo, mid, hi, _m in SENSITIVITY_SPEC}
    g = s.groupby(["parameter", "module", "direction", "output"], sort=False)[["base", "value"]].mean().reset_index()
    rows = []
    for r in g.itertuples(index=False):
        lo, mid, hi = spec[r.parameter]
        val = lo if r.direction == "low" else hi
        rel_par = (val - mid) / mid if mid else np.nan
        rel_out = (r.value - r.base) / abs(r.base) if abs(r.base) > 1e-9 else np.nan
        rows.append(dict(parameter=r.parameter, module=r.module, direction=r.direction, param_base=mid,
                         param_value=val, output=r.output, base=r.base, value=r.value,
                         pct_change_out=100 * rel_out,
                         elasticity=rel_out / rel_par if rel_par and abs(rel_par) > 1e-9 else np.nan))
    raw = pd.DataFrame(rows)
    return raw, summarise_sensitivity(raw)


def delivery_effect(frame, weights=None):
    """The audit's formula on delivery outcomes: change in the seed-MEAN output
    relative to the seed-mean base, largest over directions and outputs."""
    frame = frame[frame.output.isin(DELIVERY)]
    wt = frame.seed.map(weights) if weights is not None else pd.Series(1.0, index=frame.index)
    g = frame.assign(wt=wt, bw=frame.base * wt, vw=frame.value * wt).groupby(
        ["parameter", "direction", "output"])[["bw", "vw", "wt"]].sum()
    b, v = g.bw / g.wt, g.vw / g.wt
    return (100 * (v - b) / b.abs()).abs().groupby("parameter").max()


def rank_with_ci(s, n_boot=1000, seed=13):
    """Delivery-effect ranks with seed-bootstrap 95% rank ranges."""
    eff = delivery_effect(s).sort_values(ascending=False)
    rng = np.random.default_rng(seed)
    seeds = np.sort(s.seed.unique())
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(seeds, len(seeds), replace=True)
        boot.append(delivery_effect(s[s.seed.isin(pick)], pd.Series(pick).value_counts()).rank(ascending=False))
    boot = pd.DataFrame(boot)
    return pd.DataFrame({"effect": eff, "rank": eff.rank(ascending=False).astype(int),
                         "rank_lo": boot.quantile(0.025).reindex(eff.index),
                         "rank_hi": boot.quantile(0.975).reindex(eff.index)})


def summarise_round14(report):
    from scipy import stats
    # ---- sensitivity under both shock regimes ------------------------------
    imp, cal = _load("sensitivity"), _load("sensitivitycal")
    if not imp.empty and not cal.empty:
        raw, summary = a3_frames(cal)
        audit = ROOT / "outputs" / "audit"
        raw.to_csv(audit / "a3_sensitivity_calibrated_raw.csv", index=False)
        summary.to_csv(audit / "a3_sensitivity_calibrated_summary.csv", index=False)
        ri, rc = rank_with_ci(imp), rank_with_ci(cal)
        t = ri.add_suffix("_imposed").join(rc.add_suffix("_calibrated"), how="outer")
        t["rank_mean"] = (t.rank_imposed + t.rank_calibrated) / 2
        t = t.sort_values(["rank_mean", "effect_calibrated"], ascending=[True, False])
        t["rank_combined"] = range(1, len(t) + 1)
        t.reset_index(names="parameter").to_csv(OUT / "sensitivity_rank_by_regime.csv", index=False)
        report["sensitivity_by_regime"] = dict(
            seeds=int(cal.seed.nunique()),
            spearman=round(float(stats.spearmanr(t.rank_imposed, t.rank_calibrated).statistic), 3),
            top5_imposed=list(ri.index[:5]), top5_calibrated=list(rc.index[:5]),
            moves_over_2=t.index[(t.rank_imposed - t.rank_calibrated).abs() > 2].tolist())

    # ---- risk-aversion sweep -------------------------------------------------
    rs = _load("risksweep")
    if not rs.empty:
        risk = ROOT / "outputs" / "risk"
        for name in ("risk_sweep", "risk_sweep_raw"):
            keep = OUT / f"{name}_3seeds.csv"
            if not keep.exists() and (risk / f"{name}.csv").exists():
                keep.write_bytes((risk / f"{name}.csv").read_bytes())
        rs = rs.drop(columns=["seed_index"])
        rs.to_csv(risk / "risk_sweep_raw.csv", index=False)
        agg = rs.groupby("target_mean_c1").mean(numeric_only=True).drop(columns=["seed"]).round(4)
        agg.reset_index().to_csv(risk / "risk_sweep.csv", index=False)
        lo_t, hi_t = rs.target_mean_c1.min(), rs.target_mean_c1.max()
        rows = []
        for m in ["adopt", "effective_use", "effort_T3", "mitigation", "loss", "income_p10"]:
            w = rs.pivot_table(index="seed", columns="target_mean_c1", values=m)
            d = w[hi_t] - w[lo_t]
            c = _ci(d)
            rows.append(dict(metric=m, low=float(w[lo_t].mean()), high=float(w[hi_t].mean()), diff=c["mean"],
                             half95=c["half"], n=c["n"], positive_share=float((d > 0).mean()),
                             separated=bool(abs(c["mean"]) > c["half"])))
        pd.DataFrame(rows).to_csv(OUT / "risk_sweep_ci.csv", index=False)
        report["risk_sweep"] = rows

    # ---- three independent calibrated-shock samples -----------------------
    ext = _load("mcext")
    mc_path = ROOT / "outputs" / "monte_carlo" / "stochastic_raw.csv"
    r3 = _load("rq3")
    if not ext.empty and mc_path.exists() and not r3.empty:
        # stochastic_raw.csv has both `rep` and its own `seed` column
        samples = {"monte_carlo": pd.read_csv(mc_path).drop(columns=["seed"]).rename(columns={"rep": "seed"}),
                   "rq3_calibrated": r3[r3.regime == "calibrated"], "mcext": ext}
        wides = {k: df.pivot_table(index="seed", columns="scenario", values="mitigation_rate")
                 for k, df in samples.items()}
        base = float(np.mean(np.concatenate([w["baseline"].to_numpy() for w in wides.values()])))
        rows = []
        for sc in wides["mcext"].columns:
            if sc == "baseline":
                continue
            parts = {k: (w[sc] - w["baseline"]).to_numpy() for k, w in wides.items()}
            pooled = np.concatenate(list(parts.values()))
            c = _ci(pooled)
            rows.append(dict(scenario=sc, **{f"{k}_mean": float(v.mean()) for k, v in parts.items()},
                             **{f"{k}_n": len(v) for k, v in parts.items()},
                             pooled=c["mean"], pooled_half95=c["half"], pooled_n=c["n"],
                             pooled_rel_pct=100 * c["mean"] / base, pooled_rel_half=100 * c["half"] / base,
                             heterogeneity_p=float(stats.f_oneway(*parts.values()).pvalue)))
        pd.DataFrame(rows).sort_values("pooled", ascending=False).to_csv(OUT / "mc_pooled.csv", index=False)
        report["mc_pooled"] = dict(baseline=base, rows=rows)


def _ci(x):
    x = np.asarray(pd.Series(x).dropna(), float)
    n = len(x)
    if n < 2:
        return dict(mean=float(x.mean()) if n else np.nan, half=np.nan, n=n)
    from scipy.stats import t
    return dict(mean=float(x.mean()), half=float(t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)), n=n)


def _load(prefix):
    files = sorted(OUT.glob(f"{prefix}_[0-9][0-9][0-9].csv"))  # seed chunks only
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def summarise():
    report = {}

    # ---- sensitivity rank stability ---------------------------------------
    s = _load("sensitivity")
    if not s.empty:
        write_a3(s)
        s = s[s.output.isin(DELIVERY)]
        per_seed = (s.assign(eff=s.pct_change_out.abs())
                     .groupby(["seed", "parameter"]).eff.max().unstack())
        ranks = per_seed.rank(axis=1, ascending=False)

        pooled = delivery_effect(s).sort_values(ascending=False)
        rng = np.random.default_rng(13)
        boot = []
        seeds = per_seed.index.to_numpy()
        for _ in range(1000):
            pick = rng.choice(seeds, len(seeds), replace=True)
            w = pd.Series(pick).value_counts()
            boot.append(delivery_effect(s[s.seed.isin(pick)], w).rank(ascending=False))
        boot = pd.DataFrame(boot)
        old = pd.read_csv(OUT / "a3_sensitivity_summary_2seeds.csv")
        old_eff = old.set_index("parameter")[list(DELIVERY)].abs().max(axis=1).sort_values(ascending=False)
        table = pd.DataFrame({
            "pooled_delivery_effect_pct": pooled.round(2),
            "rank_pooled": pooled.rank(ascending=False).astype(int),
            "rank_ci_low": boot.quantile(0.025).reindex(pooled.index),
            "rank_ci_high": boot.quantile(0.975).reindex(pooled.index),
            "seed_rank_median": ranks.median().reindex(pooled.index),
            "a3_2seed_effect_pct": old_eff.reindex(pooled.index).round(2),
            "a3_2seed_rank": old_eff.rank(ascending=False).reindex(pooled.index),
        }).reset_index().rename(columns={"index": "parameter"})
        table.to_csv(OUT / "sensitivity_rank_stability.csv", index=False)
        from scipy.stats import spearmanr
        report["sensitivity"] = dict(
            seeds=int(len(seeds)),
            spearman_vs_a3=round(float(spearmanr(table.rank_pooled, table.a3_2seed_rank).statistic), 3),
            top3_pooled=list(pooled.index[:3]),
            top3_a3=list(old_eff.index[:3]),
            rank_moves_over_2=int((table.rank_pooled - table.a3_2seed_rank).abs().gt(2).sum()),
            median_rank_ci_width=float((table.rank_ci_high - table.rank_ci_low).median()),
            capacity_coverage_rank=int(table.set_index("parameter").loc["capacity coverage", "rank_pooled"]),
            capacity_coverage_rank_ci=[float(table.set_index("parameter").loc["capacity coverage", "rank_ci_low"]),
                                       float(table.set_index("parameter").loc["capacity coverage", "rank_ci_high"])],
        )

    # ---- RQ1 ---------------------------------------------------------------
    q = _load("rq1quart")
    v = _load("rq1verif")
    if not q.empty:
        qs = []
        for quart, g in q.groupby("risk_quartile"):
            for col in ("adopt_any", "effective", "service_T3", "mean_effort"):
                c = _ci(g[col])
                qs.append(dict(risk_quartile=quart, metric=col, mean=c["mean"], half95=c["half"], n=c["n"]))
        pd.DataFrame(qs).to_csv(OUT / "rq1_quartiles_ci.csv", index=False)
        piv = q.pivot_table(index="seed", columns="risk_quartile", values="adopt_any")
        grad = piv.iloc[:, -1] - piv.iloc[:, 0]
        report["rq1_quartile_gradient_adopt_Q4_minus_Q1"] = _ci(grad)
    if not v.empty:
        piv = v.pivot_table(index="seed", columns="regime", values=["mean_effort_T3", "effective_use_rate"])
        fb = piv["mean_effort_T3"]["first-best (fully verifiable)"]
        nm = piv["mean_effort_T3"]["no monitoring (shirking)"]
        report["rq1_verifiability"] = dict(
            effort_drop_share=_ci(1 - nm / fb),
            effective_use_first_best=_ci(piv["effective_use_rate"]["first-best (fully verifiable)"]),
            effective_use_partial=_ci(piv["effective_use_rate"]["partial monitoring (as configured)"]),
            effective_use_none=_ci(piv["effective_use_rate"]["no monitoring (shirking)"]))

    # ---- RQ2 ---------------------------------------------------------------
    r2 = _load("rq2")
    if not r2.empty:
        rows = []
        for design, g in r2.groupby("design", sort=False):
            if design.startswith("no shock"):
                continue
            ratio = g.naive_adopter_effect / g.causal_mitigation_rate
            rows.append(dict(
                design=design,
                income_drop_pct=_ci(g.income_drop_pct), recovery_seasons=_ci(g.recovery_seasons),
                recovery_values=sorted(g.recovery_seasons.dropna().unique().tolist()),
                causal_mitigation=_ci(g.causal_mitigation_rate), naive_effect=_ci(g.naive_adopter_effect),
                naive_minus_causal=_ci(g.naive_adopter_effect - g.causal_mitigation_rate),
                ratio_median=float(ratio.median()), ratio_iqr=[float(ratio.quantile(.25)), float(ratio.quantile(.75))],
                naive_sign_negative_share=float((g.naive_adopter_effect < 0).mean())))
        report["rq2"] = rows
        pd.json_normalize(rows).to_csv(OUT / "rq2_resilience_ci.csv", index=False)

    # ---- RQ3 ---------------------------------------------------------------
    r3 = _load("rq3")
    if not r3.empty:
        metrics = ["mitigation_rate", "effective_use_rate", "mean_wait_days", "peak_wait_days",
                   "income_p10", "exit_rate", "fiscal_cost", "equity_gap"]
        out = []
        for regime, g in r3.groupby("regime"):
            w = g.pivot_table(index="seed", columns="scenario", values=metrics)
            for sc in g.scenario.unique():
                for mtr in metrics:
                    rec = dict(regime=regime, scenario=sc, metric=mtr, level=_ci(w[mtr][sc])["mean"])
                    if sc != "baseline":
                        c = _ci(w[mtr][sc] - w[mtr]["baseline"])
                        base = w[mtr]["baseline"].mean()
                        rec.update(diff=c["mean"], half95=c["half"], n=c["n"],
                                   rel_pct=100 * c["mean"] / base if base else np.nan,
                                   separated=bool(abs(c["mean"]) > c["half"]))
                    out.append(rec)
        tab = pd.DataFrame(out)
        tab.to_csv(OUT / "rq3_both_regimes_ci.csv", index=False)
        # regime x policy interaction on mitigation, paired by seed
        inter = []
        piv = r3.pivot_table(index=["seed"], columns=["regime", "scenario"], values="mitigation_rate")
        for sc in r3.scenario.unique():
            if sc == "baseline":
                continue
            rel = lambda reg: (piv[(reg, sc)] - piv[(reg, "baseline")]) / piv[(reg, "baseline")].mean()
            c = _ci(100 * (rel("calibrated") - rel("imposed")))
            inter.append(dict(scenario=sc, calibrated_minus_imposed_pct_points=c["mean"], half95=c["half"],
                              separated=bool(abs(c["mean"]) > c["half"])))
        pd.DataFrame(inter).to_csv(OUT / "rq3_regime_interaction.csv", index=False)
        report["rq3_regime_interaction"] = inter
        report["rq3_seeds"] = int(r3.seed.nunique())

    summarise_round14(report)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(json.dumps(report, indent=2, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="smartagri.replication")
    ap.add_argument("--part", choices=sorted(PARTS))
    ap.add_argument("--parts", nargs="*", choices=sorted(PARTS),
                    help="run these parts in parallel with their default seed counts")
    ap.add_argument("--all", action="store_true", help="every part in parallel, then summarise")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=None, help="seeds per parallel chunk")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-count", type=int, default=10)
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.all or a.parts:
        failed = run_parallel(sorted(PARTS) if a.all else a.parts, a.workers, a.chunk)
        if failed:
            print(f"{failed} chunk(s) failed; not summarising", flush=True)
            return 1
        summarise()
        return 0
    if a.summarise:
        summarise()
        return 0
    print(run_chunk(a.part, a.seed_start, a.seed_count), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
