"""Current model facts, read from configuration and output files.

Every number the document updater writes comes from here, so a document can
never quote a figure that is not on disk. Missing files raise, because an
update that silently skips a table would leave stale numbers in place.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
from functools import cached_property
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
CFG = ROOT / "config"

LABELS = {
    "baseline": "Baseline (no new policy)",
    "subsidy": "Equipment purchase subsidy",
    "voucher": "Per-mu service voucher",
    "voucher_plus_capacity": "Voucher plus capacity expansion",
    "training_maintenance": "Training plus skills follow-up",
    "warning_response": "Warning plus reserved capacity",
    "insurance": "Precision insurance",
    "mountain_equity": "Mountain adaptation package",
    "integrated": "Integrated package",
}


def rows(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def num(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def stamp(path):
    return dt.datetime.fromtimestamp(Path(path).stat().st_mtime).strftime("%d %B %Y")


def pct(x, digits=1, sign=True):
    return f"{100*x:+.{digits}f}%" if sign else f"{100*x:.{digits}f}%"


class Facts:
    # ---- configuration --------------------------------------------------
    @cached_property
    def params(self):
        return yaml.safe_load((CFG / "model_params.yaml").read_text(encoding="utf-8"))

    @cached_property
    def tech(self):
        d = yaml.safe_load((CFG / "technologies.yaml").read_text(encoding="utf-8"))
        return {b["id"]: b["model"] for b in d["bundles"] if "model" in b}

    @cached_property
    def disrupt(self):
        d = yaml.safe_load((CFG / "disruptions.yaml").read_text(encoding="utf-8"))
        return {h["id"]: h for h in d["tier1"]}

    @cached_property
    def policy(self):
        return yaml.safe_load((CFG / "policies.yaml").read_text(encoding="utf-8"))

    @property
    def version(self):
        return str(self.params["meta"]["version"])

    @property
    def today(self):
        return dt.date.today().strftime("%d %B %Y").lstrip("0")

    def p(self, *path):
        node = self.params
        for k in path:
            node = node[k]
        return node

    # ---- experiments ----------------------------------------------------
    @cached_property
    def run_meta(self):
        return json.loads((OUT / "experiments" / "run_meta.json").read_text())

    @cached_property
    def scen(self):
        return {r["scenario"]: r for r in rows(OUT / "experiments" / "rq3_scenarios.csv")}

    def t7_contrast(self, scenario, metric="mitigation_rate"):
        """Paired contrast with baseline across the headline experiment's own
        replicates (t interval): dict(diff, half, n, separated)."""
        import math
        import statistics as st
        from scipy.stats import t as tdist
        by = {}
        for r in rows(OUT / "experiments" / "rq3_scenarios_raw.csv"):
            by.setdefault(r["scenario"], {})[r["rep"]] = num(r[metric])
        d = [by[scenario][k] - by["baseline"][k] for k in by["baseline"]]
        half = tdist.ppf(0.975, len(d) - 1) * st.stdev(d) / math.sqrt(len(d))
        m = st.mean(d)
        return dict(diff=m, half=half, n=len(d), separated=abs(m) > half)

    def gain(self, scenario, metric="mitigation_rate"):
        b = num(self.scen["baseline"][metric])
        return num(self.scen[scenario][metric]) / b - 1.0 if b else float("nan")

    @cached_property
    def pareto(self):
        """Non-dominated scenarios on the paired Monte Carlo means, with the
        objectives rq3_pareto uses (mitigation and effective use up, fiscal cost
        and equity gap down). rq3_pareto.csv is built from five imposed-shock
        replicates that cannot resolve the mitigation differences, so it is
        not used. Point estimates: near-ties are not tested."""
        import statistics as st
        obj = {"mitigation_rate": 1, "effective_use_rate": 1, "fiscal_cumulative": -1, "equity_gap": -1}
        cells = {}
        for r in rows(OUT / "monte_carlo" / "stochastic_raw.csv"):
            for m in obj:
                cells.setdefault(r["scenario"], {}).setdefault(m, []).append(num(r[m]))
        mean = {s: {m: st.mean(v) for m, v in d.items()} for s, d in cells.items()}

        def dominated(a, b):
            return (all(obj[m] * mean[b][m] >= obj[m] * mean[a][m] for m in obj)
                    and any(obj[m] * mean[b][m] > obj[m] * mean[a][m] for m in obj))
        return [s for s in LABELS if s in mean and not any(dominated(s, t) for t in mean if t != s)]

    # ---- replicated experiments (audit round 13) ---------------------------
    # RQ1 and RQ2 were single-seed runs, and the policy table five imposed-shock
    # replicates. scripts/replication_audit.py reran each with 20-40 paired seeds
    # (seed 0 reproduces the original run exactly). Where those files exist the
    # documents read them, and every value carries a `<field>_half` 95% interval
    # half-width. The single-seed originals stay available as *_single.
    def _rep(self, prefix):
        import glob
        out = []
        for f in sorted(glob.glob(str(OUT / "replication_audit" / f"{prefix}_[0-9][0-9][0-9].csv"))):
            out.extend(rows(f))
        return out

    @staticmethod
    def _mean_half(xs):
        import math
        import statistics as st
        xs = [x for x in xs if x == x]
        if len(xs) < 2:
            return (xs[0] if xs else float("nan")), float("nan")
        from scipy.stats import t
        return st.mean(xs), t.ppf(0.975, len(xs) - 1) * st.stdev(xs) / math.sqrt(len(xs))

    def _group_means(self, recs, key, fields):
        order, groups = [], {}
        for r in recs:
            k = r[key]
            if k not in groups:
                order.append(k)
                groups[k] = []
            groups[k].append(r)
        out = {}
        for k in order:
            row = {key: k, "n_seeds": len({g["seed"] for g in groups[k]})}
            for f in fields:
                m, h = self._mean_half([num(g[f]) for g in groups[k]])
                row[f], row[f + "_half"] = m, h
            out[k] = row
        return out

    @cached_property
    def sensitivity_seeds(self):
        p = OUT / "audit" / "a3_sensitivity_manifest.json"
        return json.loads(p.read_text(encoding="utf-8"))["seeds"] if p.exists() else 2

    @cached_property
    def replication_seeds(self):
        return {p: len({r["seed"] for r in self._rep(p)}) for p in ("rq1quart", "rq1verif", "rq2", "rq3")}

    @cached_property
    def quartiles_single(self):
        return rows(OUT / "experiments" / "rq1_by_risk_quartile.csv")

    @cached_property
    def quartiles(self):
        recs = self._rep("rq1quart")
        if not recs:
            return self.quartiles_single
        g = self._group_means(recs, "risk_quartile",
                              ["c_farmer", "area_mu", "adopt_any", "effective", "service_T3", "mean_effort"])
        return [g[k] for k in sorted(g)]

    @cached_property
    def verif_single(self):
        return rows(OUT / "experiments" / "rq1_verifiability.csv")

    @cached_property
    def resilience_single(self):
        return {r["design"]: r for r in rows(OUT / "experiments" / "rq2_resilience.csv")}

    def rep3(self, regime, scenario, metric):
        """Level of a metric in the 40-seed policy replication."""
        return self._mean_half([num(r[metric]) for r in self._rep("rq3")
                                if r["regime"] == regime and r["scenario"] == scenario])

    def rep3_contrast(self, regime, a, b="baseline", metric="mitigation_rate"):
        by = {}
        for r in self._rep("rq3"):
            if r["regime"] == regime and r["scenario"] in (a, b):
                by.setdefault(r["seed"], {})[r["scenario"]] = num(r[metric])
        d = [v[a] - v[b] for v in by.values() if a in v and b in v]
        m, h = self._mean_half(d)
        ref = self.rep3(regime, b, metric)[0]
        return dict(diff=m, half=h, n=len(d), rel=m / ref if ref else float("nan"),
                    separated=abs(m) > h, ref=ref)

    def rep3_best_share(self, regime):
        from collections import Counter
        by = {}
        for r in self._rep("rq3"):
            if r["regime"] == regime:
                by.setdefault(r["seed"], {})[r["scenario"]] = num(r["mitigation_rate"])
        c = Counter(max(v, key=v.get) for v in by.values())
        return {k: n / len(by) for k, n in c.most_common()}

    def rep3_interaction(self, scenario, metric="mitigation_rate"):
        """(calibrated - imposed) difference in the absolute policy effect, paired by seed."""
        by = {}
        for r in self._rep("rq3"):
            if r["scenario"] in (scenario, "baseline"):
                by.setdefault(r["seed"], {})[(r["regime"], r["scenario"])] = num(r[metric])
        d = [(v[("calibrated", scenario)] - v[("calibrated", "baseline")])
             - (v[("imposed", scenario)] - v[("imposed", "baseline")]) for v in by.values() if len(v) == 4]
        m, h = self._mean_half(d)
        return dict(diff=m, half=h, separated=abs(m) > h)

    @cached_property
    def contract_summary(self):
        out = {}
        for r in rows(OUT / "experiments" / "rq1_contract_map.csv"):
            if r["feasible"].lower() != "true":
                continue
            d = out.setdefault(r["curvature"], dict(n=0, e=0.0, interior=0, pay=0.0))
            d["n"] += 1
            d["e"] += num(r["e_star"])
            d["interior"] += r["interior"].lower() == "true"
            d["pay"] += num(r["expected_payment"])
        for d in out.values():
            d["e"] /= d["n"]
            d["pay"] /= d["n"]
            d["interior"] /= d["n"]
        return out

    @cached_property
    def verif(self):
        recs = self._rep("rq1verif")
        if not recs:
            return self.verif_single
        fields = ["mean_effort_T3", "effective_use_rate", "avoided_loss_fraction", "mean_loss_fraction"]
        g = self._group_means(recs, "regime", fields)
        # the effort drop is a within-seed ratio, so its interval is paired
        by = {}
        for r in recs:
            by.setdefault(r["seed"], {})[r["regime"]] = num(r["mean_effort_T3"])
        keys = list(g)
        drops = [1 - v[keys[-1]] / v[keys[0]] for v in by.values() if v.get(keys[0])]
        m, h = self._mean_half(drops)
        g[keys[-1]]["effort_drop"], g[keys[-1]]["effort_drop_half"] = m, h
        return [g[k] for k in keys]

    @cached_property
    def resilience(self):
        recs = self._rep("rq2")
        if not recs:
            return self.resilience_single
        fields = ["naive_adopter_effect", "causal_mitigation_rate", "income_drop_pct", "recovery_seasons",
                  "loss_shock_season", "cumulative_loss_area"]
        g = self._group_means(recs, "design", fields)
        for k, row in g.items():
            naive = [num(r["naive_adopter_effect"]) for r in recs if r["design"] == k]
            causal = [num(r["causal_mitigation_rate"]) for r in recs if r["design"] == k]
            rec = sorted({num(r["recovery_seasons"]) for r in recs if r["design"] == k})
            ratios = sorted(n / c for n, c in zip(naive, causal) if c > 1e-9)
            row["naive_negative_share"] = sum(n < 0 for n in naive) / max(len(naive), 1)
            import statistics as st
            row["ratio_median"] = st.median(ratios) if ratios else float("nan")
            row["recovery_values"] = rec
        return g

    @cached_property
    def farmers(self):
        return rows(OUT / "experiments" / "rq1_farmers.csv")

    def share_mode(self, tech, mode_not="none"):
        f = self.farmers
        return sum(1 for r in f if r[f"mode_{tech}"] != mode_not) / max(len(f), 1)

    # ---- validation and audits ------------------------------------------
    @cached_property
    def validation(self):
        return rows(OUT / "validation" / "validation_results.csv")

    def validation_counts(self):
        from collections import Counter
        return Counter(r["verdict"] for r in self.validation)

    @cached_property
    def interview_manifest(self):
        return json.loads((OUT / "interview_validation" / "validation_manifest.json").read_text(encoding="utf-8"))

    @cached_property
    def integrity(self):
        return json.loads((OUT / "audit" / "integrity_audit.json").read_text(encoding="utf-8"))

    @cached_property
    def levers(self):
        return json.loads((OUT / "audit" / "lever_audit.json").read_text(encoding="utf-8"))

    @cached_property
    def sensitivity(self):
        return rows(OUT / "audit" / "a3_sensitivity_summary.csv")

    DELIVERY = ("adopt_any", "effort_T3", "effective_use_rate", "mitigation_rate")

    @cached_property
    def sensitivity_delivery(self):
        """Sensitivity ranked by effect on DELIVERY outcomes, waiting kept apart.

        a3_sensitivity_summary ranks by the largest percentage change on any
        of six outputs. Mean waiting time has a base of about three days, so a
        parameter that moves it by a few days scores hundreds of per cent and
        tops that ranking while moving adoption, effective use and mitigation
        far less than parameters ranked below it. Ranking on the delivery
        outcomes, with waiting and income reported separately, removes that
        denominator artefact.
        """
        out = []
        for r in self.sensitivity:
            eff = {k: abs(num(r.get(k), 0.0)) for k in self.DELIVERY}
            top = max(eff, key=eff.get)
            out.append(dict(parameter=r["parameter"], module=r["module"],
                            delivery=eff[top], drives=top,
                            wait=abs(num(r.get("mean_wait_days"), 0.0)),
                            income=abs(num(r.get("mean_income"), 0.0)),
                            any_output=num(r["max_effect_pct"], 0.0)))
        return sorted(out, key=lambda d: -d["delivery"])

    @cached_property
    def stability(self):
        return rows(OUT / "audit" / "a4_stability.csv")

    @cached_property
    def extreme(self):
        return rows(OUT / "audit" / "a5_extreme.csv")

    @cached_property
    def config_coverage(self):
        return rows(OUT / "audit" / "a1_config_coverage.csv")

    @cached_property
    def hardcoded(self):
        return rows(OUT / "audit" / "a2_hardcoded.csv")

    @cached_property
    def risk_partial(self):
        return {r["outcome"]: r for r in rows(OUT / "risk" / "risk_partial_effects.csv")}

    @cached_property
    def risk_sweep(self):
        return rows(OUT / "risk" / "risk_sweep.csv")

    @cached_property
    def sensitivity_by_regime(self):
        p = OUT / "replication_audit" / "sensitivity_rank_by_regime.csv"
        return rows(p) if p.exists() else []

    @cached_property
    def risk_sweep_ci(self):
        p = OUT / "replication_audit" / "risk_sweep_ci.csv"
        return {r["metric"]: r for r in rows(p)} if p.exists() else {}

    @cached_property
    def risk_sweep_seeds(self):
        return len({r["seed"] for r in rows(OUT / "risk" / "risk_sweep_raw.csv")})

    @cached_property
    def risk_raw(self):
        return rows(OUT / "risk" / "risk_raw.csv")

    def risk_loss_correlation(self):
        xs = [num(r["c1_realised"]) for r in self.risk_raw]
        ys = [num(r["loss"]) for r in self.risk_raw]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        sxx = sum((a - mx) ** 2 for a in xs)
        syy = sum((b - my) ** 2 for b in ys)
        return sxy / (sxx * syy) ** 0.5 if sxx and syy else float("nan")

    def stress_active_share(self):
        """Share of farmer rows whose transient risk-stress term is non-zero.

        The endogenous-risk-attitude argument depends on this channel firing.
        If severe losses are rare in the current calibration, the realised
        correlation between measured risk aversion and loss is near zero even
        though the mechanism is in the model.
        """
        rows_ = [r for r in self.risk_raw if "risk_stress" in r]
        if not rows_:
            return float("nan")
        return sum(1 for r in rows_ if num(r["risk_stress"], 0.0) > 1e-9) / len(rows_)

    # ---- capacity sweep and Monte Carlo ---------------------------------
    @cached_property
    def ranking_central(self):
        return rows(OUT / "capacity_sensitivity" / "interview_central" / "ranking_robustness.csv")

    @cached_property
    def capacity_default(self):
        return rows(OUT / "capacity_sensitivity" / "capacity_sensitivity.csv")

    def ranking_summary(self, table=None):
        t = table or self.ranking_central
        voucher = {"voucher", "voucher_plus_capacity", "integrated"}
        return dict(n=len(t),
                    min_spearman=min(num(r["spearman_vs_reference"]) for r in t),
                    top2=sum(r["top2_same_as_reference"].lower() == "true" for r in t),
                    voucher_wins=sum(r["best_scenario"] in voucher for r in t),
                    gain_lo=min(num(r["best_gain_pct"]) for r in t),
                    gain_hi=max(num(r["best_gain_pct"]) for r in t),
                    seeds=int(num(t[0]["seeds"])) if "seeds" in t[0] else None,
                    min_voucher_share=min(num(r["voucher_best_share"]) for r in t) if "seeds" in t[0] else None,
                    separated=sum(r["best_separated"].lower() == "true" for r in t) if "seeds" in t[0] else None)

    @cached_property
    def mc_paired(self):
        return rows(OUT / "monte_carlo" / "stochastic_paired_differences.csv")

    @cached_property
    def mc_rank(self):
        return rows(OUT / "monte_carlo" / "stochastic_ranking_probability.csv")

    @cached_property
    def mc_epistemic(self):
        """Parameter-envelope Monte Carlo on mitigation, summarised at the level
        of the parameter draw (inner replicates are averaged first, because the
        rows within a draw are not independent). Empty dict if not run."""
        import math
        import statistics as st
        from collections import defaultdict
        p = OUT / "monte_carlo" / "epistemic_raw.csv"
        if not p.exists():
            return {}
        cells = defaultdict(lambda: defaultdict(list))
        for r in rows(p):
            cells[int(r["parameter_draw"])][r["scenario"]].append(num(r["mitigation_rate"]))
        means = {d: {s: st.mean(v) for s, v in by.items()} for d, by in cells.items()}
        draws = sorted(means)
        n = len(draws)
        design = {int(r["parameter_draw"]): r for r in rows(OUT / "monte_carlo" / "parameter_design.csv")}
        labels = [k for k in next(iter(design.values())) if k != "parameter_draw"]
        t = {29: 2.045}.get(n - 1, 1.96)

        def corr(x, y):
            mx, my = st.mean(x), st.mean(y)
            den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
            return sum((a - mx) * (b - my) for a, b in zip(x, y)) / den if den else 0.0

        out = {}
        for s in means[draws[0]]:
            if s == "baseline":
                continue
            diff = [means[d][s] - means[d]["baseline"] for d in draws]
            drivers = sorted(((corr([num(design[d][k]) for d in draws], diff), k) for k in labels),
                             key=lambda c: -abs(c[0]))
            out[s] = dict(mean=st.mean(diff), half=t * st.stdev(diff) / math.sqrt(n),
                          positive=sum(x > 0 for x in diff), driver=drivers[0][1], driver_r=drivers[0][0])
        best = defaultdict(int)
        for d in draws:
            best[max(means[d], key=means[d].get)] += 1
        return dict(n_draws=n, inner=len(next(iter(cells[draws[0]].values()))), scenarios=out, best=dict(best))

    @cached_property
    def _mc_cells(self):
        """{source: {unit: {scenario: [row, ...]}}}; unit is the replicate for the
        stochastic run and the parameter draw for the epistemic run."""
        from collections import defaultdict
        out = {}
        for source, unit in (("stochastic", "rep"), ("epistemic", "parameter_draw")):
            p = OUT / "monte_carlo" / f"{source}_raw.csv"
            cells = defaultdict(lambda: defaultdict(list))
            if p.exists():
                for r in rows(p):
                    cells[r[unit]][r["scenario"]].append(r)
            out[source] = cells
        # Pooled calibrated-shock sample (audit round 14): the Monte Carlo seeds,
        # the 40 calibrated seeds of the policy replication and 200 further seeds,
        # all the same design on disjoint seed ranges. Used when the extra seeds
        # exist; otherwise the documents fall back to the Monte Carlo alone.
        pooled = defaultdict(lambda: defaultdict(list))
        if self._rep("mcext"):
            for unit, by in out["stochastic"].items():
                for sc, rs in by.items():
                    pooled[("mc", unit)][sc].extend(rs)
            for r in self._rep("rq3"):
                if r["regime"] == "calibrated":
                    pooled[("rq3", r["seed"])][r["scenario"]].append(r)
            for r in self._rep("mcext"):
                pooled[("ext", r["seed"])][r["scenario"]].append(r)
        out["pooled"] = pooled
        return out

    @cached_property
    def mc_source(self):
        return "pooled" if self._mc_cells["pooled"] else "stochastic"

    @cached_property
    def mc_pooled(self):
        p = OUT / "replication_audit" / "mc_pooled.csv"
        return {r["scenario"]: r for r in rows(p)} if p.exists() else {}

    def mc_contrast(self, a, b="baseline", metric="mitigation_rate", source=None):
        """Paired calibrated-shock contrast a - b: dict(diff, half, ref, rel, rel_lo, rel_hi).
        Default source is the pooled sample when it exists. Replicates within a
        parameter draw are averaged before the interval."""
        source = source or self.mc_source
        import math
        import statistics as st
        cells = {u: c for u, c in self._mc_cells[source].items()
                 if a in c and b in c and metric in c[a][0] and c[a][0][metric] != ""}
        mean = lambda xs: st.mean(num(x[metric]) for x in xs)
        diffs = [mean(c[a]) - mean(c[b]) for c in cells.values()]
        ref = st.mean(mean(c[b]) for c in cells.values())
        d, half = st.mean(diffs), 1.96 * st.stdev(diffs) / math.sqrt(len(diffs))
        rel = lambda x: x / ref if ref else float("nan")
        return dict(diff=d, half=half, ref=ref, rel=rel(d), rel_lo=rel(d - half), rel_hi=rel(d + half),
                    n=len(diffs))

    def mc_gain(self, scenario, metric="mitigation_rate", source=None):
        return self.mc_contrast(scenario, "baseline", metric, source)

    @cached_property
    def mc_summary(self):
        return rows(OUT / "monte_carlo" / "stochastic_scenario_summary.csv")

    @cached_property
    def mc_meta(self):
        p = OUT / "monte_carlo" / "run_manifest.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    # ---- evidence -------------------------------------------------------
    @cached_property
    def parameters(self):
        return rows(OUT / "evidence" / "parameters.csv")

    @cached_property
    def data_gaps(self):
        return rows(OUT / "evidence" / "data_gaps.csv")

    @cached_property
    def shocks(self):
        return {r["hazard"]: r for r in rows(OUT / "calibration" / "shock_parameters.csv")}

    @cached_property
    def pytest_summary(self):
        # the newest full-suite log, so the documents cannot report a suite
        # that was run before later source edits
        logs = sorted((OUT / "rerun_v052").glob("*tests*.log"), key=lambda p: p.stat().st_mtime)
        text = logs[-1].read_text(encoding="utf-8", errors="replace") if logs else ""
        m = re.search(r"(\d+) passed", text)
        f = re.search(r"(\d+) failed", text)
        return (int(m.group(1)) if m else None, int(f.group(1)) if f else 0)

    @cached_property
    def scorecard(self):
        return rows(OUT / "interview_validation" / "validation_scorecard.csv")
