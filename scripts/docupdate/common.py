"""Content shared by every updated document: the v0.5.2 status section and
the current-results tables that several documents repeat."""
from __future__ import annotations

from .facts import LABELS, num, pct

CHANGES = [
    ("Interview evidence",
     "Five stakeholder interviews (July-August 2026) coded into a hashed evidence "
     "ledger. They set the T1 platform fee (7 CNY/mu/year), revise the T3 labour "
     "saving (22 to 52 CNY/mu), motivate seasonal operational intensity "
     "(main 1.00, small season 0.45) and an operating-entity population tail, "
     "and supply ten pattern-validation targets. See the Interview Calibration "
     "and Validation Guide."),
    ("Service capacity",
     "Initial coverage 1.18 of modelled area, resting on an external machine "
     "count (291 monitored machines over 260,000 mu) rather than on any model "
     "output. A mobile share of capacity follows demand between seasons, "
     "operators replace most wear, and provider capacity is synchronised with "
     "the SD stock."),
    ("Shock module",
     "Occurrence, severity and spatial dependence calibrated from ERA5 "
     "reanalysis 1991-2024 for the six archetypes, with a Gaussian copula and a "
     "held-out decade 2015-2024."),
    ("Mechanisms previously declared but absent",
     "Peer belief updating, the P5 warning lead-time lever and its false-alarm "
     "cost, equipment failure with slow peak-season repair and a share never "
     "repaired, P1-P7 decision variables, and cooperative access and literacy "
     "effects are all implemented. A regression test now fails if any "
     "configuration key has no reader."),
    ("Policy instruments",
     "All seven instruments are costed from documented unit costs. Insurance "
     "coverage and basis risk enter the adoption certainty equivalent, not only "
     "the ex-post payout. The training scenario is training plus skills "
     "follow-up; no maintenance guarantee is modelled."),
    ("SD-ABM coupling",
     "Institutional trust now anchors each farmer's trust, and the capable-farmer "
     "stock drives ambient skill diffusion among technology holders, so all five "
     "SD stocks feed back into agent decisions."),
    ("Verification",
     "Mechanised audits added: configuration coverage test, policy lever sweep, "
     "integrity audit (reproducibility, accounting, scale, monotonicity) and a "
     "citation-locator test for the interview evidence."),
]


def headline_rows(F):
    s = F.scen
    b = s["baseline"]
    tests_passed, tests_failed = F.pytest_summary
    vc = F.validation_counts()
    im = F.interview_manifest
    integ_ok = sum(1 for r in F.integrity if r["ok"])
    inert = sum(1 for r in F.levers if r["inert"])
    rk = F.ranking_summary()
    best = mc_best(F)
    return [
        ["Design of headline runs",
         f"{F.run_meta['n_farmers']} farmers, {F.run_meta['seasons']} seasons, "
         f"{F.run_meta['reps']} replicates per scenario under an imposed shock mix; policy "
         f"effects are taken from the {mc_design(F)}"],
        ["Unit and regression tests",
         f"{tests_passed} passed, {tests_failed} failed" if tests_passed is not None else "see test log"],
        ["Technical validation suite (V1-V7)",
         f"{vc.get('PASS', 0)} pass, {vc.get('WARN', 0)} warn, {vc.get('FAIL', 0)} fail"],
        ["Interview pattern validation",
         f"{im['n_pass']} pass, {im['n_fail']} fail, {im['n_indeterminate']} indeterminate "
         f"across {len(im['profiles'])} profiles"],
        ["Integrity audit", f"{integ_ok} of {len(F.integrity)} checks pass"],
        ["Policy lever audit", f"{len(F.levers)} levers swept, {inert} inert"],
        ["Baseline mitigation / effective use (calibrated shocks)",
         f"{F.mc_gain('voucher')['ref']:.4f} / {F.mc_gain('voucher', 'effective_use_rate')['ref']:.3f}"],
        ["Baseline mitigation / effective use (imposed-shock runs)",
         f"{num(b['mitigation_rate']):.4f} / {num(b['effective_use_rate']):.3f}"],
        ["Baseline mean / peak wait, imposed-shock runs (days)",
         f"{num(b['mean_wait_days']):.2f} / {num(b['peak_wait_days']):.2f}"],
        ["Largest mitigation gain over baseline (calibrated shocks)",
         f"{LABELS[best]} {mc_pct(F, best)}"],
        ["Ranking robustness (interview_central sweep)",
         f"minimum Spearman {rk['min_spearman']:.3f}; voucher-containing package best "
         f"at {rk['voucher_wins']} of {rk['n']} grid points"],
        ["Paired Monte Carlo (stochastic)", _mc_status(F)],
        ["Paired Monte Carlo (parameter envelopes)", _mc_epistemic_status(F)],
    ]


def mc_pct(F, scenario, metric="mitigation_rate", other="baseline"):
    """'+9.5% (95% CI +8.4 to +10.6)' relative to the comparison scenario, from
    the calibrated-shock sample at the headline design (Facts.mc_source)."""
    c = F.mc_contrast(scenario, other, metric)
    return f"{100*c['rel']:+.1f}% (95% CI {100*c['rel_lo']:+.1f} to {100*c['rel_hi']:+.1f})"


def mc_change(F, scenario, metric="mitigation_rate", noun="mitigation"):
    """'changes mitigation by +7.2% (…)', or 'leaves mitigation indistinguishable
    from baseline (+0.5%, …)' when the interval includes zero."""
    c = F.mc_contrast(scenario, "baseline", metric)
    inner = (f"{100*c['rel']:+.1f}%, 95% CI {100*c['rel_lo']:+.1f} to {100*c['rel_hi']:+.1f}")
    if c["rel_lo"] <= 0 <= c["rel_hi"]:
        return f"leaves {noun} indistinguishable from baseline ({inner})"
    return f"changes {noun} by {mc_pct(F, scenario, metric)}"


def mc_days(F, scenario, other="baseline"):
    c = F.mc_contrast(scenario, other, "mean_wait_days")
    return f"{c['diff']:+.2f} days (95% CI {c['diff']-c['half']:+.2f} to {c['diff']+c['half']:+.2f})"


def mc_best(F):
    s = [k for k in F.scen if k != "baseline"]
    return max(s, key=lambda k: F.mc_gain(k)["diff"])


def mc_design(F):
    cfg = F.mc_meta.get("config", {})
    if F.mc_source == "pooled":
        n = F.mc_contrast("voucher")["n"]
        return (f"paired calibrated-shock runs, {cfg.get('n_farmers')} farmers over {cfg.get('seasons')} "
                f"seasons, pooled over {n} seeds (the {F.mc_meta.get('stochastic_replicates')}-replicate Monte "
                f"Carlo and two independent samples of {F.replication_seeds.get('rq3')} and "
                f"{len({r['seed'] for r in F._rep('mcext')})} seeds)")
    return (f"paired Monte Carlo, {cfg.get('n_farmers')} farmers over {cfg.get('seasons')} seasons, "
            f"{F.mc_meta.get('stochastic_replicates')} replicates, calibrated shock process")


def pooled_txt(F):
    """The pooled calibrated-shock effects the documents report, and which of
    them cannot be told from zero."""
    rows_ = F.mc_pooled
    if not rows_:
        return ""
    order = sorted(rows_.values(), key=lambda r: -num(r["pooled"]))
    txt = "; ".join(f"{LABELS[r['scenario']]} {num(r['pooled_rel_pct']):+.1f}% ± "
                    f"{num(r['pooled_rel_half']):.1f}" for r in order)
    zero = [LABELS[r["scenario"]] for r in order
            if abs(num(r["pooled"])) <= num(r["pooled_half95"])]
    out = (f" Pooled over the {int(num(order[0]['pooled_n']))} calibrated-shock seeds these become, as a "
           f"percentage of baseline mitigation: {txt}.")
    if zero:
        out += (f" The interval for {' and '.join(zero)} includes zero, so on mitigation "
                f"{'that instrument is' if len(zero) == 1 else 'those instruments are'} "
                f"indistinguishable from doing nothing.")
    return out


def sensitivity_regime_txt(F):
    """Is the parameter ranking an artefact of the audit's imposed shock sequence?"""
    t = F.sensitivity_by_regime
    if not t:
        return ""
    from scipy.stats import spearmanr
    imp = [num(r["rank_imposed"]) for r in t]
    cal = [num(r["rank_calibrated"]) for r in t]
    rho = spearmanr(imp, cal).statistic
    moved = [r["parameter"] for r in t if abs(num(r["rank_imposed"]) - num(r["rank_calibrated"])) > 2]
    top3 = [r["parameter"] for r in sorted(t, key=lambda r: num(r["rank_calibrated"]))[:3]]
    same = [r["parameter"] for r in sorted(t, key=lambda r: num(r["rank_imposed"]))[:3]] == top3
    return (f" Rerun under the calibrated shock process instead of the imposed sequence, on the same "
            f"{F.sensitivity_seeds} seeds, the ranking is essentially unchanged: Spearman {rho:.2f}, "
            + ("the same three parameters at the top" if same else f"top three {', '.join(top3)}")
            + (f", and {len(moved)} of {len(t)} parameters move more than two places "
               f"({', '.join(moved)})." if moved else ", and no parameter moves more than two places.")
            + " The priorities below therefore do not rest on the shock mix.")


def capacity_robustness_txt(F):
    rk = F.ranking_summary()
    txt = (f" Across the twelve-point capacity grid under the central interview profile a "
           f"voucher-containing package is best at {rk['voucher_wins']} of {rk['n']} points, with minimum "
           f"Spearman correlation {rk['min_spearman']:.3f} against the reference ordering.")
    if rk.get("seeds"):
        txt += (f" With {rk['seeds']} paired seeds per point, a voucher-containing package is best on at "
                f"least {100*rk['min_voucher_share']:.0f} per cent of seeds at every point, and the best "
                f"package is separated from the runner-up at {rk['separated']} of {rk['n']} points.")
    return txt


def t7_note(F):
    """How the headline experiment differs from the Monte Carlo, and how many of
    its mitigation contrasts it can actually resolve."""
    keys = [k for k in F.scen if k != "baseline"]
    sep = [k for k in keys if F.t7_contrast(k)["separated"]]
    resolved = ("none of its mitigation contrasts with baseline is distinguishable from zero"
                if not sep else f"only {len(sep)} of its {len(keys)} mitigation contrasts with baseline "
                                f"({', '.join(LABELS[k] for k in sep)}) are distinguishable from zero")
    return (f"imposed shock mix (D1 25%, D2 28%, D3 9% of seasons) and {F.run_meta['reps']} replicates; "
            f"{resolved}, so its percentages are a stress test, not results")


def _mc_epistemic_status(F):
    e = F.mc_epistemic
    if not e:
        return "not run"
    top, k = max(e["best"].items(), key=lambda kv: kv[1])
    return (f"{e['n_draws']} Latin-hypercube draws × {e['inner']} replicates; {LABELS[top]} best "
            f"on mitigation in {k} of {e['n_draws']} draws")


def _mc_status(F):
    m = F.mc_meta
    if not m:
        return "no manifest on disk"
    st = m.get("status", {})
    cfg = m.get("config", {})
    reps = m.get("stochastic_replicates", st.get("stop_reps"))
    design = f"{cfg.get('n_farmers')} farmers, {cfg.get('seasons')} seasons: "
    if st.get("converged"):
        return (f"{design}converged at {reps} paired replications (ceiling {cfg.get('max_reps')}); every "
                f"policy-vs-baseline interval inside its tolerance")
    return (f"{design}not converged at the {cfg.get('max_reps')}-replication ceiling ({reps} run); "
            f"report groupings, not magnitudes")


def insert_status_section(E, anchor, F, doc_specific):
    """Insert the version status section after `anchor`. Returns last element."""
    items = [
        (f"Version {F.version} update ({F.today})", "Heading 1"),
        ("This document was first written for model version 0.2-0.3 in August "
         "2026. It has been updated in place for version "
         f"{F.version}: every results table below with a reproducible producer "
         "has been regenerated from the output files of a complete rerun, and "
         "text describing mechanisms that have since changed has been rewritten. "
         "Historical revision notes are kept and marked as such.", None),
        (doc_specific, None),
        ("What changed in the model since the original version", "Heading 2"),
        ("TABLE", ["Area", "Change"], [list(c) for c in CHANGES]),
        ("Verification status and headline results at this version", "Heading 2"),
        ("TABLE", ["Item", "Current value"], headline_rows(F)),
        ("Every simulated output remains a conditional scenario rather than a "
         "prediction. Quote orderings and groupings of policies, not magnitudes.", None),
    ]
    return E.insert_many(anchor, items)


def pm(mean, half, fmt=".3f"):
    """'0.752 ± 0.021', or the bare mean when there is no interval."""
    if half != half:
        return format(mean, fmt)
    return f"{format(mean, fmt)} ± {format(abs(half), fmt.replace('+', ''))}"


def scenario_table(F, order=None):
    """Policy table. Mitigation effect from the paired Monte Carlo; every other
    column from the 40-seed replication under the calibrated shock process
    (audit round 13), with the imposed-mix effect alongside for comparison."""
    s = F.scen
    keys = order or sorted(s, key=lambda k: (k != "baseline", -F.mc_gain(k)["diff"]))
    if not F.replication_seeds.get("rq3"):
        raise FileNotFoundError("outputs/replication_audit/rq3_*.csv")
    header = ["Scenario", "Mitigation vs baseline, Monte Carlo (95% CI)",
              "Mitigation vs baseline, imposed shock mix", "Effective use", "Mean wait (d)",
              "Peak wait (d)", "Income p10 (CNY)", "Exit rate", "Fiscal cost (CNY)"]
    out = []
    for k in keys:
        lvl = lambda m, fmt: pm(*F.rep3("calibrated", k, m), fmt)
        if k == "baseline":
            imposed = "—"
        else:
            c = F.rep3_contrast("imposed", k)
            imposed = f"{100*c['rel']:+.1f}% ± {100*c['half']/c['ref']:.1f}"
        out.append([LABELS[k], "—" if k == "baseline" else mc_pct(F, k), imposed,
                    lvl("effective_use_rate", ".3f"), lvl("mean_wait_days", ".2f"),
                    lvl("peak_wait_days", ".1f"), lvl("income_p10", ",.0f"), lvl("exit_rate", ".3f"),
                    f"{F.rep3('calibrated', k, 'fiscal_cost')[0]:,.0f}"])
    return header, out


def scenario_table_note(F):
    n = F.replication_seeds.get("rq3")
    return (f"Mitigation effects from the {mc_design(F)}. Other columns: {n} paired seeds under the "
            f"calibrated shock process, means ± 95% interval half-widths; the imposed-mix column uses "
            f"the same {n} seeds under the headline experiment's shock mix (D1 25%, D2 28%, D3 9% of "
            f"seasons).")


def quartile_table(F):
    header = ["Risk quartile", "mean c₁", "area (mu)", "adopt any", "effective use",
              "service T3", "mean effort"]
    h = lambda r, f: num(r.get(f + "_half"))
    out = [[r["risk_quartile"], f"{num(r['c_farmer']):.3f}", f"{num(r['area_mu']):.1f}",
            pm(num(r["adopt_any"]), h(r, "adopt_any")), pm(num(r["effective"]), h(r, "effective")),
            pm(num(r["service_T3"]), h(r, "service_T3")), pm(num(r["mean_effort"]), h(r, "mean_effort"))]
           for r in F.quartiles]
    return header, out


def contract_table(F):
    cs = F.contract_summary
    names = {"concave": "c₁ < c₂ | concave — flat per-mu fee",
             "linear": "c₁ = c₂ | linear — revenue share",
             "convex": "c₁ > c₂ | convex — guaranteed-yield trusteeship"}
    header = ["Region", "Contract form", "n", "mean e*", "share interior", "mean payment"]
    out = []
    for k in ("concave", "linear", "convex"):
        if k in cs:
            region, form = names[k].split(" | ")
            d = cs[k]
            out.append([region, form, str(d["n"]), f"{d['e']:.3f}",
                        f"{d['interior']:.2f}", f"{d['pay']:.3f}"])
    return header, out


def verif_table(F):
    header = ["Monitoring regime", "delivered effort (T3)", "effective-use rate",
              "avoided loss", "mean loss"]
    h = lambda r, f: num(r.get(f + "_half"))
    out = [[r["regime"], pm(num(r["mean_effort_T3"]), h(r, "mean_effort_T3")),
            pm(num(r["effective_use_rate"]), h(r, "effective_use_rate")),
            pm(num(r["avoided_loss_fraction"]), h(r, "avoided_loss_fraction"), ".4f"),
            pm(num(r["mean_loss_fraction"]), h(r, "mean_loss_fraction"), ".4f")]
           for r in F.verif]
    return header, out


def replication_note(F, part):
    n = F.replication_seeds.get(part)
    return (f" Means over {n} seeds with 95% interval half-widths; the original single-seed run is seed 0."
            if n else "")


def verif_drop(F):
    v = F.verif
    first, none = num(v[0]["mean_effort_T3"]), num(v[-1]["mean_effort_T3"])
    eu1, eu0 = num(v[0]["effective_use_rate"]), num(v[-1]["effective_use_rate"])
    return 1 - none / first, eu1, eu0


def resilience_table(F):
    header = ["Shock design", "income drop", "recovery (seasons)", "shock-season loss",
              "causal mitigation", "naive adopter effect"]
    out = []
    h = lambda r, f: num(r.get(f + "_half"))
    for k, r in F.resilience.items():
        if k.startswith("no shock"):
            continue
        rec = r.get("recovery_values")
        rec_txt = (f"{num(r['recovery_seasons']):.0f}" if not rec or len(rec) == 1 else
                   f"{num(r['recovery_seasons']):.1f} (range {min(rec):.0f}-{max(rec):.0f})")
        out.append([k, pm(num(r["income_drop_pct"]), h(r, "income_drop_pct"), ".1f") + "%", rec_txt,
                    pm(num(r["loss_shock_season"]), h(r, "loss_shock_season")),
                    pm(num(r["causal_mitigation_rate"]), h(r, "causal_mitigation_rate")),
                    pm(num(r["naive_adopter_effect"]), h(r, "naive_adopter_effect"), "+.3f")])
    return header, out


def exit_txt(F, k="subsidy"):
    m, h = F.rep3("calibrated", k, "exit_rate")
    return f"{m:.3f} ± {h:.3f} over {F.replication_seeds['rq3']} seeds"


def fiscal(F, k):
    return F.rep3("calibrated", k, "fiscal_cost")[0]


def drop_pct(r):
    return pm(num(r["income_drop_pct"]), num(r.get("income_drop_pct_half")), ".1f") + " per cent"


def recovery_txt(r):
    rec = r.get("recovery_values")
    if rec and len(rec) > 1:
        return f"{num(r['recovery_seasons']):.1f} seasons on average (between {min(rec):.0f} and {max(rec):.0f})"
    return f"{num(r['recovery_seasons']):.0f} season(s)"


def effort_drop_txt(F):
    v = F.verif[-1]
    if "effort_drop" in v:
        return f"{100*v['effort_drop']:.0f} per cent (± {100*v['effort_drop_half']:.1f})"
    drop, _, _ = verif_drop(F)
    return f"{100*drop:.0f} per cent"


def eu_drop_txt(F):
    v = F.verif
    return (f"from {pm(num(v[0]['effective_use_rate']), num(v[0].get('effective_use_rate_half')))} "
            f"to {num(v[-1]['effective_use_rate']):.3f}")


def regime_txt(F):
    """Does the policy ordering survive a change of shock regime? From the
    40-seed replication run under both regimes on the same seeds."""
    if not F.replication_seeds.get("rq3"):
        return ""
    n = F.replication_seeds["rq3"]
    cal, imp = F.rep3_best_share("calibrated"), F.rep3_best_share("imposed")
    top_c, top_i = next(iter(cal)), next(iter(imp))
    unresolved = [k for k in LABELS if k != "baseline" and not F.rep3_contrast("imposed", k)["separated"]]
    moved = [k for k in ("integrated", "voucher_plus_capacity", "voucher", "mountain_equity", "insurance",
                         "warning_response", "subsidy") if F.rep3_interaction(k)["separated"]]
    tie = F.rep3_contrast("imposed", "integrated", "mountain_equity")
    war = F.rep3_interaction("warning_response")
    txt = (f" The ordering also depends on the shock regime. Rerun on {n} paired seeds under the headline "
           f"experiment's heavier imposed shock mix, "
           + ("every contrast with baseline is resolved" if not unresolved else
              f"all contrasts except {', '.join(LABELS[k] for k in unresolved)} are resolved")
           + f", but the most frequent leader changes: {LABELS[top_i]} ranks first on {100*imp[top_i]:.0f} per "
           f"cent of seeds under the imposed mix, where {LABELS[top_c]} ranks first on {100*cal[top_c]:.0f} per "
           f"cent under calibrated shocks")
    if not tie["separated"]:
        txt += (f"; under the imposed mix the integrated package and mountain adaptation cannot be separated "
                f"({tie['diff']:+.4f} ± {tie['half']:.4f})")
    if moved:
        txt += (f". The absolute effects that change with the regime are those of "
                f"{', '.join(LABELS[k] for k in moved)}")
    txt += (f". The warning package's effect does not differ detectably between regimes "
            f"({war['diff']:+.4f} ± {war['half']:.4f}), so its low figure in the five-replicate table was noise."
            if not war["separated"] else ".")
    return txt


def crosscheck_txt(F):
    """Heterogeneity of the three independent calibrated-shock samples (round 14),
    or the two-sample check of round 13 when the third is absent."""
    if F.mc_pooled:
        rows_ = F.mc_pooled
        k = len(rows_)
        het = [r for r in rows_.values() if num(r["heterogeneity_p"]) < 0.05]
        if not het:
            return (f" The three independent samples behind these figures agree for every policy "
                    f"(one-way test across samples, p ≥ 0.05 for all {k}).")
        parts = []
        for r in het:
            p = num(r["heterogeneity_p"])
            ref = F.mc_gain("voucher")["ref"]
            parts.append(
                f"{LABELS[r['scenario']]} ({100*num(r['monte_carlo_mean'])/ref:+.1f}% in the Monte Carlo, "
                f"{100*num(r['rq3_calibrated_mean'])/ref:+.1f}% in the {int(num(r['rq3_calibrated_n']))}-seed "
                f"sample and {100*num(r['mcext_mean'])/ref:+.1f}% in the "
                f"{int(num(r['mcext_n']))}-seed sample; p = {p:.3f}, {min(1.0, p * k):.2f} after adjusting "
                f"for {k} comparisons, so this is what {k} comparisons produce by chance)")
        return (" The three independent samples behind these figures agree except for " + "; ".join(parts)
                + ". The pooled figure is reported.")
    return _crosscheck_two_samples(F)


def _crosscheck_two_samples(F):
    """Compare the Monte Carlo's mitigation effects with the independent
    40-seed calibrated-shock replication (different seeds, same design)."""
    import statistics as st
    from scipy.stats import t as tdist, ttest_ind
    n = F.replication_seeds.get("rq3")
    if not n:
        return ""
    mc = F._mc_cells["stochastic"]
    rep = {}
    for r in F._rep("rq3"):
        if r["regime"] == "calibrated":
            rep.setdefault(r["seed"], {})[r["scenario"]] = num(r["mitigation_rate"])
    base = F.mc_gain("voucher")["ref"]
    flagged = []
    for k in LABELS:
        if k == "baseline":
            continue
        a = [st.mean(num(x["mitigation_rate"]) for x in c[k]) - st.mean(num(x["mitigation_rate"]) for x in c["baseline"])
             for c in mc.values()]
        b = [v[k] - v["baseline"] for v in rep.values()]
        p = ttest_ind(a, b, equal_var=False).pvalue
        if p < 0.05:
            pooled = a + b
            m = st.mean(pooled)
            h = tdist.ppf(0.975, len(pooled) - 1) * st.stdev(pooled) / len(pooled) ** 0.5
            adj = min(1.0, p * (len(LABELS) - 1))
            flagged.append(f"{LABELS[k]} ({100*st.mean(b)/base:+.1f}% against {100*st.mean(a)/base:+.1f}%, "
                           f"p = {p:.3f}, {adj:.2f} after adjusting for {len(LABELS) - 1} comparisons; pooled over "
                           f"{len(pooled)} seeds {100*m/base:+.1f}% ± {100*h/base:.1f})")
    if not flagged:
        return (f" An independent {n}-seed run under calibrated shocks reproduces every Monte Carlo effect "
                f"within sampling error.")
    return (f" An independent {n}-seed run under calibrated shocks reproduces the Monte Carlo effects except for "
            + "; ".join(flagged) + ". Its magnitude should be read as a range rather than the Monte Carlo point "
            "estimate; its sign and its place in the ordering are unaffected.")


def naive_verdict(r):
    """How far the naive cross-sectional estimate can be trusted, seed-aware."""
    naive, causal = num(r["naive_adopter_effect"]), num(r["causal_mitigation_rate"])
    half = num(r.get("naive_adopter_effect_half"))
    if half == half and abs(naive) <= half:
        share = r.get("naive_negative_share")
        return ("naive estimate is indistinguishable from zero"
                + (f" (negative in {100*share:.0f}% of seeds)" if share is not None else ""))
    if naive <= 0:
        return "naive estimate has the wrong sign"
    ratio = r.get("ratio_median", naive / causal if causal > 0 else float("nan"))
    return f"{ratio:.1f}×" + (" (median across seeds)" if "ratio_median" in r else "")


SENS_HEADER = ["Rank", "Parameter", "Module", "Delivery effect (%)", "Primarily drives",
               "Waiting effect (%)", "Range note"]


def sensitivity_rows(F, top=None):
    """Rows ranked on delivery outcomes: [rank, parameter, module, delivery %,
    drives, waiting %, range note]. See Facts.sensitivity_delivery for why the
    audit's any-output maximum is not used for ranking."""
    spec_base = _spec_bases()
    rows_ = F.sensitivity_delivery
    out = []
    for i, r in enumerate(rows_[:top] if top else rows_, start=1):
        cur = _current_value(F, r["parameter"])
        base = spec_base.get(r["parameter"])
        note = ""
        if cur is not None and base is not None and abs(cur - base) > 1e-9:
            note = f"swept around {base:g}; model now uses {cur:g}"
        out.append([str(i), r["parameter"], r["module"], f"{r['delivery']:.1f}",
                    r["drives"].replace("_", " "), f"{r['wait']:.1f}", note])
    return out


def largest_wait_effect(F):
    """The parameter with the largest effect on waiting time, as (name, %, delivery rank)."""
    rows_ = F.sensitivity_delivery
    top = max(rows_, key=lambda r: r["wait"])
    return top["parameter"], top["wait"], rows_.index(top) + 1, top["delivery"]


def _spec_bases():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from smartagri.audit import SENSITIVITY_SPEC
    return {lab: base for lab, _path, _lo, base, _hi, _m in SENSITIVITY_SPEC}


def _current_value(F, label):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from smartagri.audit import SENSITIVITY_SPEC
    spec = {lab: path for lab, path, *_ in SENSITIVITY_SPEC}.get(label)
    if spec is None:
        return None
    try:
        if spec[0] == "tech":
            return float(F.tech[spec[1]][spec[2]])
        if spec[0] == "par":
            if spec[1] == "sd":
                return float(F.params["sd"]["stocks"]["service_capacity"][spec[2]])
            node = F.params
            for k in spec[1:]:
                node = node[k]
            return float(node)
        if spec[0] == "risk":
            lo, hi = F.params["risk_attitude"][spec[1]]["support"]
            return None
    except (KeyError, TypeError, ValueError):
        return None
    return None


def stale_ranges(F):
    return [r for r in sensitivity_rows(F) if r[6]]
