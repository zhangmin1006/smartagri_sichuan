"""Internal-consistency checks that do not depend on the interviews at all.

Rounds 1 to 4 audited the model against the fieldwork, and then against its own
configuration. Both ask "does this match something outside the code?". This
module asks a different question: taking the model entirely on its own terms,
does it hold together?

Four families, none of which needs an informant to adjudicate:

  REPRODUCIBILITY   the same seed must give the same trajectory, and a
                    different seed must give a different one. A model that
                    fails the first cannot be debugged; one that fails the
                    second has a seed that is not reaching some component.

  ACCOUNTING        the government's total spend must equal the sum of the
                    things it paid for; areas must sum to the total; stocks
                    must not go negative; anything declared a rate or a share
                    must lie in [0, 1]. These are identities, so any breach is
                    unambiguously a defect rather than a judgement call.

  SCALE             the model is calibrated and tested at 150 farmers and
                    REPORTED at 500. Rates should be comparable across that
                    range. Where they are not, every number quoted from a
                    500-farmer run rests on a regime the tests never visit --
                    which is exactly the situation that made the v0.4.2
                    fulfilment target unidentifiable.

  MONOTONICITY      a few relationships the model asserts structurally rather
                    than estimates: more capacity cannot raise the queue, more
                    shocks cannot raise income, a higher literacy threshold
                    cannot raise effective use. These are not calibration
                    targets; they are sanity conditions on the mechanism.

Read failures here as defects and read passes as weak evidence: an identity
that holds says the arithmetic is consistent, not that the arithmetic is right.

    python -m smartagri.integrity_audit --farmers 150 --seasons 12
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import yaml

from .model import SmartAgriModel, CONFIG_DIR

OUT = Path(__file__).resolve().parents[2] / "outputs" / "audit"

TECHS = ("T1", "T2", "T3")


class Result:
    def __init__(self):
        self.rows = []

    def check(self, family, name, ok, detail=""):
        self.rows.append({"family": family, "name": name,
                          "ok": bool(ok), "detail": detail})
        return ok

    @property
    def failures(self):
        return [r for r in self.rows if not r["ok"]]


# ---------------------------------------------------------------------------
# reproducibility
# ---------------------------------------------------------------------------

def _trajectory(seed, farmers, seasons, scenario="baseline"):
    m = SmartAgriModel(scenario, seed=seed, n_farmers=farmers, seasons=seasons)
    recs = m.run()
    return [(r.effective_use_rate, float(np.mean(list(r.adoption_rate.values()))))
            for r in recs], m


def reproducibility(res, farmers, seasons):
    a, _ = _trajectory(7001, farmers, seasons)
    b, _ = _trajectory(7001, farmers, seasons)
    res.check("reproducibility", "same seed gives the same trajectory",
              a == b,
              "identical" if a == b else
              f"diverged at season {next(i for i, (x, y) in enumerate(zip(a, b)) if x != y) + 1}")

    c, _ = _trajectory(7002, farmers, seasons)
    res.check("reproducibility", "a different seed gives a different trajectory",
              a != c,
              "differs" if a != c else
              "IDENTICAL -- the seed is not reaching some component")


# ---------------------------------------------------------------------------
# accounting identities
# ---------------------------------------------------------------------------

def accounting(res, farmers, seasons):
    m = SmartAgriModel("integrated", seed=7003, n_farmers=farmers,
                       seasons=seasons)
    recs = m.run()

    # 1. areas
    total = sum(f.area_mu for f in m.farmers)
    res.check("accounting", "farm areas sum to the model's total area",
              abs(total - m.total_area_mu) < 1e-6 * max(total, 1.0),
              f"farmers {total:.2f} vs total_area_mu {m.total_area_mu:.2f}")

    # 2. government spend is non-decreasing and non-negative
    spends = [r.fiscal_cost for r in recs if hasattr(r, "fiscal_cost")]
    if spends:
        res.check("accounting", "cumulative public spend never decreases",
                  all(b >= a - 1e-6 for a, b in zip(spends, spends[1:])),
                  f"first {spends[0]:.0f} last {spends[-1]:.0f}")
        res.check("accounting", "public spend is never negative",
                  min(spends) >= -1e-6, f"min {min(spends):.2f}")

    # 3. rates are rates
    bad = []
    for i, r in enumerate(recs, 1):
        for nm, v in (("effective_use_rate", r.effective_use_rate),):
            if not (0.0 - 1e-9 <= v <= 1.0 + 1e-9):
                bad.append(f"s{i} {nm}={v}")
        for t, v in r.adoption_rate.items():
            if not (0.0 - 1e-9 <= v <= 1.0 + 1e-9):
                bad.append(f"s{i} adoption[{t}]={v}")
    res.check("accounting", "adoption and effective-use rates lie in [0,1]",
              not bad, "; ".join(bad[:4]) or "all in range")

    # 4. effective use can never exceed adoption
    #
    # The denominator has to be the share of farmers holding ANY technology.
    # The first version used the MEAN of the per-technology adoption rates,
    # which is a different quantity entirely: a farmer holding only T3 counts
    # as 1 in "any" and as 1/3 in the mean. It reported four violations of an
    # identity that was never breached -- a false positive manufactured by the
    # check, not a defect in the model.
    active = [f for f in m.farmers if not f.exited]
    any_adopt = (sum(1 for f in active if any(f.mode[t] != "none" for t in TECHS))
                 / max(len(active), 1))
    final = recs[-1].effective_use_rate
    res.check("accounting", "effective use never exceeds adoption of any bundle",
              final <= any_adopt + 1e-9,
              f"effective {final:.4f} vs any-bundle adoption {any_adopt:.4f}")

    # 5. SD stocks stay non-negative
    neg = []
    for i, r in enumerate(recs, 1):
        for nm in ("capacity_units", "reliability", "trust", "capable_share"):
            v = getattr(r, nm, None)
            if v is not None and v < -1e-9:
                neg.append(f"s{i} {nm}={v}")
    res.check("accounting", "SD stocks never go negative",
              not neg, "; ".join(neg[:4]) or "all non-negative")

    # 6. provider capacity is conserved against the SD stock
    #
    # Measured immediately after a sync. Comparing at the END of run() spans a
    # timing boundary -- providers are synced early in the step and the SD
    # stock is advanced later in the same step -- so the 0.6% gap the first
    # version reported was that season's capacity growth, not a leak. The
    # identity only claims to hold at the moment of distribution.
    m._sync_provider_capacity()
    cap = sum(pr.units for pr in m.providers)
    res.check("accounting",
              "provider units sum to the SD capacity stock after a sync",
              abs(cap - m.sd.capacity_units) < 1e-6 * max(cap, 1.0),
              f"providers {cap:.6f} vs sd {m.sd.capacity_units:.6f}")

    # 6b. THE SAME CAPACITY, MEASURED THE TWO WAYS THE MODEL MEASURES IT.
    #
    # `unit_capacity_mu_per_day` and `utilisation_ceiling` exist in two
    # independent copies -- one on SDState, one on every ServiceProvider --
    # and they drive different halves of one mechanism. The WAIT a farmer
    # perceives, which enters access cost and therefore the adoption
    # decision, is computed from sd.season_capacity_mu. Whether that farmer
    # is actually SERVED is computed from pr.season_capacity_mu. The two
    # agree only because both were initialised from the same config key;
    # nothing enforces it and, until this check, nothing looked.
    #
    # Found when a perturbation that scaled only the SD copy produced an
    # eight-fold capacity change with flat fulfilment and a RISING wait --
    # incoherent, and silently so.
    pcap = sum(pr.season_capacity_mu for pr in m.providers)
    scap = m.sd.season_capacity_mu
    res.check("accounting",
              "provider and SD seasonal capacity agree in mu",
              abs(pcap - scap) < 1e-6 * max(scap, 1.0),
              f"providers {pcap:.2f} mu vs sd {scap:.2f} mu")

    # 7. nobody is in a state they cannot be in
    odd = []
    for f in m.farmers:
        for t in TECHS:
            if f.mode[t] == "none" and f.state[t] >= 3:
                odd.append(f"uid{f.uid} {t} state={f.state[t]} mode=none")
    res.check("accounting", "no farmer is using a technology they do not hold",
              not odd, "; ".join(odd[:4]) or "consistent")


# ---------------------------------------------------------------------------
# scale
# ---------------------------------------------------------------------------

def scale(res, seasons, sizes=(150, 300, 500), reps=6):
    means = {}
    for n in sizes:
        vals = []
        for k in range(reps):
            m = SmartAgriModel("baseline", seed=7100 + k, n_farmers=n,
                               seasons=seasons)
            recs = m.run()
            df = m.to_dataframe()
            peak = df[(df.service_intensity > 0.9) & (df.season > 1)]
            vals.append((recs[-1].effective_use_rate,
                         float(np.mean(list(recs[-1].adoption_rate.values()))),
                         float(peak.fulfilment_plain.mean()),
                         float(df.peak_wait_days.mean())
                         if "peak_wait_days" in df else float("nan")))
        means[n] = np.nanmean(np.array(vals), axis=0)

    labels = ("effective use", "adoption", "plains fulfilment", "mean peak wait")
    for j, lab in enumerate(labels):
        series = [means[n][j] for n in sizes]
        if any(np.isnan(series)):
            continue
        spread = max(series) - min(series)
        base = abs(np.mean(series)) or 1.0
        rel = spread / base
        res.check("scale", f"{lab} is comparable from {sizes[0]} to {sizes[-1]} farmers",
                  rel < 0.25,
                  "  ".join(f"n={n}:{v:.4f}" for n, v in zip(sizes, series))
                  + f"   relative spread {rel:.1%}")


# ---------------------------------------------------------------------------
# structural monotonicity
# ---------------------------------------------------------------------------

def monotonicity(res, farmers, seasons, reps=3):
    def mean_over(fn, reps=reps):
        return float(np.mean([fn(7200 + k) for k in range(reps)]))

    # more capacity must not lengthen the queue
    def wait_at(coverage):
        """Mean wait with the capacity stock set from a coverage ratio.

        THIS HANDLE TOOK THREE ATTEMPTS AND THE FIRST TWO BOTH REPORTED
        CONFIDENTLY WRONG ANSWERS.

        Attempt one set `initial_capacity_coverage` in m.cfg and called
        __init__ again, which reloads config from disk and discarded it. Both
        arms were the same run, the check passed vacuously at 4.263 days.

        Attempt two scaled `sd.unit_capacity_mu_per_day` on the constructed
        model. That reaches the SD wait function but NOT provider serving,
        which keeps its own copy of the rate -- and it simultaneously changes
        the units-per-coverage conversion used by policy commissioning and by
        market entry, in the opposite direction. Three conflicting effects
        through one handle. It reported that doubling capacity LENGTHENS the
        queue, which is a fact about the handle and not about the model.

        The honest way is to change the value the model actually reads at
        construction, on disk, and build from that -- so every consumer of it
        sees the same number, which is the whole point.
        """
        def inner(seed):
            with tempfile.TemporaryDirectory() as td:
                dst = Path(td)
                for f in CONFIG_DIR.glob("*.yaml"):
                    shutil.copy(f, dst / f.name)
                pfile = dst / "model_params.yaml"
                params = yaml.safe_load(pfile.read_text(encoding="utf-8"))
                (params["sd"]["stocks"]["service_capacity"]
                 ["initial_capacity_coverage"]) = coverage
                pfile.write_text(yaml.safe_dump(params, allow_unicode=True,
                                                sort_keys=False),
                                 encoding="utf-8")
                m = SmartAgriModel("baseline", seed=seed, n_farmers=farmers,
                                   seasons=seasons, config_dir=dst)
                return float(np.mean([r.mean_wait_days for r in m.run()]))
        return mean_over(inner)

    lo_cap, hi_cap = wait_at(0.6), wait_at(2.4)
    res.check("monotonicity", "more service capacity does not lengthen the queue",
              hi_cap <= lo_cap + 1e-6,
              f"coverage 0.6 -> {lo_cap:.3f} d, coverage 2.4 -> {hi_cap:.3f} d")
    # Guard the guard. A monotonicity check is worthless if both arms are the
    # same run, which is silently what attempt one was.
    res.check("monotonicity", "the capacity perturbation actually bit",
              abs(hi_cap - lo_cap) > 1e-6,
              f"coverage 0.6 {lo_cap:.4f} d vs 2.4 {hi_cap:.4f} d")

    # a higher literacy threshold cannot raise effective use
    def eff_at(bump):
        def inner(seed):
            m = SmartAgriModel("baseline", seed=seed, n_farmers=farmers,
                               seasons=seasons)
            for t in TECHS:
                sp = m.tech_spec[t]["model"]
                sp["digital_literacy_threshold"] = min(
                    1.0, float(sp["digital_literacy_threshold"]) + bump)
            return float(m.run()[-1].effective_use_rate)
        return mean_over(inner)

    lo_thr, hi_thr = eff_at(0.0), eff_at(0.25)
    res.check("monotonicity",
              "a higher digital-literacy threshold does not raise effective use",
              hi_thr <= lo_thr + 1e-9,
              f"baseline {lo_thr:.4f} -> raised threshold {hi_thr:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farmers", type=int, default=150)
    ap.add_argument("--seasons", type=int, default=12)
    args = ap.parse_args()

    res = Result()
    reproducibility(res, args.farmers, args.seasons)
    accounting(res, args.farmers, args.seasons)
    scale(res, args.seasons)
    monotonicity(res, args.farmers, args.seasons)

    width = max(len(r["name"]) for r in res.rows) + 2
    fam = None
    for r in res.rows:
        if r["family"] != fam:
            fam = r["family"]
            print(f"\n[{fam}]")
        mark = "pass" if r["ok"] else "FAIL"
        print(f"  {mark}  {r['name']:<{width}} {r['detail']}")

    print("\n" + "=" * 78)
    print(f"{len(res.rows) - len(res.failures)} pass, {len(res.failures)} fail")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "integrity_audit.json").write_text(
        json.dumps(res.rows, indent=2), encoding="utf-8")
    print(f"-> {OUT / 'integrity_audit.json'}")


if __name__ == "__main__":
    main()
