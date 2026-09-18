"""Does every policy decision variable actually do something?

The v0.4.9 audit found `mountain_allocation_share` and `false_alarm_penalty`
declared on instruments P3 and P5 and read by nothing, so two of the levers
the model offers a policy maker were inert. Both were found by reading. This
module asks the question mechanically instead, through the production path:
for each instrument, and each of its decision variables, run the model at the
bottom and the top of the declared range with everything else held at its
default, on paired seeds, and report what moves.

A lever that moves nothing is not automatically a defect -- it may be
genuinely dominated, or bind only in a regime the default scenario does not
reach -- but it is always worth an explanation, and a lever that moves nothing
because no code reads it is exactly the defect this is for.

Read the output as a screen, not a result. Effects here are single-variable
and measured against one scenario; the paired-seed ablations in
docs/05 section 5 are the instrument for anything quantitative.

    python -m smartagri.lever_audit --reps 4 --farmers 150 --seasons 12
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .model import SmartAgriModel, CONFIG_DIR, load_configs

OUT = Path(__file__).resolve().parents[2] / "outputs" / "audit"


def _outcomes(model, records) -> dict:
    """The things a policy maker would look at."""
    last = records[-1]
    active = [f for f in model.farmers if not f.exited]
    by_terrain = (last.extras or {}).get("effective_use_by_terrain", {}) or {}
    return {
        "effective_use": float(last.effective_use_rate),
        "adoption_mean": float(np.mean(list(last.adoption_rate.values()))),
        "trust": float(np.mean([f.trust for f in active])) if active else 0.0,
        "spend_total": float(model.gov.spent_total),
        "upland_effective_use": float(
            np.mean([by_terrain.get("hill", 0.0),
                     by_terrain.get("mountain", 0.0)])),
        "exited": float(sum(1 for f in model.farmers if f.exited)
                        / max(len(model.farmers), 1)),
    }


def _run(scenario, instruments, seed, farmers, seasons) -> dict:
    m = SmartAgriModel(scenario, seed=seed, n_farmers=farmers,
                       seasons=seasons, instruments=instruments)
    return _outcomes(m, m.run())


def audit(reps: int, farmers: int, seasons: int, base_seed: int = 90210):
    cfg = load_configs(CONFIG_DIR)
    seeds = [base_seed + i for i in range(reps)]
    rows = []

    for inst in cfg["policy"].get("instruments", []):
        iid = inst["id"]
        dvs = inst.get("decision_variables") or {}
        defaults = {k: v.get("default") for k, v in dvs.items()}
        for name, spec in dvs.items():
            rng = spec.get("range")
            if not rng or len(rng) != 2:
                continue          # categorical or free-form; not sweepable
            lo, hi = rng
            if not all(isinstance(x, (int, float)) for x in (lo, hi)):
                continue
            if lo == hi:
                continue

            low = {iid: dict(defaults, **{name: lo})}
            high = {iid: dict(defaults, **{name: hi})}
            deltas = {}
            for seed in seeds:
                a = _run("baseline", low, seed, farmers, seasons)
                b = _run("baseline", high, seed, farmers, seasons)
                for k in a:
                    deltas.setdefault(k, []).append(b[k] - a[k])

            summary = {k: float(np.mean(v)) for k, v in deltas.items()}
            spread = {k: float(np.std(v)) for k, v in deltas.items()}
            moved = {k: v for k, v in summary.items() if abs(v) > 1e-9}
            rows.append({
                "instrument": iid,
                "variable": name,
                "range": [lo, hi],
                "mean_delta": summary,
                "sd_delta": spread,
                "n_outcomes_moved": len(moved),
                "inert": not moved,
            })
            flag = "INERT" if not moved else f"{len(moved)} moved"
            print(f"  {iid:>3} {name:<32} [{lo}, {hi}]  {flag}")

    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--farmers", type=int, default=150)
    ap.add_argument("--seasons", type=int, default=12)
    args = ap.parse_args()

    print(f"Lever audit: {args.reps} paired seeds, {args.farmers} farmers, "
          f"{args.seasons} seasons, scenario 'baseline'\n")
    rows = audit(args.reps, args.farmers, args.seasons)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "lever_audit.json"
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    inert = [r for r in rows if r["inert"]]
    print(f"\n{len(rows)} levers swept, {len(inert)} inert.")
    for r in inert:
        print(f"  INERT  {r['instrument']} {r['variable']} "
              f"over [{r['range'][0]}, {r['range'][1]}]")
    if inert:
        print("\nAn inert lever is not automatically a defect -- it may be")
        print("dominated, or bind only outside the baseline regime -- but it")
        print("always needs an explanation. Check first that something reads")
        print("it: that is how mountain_allocation_share and")
        print("false_alarm_penalty got to v0.4.9 unread.")
    print(f"\nWritten to {path}")


if __name__ == "__main__":
    main()
