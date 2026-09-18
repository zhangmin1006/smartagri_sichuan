"""Run the epistemic (parameter-envelope) Monte Carlo on top of an existing
stochastic run, without repeating the stochastic stage.

`python -m smartagri.monte_carlo --parameter-draws N` always reruns the
stochastic stage first. This driver reads `outputs/monte_carlo/stochastic_raw.csv`
and the stochastic status from `run_manifest.json`, runs the epistemic stage at
the same design with the same seeds and Latin-hypercube design as
`run_epistemic`, checkpoints after every parameter draw, and writes all outputs
through `write_outputs`.

    python scripts/run_epistemic_monte_carlo.py --parameter-draws 30 --inner-reps 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smartagri.monte_carlo import (OUT, MonteCarloConfig, _run_one,  # noqa: E402
                                   _scenario_keys, parameter_design, write_outputs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parameter-draws", type=int, default=30)
    ap.add_argument("--inner-reps", type=int, default=5)
    ap.add_argument("--resummarise", action="store_true",
                    help="rewrite every summary CSV from the raw files on disk with the current "
                         "summary code, without simulating")
    args = ap.parse_args(argv)

    manifest = json.loads((OUT / "run_manifest.json").read_text(encoding="utf-8"))
    cfg = MonteCarloConfig(**manifest["config"])
    status = manifest["status"]
    raw = pd.read_csv(OUT / "stochastic_raw.csv")
    if args.resummarise:
        # The raw rows were simulated by the code the old manifest fingerprints;
        # keep that fingerprint so the summaries cannot be mistaken for a rerun.
        sim_hash = manifest.get("simulation_model_hash", manifest["model_hash"])
        sim_version = manifest.get("simulation_model_version", manifest["model_version"])
        write_outputs(raw, cfg, status, manifest["runtime_s"],
                      pd.read_csv(OUT / "epistemic_raw.csv"), pd.read_csv(OUT / "parameter_design.csv"))
        new = json.loads((OUT / "run_manifest.json").read_text(encoding="utf-8"))
        new.update(simulation_model_hash=sim_hash, simulation_model_version=sim_version,
                   resummarised=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   resummarise_note="summaries recomputed from raw rows by the model_hash code; "
                                    "simulation_model_hash identifies the code that produced the rows")
        (OUT / "run_manifest.json").write_text(json.dumps(new, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: new[k] for k in ("model_version", "model_hash", "simulation_model_hash")}))
        return 0
    scenarios = _scenario_keys()
    assert sorted(scenarios) == manifest["scenarios"], "scenario set changed since the stochastic run"

    checkpoint = OUT / "epistemic_raw.partial.csv"
    design, draws = parameter_design(args.parameter_draws, cfg.seed0 + 100000)
    rows = pd.read_csv(checkpoint).to_dict("records") if checkpoint.exists() else []
    done = {r["parameter_draw"] for r in rows
            if sum(1 for q in rows if q["parameter_draw"] == r["parameter_draw"])
            == args.inner_reps * len(scenarios)}
    rows = [r for r in rows if r["parameter_draw"] in done]

    t0 = time.time()
    print(f"design {cfg.n_farmers} farmers x {cfg.seasons} seasons; "
          f"{args.parameter_draws} draws x {args.inner_reps} reps; resuming with {len(done)} done", flush=True)
    for draw_id, overrides in enumerate(draws):
        if draw_id in done:
            continue
        for rep in range(args.inner_reps):
            seed = cfg.seed0 + draw_id * 1000 + rep
            for scenario in scenarios:
                result = _run_one(scenario, seed, cfg.n_farmers, cfg.seasons, overrides)
                rows.append({"parameter_draw": draw_id, "rep": rep, "seed": seed,
                             "scenario": scenario, **result})
        pd.DataFrame(rows).to_csv(checkpoint, index=False)
        print(f"draw {draw_id + 1}/{args.parameter_draws} done, {(time.time() - t0) / 60:.1f} min", flush=True)

    eraw = pd.DataFrame(rows)
    write_outputs(raw, cfg, status, manifest["runtime_s"] + time.time() - t0, eraw, design)
    checkpoint.unlink()
    print(json.dumps({"output": str(OUT), "epistemic_rows": len(eraw), **status}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
