"""The lever audit, pointed at the parameters nobody sweeps.

`lever_audit` covers the twenty-five policy decision variables, because those
are what a policy maker turns. It found two dead ones. But the policy block is
a small minority of the model's numbers: the behavioural, structural and
technology parameters in model_params.yaml and technologies.yaml are far more
numerous, are never swept by anything, and are exactly where a defect of the
P6 kind hides -- a value that is read into a variable and then fails to reach
any outcome.

The method is the same and so is the reading. For every numeric leaf, perturb
it by a fixed relative amount with everything else held fixed, run paired
seeds through the production path, and report what moves. A parameter that
moves nothing is not automatically a defect: it may be genuinely dominated, it
may bind only outside the baseline regime, or it may be descriptive metadata
that was never meant to drive anything. But it always needs an explanation,
and "nothing reads it" is the explanation this is built to find.

Two things this deliberately does NOT do. It does not perturb the whole space
jointly, so it says nothing about interactions. And it does not treat effect
size as meaningful -- a single-parameter perturbation against one scenario is
a screen, not an elasticity. Use the paired-seed ablations for anything
quantitative.

    python -m smartagri.structural_audit --reps 3 --farmers 120 --pct 0.3
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import yaml

from .model import SmartAgriModel, CONFIG_DIR, load_configs

OUT = Path(__file__).resolve().parents[2] / "outputs" / "audit"

# Numbers that describe the run itself, or that index into something, rather
# than parametrising a mechanism. Perturbing these tests the harness, not the
# model.
SKIP_KEYS = {
    "version", "seed", "n_farmers", "seasons", "seasons_per_year",
    "n_providers", "id", "year", "n", "months", "season_window",
    "critical_window_months", "calendar_month", "legacy_new_centres_per_year",
    "legacy_units_per_centre", "legacy_slots_per_year",
}
SKIP_PATH_PARTS = {"meta", "scenarios", "provenance", "source", "notes"}


def _leaves(node, path=()):
    """Yield (path, value) for every numeric leaf worth perturbing."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k in SKIP_KEYS or k in SKIP_PATH_PARTS:
                continue
            yield from _leaves(v, path + (k,))
    elif isinstance(node, list):
        # lists of numbers are ranges or profiles; perturb as a unit
        if node and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                        for x in node):
            yield path, node
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield path, node


def _set(cfg, path, value):
    node = cfg
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value


def _outcomes(model, records):
    last = records[-1]
    active = [f for f in model.farmers if not f.exited]
    return np.array([
        float(last.effective_use_rate),
        float(np.mean(list(last.adoption_rate.values()))),
        float(np.mean([f.trust for f in active])) if active else 0.0,
        float(last.mean_wait_days),
        float(last.mitigation_rate),
        float(model.gov.spent_total),
    ])


def _run_with(params, seed, farmers, seasons):
    """Build a model from a perturbed parameter set, via disk.

    It has to go through the config directory. Assigning `m.cfg["params"]`
    on an already-constructed model does NOT work: __init__ has by then
    consumed most of these values to build the population, the providers and
    the SD stocks, so a perturbation applied afterwards reaches only the
    handful of parameters that happen to be read per-season. Every other
    parameter would be reported inert -- a silent false negative across most
    of the sweep, which is the exact defect class this audit exists to find,
    and which the integrity audit's capacity handle had already demonstrated
    twice before this module was written.
    """
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td)
        for f in CONFIG_DIR.glob("*.yaml"):
            shutil.copy(f, dst / f.name)
        (dst / "model_params.yaml").write_text(
            yaml.safe_dump(params, allow_unicode=True, sort_keys=False),
            encoding="utf-8")
        m = SmartAgriModel("integrated", seed=seed, n_farmers=farmers,
                           seasons=seasons, config_dir=dst)
        return _outcomes(m, m.run())


def audit(reps, farmers, seasons, pct, base_seed=91000, limit=None):
    cfg = load_configs(CONFIG_DIR)
    base_params = cfg["params"]
    seeds = [base_seed + i for i in range(reps)]

    targets = [(p, v) for p, v in _leaves(base_params)
               if not any(part in SKIP_PATH_PARTS for part in p)]
    if limit:
        targets = targets[:limit]

    base = np.array([_run_with(copy.deepcopy(base_params), s, farmers, seasons)
                     for s in seeds])

    rows = []
    for path, value in targets:
        if isinstance(value, list):
            hi = [x * (1 + pct) for x in value]
        elif value == 0:
            hi = pct              # nudge a zero off zero
        else:
            hi = value * (1 + pct)
        try:
            params = copy.deepcopy(base_params)
            _set(params, path, hi)
            got = np.array([_run_with(params, s, farmers, seasons)
                            for s in seeds])
        except Exception as exc:                      # noqa: BLE001
            rows.append({"path": ".".join(path), "moved": None,
                         "error": f"{type(exc).__name__}: {exc}"})
            continue
        delta = np.abs(got.mean(axis=0) - base.mean(axis=0))
        scale = np.maximum(np.abs(base.mean(axis=0)), 1e-9)
        moved = int(np.sum(delta / scale > 1e-6))
        rows.append({"path": ".".join(path), "moved": moved})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--farmers", type=int, default=120)
    ap.add_argument("--seasons", type=int, default=12)
    ap.add_argument("--pct", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rows = audit(args.reps, args.farmers, args.seasons, args.pct,
                 limit=args.limit)
    inert = [r for r in rows if r.get("moved") == 0]
    errs = [r for r in rows if r.get("moved") is None]

    for r in rows:
        if r.get("moved") is None:
            print(f"  ERROR  {r['path']}  {r['error']}")
        elif r["moved"] == 0:
            print(f"  INERT  {r['path']}")

    print("\n" + "=" * 78)
    print(f"{len(rows)} structural parameters perturbed by {args.pct:+.0%}: "
          f"{len(inert)} inert, {len(errs)} errored")
    print("\nAn inert parameter is not automatically a defect -- it may be "
          "dominated,\nbind only outside the baseline regime, or be "
          "descriptive. It always needs\nan explanation, and 'nothing reads "
          "it' is the one this is built to find.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "structural_audit.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")
    print(f"-> {OUT / 'structural_audit.json'}")


if __name__ == "__main__":
    main()
