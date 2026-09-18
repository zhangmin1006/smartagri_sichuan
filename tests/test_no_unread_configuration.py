"""Every configuration key must either be read by the code or be on a list.

This test exists because the same defect was found three times, by hand, in
three separate audit rounds:

  v0.4.7  four provider risk-attitude covariates -- inside the mechanism the
          whole model is built around -- that no code read
  v0.4.9  failure_rate_annual, repair_delay_days_prior, requires_water_source,
          congestion_sensitive, mountain_allocation_share, false_alarm_penalty

A declared-but-unread key is worse than a missing one, because a declared key
is a claim. `failure_rate_annual: 0.22` says the model breaks equipment. P3's
`equity_flag: depends_on_allocation` next to `mountain_allocation_share` says
the instrument can be aimed uphill. Neither was true, and three rounds of
documentation cited those files as the specification.

Writing this test immediately found a seventh, of a different kind: D2 lists
`flowering` in its `crop_stages_at_risk`, `stage_vulnerability` had no entry
for it, and `damage_fraction` defaulted to 1.0 -- the top of the declared
range -- so a quarter of all flood events silently took the most damaging
value in the table. That one was a config-to-config mismatch hidden by a
plausible default, which no amount of reading either file would have caught.

The check is deliberately crude: a key counts as read if its name appears
anywhere in `src/`. It cannot catch a key that is read into a variable and
then dropped -- that class needs the does-it-change-anything tests in the
other modules. What it does catch is a key with NO reader at all, on every
commit, which beats a careful audit that happens once a quarter.

The two exemption lists are the specification of what the configuration
records but does not do. Adding to either is a deliberate act that shows up in
review. That is the point.
"""
from pathlib import Path
import re

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
SRC = ROOT / "src"


# Subtrees that are documentation by design: the real policy landscape, the
# ABM/SD ownership contract, provenance blocks, and the profile NAMES (which
# are data selected by string at the CLI, not parameter names). Matched as a
# path prefix, so everything below them is exempt.
DOCUMENTARY_SUBTREES = (
    ("policies.yaml", ("national",)),
    ("policies.yaml", ("provincial",)),
    ("model_params.yaml", ("sd", "interface_contract")),
    # Read DYNAMICALLY, by stage name, from the shock event -- so the
    # name-in-source check cannot see them. Covered properly, and more
    # strictly, by test_every_crop_stage_at_risk_has_a_vulnerability.
    ("model_params.yaml", ("loss", "stage_vulnerability")),
    ("model_params.yaml", ("meta",)),
    ("technologies.yaml", ("meta",)),
    ("disruptions.yaml", ("meta",)),
    ("policies.yaml", ("meta",)),
    ("interview_profiles.yaml", ("meta",)),
    ("interview_profiles.yaml", ("profiles",)),   # profile names
)

# Individual keys that are declared on purpose and read by nothing. See
# section 6C.5 of docs/05_interview_evidence_and_validation.md.
DESCRIPTIVE = {
    # Durations in days, in a model that steps in seasons. Shock intensity
    # travels through severity and availability multipliers; a duration has
    # nowhere to enter without a within-season time base the model lacks.
    "typical_duration_days",
    "outage_duration_days",
    # On D4, the input-price shock, moved out of the modelled set in the
    # Aug-2026 scope revision with its own `why_deferred`. Unread because the
    # whole disruption is. `risk_aversion_shift: 0.08` duplicates
    # `stress_shift.input_price_shock`, which is where the model WOULD read
    # it; the two have to move together if D4 is ever reinstated.
    "liquidity_stress_elasticity",
    "risk_aversion_shift",
    "input_price_shock",
    # Inert at their declared values -- two are zero, and a 180-day voucher
    # spans the season it is issued in either way. They mark where a non-zero
    # value would attach.
    "capex_per_farm",
    "liquidity_floor",
    "validity_days",
    # Calendar context. Only `critical_window_months` drives the season
    # profile; sowing and harvest months situate it for the reader.
    "sowing_month",
    "harvest_month",
    # Retained for provenance and explicitly IGNORED since v0.4.3, when P3 and
    # P4 were re-expressed in coverage and population-share units.
    "legacy_new_centres_per_year",
    "legacy_units_per_centre",
    "legacy_slots_per_year",
    # Provider covariates with no attribute to attach to and no interview
    # basis for a distribution. See the covariates_not_implemented block.
    "years_operating",
    "contract_diversification",
    "debt_ratio",
    # Prose and provenance fields.
    "decision_date",
    "selection_rationale",
    "tier1_rationale",
    "scope_change_2026_08",
    "spatial_signature",
    "why_included",
    "why_deferred",
    "verify_queries",
    "data_needed",
    "abm_mechanism",
    "compiled",
    "options",
    "name_en",
    "name_zh",
    "evidence_grade",
    "state_warning",
    "covariates_not_implemented",
}


def _walk(node, path, out):
    """Yield (path, key) for every mapping key in the document."""
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(k, str):
                out.append((path, k))
                _walk(v, path + (k,), out)
    elif isinstance(node, list):
        for v in node:
            _walk(v, path, out)
    return out


def _exempt_subtree(config_name, path, key):
    full = path + (key,)
    for name, prefix in DOCUMENTARY_SUBTREES:
        if name != config_name:
            continue
        if full[:len(prefix)] == prefix:
            return True
    return False


@pytest.fixture(scope="module")
def source_text():
    return "\n".join(p.read_text(encoding="utf-8") for p in SRC.rglob("*.py"))


@pytest.mark.parametrize("config_name", sorted(
    p.name for p in CONFIG.glob("*.yaml")))
def test_every_declared_key_has_a_reader(config_name, source_text):
    doc = yaml.safe_load((CONFIG / config_name).read_text(encoding="utf-8"))
    unread = []
    for path, key in _walk(doc, (), []):
        if key in DESCRIPTIVE:
            continue
        if _exempt_subtree(config_name, path, key):
            continue
        if len(key) < 4 or not re.fullmatch(r"[a-z][a-z0-9_]*", key):
            continue          # ids, terrain names, tech codes
        if key not in source_text:
            unread.append("/".join(path + (key,)))
    assert not unread, (
        f"{config_name} declares keys that no code in src/ reads: {unread}. "
        "A declared key is a claim about the model's behaviour. Either wire "
        "it up, or add it to DESCRIPTIVE in this file with the reason.")


def test_the_descriptive_list_is_not_stale():
    """A key on the exemption list that IS read now should leave the list.

    Otherwise the list becomes a graveyard and stops meaning anything.
    """
    declared = set()
    for path in CONFIG.glob("*.yaml"):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        declared.update(k for _, k in _walk(doc, (), []))
    gone = sorted(k for k in DESCRIPTIVE if k not in declared)
    assert not gone, (
        f"DESCRIPTIVE names keys that no config declares any more: {gone}")


def test_every_crop_stage_at_risk_has_a_vulnerability():
    """The config-to-config mismatch that writing this module found.

    `damage_fraction` used to default a missing stage to 1.0, the top of the
    declared range, so `flowering` -- listed in D2's crop_stages_at_risk and
    absent from stage_vulnerability -- silently gave every fourth flood event
    the most damaging value in the table. The lookup is strict now; this
    catches the mismatch at the config level, with a better message.
    """
    params = yaml.safe_load(
        (CONFIG / "model_params.yaml").read_text(encoding="utf-8"))
    disrupt = yaml.safe_load(
        (CONFIG / "disruptions.yaml").read_text(encoding="utf-8"))
    declared = set(params["loss"]["stage_vulnerability"])

    missing = {}
    for tier in ("tier1", "tier2", "deferred"):
        for entry in disrupt.get(tier) or []:
            for stage in entry.get("crop_stages_at_risk") or []:
                if stage not in declared:
                    missing.setdefault(entry["id"], []).append(stage)
    assert not missing, (
        f"disruptions name crop stages with no vulnerability declared: "
        f"{missing}. A missing stage used to silently take 1.0.")
