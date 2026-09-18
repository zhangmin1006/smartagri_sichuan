"""Round-11 fixes to the Detailed Model document: legacy v0.2 text the first pass missed."""
from __future__ import annotations

from .common import t7_note

from .detailed_doc import set_row
from .spec_fixes import INSTRUMENT_VARS

SEQUENCE = [
    ("1.  SD → ABM", "1.  SD → ABM  —  Read budget, capacity, reliability, institutional trust and the capable-farmer share."),
    ("4.  Matching", "4.  Failures and shocks  —  Draw equipment failures, then correlated shocks (5.2)–(5.3); availability may collapse."),
    ("5.  Contracting", "5.  Matching  —  Aggregate demand, assign requests to provider markets, allocate capacity."),
    ("6.  Shocks", "6.  Contracting  —  For each matched pair solve (2.10)–(2.16) for e*, contract form and b(e*); apply (3.1)."),
]


def update(E, F):
    for prefix, text in SEQUENCE:
        E.set(prefix, text)
    E.set("Two further steps were added after version 0.2.",
          "Two steps were added after version 0.2. Equipment failures are drawn just before the shocks "
          "(step 4), so availability can collapse through breakdown as well as outage, and the event is "
          "drawn before dispatch so reserved capacity can respond to a warning. After the SD step, every "
          "active farmer's trust is pulled toward the institutional-trust stock and technology holders "
          "gain literacy in proportion to the capable-farmer stock.")

    shock = E.table_with_header("ID", "Shock", "Family", "P(ann.)")
    for row in shock.rows:
        hid = row.cells[0].text.strip()
        if hid in F.disrupt:
            E._set_cell(row.cells[3], f"{F.disrupt[hid]['model']['annual_probability_prior']:.3f}")
    par = E.find("Table 8.")
    E.set(par, par.text + " Annual probabilities are estimated from ERA5 reanalysis 1991-2024 and "
               "tested on the held-out decade 2015-2024.")
    rho = ", ".join(f"{h} {F.disrupt[h]['model']['spatial_correlation']:g}" for h in ("D1", "D2", "D3"))
    E.insert_after(E.find("sev_c = clip["),
        f"Superseded in version 0.3: county occurrence is drawn from a Gaussian copula with a latent "
        f"correlation estimated per hazard by tetrachoric correction ({rho}), and county probabilities "
        f"differ by archetype. Equation (5.3) is kept for the record.")

    E.set("More adoption raises service demand",
          "More adoption raises service demand; demand raises utilisation; utilisation raises waiting "
          "time through the convex function (6.4); and longer waits raise the access-cost term in (4.9), "
          "suppressing further adoption. The loop is benign at low utilisation and sharply punitive above "
          "ϱ = 0.85. Where capacity is short a voucher converts money into queue rather than protection; "
          "at the calibrated coverage the plains rarely reach that region, which is why the voucher alone "
          f"still gains {100*F.mc_gain('voucher')['rel']:+.1f}% in the paired Monte Carlo.")
    E.set("Both layers advance on the same half-year step",
          "Both layers advance on the same half-year step, so no interpolation is required. Within a "
          "season the ABM reads the SD state before any agent acts, and the SD layer advances only after "
          "every agent outcome is resolved. Policy flows specified annually — P3's coverage points per "
          "year, P4's share of farmers trained per year — are divided by the number of seasons per year.")
    tbl = E.table_with_header("ID", "Instrument", "Decision variables", "Enters at")
    for pid, text in INSTRUMENT_VARS.items():
        set_row(E, tbl, pid, [None, text])
    E.set("Every scenario faces the SAME shock sequence",
          "Every scenario faces the SAME shock sequence within each replicate, a variance-reduction device "
          "that attributes differences to policy rather than shock luck. The sequence is drawn in "
          "experiments.py with a fixed hazard mix — D1 in 25 per cent of seasons, D2 in 28 and D3 in 9 — "
          "deliberately heavier than the ERA5 annual probabilities so that a short run exercises each "
          "hazard. That mix predates the ERA5 calibration and has not been re-derived from it. "
          f"Policy effects are therefore not taken from these runs: with {F.run_meta['reps']} replicates "
          f"{t7_note(F).split('; ', 1)[1]}. They come from the paired Monte Carlo, which draws shocks from "
          "the calibrated process with the same seed for every scenario in a replicate, so the "
          "variance-reduction device is kept.")
