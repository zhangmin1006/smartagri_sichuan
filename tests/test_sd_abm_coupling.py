"""Every SD stock must feed back into the ABM, or it is not a hybrid model.

The v0.5.0 structural audit found `institutional_trust` and `capable_farmers`
advanced every season, written into the season record, plotted -- and read by
nothing that affects a decision. Clamping either to an absurd value for twelve
seasons left all seven measured ABM outcomes BIT-IDENTICAL:

    clamped stock      outcomes moved
    trust = 0.05             0 / 7
    trust = 0.95             0 / 7
    capable_share = 0.0      0 / 7
    capable_share = 1.0      0 / 7
    reliability = 0.25       7 / 7
    reliability = 0.995      7 / 7
    budget = 0.0             7 / 7

Two of the four stocks were decorative. That is a claim-level defect rather
than a parameter-level one: this model is presented as an ABM-SD hybrid, and
half of its stocks closed no loop.

Both had a PARALLEL implementation inside the ABM, which is why five audit
rounds missed it. P4 training raises `digital_literacy` on sampled farmers
directly, so `skill_gain` moved four outcomes in the lever audit while every
`capable_farmers` stock parameter sat inert. Farmer trust is a per-agent
attribute updated by agent-level events, entirely separate from the SD trust
stock. Each stock shadowed a real quantity without feeding it, so the outputs
looked alive.

These tests pin the coupling. The clamp is the instrument -- a stock the ABM
reads cannot be pinned at either extreme without something downstream noticing.
"""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smartagri.model import SmartAgriModel

TECHS = ("T1", "T2", "T3")


def _outcomes(m, recs):
    active = [f for f in m.farmers if not f.exited]
    last = recs[-1]
    return np.array([
        last.effective_use_rate,
        float(np.mean(list(last.adoption_rate.values()))),
        last.mitigation_rate,
        float(np.mean([f.trust for f in active])) if active else 0.0,
        float(np.mean([f.digital_literacy for f in active])) if active else 0.0,
    ])


def _run(clamp=None, value=None, seed=1234, seasons=12):
    """Run with one SD stock pinned after every SD update."""
    m = SmartAgriModel("integrated", seed=seed, n_farmers=120, seasons=seasons)
    if clamp is not None:
        real_step = m.sd.step

        def patched(dt, fb, pol):
            real_step(dt, fb, pol)
            setattr(m.sd, clamp, value)
            return m.sd.interface()

        m.sd.step = patched
        setattr(m.sd, clamp, value)
    return _outcomes(m, m.run())


@pytest.mark.parametrize("stock,lo,hi", [
    ("trust", 0.05, 0.95),
    ("capable_share", 0.0, 1.0),
    ("reliability", 0.25, 0.995),
])
def test_every_sd_stock_reaches_the_abm(stock, lo, hi):
    """Pinning a stock at either extreme must change something downstream.

    Asserted on the SPREAD between the two extremes rather than against the
    free-running baseline, so it cannot pass by accident when a stock happens
    to sit near one end of its range anyway.
    """
    a = _run(stock, lo)
    b = _run(stock, hi)
    rel = np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), 1e-9)
    assert rel.max() > 1e-6, (
        f"SD stock '{stock}' is decorative: pinned at {lo} and at {hi} the "
        f"ABM produced identical outcomes {a}. A stock the ABM never reads "
        f"is not part of a hybrid model.")


def test_institutional_trust_moves_farmer_trust_in_the_right_direction():
    """High institutional reputation must not lower individual trust.

    The coupling is a mean reversion toward the institutional level (I3 P44/P155,
    I2 P144), so the direction is the whole content of the claim;
    the magnitude is analyst-selected and deliberately slow.
    """
    lo = _run("trust", 0.05)
    hi = _run("trust", 0.95)
    assert hi[3] > lo[3], (
        f"farmer trust under a trusted institution ({hi[3]:.4f}) should "
        f"exceed that under a distrusted one ({lo[3]:.4f})")


def test_capable_share_raises_ambient_literacy():
    """A skilled environment must not lower literacy.

    I3 P67: the devices gather plenty of data and there is nobody to read it,
    so it never becomes a farming decision. The ambient stock of people who
    can interpret is the constraint this represents -- distinct from P4's
    direct training, which targets a sample of farmers.
    """
    lo = _run("capable_share", 0.0)
    hi = _run("capable_share", 1.0)
    assert hi[4] > lo[4], (
        f"literacy in a skilled environment ({hi[4]:.4f}) should exceed that "
        f"in an unskilled one ({lo[4]:.4f})")


def test_the_couplings_can_be_switched_off():
    """Setting both coefficients to zero must restore the decorative case.

    This is what makes the coupling measurable rather than merely present: the
    ablation that says what it is worth is the same switch that recovers the
    pre-v0.5.0 model.
    """
    def run_with(pull, ambient, stock, value):
        m = SmartAgriModel("integrated", seed=1234, n_farmers=120, seasons=12)
        m.cfg["params"]["sd_coupling"]["institutional_trust_pull"] = pull
        m.cfg["params"]["sd_coupling"]["ambient_literacy_gain"] = ambient
        real_step = m.sd.step

        def patched(dt, fb, pol):
            real_step(dt, fb, pol)
            setattr(m.sd, stock, value)
            return m.sd.interface()

        m.sd.step = patched
        setattr(m.sd, stock, value)
        return _outcomes(m, m.run())

    off_lo = run_with(0.0, 0.0, "trust", 0.05)
    off_hi = run_with(0.0, 0.0, "trust", 0.95)
    assert np.allclose(off_lo, off_hi), (
        "with the coupling off, SD trust should be decorative again")
