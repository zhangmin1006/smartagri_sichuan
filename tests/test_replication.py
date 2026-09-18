"""The replication audit must reproduce the single runs it replicates, and its
sensitivity statistic must be the audit's own formula (audit rounds 13-14)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from smartagri.experiments import rq2_resilience
from smartagri.replication import delivery_effect, part_rq2


def test_seed_zero_reproduces_the_single_seed_experiment():
    rep = part_rq2([0], n_farmers=30).drop(columns=["seed"]).reset_index(drop=True)
    one = rq2_resilience(30, seed=17)["summary"].reset_index(drop=True)
    pd.testing.assert_frame_equal(rep, one)


def test_delivery_effect_is_change_in_seed_means_not_mean_of_changes():
    # seed 0: base 1 -> 2 (+100%); seed 1: base 3 -> 3 (0%). The mean of the
    # per-seed changes is 50%; the audit formula compares seed means, 2 -> 2.5,
    # which is +25%.
    rows = []
    for seed, base, value in ((0, 1.0, 2.0), (1, 3.0, 3.0)):
        rows.append(dict(seed=seed, parameter="p", direction="high", output="mitigation_rate",
                         base=base, value=value))
    eff = delivery_effect(pd.DataFrame(rows))
    assert np.isclose(eff["p"], 25.0)
