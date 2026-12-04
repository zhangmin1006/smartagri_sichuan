import pandas as pd
from smartagri.validate import _compound_event_indicators


def test_low_heat_percentile_does_not_remove_five_day_event_minimum():
    hot = pd.DataFrame({'county': [0, 0, 0, 0, 1, 2, 3, 5]})
    dry = pd.DataFrame({'county': [-1.2] * 8})
    observed = _compound_event_indicators(dry, hot)
    assert observed['county'].tolist() == [False] * 7 + [True]


def test_cold_county_drought_alone_is_not_a_compound_event():
    hot = pd.DataFrame({'mountain': [0] * 8})
    dry = pd.DataFrame({'mountain': [-2.0] * 8})
    assert not _compound_event_indicators(dry, hot).to_numpy().any()
