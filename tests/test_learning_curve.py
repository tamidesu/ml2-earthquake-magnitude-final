import numpy as np
import pandas as pd

from learning_curve import PASSES_PER_EPOCH, PERCENTS, comparison_table, drawn_records


def test_draws_keep_whole_earthquakes_and_are_nested():
    earthquake = pd.Series(np.random.default_rng(0).integers(0, 1000, 5000))
    draws = {percent: set(drawn_records(earthquake, percent, seed=3)) for percent in [10, 25, 50, 100]}
    assert draws[10] < draws[25] < draws[50] < draws[100] == set(range(5000))
    for percent, drawn in draws.items():
        inside = earthquake.iloc[sorted(drawn)]
        assert inside.nunique() == round(earthquake.nunique() * percent / 100)
        assert not set(inside) & set(earthquake.drop(list(drawn)))
    assert draws[10] != set(drawn_records(earthquake, 10, seed=4))


def test_every_size_gets_the_same_number_of_records_per_epoch():
    assert all(percent * passes == 100 for percent, passes in PASSES_PER_EPOCH.items())


def test_table_compares_each_size_with_the_next_smaller_one():
    records = pd.DataFrame({'earthquake': range(20), 'station': 'A.B', 'magnitude': np.linspace(3, 5.5, 20)})
    size_of_error = {('B2', 50): 0.5, ('B2', 100): 0.4, ('CNN', 50): 0.3, ('CNN', 100): 0.1}
    predictions = {case: pd.DataFrame({'seed0': records['magnitude'] + error, 'seed1': records['magnitude'] - error})
                   for case, error in size_of_error.items()}
    assert PERCENTS == [10, 25, 50, 100]
    predictions |= {(model, percent): predictions[model, 50] for model in ['B2', 'CNN'] for percent in [10, 25]}
    table = comparison_table(records, predictions).query('records == "all"').set_index(['model', 'percent'])
    assert np.allclose(table.loc[('CNN', 100), ['against_smaller', 'smaller_low', 'smaller_high']].astype(float), -0.2)
    assert np.isclose(table.loc[('CNN', 100), 'against_B2'], -0.3)
    assert np.isnan(table.loc[('CNN', 10), 'against_smaller'])
