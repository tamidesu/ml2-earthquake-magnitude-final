import numpy as np
import pandas as pd

from final_tables import absolute_error, main_table


def test_cnn_error_is_averaged_over_seeds_and_offset_is_removed():
    magnitude = np.linspace(3, 5, 50)
    columns = {f'{model}_{seconds}s': magnitude - 0.3 for model in ['B0', 'B1', 'B2'] for seconds in [1, 2, 3]}
    columns |= {f'CNN_{seconds}s_seed{seed}': magnitude + sign for seconds in [1, 2, 3]
                for seed, sign in enumerate([0.1, -0.3])}
    predictions = pd.DataFrame({'magnitude': magnitude, 'earthquake': range(50)} | columns)
    assert np.allclose(absolute_error(predictions, 'CNN', 3), 0.2)
    table = main_table(predictions).set_index(['model', 'seconds'])
    assert np.isclose(table.loc[('B2', 3), 'mae'], 0.3)
    assert np.isclose(table.loc[('CNN', 3), 'bias'], -0.1)
    assert np.allclose(table['mae_without_median_error'], 0)
