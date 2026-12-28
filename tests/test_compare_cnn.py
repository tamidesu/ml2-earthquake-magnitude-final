import numpy as np
import pandas as pd

from compare_cnn import compare_with_boosting


def predictions_with_errors(cnn_error, boosting_error, records=400):
    magnitude = np.random.default_rng(0).uniform(2.5, 5, records)
    return pd.DataFrame({'earthquake': np.arange(records) // 2, 'magnitude': magnitude,
                         'B2_3s': magnitude + boosting_error,
                         'CNN_3s_seed0': magnitude + cnn_error, 'CNN_3s_seed1': magnitude - cnn_error})


def test_smaller_cnn_error_passes_and_equal_error_does_not():
    assert compare_with_boosting(predictions_with_errors(0.1, 0.2), 3)['cnn_better']
    assert not compare_with_boosting(predictions_with_errors(0.2, 0.2), 3)['cnn_better']


def test_seed_errors_are_averaged_and_not_the_predictions():
    result = compare_with_boosting(predictions_with_errors(0.3, 0.2), 3)
    assert np.isclose(result['mae_difference'], 0.1)
