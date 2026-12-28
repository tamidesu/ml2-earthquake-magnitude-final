import pandas as pd

from baselines import RESULTS, WINDOWS_S
from evaluation import bootstrap_mean, magnitude_bin, summarize

MODELS = ['B0', 'B1', 'B2', 'CNN']
DISTANCE_BINS_KM = [0, 50, 100, 150, 200]
MAIN_WINDOW_S = 3


def model_errors(predictions, model, seconds):
    """Prediction minus catalogue magnitude; one column, or one for each CNN seed."""
    return predictions.filter(regex=f'^{model}_{seconds}s').sub(predictions['magnitude'], axis=0)


def absolute_error(predictions, model, seconds):
    return model_errors(predictions, model, seconds).abs().mean(axis=1)


def main_table(predictions):
    rows = []
    for model in MODELS:
        for seconds in WINDOWS_S:
            errors = model_errors(predictions, model, seconds)
            runs = pd.DataFrame([summarize(predictions['magnitude'], predictions['magnitude'] + errors[column])
                                 for column in errors])
            low, high = bootstrap_mean(absolute_error(predictions, model, seconds), predictions['earthquake'])
            without_offset = (errors - errors.median()).abs().mean().mean()
            rows.append({'model': model, 'seconds': seconds} | runs.mean().to_dict()
                        | {'mae_low': low, 'mae_high': high, 'mae_sd_over_seeds': runs['mae'].std(),
                           'mae_without_median_error': without_offset})
    return pd.DataFrame(rows)


def paired_differences(predictions, pairs):
    rows = []
    for (model, seconds), (other, other_seconds) in pairs:
        difference = absolute_error(predictions, model, seconds) - absolute_error(predictions, other, other_seconds)
        low, high = bootstrap_mean(difference, predictions['earthquake'])
        site_low, site_high = bootstrap_mean(difference, predictions['site'])
        rows.append({'first': f'{model} {seconds} s', 'second': f'{other} {other_seconds} s',
                     'mae_difference': difference.mean(), 'low': low, 'high': high,
                     'site_low': site_low, 'site_high': site_high})
    return pd.DataFrame(rows)


def group_table(predictions, seconds=MAIN_WINDOW_S):
    groups = {
        'magnitude': magnitude_bin(predictions['magnitude']),
        'distance_km': pd.cut(predictions['distance_km'], DISTANCE_BINS_KM),
        'scale': predictions['magnitude_type'],
        'central_asia': predictions['central_asia'],
    }
    tables = []
    for name, group in groups.items():
        columns = {'records': predictions.groupby(group, observed=True).size()}
        for model in MODELS:
            columns[f'{model}_mae'] = absolute_error(predictions, model, seconds).groupby(group, observed=True).mean()
        for model in ['B2', 'CNN']:
            error = model_errors(predictions, model, seconds).mean(axis=1)
            columns[f'{model}_bias'] = error.groupby(group, observed=True).mean()
        tables.append(pd.DataFrame(columns).rename_axis('value').reset_index().assign(group=name))
    return pd.concat(tables, ignore_index=True).set_index('group').reset_index()


PAIRS = [(('CNN', seconds), ('B2', seconds)) for seconds in WINDOWS_S] + [
    (('CNN', 3), ('B0', 3)), (('B2', 3), ('B0', 3)), (('B2', 3), ('B1', 3)),
    (('CNN', 2), ('CNN', 1)), (('CNN', 3), ('CNN', 2)), (('B2', 3), ('B2', 1))]


def against_own_median(predictions, seconds=MAIN_WINDOW_S):
    """The models against one constant that has seen the labels: the median magnitude of these same records."""
    constant_error = (predictions['magnitude'] - predictions['magnitude'].median()).abs()
    rows = []
    for model in MODELS:
        difference = absolute_error(predictions, model, seconds) - constant_error
        low, high = bootstrap_mean(difference, predictions['earthquake'])
        rows.append({'model': model, 'constant_mae': constant_error.mean(), 'mae_difference': difference.mean(),
                     'low': low, 'high': high})
    return pd.DataFrame(rows)


def write_tables(name, predictions):
    for table, kind in [(main_table(predictions), 'main'), (paired_differences(predictions, PAIRS), 'differences'),
                        (group_table(predictions), 'groups'), (against_own_median(predictions), 'own_median')]:
        table.round(6).to_csv(RESULTS / f'final_{name}_{kind}.csv', index=False)
        print(f'\n{name}: {kind}\n{table.round(3).to_string(index=False)}')


def main():
    write_tables('test', pd.read_csv(RESULTS / 'final_predictions_test.csv'))
    qz = pd.read_csv(RESULTS / 'final_predictions_qz.csv')
    is_mb = qz['magnitude_type'] == 'mb'
    write_tables('qz_mb', qz[is_mb].reset_index(drop=True))
    write_tables('qz_other_scales', qz[~is_mb].reset_index(drop=True))


if __name__ == '__main__':
    main()
