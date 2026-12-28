import numpy as np
import pandas as pd

from adapt_qz import SPLIT_DATE, corrected, offset
from baselines import RESULTS, WINDOWS_S
from compare_cnn import UNUSUAL_STATION
from evaluation import bootstrap_mean, magnitude_bin

LEVEL = 0.9
MODELS = ['B0', 'B2', 'CNN']
MAIN_WINDOW_S = 3
TABLE = RESULTS / 'prediction_intervals.csv'
BY_GROUP = RESULTS / 'prediction_intervals_by_group.csv'


def upper_limit(errors, level):
    """Conformal quantile: a new error from the same source is at most this large with the given probability."""
    rank = int(np.ceil(round(level * (len(errors) + 1), 9)))
    return np.sort(errors)[rank - 1] if rank <= len(errors) else np.inf


def one_width(prediction, records, new_prediction, new_records):
    width = upper_limit((records['magnitude'] - prediction).abs(), LEVEL)
    return new_prediction - width, new_prediction + width


def margins_by_scale(prediction, records, new_prediction, new_records):
    error = records['magnitude'] - prediction
    one_side = (1 + LEVEL) / 2
    below = new_records['magnitude_type'].map((-error).groupby(records['magnitude_type']).agg(upper_limit, one_side))
    above = new_records['magnitude_type'].map(error.groupby(records['magnitude_type']).agg(upper_limit, one_side))
    return new_prediction - below, new_prediction + above


def predictions_of(records, model, seconds=MAIN_WINDOW_S):
    return records.filter(regex=f'^{model}_{seconds}s')


def intervals(method, known, known_predictions, new, new_predictions):
    """Whether each new record is covered and how wide its interval is, one column per CNN seed."""
    covered, width = {}, {}
    for column in known_predictions:
        low, high = method(known_predictions[column], known, new_predictions[column], new)
        covered[column] = new['magnitude'].between(low, high)
        width[column] = high - low
    return pd.DataFrame(covered).astype(float), pd.DataFrame(width)


def summary(covered, width, records):
    by_record = covered.mean(axis=1)
    low, high = bootstrap_mean(by_record, records['earthquake'])
    site_low, site_high = bootstrap_mean(by_record, records['site'])
    return {'n': len(records), 'coverage': by_record.mean(), 'low': low, 'high': high, 'site_low': site_low,
            'site_high': site_high, 'sd_over_seeds': covered.mean().std(), 'width': width.mean().mean()}


def load_records():
    validation, test, qz = [pd.read_csv(RESULTS / f'final_predictions_{name}.csv') for name in ['validation', 'test', 'qz']]
    qz = qz[qz['magnitude_type'] == 'mb'].reset_index(drop=True)
    is_earlier = pd.to_datetime(qz['trace_name'].str[:8]) < SPLIT_DATE
    return validation, test, qz, qz[is_earlier].reset_index(drop=True), qz[~is_earlier].reset_index(drop=True)


def stead_cases(validation, test, qz):
    usual = validation[validation['station'] != UNUSUAL_STATION]
    main = ('one width', one_width, validation, MAIN_WINDOW_S)
    for data, records in [('STEAD test', test), ('QZ mb', qz)]:
        cases = [(model, *main) for model in MODELS]
        cases += [('CNN', 'one width', one_width, validation, seconds) for seconds in WINDOWS_S if seconds != MAIN_WINDOW_S]
        cases += [('CNN', 'margins by scale', margins_by_scale, validation, MAIN_WINDOW_S),
                  ('CNN', f'one width without {UNUSUAL_STATION}', one_width, usual, MAIN_WINDOW_S)]
        for model, version, method, known, seconds in cases:
            yield (data, model, version, seconds), records, intervals(
                method, known, predictions_of(known, model, seconds), records, predictions_of(records, model, seconds))


def local_cases(validation, earlier, later):
    before, after = [corrected('CNN', offset, earlier, records) for records in (earlier, later)]
    raw = predictions_of(later, 'CNN')
    stead = predictions_of(validation, 'CNN')
    for version, known, known_predictions, new_predictions in [
            ('no correction, STEAD width', validation, stead, raw),
            ('offset, STEAD width', validation, stead, after),
            ('offset, QZ width', earlier, before, after)]:
        yield (('QZ mb from 2025', 'CNN', version, MAIN_WINDOW_S), later,
               intervals(one_width, known, known_predictions, later, new_predictions))


def coverage_by_group(covered, records):
    groups = {'magnitude': magnitude_bin(records['magnitude']), 'scale': records['magnitude_type']}
    tables = [covered.mean(axis=1).groupby(group.rename('value'), observed=True).agg(['size', 'mean']).reset_index()
              .assign(group=name) for name, group in groups.items()]
    return pd.concat(tables).rename(columns={'size': 'n', 'mean': 'coverage'})


def main():
    validation, test, qz, earlier, later = load_records()
    rows, by_group = [], []
    for case, records, (covered, width) in [*stead_cases(validation, test, qz), *local_cases(validation, earlier, later)]:
        name = dict(zip(['data', 'model', 'version', 'seconds'], case))
        rows.append(name | summary(covered, width, records))
        if case[1] == 'CNN' and case[3] == MAIN_WINDOW_S:
            by_group.append(coverage_by_group(covered, records).assign(data=case[0], version=case[2]))
    table, by_group = pd.DataFrame(rows), pd.concat(by_group)[['data', 'version', 'group', 'value', 'n', 'coverage']]
    table.round(6).to_csv(TABLE, index=False)
    by_group.round(6).to_csv(BY_GROUP, index=False)
    print(table.round(3).to_string(index=False))
    print(by_group.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
