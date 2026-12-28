import json

import numpy as np
import pandas as pd

from adapt_qz import offset
from baselines import RESULTS
from cnn_experiments import PREPARED
from download_stead import WINDOWS
from evaluation import magnitude_bin
from pick_qz import PICKS, read_counts
from prediction_intervals import LEVEL, load_records, upper_limit
from processing import SAMPLE_RATE
from select_qz import SELECTION as QZ_SELECTION
from select_stead import SAMPLES_AFTER_P, SAMPLES_BEFORE_P, SELECTION, read_table
from service import CORRECTED_WINDOW_S, EXAMPLES, SEED, SETTINGS, WINDOWS_S

STEAD_GROUPS = ['2.5-3', '3.5-4', '4.5-5', '5+']
QZ_GROUPS = ['3.5-4', '4.5-5']
TRAINING_SHARE = (0.5, 99.5)


def column(seconds):
    return f'CNN_{seconds}s_seed{SEED}'


def settings(validation, earlier):
    corrected_column = column(CORRECTED_WINDOW_S)
    shift = offset(earlier[corrected_column], earlier['magnitude'])(0)
    remaining = (earlier[corrected_column] + shift - earlier['magnitude']).abs()
    velocity = np.load(PREPARED / 'train_velocity.npy', mmap_mode='r')
    log_peak = {seconds: np.log10(np.abs(velocity[:, SAMPLES_BEFORE_P:SAMPLES_BEFORE_P + seconds * SAMPLE_RATE]).max(axis=1))
                for seconds in WINDOWS_S}
    return {
        'half_width': {seconds: round(upper_limit((validation[column(seconds)] - validation['magnitude']).abs(), LEVEL), 4)
                       for seconds in WINDOWS_S},
        'qz_correction': {'offset': round(shift, 4), 'half_width': round(upper_limit(remaining, LEVEL), 4)},
        'training_log_peak': {seconds: np.percentile(values, TRAINING_SHARE).round(3).tolist()
                              for seconds, values in log_peak.items()},
    }


def typical_records(records, prediction, groups):
    """From each magnitude group the record with the median error, so the examples are neither the best nor the worst."""
    error = (prediction - records['magnitude']).abs()
    chosen = []
    for group in groups:
        in_group = error[magnitude_bin(records['magnitude']) == group].sort_values(kind='stable')
        chosen.append(in_group.index[len(in_group) // 2])
    return records.loc[chosen]


def example(record, data, counts, sensitivity):
    return {'id': record.trace_name, 'data': data, 'station': record.station, 'magnitude': record.magnitude,
            'magnitude_type': record.magnitude_type, 'distance_km': round(record.distance_km),
            'sensitivity': sensitivity, 'sample_rate': SAMPLE_RATE, 'p_index': SAMPLES_BEFORE_P,
            'counts': [round(float(value), 2) for value in counts]}


def stead_examples(test):
    chosen = typical_records(test, test[column(3)], STEAD_GROUPS)
    selection = read_table(SELECTION)
    windows = np.load(WINDOWS, mmap_mode='r')
    rows = selection.reset_index().set_index('trace_name').loc[chosen['trace_name'], ['index', 'sensitivity']]
    return [example(record, 'STEAD test', windows[row], sensitivity)
            for record, (row, sensitivity) in zip(chosen.itertuples(), rows.itertuples(index=False))]


def qz_examples(later, shift):
    chosen = typical_records(later, later[column(3)] + shift, QZ_GROUPS)
    about = read_table(QZ_SELECTION).merge(read_table(PICKS), on='record').set_index('record')
    examples = []
    for record in chosen.itertuples():
        row = about.loc[record.trace_name]
        counts, predicted = read_counts(record.trace_name, row['predicted_p_time'])
        p = predicted + round(row['seconds_after_predicted_p'] * SAMPLE_RATE)
        examples.append(example(record, 'QZ from 2025', counts[p - SAMPLES_BEFORE_P:p + SAMPLES_AFTER_P], row['sensitivity']))
    return examples


def main():
    validation, test, _, earlier, later = load_records()
    values = settings(validation, earlier)
    SETTINGS.parent.mkdir(exist_ok=True)
    SETTINGS.write_text(json.dumps(values, indent=2) + '\n', encoding='utf-8')
    examples = stead_examples(test) + qz_examples(later, values['qz_correction']['offset'])
    EXAMPLES.write_text('[\n' + ',\n'.join(json.dumps(item) for item in examples) + '\n]\n', encoding='utf-8')
    print(json.dumps(values))
    print(pd.DataFrame(examples).drop(columns='counts').to_string(index=False))


if __name__ == '__main__':
    main()
