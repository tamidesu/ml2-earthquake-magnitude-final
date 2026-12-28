import pandas as pd

from baselines import RESULTS, WINDOWS_S
from cnn_experiments import PREPARED
from evaluation import bootstrap_mean, summarize

UNUSUAL_STATION = 'IU.SNZO'


def seed_columns(predictions, seconds):
    return [column for column in predictions if column.startswith(f'CNN_{seconds}s_seed')]


def compare_with_boosting(predictions, seconds):
    """Paired difference in absolute error, CNN minus B2. The CNN error of a record is its mean over the seeds."""
    seeds = predictions[seed_columns(predictions, seconds)]
    cnn_error = seeds.sub(predictions['magnitude'], axis=0).abs().mean(axis=1)
    difference = cnn_error - (predictions[f'B2_{seconds}s'] - predictions['magnitude']).abs()
    low, high = bootstrap_mean(difference, predictions['earthquake'])
    return {'mae_difference': difference.mean(), 'low': low, 'high': high, 'cnn_better': high < 0}


def seed_summary(predictions, seconds):
    return pd.DataFrame([summarize(predictions['magnitude'], predictions[column])
                         for column in seed_columns(predictions, seconds)])


def main():
    baselines = pd.read_csv(RESULTS / 'validation_predictions_baselines.csv')
    cnn = pd.read_csv(RESULTS / 'validation_predictions_cnn.csv')
    predictions = baselines.merge(cnn, on='trace_name', validate='one_to_one')
    assert len(predictions) == len(baselines) == len(cnn)
    records = pd.read_csv(PREPARED / 'validation_records.csv', usecols=['trace_name', 'station'])
    assert records['trace_name'].equals(predictions['trace_name'])
    station = records['station']

    summaries, gate = [], []
    for seconds in WINDOWS_S:
        by_seed = seed_summary(predictions, seconds)
        boosting = summarize(predictions['magnitude'], predictions[f'B2_{seconds}s'])
        summaries.append({'seconds': seconds, 'seeds': len(by_seed)}
                         | {f'cnn_{name}': value for name, value in by_seed.mean().items()}
                         | {f'cnn_{name}_sd': value for name, value in by_seed.std().items()}
                         | {f'b2_{name}': value for name, value in boosting.items()})
        for subset, chosen in [('all', station.notna()), (f'without {UNUSUAL_STATION}', station != UNUSUAL_STATION)]:
            gate.append({'seconds': seconds, 'records': subset}
                        | compare_with_boosting(predictions[chosen].reset_index(drop=True), seconds))

    for table, name in [(summaries, 'validation_cnn.csv'), (gate, 'gate2.csv')]:
        table = pd.DataFrame(table).round(6)
        table.to_csv(RESULTS / name, index=False)
        print(table.T.to_string() if name == 'validation_cnn.csv' else table.to_string(index=False))


if __name__ == '__main__':
    main()
