import numpy as np
import pandas as pd
from obspy import UTCDateTime, read

from download_qz import SECONDS_AROUND_P, WAVEFORMS
from picking import pick_p
from processing import MIN_SNR_DB, SAMPLE_RATE, causal_bandpass, snr_db
from select_qz import SELECTION
from select_stead import RAW, read_table

ANNOTATIONS = RAW.parents[1] / 'annotations'
CORRECTIONS = ANNOTATIONS / 'qz_corrections.csv'
PICKS = ANNOTATIONS / 'qz_picks.csv'
NOISE_S = (-35, -12)
SEARCH_S = (-10, 8)


def read_counts(record, predicted_p_time):
    """Counts and the sample index of the predicted P, or None if the archive has no complete record."""
    path = WAVEFORMS / f'{record}.mseed'
    if not path.exists():
        return None
    trace = read(str(path))[0]
    predicted = round((UTCDateTime(predicted_p_time) - trace.stats.starttime) * SAMPLE_RATE)
    if min(predicted, trace.stats.npts - predicted) < (SECONDS_AROUND_P - 1) * SAMPLE_RATE:
        return None
    return trace.data.astype(float), predicted


def pick_record(record, predicted_p_time, corrected_s):
    loaded = read_counts(record, predicted_p_time)
    if loaded is None:
        return {'outcome': 'no complete record'}
    counts, predicted = loaded
    velocity = causal_bandpass(counts - counts[:10 * SAMPLE_RATE].mean())

    def around_prediction(seconds):
        return slice(predicted + seconds[0] * SAMPLE_RATE, predicted + seconds[1] * SAMPLE_RATE)

    if corrected_s is not None:
        onset = predicted + round(corrected_s * SAMPLE_RATE)
    else:
        onset = pick_p(velocity, around_prediction(NOISE_S), around_prediction(SEARCH_S))
    if onset is None:
        return {'outcome': 'no arrival found'}
    seconds_after_predicted_p = (onset - predicted) / SAMPLE_RATE
    snr = snr_db(velocity, onset)
    if not SEARCH_S[0] <= seconds_after_predicted_p <= SEARCH_S[1]:
        outcome = 'too far from prediction'
    elif snr < MIN_SNR_DB:
        outcome = 'weak signal'
    else:
        outcome = 'picked'
    return {
        'outcome': outcome,
        'source': 'automatic' if corrected_s is None else 'corrected',
        'seconds_after_predicted_p': seconds_after_predicted_p,
        'snr_db': round(snr, 1),
    }


def main():
    records = read_table(SELECTION)
    corrections = read_table(CORRECTIONS).set_index('record')['seconds_after_predicted_p']
    picks = pd.DataFrame([
        pick_record(row.record, row.predicted_p_time, corrections.get(row.record)) for row in records.itertuples()
    ])
    picks.insert(0, 'record', records['record'])
    picks.to_csv(PICKS, index=False)
    print(picks.groupby([records['station'], 'outcome']).size().unstack(fill_value=0).to_string())


if __name__ == '__main__':
    main()
