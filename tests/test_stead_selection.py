import pandas as pd

from download_stead import RECORD_SAMPLES, window_positions
from select_stead import add_sensitivity, drop_repeated_recordings


def channel(start, end, scale, sample_rate=100.0):
    return {'Network': 'CI', 'Station': 'AAA', 'Channel': 'HHZ', 'Scale': scale, 'ScaleUnits': 'M/S',
            'SampleRate': sample_rate, 'StartTime': start, 'EndTime': end}


def record(year):
    return pd.DataFrame({'trace_name': [f'trace-{year}'], 'station_network_code': ['CI'], 'station_code': ['AAA'],
                         'trace_channel': ['HH'], 'trace_start_time': [pd.Timestamp(f'{year}-06-01')]})


def test_sensitivity_comes_from_the_epoch_active_at_record_time():
    channels = pd.DataFrame([channel('2010-01-01', '2014-12-31', 1e8), channel('2015-01-01', None, 5e8)])
    assert add_sensitivity(record(2012), channels)['sensitivity'].item() == 1e8
    assert add_sensitivity(record(2018), channels)['sensitivity'].item() == 5e8


def test_record_with_conflicting_sensitivities_is_dropped():
    channels = pd.DataFrame([channel('2010-01-01', None, 1e8), channel('2010-01-01', None, 5e8)])
    assert add_sensitivity(record(2012), channels).empty


def test_impossible_sensitivity_is_dropped():
    for scale in [-8e8, 6e14]:
        channels = pd.DataFrame([channel('2010-01-01', None, scale)])
        assert add_sensitivity(record(2012), channels).empty


def test_same_event_at_same_station_is_kept_once():
    records = pd.DataFrame({'trace_name': ['a', 'b', 'c'], 'source_id': ['1', '1', '1'],
                            'station_network_code': ['CI'] * 3, 'station_code': ['AAA', 'AAA', 'BBB']})
    assert drop_repeated_recordings(records)['trace_name'].tolist() == ['a', 'c']


def test_slowly_sampled_channel_is_dropped():
    channels = pd.DataFrame([channel('2010-01-01', None, 1e8, sample_rate=20.0)])
    assert add_sensitivity(record(2012), channels).empty


def test_window_starts_four_seconds_before_p_on_the_vertical_component():
    records = pd.DataFrame({'bucket': ['bucket1'], 'row_in_bucket': [2], 'trace_p_arrival_sample': [700.0]})
    layout = {'z_index': 0, 'offsets': {'bucket1': 1000}}
    assert window_positions(records, layout).item() == 1000 + (2 * 3 * RECORD_SAMPLES + 300) * 4
