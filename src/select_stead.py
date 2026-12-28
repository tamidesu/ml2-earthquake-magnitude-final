from io import StringIO
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / 'data' / 'raw'
METADATA = RAW / 'stead_metadata.csv'
CHANNELS = RAW / 'station_channels.csv'
SELECTION = RAW / 'stead_selection.csv'
METADATA_URL = 'https://seisbench.gfz.de/mirror/datasets/stead/metadata.csv'

SAMPLES_BEFORE_P = 400
SAMPLES_AFTER_P = 400
MIN_S_MINUS_P = 350
MIN_MAGNITUDE = 2.5
DISTANCE_KM = (10, 200)
MIN_SAMPLE_RATE = 40
MAX_SENSITIVITY_RATIO = 1.02
SENSITIVITY_RANGE = (1e7, 2e10)

STATION_SERVICES = {
    'https://service.scedc.caltech.edu/fdsnws/station/1/query': ['CI'],
    'https://service.ncedc.org/fdsnws/station/1/query': ['BK', 'NC'],
}
DEFAULT_SERVICE = 'https://service.earthscope.org/fdsnws/station/1/query'


def read_table(path):
    return pd.read_csv(path, low_memory=False, keep_default_na=False, na_values=['', 'None'])


def filter_records(metadata):
    records = metadata[metadata['trace_category'] != 'noise'].copy()
    # The mirror lost the network code 'NA' (Caribbean Netherlands) by treating it as a missing value.
    records['station_network_code'] = records['station_network_code'].fillna('NA')
    records['magnitude_type'] = records['source_magnitude_type'].str.lower()
    s_minus_p = records['trace_s_arrival_sample'] - records['trace_p_arrival_sample']
    conditions = {
        'S at least 3.5 s after P': s_minus_p >= MIN_S_MINUS_P,
        'HH or BH channel': records['trace_channel'].isin(['HH', 'BH']),
        'ML or mb magnitude': records['magnitude_type'].isin(['ml', 'mb']),
        'at least 4 s before P': records['trace_p_arrival_sample'].round() >= SAMPLES_BEFORE_P,
        'distance 10-200 km': records['source_distance_km'].between(*DISTANCE_KM),
        'magnitude 2.5+': records['source_magnitude'] >= MIN_MAGNITUDE,
        'manual P pick': records['trace_p_status'] == 'manual',
    }
    print(f'{"earthquake records":28}{len(records):>9}')
    keep = pd.Series(True, index=records.index)
    for name, condition in conditions.items():
        keep &= condition
        print(f'{name:28}{keep.sum():>9}')
    return records[keep]


def fetch_channel_table(url, networks, channels):
    params = {'net': ','.join(networks), 'cha': channels, 'level': 'channel', 'format': 'text'}
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    table = pd.read_csv(StringIO(response.text), sep='|', dtype=str, keep_default_na=False)
    table.columns = table.columns.str.strip('# ')
    return table


def fetch_channels(networks):
    listed = {network for group in STATION_SERVICES.values() for network in group}
    requests_by_service = STATION_SERVICES | {DEFAULT_SERVICE: sorted(set(networks) - listed)}
    tables = [fetch_channel_table(url, codes, 'HHZ,BHZ') for url, codes in requests_by_service.items()]
    return pd.concat(tables, ignore_index=True)


def add_sensitivity(records, channels):
    channels = channels[channels['ScaleUnits'].str.lower() == 'm/s'].copy()
    channels['trace_channel'] = channels['Channel'].str[:2]
    for column in ['StartTime', 'EndTime']:
        channels[column] = pd.to_datetime(channels[column], format='ISO8601', errors='coerce')
    channels['EndTime'] = channels['EndTime'].fillna(pd.Timestamp('2100-01-01'))

    pairs = records[['trace_name', 'station_network_code', 'station_code', 'trace_channel', 'trace_start_time']].merge(
        channels,
        left_on=['station_network_code', 'station_code', 'trace_channel'],
        right_on=['Network', 'Station', 'trace_channel'],
    )
    active = pairs['trace_start_time'].between(pairs['StartTime'], pairs['EndTime'])
    matched = pairs[active].groupby('trace_name').agg(
        sensitivity=('Scale', 'max'),
        lowest_sensitivity=('Scale', 'min'),
        original_sample_rate=('SampleRate', 'min'),
    )
    unambiguous = matched['sensitivity'] / matched['lowest_sensitivity'] < MAX_SENSITIVITY_RATIO
    fast_enough = matched['original_sample_rate'] >= MIN_SAMPLE_RATE
    plausible = (matched['lowest_sensitivity'] >= SENSITIVITY_RANGE[0]) & (matched['sensitivity'] <= SENSITIVITY_RANGE[1])
    print(f'{"active sensitivity found":28}{len(matched):>9}')
    print(f'{"single plausible value":28}{(unambiguous & plausible).sum():>9}')
    print(f'{"sampled at 40 Hz or more":28}{(unambiguous & plausible & fast_enough).sum():>9}')
    usable = matched.loc[unambiguous & plausible & fast_enough, ['sensitivity', 'original_sample_rate']]
    return records.merge(usable, left_on='trace_name', right_index=True)


def drop_repeated_recordings(records):
    # STEAD holds some recordings several times, cut with a different start before the same P arrival.
    recording = ['source_id', 'station_network_code', 'station_code']
    unique = records.sort_values('trace_name').drop_duplicates(recording)
    print(f'{"one per event and station":28}{len(unique):>9}')
    return unique


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if not METADATA.exists():
        urlretrieve(METADATA_URL, METADATA)
    records = filter_records(read_table(METADATA))
    records['trace_start_time'] = pd.to_datetime(records['trace_start_time'], format='ISO8601')

    if not CHANNELS.exists():
        fetch_channels(records['station_network_code'].unique()).to_csv(CHANNELS, index=False)
    records = add_sensitivity(records, read_table(CHANNELS))

    records = drop_repeated_recordings(records)

    location = records['trace_name'].str.extract(r'^(?P<bucket>bucket\d+)\$(?P<row>\d+)')
    records['bucket'] = location['bucket']
    records['row_in_bucket'] = location['row'].astype(int)
    records = records.sort_values(['bucket', 'row_in_bucket']).reset_index(drop=True)
    records.to_csv(SELECTION, index=False)
    print(f'\nselected {len(records)} records, {records["source_id"].nunique()} events, '
          f'{records.groupby(["station_network_code", "station_code"]).ngroups} stations')


if __name__ == '__main__':
    main()
