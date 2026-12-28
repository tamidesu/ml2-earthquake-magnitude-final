import numpy as np
import pandas as pd

from download_stead import FINISHED, WINDOWS
from grouping import number_earthquakes, number_sites
from pick_qz import PICKS, read_counts
from processing import MIN_SNR_DB, SAMPLE_RATE, ground_velocity, snr_db
from select_qz import SELECTION as QZ_SELECTION
from select_stead import SAMPLES_AFTER_P, SAMPLES_BEFORE_P, read_table
from select_stead import SELECTION as STEAD_SELECTION

LONGEST_WINDOW_S = 3
CENTRAL_ASIA_NETWORKS = ['KR', 'KC', 'KZ']
# Its noise is lower than at any other station with 5 or more records, so the published sensitivity is probably wrong.
WRONG_SENSITIVITY_STATION = 'KR.DRK'


def add_physical_groups(records):
    times = pd.to_datetime(records['source_origin_time'], format='ISO8601')
    earthquake = number_earthquakes(times, records['source_latitude_deg'], records['source_longitude_deg'])
    stations = records.groupby('station')[['station_latitude_deg', 'station_longitude_deg']].median()
    site = pd.Series(number_sites(stations['station_latitude_deg'], stations['station_longitude_deg']), stations.index)
    return records.assign(earthquake=earthquake, site=records['station'].map(site),
                          central_asia=records['network'].isin(CENTRAL_ASIA_NETWORKS))


def load_stead(seconds_after_p=LONGEST_WINDOW_S):
    """Records and their velocity from 4 s before P to 3 s after it, or to another end of at most 4 s.

    Keeps signals of at least 10 dB and one record per earthquake and site.
    """
    if not np.load(FINISHED).all():
        raise RuntimeError('the STEAD download is not finished')
    records = read_table(STEAD_SELECTION).rename(columns={
        'source_id': 'event_id', 'source_magnitude': 'magnitude', 'source_distance_km': 'distance_km',
        'source_depth_km': 'depth_km', 'station_network_code': 'network'})
    records['station'] = records['network'] + '.' + records['station_code']
    records = add_physical_groups(records)
    velocity = ground_velocity(np.load(WINDOWS), records['sensitivity'].to_numpy(), seconds_after_p)
    records['snr_db'] = [snr_db(row, SAMPLES_BEFORE_P) for row in velocity]
    usable = (records['snr_db'] >= MIN_SNR_DB) & (records['station'] != WRONG_SENSITIVITY_STATION)
    repeated = records[usable].sort_values('trace_name').duplicated(['earthquake', 'site'])
    keep = usable & ~repeated.reindex(records.index, fill_value=False)
    return records[keep].reset_index(drop=True), velocity[keep.to_numpy()]


def load_qz(seconds_after_p=LONGEST_WINDOW_S):
    """The same as load_stead for QZ records with an accepted P pick."""
    records = read_table(QZ_SELECTION).merge(read_table(PICKS), on='record', validate='one_to_one')
    records = records[records['outcome'] == 'picked'].reset_index(drop=True)
    windows = []
    for row in records.itertuples():
        counts, predicted = read_counts(row.record, row.predicted_p_time)
        p = predicted + round(row.seconds_after_predicted_p * SAMPLE_RATE)
        windows.append(counts[p - SAMPLES_BEFORE_P:p + SAMPLES_AFTER_P])
    return records, ground_velocity(np.stack(windows), records['sensitivity'].to_numpy(), seconds_after_p)
