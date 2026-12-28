from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from select_qz import SELECTION
from select_stead import RAW, read_table

WAVEFORMS_URL = 'https://service.earthscope.org/fdsnws/dataselect/1/query'
WAVEFORMS = RAW / 'qz_waveforms'
LOCATION = '00'
SECONDS_AROUND_P = 40
CONNECTIONS = 4


def download_record(session, record):
    path = WAVEFORMS / f'{record.record}.mseed'
    if path.exists():
        return 'saved'
    predicted_p = pd.Timestamp(record.predicted_p_time)
    margin = pd.Timedelta(seconds=SECONDS_AROUND_P)
    response = session.get(WAVEFORMS_URL, timeout=60, params={
        'net': 'QZ', 'sta': record.station, 'loc': LOCATION, 'cha': 'HHZ',
        'start': (predicted_p - margin).isoformat(timespec='milliseconds'),
        'end': (predicted_p + margin).isoformat(timespec='milliseconds'),
    })
    if response.status_code == 204:
        return 'no data in the archive'
    response.raise_for_status()
    path.write_bytes(response.content)
    return 'saved'


def main():
    WAVEFORMS.mkdir(exist_ok=True)
    records = read_table(SELECTION)
    session = requests.Session()
    retries = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount('https://', HTTPAdapter(max_retries=retries, pool_maxsize=CONNECTIONS))
    with ThreadPoolExecutor(CONNECTIONS) as pool:
        outcomes = pool.map(lambda record: download_record(session, record), records.itertuples())
        records['outcome'] = list(outcomes)
    print(records.groupby(['station', 'outcome']).size().unstack(fill_value=0).to_string())


if __name__ == '__main__':
    main()
