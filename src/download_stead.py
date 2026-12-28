import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import fsspec
import h5py
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from select_stead import RAW, SAMPLES_AFTER_P, SAMPLES_BEFORE_P, SELECTION, read_table

WAVEFORMS_URL = 'https://seisbench.gfz.de/mirror/datasets/stead/waveforms.hdf5'
OFFSETS = RAW / 'stead_bucket_offsets.json'
WINDOWS = RAW / 'stead_windows.npy'
FINISHED = RAW / 'stead_finished.npy'

RECORD_SAMPLES = 6000
COMPONENTS = 3
BYTES_PER_SAMPLE = 4
WINDOW_SAMPLES = SAMPLES_BEFORE_P + SAMPLES_AFTER_P
CONNECTIONS = 8
BATCH = 2000

thread_state = threading.local()


def read_bucket_offsets(buckets):
    offsets = {}
    with fsspec.open(WAVEFORMS_URL, 'rb', block_size=2**16) as remote, h5py.File(remote, 'r') as h5:
        z_index = h5['data_format/component_order'][()].decode().index('Z')
        for bucket in buckets:
            dataset = h5[f'data/{bucket}']
            if dataset.chunks or dataset.dtype != '<f4' or dataset.shape[1:] != (COMPONENTS, RECORD_SAMPLES):
                raise ValueError(f'{bucket} has an unexpected layout')
            offsets[bucket] = dataset.id.get_offset()
    return {'z_index': z_index, 'offsets': offsets}


def get_session():
    if not hasattr(thread_state, 'session'):
        thread_state.session = requests.Session()
        retries = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        thread_state.session.mount('https://', HTTPAdapter(max_retries=retries))
    return thread_state.session


def download_window(first_byte):
    last_byte = first_byte + WINDOW_SAMPLES * BYTES_PER_SAMPLE - 1
    response = get_session().get(WAVEFORMS_URL, headers={'Range': f'bytes={first_byte}-{last_byte}'}, timeout=60)
    if response.status_code != 206:
        raise RuntimeError(f'expected a partial response, got {response.status_code}')
    return np.frombuffer(response.content, dtype='<f4')


def window_positions(records, layout):
    record = records['row_in_bucket'] * COMPONENTS + layout['z_index']
    window_start = records['trace_p_arrival_sample'].round().astype(int) - SAMPLES_BEFORE_P
    samples = record * RECORD_SAMPLES + window_start
    return records['bucket'].map(layout['offsets']) + samples * BYTES_PER_SAMPLE


def main():
    records = read_table(SELECTION)
    if not OFFSETS.exists():
        OFFSETS.write_text(json.dumps(read_bucket_offsets(records['bucket'].unique())))
    positions = window_positions(records, json.loads(OFFSETS.read_text())).to_numpy()

    if WINDOWS.exists():
        windows = np.lib.format.open_memmap(WINDOWS, mode='r+')
        finished = np.load(FINISHED)
    else:
        windows = np.lib.format.open_memmap(WINDOWS, mode='w+', dtype='float32', shape=(len(records), WINDOW_SAMPLES))
        finished = np.zeros(len(records), dtype=bool)
    if len(windows) != len(records):
        raise ValueError('the selection changed: remove the old windows before downloading again')

    started = time.time()
    remaining = np.flatnonzero(~finished)
    with ThreadPoolExecutor(CONNECTIONS) as pool:
        for first in range(0, len(remaining), BATCH):
            batch = remaining[first:first + BATCH]
            windows[batch] = np.stack(list(pool.map(download_window, positions[batch])))
            windows.flush()
            finished[batch] = True
            np.save(FINISHED, finished)
            print(f'{finished.sum()}/{len(records)} windows, {time.time() - started:.0f} s', flush=True)


if __name__ == '__main__':
    main()
