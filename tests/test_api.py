import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from baselines import RESULTS
from service import EXAMPLES, SEED

RECORDS = json.loads(EXAMPLES.read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def client():
    with TestClient(app) as running:
        yield running


def request(record, **changes):
    fields = ['counts', 'sample_rate', 'p_index', 'sensitivity', 'magnitude_type']
    return {field: record[field] for field in fields} | changes


def test_answers_equal_the_saved_predictions(client):
    saved = pd.concat([pd.read_csv(RESULTS / f'final_predictions_{part}.csv') for part in ['test', 'qz']]).set_index('trace_name')
    for record in RECORDS:
        estimates = client.post('/predict', json=request(record)).json()['estimates']
        expected = [saved.loc[record['id'], f'CNN_{seconds}s_seed{SEED}'] for seconds in (1, 2, 3)]
        assert np.allclose([estimate['magnitude'] for estimate in estimates], expected, atol=0.0051)


def test_only_the_signal_up_to_each_window_is_used(client):
    record = RECORDS[0]
    p = record['p_index']
    full = client.post('/predict', json=request(record)).json()['estimates']
    short = client.post('/predict', json=request(record, counts=record['counts'][:p + 100])).json()['estimates']
    longer_noise = client.post('/predict', json=request(record, counts=[0.0] * 50 + record['counts'], p_index=p + 50)).json()['estimates']
    assert short == full[:1]
    assert longer_noise == full


def test_qz_correction_moves_the_estimate_and_uses_the_local_interval(client):
    record = RECORDS[-1]
    raw = client.post('/predict', json=request(record)).json()['estimates'][-1]
    corrected, = client.post('/predict', json=request(record, qz_correction=True)).json()['estimates']
    assert corrected['magnitude'] - raw['magnitude'] == pytest.approx(0.31, abs=0.011)
    assert corrected['high'] - corrected['low'] < raw['high'] - raw['low']


@pytest.mark.parametrize('changes, reason', [
    ({'counts': RECORDS[0]['counts'][:450]}, 'at least 1 s after P'),
    ({'p_index': 100}, 'at least 4 s before P'),
    ({'p_index': 5000}, 'at least 1 s after P'),
    ({'counts': [7.0] * 800}, 'flat'),
    ({'counts': [1e308, -1e308] * 400}, 'too large'),
    ({'counts': []}, 'at least 1 s after P'),
    ({'sample_rate': 50}, '100'),
    ({'sensitivity': 0}, 'greater than 0'),
    ({'magnitude_type': 'mw'}, "'ml' or 'mb'"),
    ({'qz_correction': True}, 'mb only'),
    ({'counts': ['a'] * 800}, 'valid number'),
])
def test_unusable_signals_are_refused_with_a_reason(client, changes, reason):
    answer = client.post('/predict', json=request(RECORDS[0], **changes))
    assert answer.status_code == 422
    assert reason in answer.text


def test_signals_unlike_the_training_data_get_a_warning(client):
    record = RECORDS[0]
    assert client.post('/predict', json=request(record)).json()['warnings'] == []
    wrong_units = client.post('/predict', json=request(record, sensitivity=1)).json()['warnings']
    assert len(wrong_units) == 1 and 'amplitude' in wrong_units[0]
    noise = np.random.default_rng(0).normal(size=800) * 1000
    assert 'above the noise' in client.post('/predict', json=request(record, counts=noise.tolist())).json()['warnings'][0]


def test_page_and_health(client):
    assert client.get('/health').json() == {'status': 'ok', 'windows_s': [1, 2, 3]}
    assert 'Magnitude from the first 3 seconds' in client.get('/').text
    assert 'not for real warnings' not in client.get('/').text + client.get('/openapi.json').text
