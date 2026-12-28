import json
from pathlib import Path

import numpy as np
import torch

from cnn import MagnitudeCNN, make_inputs, predict
from processing import MIN_SNR_DB, SAMPLE_RATE, ground_velocity, snr_db
from select_stead import SAMPLES_BEFORE_P

PROJECT = Path(__file__).resolve().parents[1]
SETTINGS = PROJECT / 'demo' / 'settings.json'
EXAMPLES = PROJECT / 'demo' / 'examples.json'
MODELS = PROJECT / 'results' / 'models'
WINDOWS_S = (1, 2, 3)
# The first of the five trained networks, not the best one.
SEED = 0
# The local correction was only tested for the longest window.
CORRECTED_WINDOW_S = 3


class UnusableSignal(ValueError):
    pass


class MagnitudeService:
    def __init__(self):
        self.settings = json.loads(SETTINGS.read_text(encoding='utf-8'))
        self.models = {}
        for seconds in WINDOWS_S:
            model = MagnitudeCNN(dropout=0)
            model.load_state_dict(torch.load(MODELS / f'cnn_{seconds}s_seed{SEED}.pt', weights_only=True))
            self.models[seconds] = model.eval()

    def estimate(self, counts, p_index, sensitivity, magnitude_type, qz_correction=False):
        """Magnitude and 90% interval for every window that the signal covers."""
        counts = np.asarray(counts, dtype=float)
        if p_index < SAMPLES_BEFORE_P:
            raise UnusableSignal('the signal must start at least 4 s before P')
        seconds_after_p = (len(counts) - p_index) / SAMPLE_RATE
        windows = [seconds for seconds in WINDOWS_S if seconds <= seconds_after_p]
        if not windows:
            raise UnusableSignal('the signal must contain at least 1 s after P')
        if qz_correction and magnitude_type != 'mb':
            raise UnusableSignal('the QZ correction was learned for mb only')
        if qz_correction and CORRECTED_WINDOW_S not in windows:
            raise UnusableSignal('the QZ correction needs 3 s after P')

        window = counts[None, p_index - SAMPLES_BEFORE_P:]
        velocity = ground_velocity(window, np.array([sensitivity]), windows[-1])
        if not np.isfinite(velocity).all():
            raise UnusableSignal('the values are too large to process')
        noise, first_second = velocity[0, :SAMPLES_BEFORE_P], velocity[0, SAMPLES_BEFORE_P:SAMPLES_BEFORE_P + SAMPLE_RATE]
        if noise.std() == 0 or first_second.std() == 0:
            raise UnusableSignal('the signal is flat before or after P')

        estimates = [self.one_window(velocity, seconds, magnitude_type, qz_correction)
                     for seconds in ([CORRECTED_WINDOW_S] if qz_correction else windows)]
        return estimates, self.warnings(velocity, windows[-1])

    def one_window(self, velocity, seconds, magnitude_type, qz_correction):
        inputs = make_inputs(velocity, np.array([magnitude_type == 'mb']), seconds)
        magnitude = float(predict(self.models[seconds], inputs)[0])
        half_width = self.settings['half_width'][str(seconds)]
        if qz_correction:
            magnitude += self.settings['qz_correction']['offset']
            half_width = self.settings['qz_correction']['half_width']
        return {'seconds': seconds, 'magnitude': round(magnitude, 2), 'low': round(magnitude - half_width, 2),
                'high': round(magnitude + half_width, 2)}

    def warnings(self, velocity, seconds):
        found = []
        if snr_db(velocity[0], SAMPLES_BEFORE_P) < MIN_SNR_DB:
            found.append('The signal is less than 10 dB above the noise. The model was not trained on such records.')
        log_peak = np.log10(np.abs(velocity[0, SAMPLES_BEFORE_P:]).max())
        low, high = self.settings['training_log_peak'][str(seconds)]
        if not low <= log_peak <= high:
            found.append('The amplitude is outside the range of the training data. Check the sensitivity and the units.')
        return found
