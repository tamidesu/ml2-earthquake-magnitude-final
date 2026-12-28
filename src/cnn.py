import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from evaluation import magnitude_bin
from processing import SAMPLE_RATE
from select_stead import SAMPLES_BEFORE_P

CHANNELS = [16, 32, 64, 64]
KERNEL = 7
HUBER_DELTA = 0.5
MAX_EPOCHS = 60
PATIENCE = 8
PREDICTION_BATCH = 4096


@dataclass
class Settings:
    learning_rate: float = 1e-3
    dropout: float = 0.2
    weight_decay: float = 1e-2
    batch_size: int = 128


@dataclass
class Inputs:
    """Waveforms divided by their peak, with log10 of the peak and the scale flag as two separate numbers."""
    shape: torch.Tensor
    scalars: torch.Tensor

    def __getitem__(self, index):
        return Inputs(self.shape[index], self.scalars[index])

    def __len__(self):
        return len(self.shape)


def make_inputs(velocity, is_mb, seconds):
    window = velocity[:, SAMPLES_BEFORE_P:SAMPLES_BEFORE_P + seconds * SAMPLE_RATE]
    peak = np.abs(window).max(axis=1, keepdims=True)
    scalars = np.column_stack([np.log10(peak[:, 0]), is_mb])
    return Inputs(torch.tensor(window / peak, dtype=torch.float32)[:, None], torch.tensor(scalars, dtype=torch.float32))


def convolution_blocks(channels):
    blocks = []
    for before, after in zip([1] + channels, channels):
        blocks += [nn.Conv1d(before, after, KERNEL, padding=KERNEL // 2, bias=False), nn.BatchNorm1d(after),
                   nn.ReLU(), nn.MaxPool1d(2)]
    return blocks


class MagnitudeCNN(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.convolutions = nn.Sequential(*convolution_blocks(CHANNELS), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(CHANNELS[-1] + 2, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))
        self.register_buffer('scalar_mean', torch.zeros(2))
        self.register_buffer('scalar_std', torch.ones(2))
        self.register_buffer('magnitude_mean', torch.zeros(1))

    def use_training_statistics(self, inputs, magnitude):
        self.scalar_mean.copy_(inputs.scalars.mean(0))
        self.scalar_std.copy_(inputs.scalars.std(0).clamp(min=1e-6))
        self.magnitude_mean.copy_(magnitude.mean())

    def forward(self, inputs):
        scalars = (inputs.scalars - self.scalar_mean) / self.scalar_std
        features = torch.cat([self.convolutions(inputs.shape), scalars], dim=1)
        return self.head(features)[:, 0] + self.magnitude_mean


def predict(model, inputs):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(inputs[first:first + PREDICTION_BATCH])
                          for first in range(0, len(inputs), PREDICTION_BATCH)]).numpy()


def magnitude_weights(magnitude, power):
    """Records from a magnitude bin with few records get more weight. Power 0 gives every record the weight 1."""
    bins = pd.Series(magnitude_bin(np.asarray(magnitude)))
    weights = bins.map(bins.value_counts()).astype(float).to_numpy() ** -power
    return weights / weights.mean()


def train_cnn(settings, seed, train_inputs, train_magnitude, validation_inputs, validation_magnitude,
              network=MagnitudeCNN, weight_power=0, patience=PATIENCE, max_epochs=MAX_EPOCHS):
    """Trains until the validation MAE stops improving and returns the best model with its history."""
    torch.manual_seed(seed)
    train_target = torch.tensor(np.asarray(train_magnitude), dtype=torch.float32)
    train_weight = torch.tensor(magnitude_weights(train_magnitude, weight_power), dtype=torch.float32)
    validation_target = np.asarray(validation_magnitude)
    model = network(settings.dropout)
    model.use_training_statistics(train_inputs, train_target)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    loss_function = nn.HuberLoss(delta=HUBER_DELTA, reduction='none')

    history, best_mae, best_state = [], np.inf, None
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0
        for batch in torch.randperm(len(train_target)).split(settings.batch_size):
            optimizer.zero_grad()
            loss = (train_weight[batch] * loss_function(model(train_inputs[batch]), train_target[batch])).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        mae = np.abs(predict(model, validation_inputs) - validation_target).mean()
        history.append({'epoch': epoch, 'train_loss': total_loss / len(train_target), 'validation_mae': mae})
        if mae < best_mae:
            best_mae, best_epoch, best_state = mae, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model, history
