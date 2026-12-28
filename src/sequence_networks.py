import torch
from torch import nn

from cnn import CHANNELS, MagnitudeCNN, convolution_blocks

SEQUENCE_WIDTH = CHANNELS[-1]
LAYERS = 2
ATTENTION_HEADS = 4
LONGEST_SEQUENCE = 40


class LastGRUState(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(CHANNELS[2], SEQUENCE_WIDTH, num_layers=LAYERS, batch_first=True)

    def forward(self, features):
        states, _ = self.gru(features.transpose(1, 2))
        return states[:, -1]


class AveragedAttention(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.positions = nn.Parameter(torch.randn(LONGEST_SEQUENCE, SEQUENCE_WIDTH) * 0.02)
        layer = nn.TransformerEncoderLayer(SEQUENCE_WIDTH, ATTENTION_HEADS, dim_feedforward=2 * SEQUENCE_WIDTH,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, LAYERS, norm=nn.LayerNorm(SEQUENCE_WIDTH), enable_nested_tensor=False)

    def forward(self, features):
        steps = features.transpose(1, 2)
        return self.encoder(steps + self.positions[:steps.shape[1]]).mean(dim=1)


class MagnitudeGRU(MagnitudeCNN):
    def __init__(self, dropout):
        super().__init__(dropout)
        self.convolutions = nn.Sequential(*convolution_blocks(CHANNELS[:3]), LastGRUState())


class MagnitudeAttention(MagnitudeCNN):
    def __init__(self, dropout):
        super().__init__(dropout)
        self.convolutions = nn.Sequential(*convolution_blocks(CHANNELS[:3]), AveragedAttention(dropout))
