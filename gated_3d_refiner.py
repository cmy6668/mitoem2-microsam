import torch
import torch.nn as nn


class Gated3DRefiner(nn.Module):
    def __init__(self, channels=3):
        super().__init__()

        self.context = nn.Sequential(
            nn.Conv3d(channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, channels, kernel_size=3, padding=1),
        )

        self.gate = nn.Sequential(
            nn.Conv3d(channels, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(8, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        delta = self.context(x)
        gate = self.gate(x)

        return x + gate * delta
