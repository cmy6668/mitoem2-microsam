import torch
import torch.nn as nn


class ResidualBranch(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size=3, padding=1),
            nn.GroupNorm(8, 16),
            nn.ReLU(inplace=True),

            nn.Conv3d(16, 16, kernel_size=3, padding=1),
            nn.GroupNorm(8, 16),
            nn.ReLU(inplace=True),

            nn.Conv3d(16, 1, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)
