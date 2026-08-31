import sys
sys.path.insert(0, "/root/external/ConvLSTM_pytorch")

import torch
import torch.nn as nn
from convlstm import ConvLSTM


class ConvLSTMEmbeddingAdapter(nn.Module):
    def __init__(self):
        super().__init__()

        self.convlstm = ConvLSTM(
            input_dim=256,
            hidden_dim=64,
            kernel_size=(3, 3),
            num_layers=1,
            batch_first=True,
            bias=True,
            return_all_layers=False,
        )

        self.proj = nn.Conv2d(
            64,
            256,
            kernel_size=1,
        )

    def forward(self, x):
        # x: [B, T, 256, 64, 64]

        outputs, _ = self.convlstm(x)

        # [B,T,64,H,W]
        h = outputs[0]

        B, T, C, H, W = h.shape

        h = h.reshape(B * T, C, H, W)
        h = self.proj(h)
        h = h.reshape(B, T, 256, H, W)

        # Residual feature propagation.
        return x + h
