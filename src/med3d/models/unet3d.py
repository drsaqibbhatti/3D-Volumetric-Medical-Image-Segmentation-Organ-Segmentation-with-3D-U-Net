from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(0.01, inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout3d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UNet3D(nn.Module):
    def __init__(self, in_channels=1, out_channels=2, base_channels=32, depth=4, dropout=0.0):
        super().__init__()
        self.depth = depth
        enc_channels = [base_channels * (2 ** i) for i in range(depth)]
        self.encoders = nn.ModuleList()
        prev = in_channels
        for ch in enc_channels:
            self.encoders.append(DoubleConv(prev, ch, dropout))
            prev = ch
        self.pool = nn.MaxPool3d(2)
        self.bottleneck = DoubleConv(enc_channels[-1], enc_channels[-1] * 2, dropout)
        dec_channels = list(reversed(enc_channels))
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        prev = enc_channels[-1] * 2
        for ch in dec_channels:
            self.upconvs.append(nn.ConvTranspose3d(prev, ch, kernel_size=2, stride=2))
            self.decoders.append(DoubleConv(ch * 2, ch, dropout))
            prev = ch
        self.head = nn.Conv3d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = up(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = dec(x)
        return self.head(x)


def build_model(cfg: dict) -> UNet3D:
    m = cfg["model"]
    return UNet3D(
        in_channels=m.get("in_channels", 1),
        out_channels=m.get("out_channels", 2),
        base_channels=m.get("base_channels", 32),
        depth=m.get("depth", 4),
        dropout=m.get("dropout", 0.0),
    )
