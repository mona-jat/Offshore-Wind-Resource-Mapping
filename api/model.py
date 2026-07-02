# ============================================================
# model.py — ResNet model definition
# ============================================================

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, channels, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)
        self.relu  = nn.ReLU(inplace=True)
        self.drop  = nn.Dropout2d(dropout)

    def forward(self, x):
        r = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.drop(x)
        x = self.bn2(self.conv2(x))
        return self.relu(x + r)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, dropout=0.1):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.refine = ResBlock(out_ch + skip_ch, dropout)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.refine(x)


class WindResNetSmall(nn.Module):
    """
    Encoder-decoder ResNet for SAR wind speed estimation.
    Input:  SAR patch (6, 256, 256)
    Output: Wind speed map (1, 256, 256) in m/s
    """
    def __init__(self, in_channels=6, dropout=0.15):
        super().__init__()

        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, 7, padding=3, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(True), ResBlock(32, dropout)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True), ResBlock(64, dropout)
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96), nn.ReLU(True), ResBlock(96, dropout)
        )
        self.bottleneck = ResBlock(96, dropout)
        self.dec3 = UpBlock(96,    64, 64, dropout)
        self.dec2 = UpBlock(64+64, 32, 32, dropout)
        self.dec1 = UpBlock(32+32, 16, 16, dropout)
        self.output = nn.Sequential(
            nn.Conv2d(16+16, 8, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(8, 1, 1),
            nn.ReLU()
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b  = self.bottleneck(e4)
        d3 = self.dec3(b,  e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return self.output(d1)
