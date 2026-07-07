from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet3D(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 2, base_channels: int = 16) -> None:
        super().__init__()
        channels = [base_channels, base_channels * 2, base_channels * 4]
        self.enc0 = ConvBlock(in_channels, channels[0])
        self.enc1 = ConvBlock(channels[0], channels[1])
        self.enc2 = ConvBlock(channels[1], channels[2])
        self.pool = nn.MaxPool3d(kernel_size=2)
        self.up1 = nn.ConvTranspose3d(channels[2], channels[1], kernel_size=2, stride=2)
        self.dec1 = ConvBlock(channels[1] * 2, channels[1])
        self.up0 = nn.ConvTranspose3d(channels[1], channels[0], kernel_size=2, stride=2)
        self.dec0 = ConvBlock(channels[0] * 2, channels[0])
        self.out = nn.Conv3d(channels[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(self.pool(e1))
        d1 = self.up1(e2)
        d1 = self.dec1(torch.cat([_match_size(d1, e1), e1], dim=1))
        d0 = self.up0(d1)
        d0 = self.dec0(torch.cat([_match_size(d0, e0), e0], dim=1))
        return self.out(d0)


def _match_size(source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if source.shape[2:] == reference.shape[2:]:
        return source
    return F.interpolate(source, size=reference.shape[2:], mode="trilinear", align_corners=False)


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    reduce_dims = tuple(range(2, probs.ndim))
    intersection = (probs * targets).sum(dim=reduce_dims)
    denominator = probs.sum(dim=reduce_dims) + targets.sum(dim=reduce_dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def segmentation_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    dice = soft_dice_loss(logits, targets)
    return bce + dice


@torch.no_grad()
def dice_score(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    preds = (torch.sigmoid(logits) >= threshold).to(targets.dtype)
    reduce_dims = tuple(range(2, preds.ndim))
    intersection = (preds * targets).sum(dim=reduce_dims)
    denominator = preds.sum(dim=reduce_dims) + targets.sum(dim=reduce_dims)
    return ((2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean(dim=0)
