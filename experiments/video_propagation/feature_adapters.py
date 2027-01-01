"""Current-frame residual adapters for native MedSAM2 propagation."""

from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


# Stable experiment/checkpoint IDs must not be renamed.
ADAPTER_DESCRIPTIONS = {
    "M0_native": "Original MedSAM2, no adapter",
    "M1_identity": "Identity control; returns coarse features unchanged",
    "M2_coarse": "Coarse-only residual adaptation using native FPN2",
    "M3_multiscale": "Fine-to-coarse residual from decoder-projected FPN1",
    "M3a_pre": "Fine-to-coarse residual from original 256-channel FPN1",
    "M4_white": "Coarse residual adaptation using whitened FPN2",
}


class IdentityAdapter(nn.Module):
    mode = "M1_identity"

    def forward(self, fpn1, fpn2):
        return fpn2


class ResidualAdapter(nn.Module):
    """E2 + gamma P(E2) for coarse mode or E2 + gamma P(pool(E1)) for multiscale mode."""

    def __init__(self, mode: str, channels=256, bottleneck=64):
        super().__init__()
        if mode not in {"M2_coarse", "M3_multiscale", "M3a_pre", "M4_white"}:
            raise ValueError(mode)
        self.mode = mode
        self.gamma = nn.Parameter(torch.ones(()))
        self.norm = nn.GroupNorm(1, channels)
        self.proj = nn.Sequential(
            nn.Conv2d(channels, bottleneck, 1),
            nn.GELU(),
            nn.Conv2d(bottleneck, channels, 1),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)
        if mode == "M4_white":
            self.register_buffer("center", torch.full((channels,), float("nan")))
            self.register_buffer(
                "transform", torch.full((channels, channels), float("nan"))
            )

    def forward(self, fpn1, fpn2):
        if self.mode == "M4_white":
            with torch.autocast(device_type=fpn2.device.type, enabled=False):
                x = fpn2.float() - self.center[None, :, None, None]
                source = F.conv2d(x, self.transform[:, :, None, None])
        elif self.mode == "M3a_pre":
            if fpn1.shape[1:] != (256, 64, 64) or fpn2.shape[1:] != (256, 32, 32):
                raise ValueError("M3a requires raw 256-channel FPN1 and native FPN2")
            source = F.interpolate(
                fpn1, size=fpn2.shape[-2:], mode="bilinear", align_corners=False
            )
        else:
            source = (
                fpn2
                if self.mode == "M2_coarse"
                else F.interpolate(
                    fpn1, size=fpn2.shape[-2:], mode="bilinear", align_corners=False
                )
            )
        if self.mode == "M3_multiscale" and source.shape[1] != fpn2.shape[1]:
            if fpn2.shape[1] % source.shape[1] != 0:
                raise ValueError(
                    f"cannot fixed-expand FPN1 channels {source.shape[1]} to FPN2 channels {fpn2.shape[1]}"
                )
            # Native MedSAM2 FPN1 is 64 channels and FPN2 is 256 channels.
            # Repeat is fixed and parameter-free, so M2 and M3 retain the same
            # trainable projection architecture and parameter count.
            source = source.repeat(1, fpn2.shape[1] // source.shape[1], 1, 1)
        return fpn2 + self.gamma * self.proj(self.norm(source))


def build_adapter(mode):
    return IdentityAdapter() if mode == "M1_identity" else ResidualAdapter(mode)
