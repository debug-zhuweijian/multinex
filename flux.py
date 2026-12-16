"""Local RGB transport. Each oriented edge contributes opposite corrections at its ends."""
import torch
from torch import nn
from torch.nn import functional as F

TRANSPORT = ("free", "demean", "mono", "flux")


def divergence(edges):
    """Edges start at each valid pixel; discard any outgoing edge that leaves the frame."""
    delta = 0
    for dx, dy, flow in zip((1, 0, 4, 0), (0, 1, 0, 4), edges.chunk(4, dim=1)):
        h, w = flow.shape[-2:]
        valid = flow[:, :, :h-dy, :w-dx]
        incoming = F.pad(valid, (dx, 0, dy, 0))
        outgoing = F.pad(valid, (0, dx, 0, dy))
        delta = delta + (incoming - outgoing)
    return delta


class FluxHead(nn.Module):
    """Same network for unrestricted correction, global centering and edge transport."""

    def __init__(self, mode):
        super().__init__()
        if mode not in TRANSPORT:
            raise ValueError(mode)
        self.mode = mode
        self.net = nn.Sequential(
            nn.Conv2d(18, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(24, 12, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, parts):
        _, center, _, _, slope, bend, hi, slope_hi, bend_hi, _ = parts
        j, k = slope + slope_hi, bend + bend_hi
        if self.mode == "mono":
            j = k = slope_hi = bend_hi = torch.zeros_like(center)
        signals = torch.cat([center, j, k, 4 * hi, 4 * slope_hi, 4 * bend_hi], dim=1)
        flow = 0.1 * self.net(signals).float().tanh()
        if self.mode in ("free", "demean"):
            delta = sum(flow.chunk(4, dim=1)) / 4
            if self.mode == "demean":
                delta = delta - delta.mean((2, 3), keepdim=True)
        else:
            delta = divergence(flow)
        return center.clamp(0, 1) + delta
