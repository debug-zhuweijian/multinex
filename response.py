"""Lightweight decoders for a frozen three-probe Multinex exposure response."""
import torch
from torch import nn
from torch.nn import functional as F

INITIAL = ("direct", "blend", "tied", "dual")
REFINED = ("single", "scene", "local", "shared", "split")
MODES = INITIAL + REFINED


def smooth(x):
    return F.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False)


def descriptor(stack):
    """Full-frame statistics, computed before cropping, never from the reference."""
    x, minus, center, plus = stack.chunk(4, dim=1)
    responses = torch.cat([x, center, (plus - minus) * .5, (plus + minus) * .5 - center], dim=1)
    spread, mean = torch.std_mean(responses, dim=(2, 3), unbiased=False)
    return torch.cat([mean, spread], dim=1)


def response_features(stack, context=None):
    # Probe coordinates e=-1,0,+1 correspond to 0.5x, 1x, 2x in RGB code space.
    x, minus, center, plus = stack.chunk(4, dim=1)
    tangent = (plus - minus) * 0.5
    curvature = (plus + minus) * 0.5 - center
    # Split the quadratic response into base and detail before routing it.
    low = smooth(torch.cat([center, tangent, curvature], dim=1))
    base, slope, bend = low.chunk(3, dim=1)
    detail = center - base
    slope_hi, bend_hi = tangent - slope, curvature - bend
    # Contrast across probes and the two response derivatives inform each decoder.
    signals = torch.cat([x, center, tangent, curvature, detail.abs(),
                         slope_hi.abs(), bend_hi.abs()], dim=1)
    features = F.avg_pool2d(signals, 4, stride=4, ceil_mode=True)
    return features, (minus, center, plus, base, slope, bend, detail, slope_hi, bend_hi, context)


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class Router(nn.Module):
    """A matched trunk for direct correction, blending and response-curve routing."""

    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.fields = nn.Sequential(
            nn.Conv2d(21, 32, 3, padding=1), nn.SiLU(),
            Block(32, 1), Block(32, 2), Block(32, 4),
            nn.Conv2d(32, 6, 1),
        )
        nn.init.zeros_(self.fields[-1].weight)
        nn.init.zeros_(self.fields[-1].bias)
        if mode in REFINED:
            self.scene = nn.Sequential(nn.Linear(24, 64), nn.SiLU(), nn.Linear(64, 32))

    def forward(self, features, parts):
        minus, center, plus, base, slope, bend, hi, slope_hi, bend_hi, context = parts
        if self.mode in REFINED:
            if self.mode == "single":
                # Only x, center and |high(center)| are observable in this control.
                features = features.clone()
                features[:, 6:12] = features[:, 15:] = 0
                context = context.clone()
                context[:, 6:12] = context[:, 18:] = 0
            if self.mode == "local":
                context = torch.zeros_like(context)
            z = self.fields[0](features) + self.scene(context)[:, :, None, None]
            for layer in list(self.fields)[1:]:
                z = layer(z)
        else:
            z = self.fields(features)
        maps = F.interpolate(z.float(), center.shape[-2:],
                             mode="bilinear", align_corners=False)
        controls, color = maps.chunk(2, dim=1)
        # The same bounded color residual is available to every variant.
        bias = 0.10 * color.tanh()
        if self.mode in ("direct", "scene", "single"):
            return center + 0.35 * controls.tanh() + bias
        if self.mode == "blend":
            weights = (controls + controls.new_tensor([0, 3, 0])[None, :, None, None]).softmax(1)
            a, b, c = weights.chunk(3, dim=1)
            return a * minus + b * center + c * plus + bias
        # At -1/0/+1, the quadratic interpolant recovers the actual probe responses.
        u, v, reliability = controls.tanh().chunk(3, dim=1)
        if self.mode in ("tied", "shared"):
            u = v = (u + v) * 0.5
        low = base + u * slope + u.square() * bend
        high = hi + v * slope_hi + v.square() * bend_hi
        if self.mode in REFINED:
            # Move the low band beyond the bracket via a bounded log-odds offset.
            # Keep high-frequency detail on its own trajectory, not the tone curve.
            r = low.clamp(0, 1)
            gain = torch.exp(2.5 * reliability)
            tone = gain * r / (1 + (gain - 1) * r)
            return tone + high + bias
        return low + (1 + reliability) * high + bias
