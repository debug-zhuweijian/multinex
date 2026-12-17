"""Numerical checks of the two reference perturbations in report.md (CPU, no data)."""
from itertools import product
import unittest

import torch

from tone import correction, tone_features
from tone_eval import BETA, scores


class TestToneCorrection(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.b = torch.rand((1, 3, 21, 29), dtype=torch.float64)
        self.y = torch.rand_like(self.b)
        self.field = (5 * torch.randn_like(self.b)).requires_grad_()
        _, parts = tone_features(self.b, self.b)
        self.delta = correction(self.field, parts, "quadratic")

    def gain(self, target):
        return ((self.b - target).square() - (self.b + self.delta - target).square()).mean()

    def test_anchor_change_preserves_gain_and_gradient(self):
        b = self.b
        a, slope, curvature = torch.rand(3, 1, 3, 1, 1, dtype=b.dtype) - 0.5
        shifted = self.y + a + slope * b + curvature * b * (1 - b)
        g0, g1 = self.gain(self.y), self.gain(shifted)
        self.assertGreater(self.delta.abs().max().item(), 0.01)
        torch.testing.assert_close(g0, g1, atol=1e-12, rtol=0)
        derivatives = [torch.autograd.grad(g, self.field, retain_graph=True)[0] for g in (g0, g1)]
        torch.testing.assert_close(*derivatives, atol=1e-12, rtol=0)

    @torch.no_grad()
    def test_reference_curve_extrema_match_all_eight_corners(self):
        measured = []
        for sign in product((-1, 1), repeat=3):
            coeff = BETA * self.y.new_tensor(sign).view(1, 3, 1, 1)
            measured.append(self.gain(self.y + coeff * self.y * (1 - self.y)).item())
        gain, radius = scores(self.b + self.delta, self.b, self.y)[0, 2:4]
        self.assertGreater(radius, 0)
        self.assertAlmostEqual(min(measured), gain - radius, places=12)
        self.assertAlmostEqual(max(measured), gain + radius, places=12)

    def test_range_and_rank_deficient_channels(self):
        for b in (self.b, torch.zeros_like(self.b), torch.ones_like(self.b),
                  torch.full_like(self.b, 0.3), torch.where(self.b > 0.5, 0.1, 0.6).double()):
            _, parts = tone_features(b, b)
            out = b + correction(self.field, parts, "quadratic")
            self.assertTrue(((out >= 0) & (out <= 1)).all())
            torch.testing.assert_close(out.mean((-1, -2)), b.mean((-1, -2)), atol=1e-10, rtol=0)


if __name__ == "__main__":
    unittest.main()
