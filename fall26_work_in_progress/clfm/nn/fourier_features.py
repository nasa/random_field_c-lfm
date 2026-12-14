"""
Cosine half-wave trunk features for 2D DeepONet trunks — the 2D counterpart of
FourierFeatures(kind='cosine') in fully_connected_nets.py (cos(pi k x), k = 1..K, on [0, 1]).

Separable per axis: features(x, y) = [x, y, cos(pi k x)_k, cos(pi k y)_k], width 2 + 2K. The trunk
receives grid-normalized coordinates (RectangularGrid.normalize maps [0, 1] x [0, W_hat] to the unit
square), so the y half-waves span the window width. cos(pi k .) modes have free ends (Neumann), which is
what a window whose axial ends are cuts, not clamps, needs; sin modes would force zeros at the ends.
"""
import math

import torch
from torch import nn, Tensor
from einops.layers.torch import Rearrange

__all__ = ["CosineFeatures2D", "FourierTrunk2D"]


class CosineFeatures2D(nn.Module):
    def __init__(self, K: int):
        super().__init__()
        self.K = int(K)
        self.out_dim = 2 + 2 * self.K

    def forward(self, x: Tensor) -> Tensor:
        # x: (..., 2) in the unit square
        k = torch.arange(1, self.K + 1, dtype=x.dtype, device=x.device)
        cx = torch.cos(math.pi * x[..., 0:1] * k)
        cy = torch.cos(math.pi * x[..., 1:2] * k)
        return torch.cat([x, cx, cy], dim=-1)


class FourierTrunk2D(nn.Module):
    """FCTrunk with CosineFeatures2D in front; same output layout (b, n, output_size, num_outputs)."""

    def __init__(self, K: int, hidden_size: int, output_size: int, num_outputs: int, num_hidden_layers: int):
        super().__init__()
        self.input_size = 2
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_outputs = num_outputs
        self.num_hidden_layers = num_hidden_layers
        self.fourier = CosineFeatures2D(K)
        layers = [nn.Linear(self.fourier.out_dim, hidden_size), nn.GELU()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_size, hidden_size), nn.GELU()]
        layers += [nn.Linear(hidden_size, output_size * num_outputs), nn.GELU(),
                   Rearrange("b n (i f) -> b n i f", f=num_outputs)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(self.fourier(x))
