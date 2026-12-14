"""
Split DeepONet trunk for the 2D DIC VAE (S1, 2026-10-06: sharp E, smooth u).

The default trunk (FCTrunk, num_outputs=3) is one network shared by u_x, u_y and E. SplitTrunk2D replaces it
with a u trunk (any 2D trunk with num_outputs=2, input (x, y)) and a separate E trunk (num_outputs=1) whose
input is x-hat only, optionally followed by cosine half-wave features cos(pi k x-hat), k = 1..K (same feature
form as FourierFeatures(kind='cosine')). Output layout is unchanged: (b, n, output_size, 3), fields ux, uy, E.
"""
import math

import torch
from torch import nn, Tensor
from einops.layers.torch import Rearrange

__all__ = ["XCosineFeatures", "ETrunkX", "SplitTrunk2D"]


class XCosineFeatures(nn.Module):
    """[x, cos(pi k x)_k] for x of shape (..., 1); K = 0 is the identity."""

    def __init__(self, K: int):
        super().__init__()
        self.K = int(K)
        self.out_dim = 1 + self.K

    def forward(self, x: Tensor) -> Tensor:
        if self.K == 0:
            return x
        k = torch.arange(1, self.K + 1, dtype=x.dtype, device=x.device)
        return torch.cat([x, torch.cos(math.pi * x * k)], dim=-1)


class ETrunkX(nn.Module):
    """E-field trunk on x-hat only; FCTrunk layer layout (GELU after every layer, including the last)."""

    def __init__(self, K: int, hidden_size: int, output_size: int, num_hidden_layers: int):
        super().__init__()
        self.input_size = 1
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_outputs = 1
        self.num_hidden_layers = num_hidden_layers
        self.features = XCosineFeatures(K)
        layers = [nn.Linear(self.features.out_dim, hidden_size), nn.GELU()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_size, hidden_size), nn.GELU()]
        layers += [nn.Linear(hidden_size, output_size), nn.GELU(), Rearrange("b n (i f) -> b n i f", f=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        # x: (b, n, 2) normalized coordinates; only x-hat enters
        return self.net(self.features(x[..., 0:1]))


class SplitTrunk2D(nn.Module):
    def __init__(self, u_trunk: nn.Module, e_trunk: nn.Module):
        super().__init__()
        self.input_size = 2
        self.u_trunk = u_trunk
        self.e_trunk = e_trunk

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([self.u_trunk(x), self.e_trunk(x)], dim=-1)    # (b, n, p, 2) + (b, n, p, 1)
