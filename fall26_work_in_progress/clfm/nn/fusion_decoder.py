"""
Fusion-DeepONet decoder for the 2D DIC FunctionalVAE (x32, 2026-11-03).

The same construction as VAE1DFu in october_30_x30/noise_sweep1d_x31x.py (--fusion --fusion_onep), moved to the 2D
model: the branch's hidden features modulate the trunk's hidden layers (Peyvan et al., Fusion-DeepONet), with the
running sums and the (1 + S) form used in the toy. Nothing is changed in clfm/nn/vae.py; FusionVAE overrides decode
only, and with fusion_onep=False it calls the parent's decode (bit-identical to FunctionalVAE).

Branch = EnhancedBranchNetwork: h0 = input_proj(z), h1 = block_1(h0), ..., h_B = block_B(h_{B-1}), beta = output_proj(h_B).
Running sums S_j = 1 + h0 + ... + h_j (fusion_onep), j = 0..B.
Trunk hidden layer j (Linear + GELU, width h_trunk): y_j = GELU(Linear(y_{j-1})) * S_j, j = 0..nhl_trunk-1;
the output layer (Linear + GELU + Rearrange) is unmodulated; field = einsum(beta, trunk) + bias as before.
With --e_x_only both trunks of SplitTrunk2D (u trunk on (x, y), ETrunkX on x-hat) are modulated by the same S_j.
Requires h_branch == h_trunk and 1 + nhl_branch == nhl_trunk (3 == 3 with the defaults), and a plain FCTrunk /
ETrunkX trunk (no FourierTrunk2D: its layer layout is not handled here).
"""
import torch
from torch import nn, Tensor
from einops import einsum

from clfm.nn.vae import FunctionalVAE
from clfm.nn.fully_connected_nets import FCTrunk, EnhancedBranchNetwork
from clfm.nn.split_trunk import SplitTrunk2D, ETrunkX

__all__ = ["FusionVAE", "fused_sequential"]


def fused_sequential(net: nn.Sequential, x: Tensor, S) -> Tensor:
    """Run an FCTrunk / ETrunkX `net` ([Linear, GELU] * nhl + [Linear, GELU, Rearrange]) with hidden layer j
    multiplied by S[j] (batch, width) after its activation. x: (batch, n, d_in)."""
    mods = list(net)
    nhl = (len(mods) - 3) // 2
    if len(mods) != 2 * nhl + 3 or len(S) != nhl:
        raise ValueError(f"fusion: trunk has {nhl} hidden layers but the branch gives {len(S)} features")
    for j in range(nhl):
        x = mods[2 * j + 1](mods[2 * j](x)) * S[j][:, None, :]
    for m in mods[2 * nhl:]:
        x = m(x)
    return x


class FusionVAE(FunctionalVAE):
    """FunctionalVAE whose decode is the Fusion-DeepONet (1 + S) decoder when fusion_onep is True."""

    def __init__(self, *args, fusion_onep: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.fusion_onep = bool(fusion_onep)
        if self.fusion_onep:
            self._check_fusion()

    def _check_fusion(self):
        br, tr = self._branch, self._trunk
        if not isinstance(br, EnhancedBranchNetwork):
            raise TypeError("fusion: branch must be EnhancedBranchNetwork")
        trunks = [tr.u_trunk, tr.e_trunk] if isinstance(tr, SplitTrunk2D) else [tr]
        for t in trunks:
            if not isinstance(t, (FCTrunk, ETrunkX)) or getattr(t, "fourier", None) is not None:
                raise TypeError("fusion: trunks must be plain FCTrunk / ETrunkX (no Fourier features)")
            if t.hidden_size != br.input_proj.out_features:
                raise ValueError("fusion: h_trunk must equal h_branch")
            if t.num_hidden_layers != 1 + len(br.blocks):
                raise ValueError(f"fusion: nhl_trunk ({t.num_hidden_layers}) must equal 1 + nhl_branch ({1 + len(br.blocks)})")

    def branch_features(self, z: Tensor):
        """(beta, [S_0, ..., S_B]) with S_j = 1 + h_0 + ... + h_j."""
        br = self._branch
        h = br.input_proj(z)
        feats = [h]
        for blk in br.blocks:
            h = blk(h)
            feats.append(h)
        beta = br.output_proj(h)
        S, s = [], None
        for f in feats:
            s = f if s is None else s + f
            S.append(1.0 + s)
        return beta, S

    def fused_trunk(self, x: Tensor, S) -> Tensor:
        tr = self._trunk
        if isinstance(tr, SplitTrunk2D):
            u = fused_sequential(tr.u_trunk.net, x, S)
            e = fused_sequential(tr.e_trunk.net, tr.e_trunk.features(x[..., 0:1]), S)
            return torch.cat([u, e], dim=-1)
        if isinstance(tr, ETrunkX):
            return fused_sequential(tr.net, tr.features(x[..., 0:1]), S)
        return fused_sequential(tr.net, x, S)

    def decode(self, z: Tensor, x: Tensor):
        if not self.fusion_onep:
            return super().decode(z, x)
        x = self.grid.normalize(x)
        beta, S = self.branch_features(z)
        t = self.fused_trunk(x, S)
        return einsum(beta, t, "b i, b n i f -> b n f") + self._bias
