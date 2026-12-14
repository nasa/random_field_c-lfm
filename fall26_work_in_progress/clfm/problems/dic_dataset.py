"""
Dataset for data/dic_2d_v0-style directories (built by scripts/dic_2d/build_dic_2d_v0.py).

Returns (u, x) per specimen: u (n_sensors, 6) = [ghat_x filled, ghat_y filled, valid, s2_xx,
s2_yy, s2_xy] and x (n_sensors, 2) sensor coordinates in [0, 1] x [0, W_hat]. The split is
enforced here: `split="train"` yields exactly metadata["train"], `split="holdout"` exactly
metadata["holdout"]; the two are checked disjoint at construction. Never loads under a
synthetic variant name (metadata["variant"] must start with "dic_").
"""
from pathlib import Path
from typing import List

import torch
from torch.utils.data import Dataset

from clfm.utils.grid import RectangularGrid


class DIC2DDataset(Dataset):
    def __init__(self, samples_dir, split: str = "train"):
        super().__init__()
        d = Path(samples_dir)
        self.meta = torch.load(d / "metadata.pt", weights_only=False)
        if not str(self.meta.get("variant", "")).startswith("dic_"):
            raise ValueError(f"refusing to load variant {self.meta.get('variant')!r} as DIC data")
        U = torch.load(d / "u_obs.pt")                      # (N, n, 6)
        x = torch.load(d / "x_sensor.pt")                   # (n, 2)
        ordered: List[str] = list(self.meta["ordered_keys"])
        train, hold = list(self.meta["train"]), list(self.meta["holdout"])
        if set(train) & set(hold):
            raise ValueError(f"train/holdout overlap: {sorted(set(train) & set(hold))}")
        if set(train) | set(hold) != set(ordered):
            raise ValueError("train + holdout != ordered_keys")
        if split == "train":
            keys = train
        elif split == "holdout":
            keys = hold
        elif split == "all":
            keys = ordered
        else:
            raise ValueError(split)
        idx = [ordered.index(k) for k in keys]
        self.keys = keys
        self.u = U[idx]
        self.x = x
        self.nx, self.ny, self.W_hat = int(self.meta["nx"]), int(self.meta["ny"]), float(self.meta["W_hat"])
        self.grid = RectangularGrid(torch.zeros(2), torch.tensor([1.0, self.W_hat]))
        self.num_fields = 3
        self.num_sensors = self.x.shape[0]

    def __len__(self):
        return self.u.shape[0]

    def __getitem__(self, i):
        return self.u[i], self.x

    def displacement_stats(self):
        """Mean/std of the two displacement channels over valid sensors (for encoder standardization);
        the other channels get mean 0, std 1 so FunctionalVAE.encode leaves them unchanged."""
        m = self.u[:, :, 2] > 0.5
        mean = torch.zeros(6); std = torch.ones(6)
        for c in (0, 1):
            v = self.u[:, :, c][m]
            mean[c] = v.mean(); std[c] = v.std().clamp(min=1e-12)
        return mean, std
