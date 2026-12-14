import math
import torch
from torch import nn, Tensor
import lightning as L
from einops import einsum
from pathlib import Path

from clfm.utils import kl_divergence, reparameterize


class FunctionalVAE(L.LightningModule):
    """
    Variational Autoencoder with a function decoder implemented with a DeepONet and a residual loss term to incorporate physical or statistical constraints.

    This model combines a traditional VAE architecture with DeepONet (Deep Operator Network) capabilities for decoding continuous functions from latent representations.

    The model consists of:
    - An encoder that maps input data to a latent space representation
    - A DeepONet-based decoder (branch and trunk networks) that reconstructs functions from latent representations
    - A residual loss component that enforces physical or statistical constraints

    Parameters
    ----------
    encoder : nn.Module
        Neural network module for encoding input data into latent space
    branch : nn.Module
        Branch network of the DeepONet that processes the latent representation
    trunk : nn.Module
        Trunk network of the DeepONet that processes the spatial/temporal coordinates
    num_fields : int
        Number of output fields/channels in the function representation
    grid : object
        Object with a normalize method to preprocess spatial/temporal coordinates
    lr : float
        Learning rate for the optimizer
    res_weight : float
        Weight factor for the residual loss component
    kld_weight : float
        Weight factor for the KL divergence loss component
    loss : object
        Loss object with methods for computing reconstruction loss, residual loss, and validation metrics
    warmup_epochs : int
        Kept for backward compatibility with old checkpoints; ignored when det_epochs > 0
    det_epochs : int
        Number of epochs for deterministic pretraining. During these epochs z=mu (no
        reparameterization) and the KL term is zeroed. At epoch det_epochs the logvar
        head bias is reset to -9.2 (sigma~0.01) before stochastic training resumes.
    kl_ramp_epochs : int
        After det_epochs, ramp kld_weight linearly from 0 to kld_weight over this many
        epochs, then hold constant.

    Attributes
    ----------
    latent_dim : int
        Dimension of the latent space (derived from branch network input size)
    """

    def __init__(
        self,
        encoder,
        branch,
        trunk,
        num_fields,
        grid,
        lr,
        res_weight,
        kld_weight,
        loss,
        warmup_epochs: int = 0,
        det_epochs: int = 0,
        kl_ramp_epochs: int = 2000,
        sigma_max: float = 0.0,
        u_mean=None,
        u_std=None,
        lr_schedule: str = "constant",
    ):
        super().__init__()
        # Convert to plain lists so Lightning can serialize them in hparams.
        u_mean = [float(x) for x in u_mean] if u_mean is not None else None
        u_std  = [float(x) for x in u_std]  if u_std  is not None else None
        self.save_hyperparameters(logger=False)
        self.grid = grid
        self.lr = lr
        self.res_weight = res_weight
        self.kld_weight = kld_weight
        self.warmup_epochs = warmup_epochs
        self.det_epochs = det_epochs
        self.kl_ramp_epochs = kl_ramp_epochs
        self.sigma_max = sigma_max
        self.lr_schedule = lr_schedule
        self.loss = loss
        self._encoder = encoder
        self._branch = branch
        self._trunk = trunk
        self._bias = nn.Parameter(torch.zeros(1, 1, num_fields))
        # register_buffer(name, None) is NOT written to state_dict → backward compatible.
        if u_mean is not None:
            self.register_buffer("u_mean_buf", torch.tensor(u_mean, dtype=torch.float32))
            self.register_buffer("u_std_buf",  torch.tensor(u_std,  dtype=torch.float32))
        else:
            self.register_buffer("u_mean_buf", None)
            self.register_buffer("u_std_buf",  None)

    @property
    def latent_dim(self):
        return self._branch.input_size

    def encode(self, u: Tensor):
        if self.u_mean_buf is not None:
            u = (u - self.u_mean_buf) / self.u_std_buf
        return self._encoder(u).chunk(2, dim=1)  # [mu, logvar]

    def decode(self, z: Tensor, x: Tensor):
        """
        evaluate latent function representation z at points x with deeponet
        z: (batch x interact_dim)
        x: (batch x num_points x point_dim)
        """
        x = self.grid.normalize(x)
        x = self._trunk(x)
        z = self._branch(z)
        return einsum(z, x, "b i, b n i f -> b n f") + self._bias

    def forward(self, u: Tensor, x: Tensor) -> Tensor:
        return self.decode(reparameterize(*self.encode(u)), x)

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.lr)
        if self.lr_schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=self.trainer.max_epochs, eta_min=0.01 * self.lr
            )
            return [opt], [{"scheduler": scheduler, "interval": "epoch"}]
        return opt

    def on_train_epoch_start(self):
        # At the det→stochastic transition: reset logvar bias to -9.2 (sigma≈0.01).
        # Fires once before the first batch of epoch det_epochs.
        if self.det_epochs > 0 and self.current_epoch == self.det_epochs:
            with torch.no_grad():
                self._encoder.net[-1].bias[self.latent_dim:].fill_(-9.2)

    def on_train_epoch_end(self):
        # Save a checkpoint at the end of the deterministic phase.
        if self.det_epochs > 0 and self.current_epoch == self.det_epochs - 1:
            path = Path(self.trainer.log_dir) / "checkpoints" / "det_phase_end.ckpt"
            self.trainer.save_checkpoint(str(path))

    def training_step(self, batch, batch_idx: int):

        u, x = batch  # (sensor data, space/time coords where data is obtained)
        mu, logvar = self.encode(u)

        if self.sigma_max > 0:
            logvar = logvar.clamp(max=2 * math.log(self.sigma_max))

        in_det = self.det_epochs > 0 and self.current_epoch < self.det_epochs

        if in_det:
            z = mu                          # deterministic: no sampling noise
            kld_loss = kl_divergence(mu, logvar)
            kld_scaled = torch.tensor(0.0, device=mu.device)
            ramp = 0.0
        else:
            z = reparameterize(mu, logvar)
            kld_loss = kl_divergence(mu, logvar)
            epochs_past_det = self.current_epoch - self.det_epochs
            if self.kl_ramp_epochs > 0 and epochs_past_det < self.kl_ramp_epochs:
                ramp = epochs_past_det / self.kl_ramp_epochs
            else:
                ramp = 1.0
            kld_scaled = self.kld_weight * ramp * kld_loss

        # evaluate reconstruction loss on function representation at sensor
        rec_loss, rec_metrics = self.loss.reconstruction(self, z, x, u)
        # evaluate constraint residual on the function representation
        res_loss, metrics = self.loss.residual(self, z)

        loss = rec_loss + kld_scaled + self.res_weight * res_loss

        # Per-dim diagnostics logged every epoch (in-batch, cheap)
        sigma = torch.exp(0.5 * logvar)
        dim_metrics = {}
        for i in range(self.latent_dim):
            kl_i = 0.5 * (mu[:, i]**2 + sigma[:, i]**2 - 1 - logvar[:, i]).mean()
            dim_metrics[f"kl_dim{i}"] = kl_i
            dim_metrics[f"sigma_enc_dim{i}"] = sigma[:, i].mean()
            dim_metrics[f"sigma_enc_std_dim{i}"] = sigma[:, i].std()
            dim_metrics[f"std_mu_dim{i}"] = mu[:, i].std()

        self.log_dict(
            {
                "rec_loss": rec_loss,
                "kld": kld_loss,
                "kld_scaled": kld_scaled,
                "res_loss": res_loss,
                "det_phase": float(in_det),
                "kl_ramp_factor": ramp,
                "total_loss": loss,
                **metrics,
                **rec_metrics,
                **dim_metrics,
            },
            prog_bar=True,
            sync_dist=True,
            on_epoch=True,
            on_step=False,
        )

        return loss

    def validation_step(self, batch, batch_idx):
        metrics = self.loss.validate(self, *batch)
        self.log_dict(metrics)
