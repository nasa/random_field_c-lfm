from argparse import ArgumentParser
import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from clfm.problems.lognormal_process import LogNormalDataset
from clfm.nn.vae import FunctionalVAE
from clfm.utils.latent_fm import train_lfm
from lnp_utils import get_result_and_model_path


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    result_dir = Path(args.result_dir)
    case_params = vars(args)
    result_path, model_path = get_result_and_model_path(case_params, result_dir)

    # loads training data using the same samples that were used for VAE
    train_data = LogNormalDataset(
        samples_dir=result_path, num_sensors=case_params["num_sensors"]
    )
    vae = FunctionalVAE.load_from_checkpoint(model_path).to(args.device)

    flow, loss = train_lfm(
        vae,
        train_data,
        case_params["latent_dim"],
        args.h_fm,
        args.nhl_fm,
        args.epochs_fm,
        args.sigma_min_fm,
        args.bs_fm,
        args.lr_fm,
        args.device,
    )

    checkpoint = {
        "architecture": {
            "latent_dim": case_params["latent_dim"],
            "hidden_size": args.h_fm,
            "num_hidden_layers": args.nhl_fm,
            "z_mean": flow.z_mean,
            "z_std": flow.z_std,
        },
        "state_dict": flow.state_dict(),
    }
    torch.save(checkpoint, Path(result_path) / "fm.pth")

    plt.figure()
    plt.plot(loss)
    plt.xlabel("FM Epoch")
    plt.ylabel("FM Loss")
    plt.show()


if __name__ == "__main__":
    parser = ArgumentParser()
    # flow matching parameters:
    parser.add_argument("--epochs_fm", type=int, default=500)
    parser.add_argument("--nhl_fm", type=int, default=3)
    parser.add_argument("--h_fm", type=int, default=128)
    parser.add_argument("--bs_fm", type=int, default=256)
    parser.add_argument("--lr_fm", type=float, default=0.0001)
    parser.add_argument("--sigma_min_fm", type=float, default=0.01)
    # problem set up
    parser.add_argument("--N_data", type=int, default=1000)
    parser.add_argument("--gp_var", type=float, default=0.5)
    parser.add_argument("--gp_cov_len", type=float, default=0.2)
    parser.add_argument("--a", type=float, default=0.0)
    parser.add_argument("--b", type=float, default=1.0)
    # NN architecture / capacity
    parser.add_argument("--latent_dim", type=int, default=4)
    parser.add_argument("--p_deeponet", type=int, default=64)
    parser.add_argument("--h_encoder", type=int, default=128)
    parser.add_argument("--h_trunk", type=int, default=128)
    parser.add_argument("--h_branch", type=int, default=128)
    parser.add_argument("--nhl_trunk", type=int, default=2)
    parser.add_argument("--nhl_branch", type=int, default=2)
    parser.add_argument("--nhl_encoder", type=int, default=3)
    parser.add_argument("--grad_clip", type=float, default=0.5)
    parser.add_argument("--bs", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    # method / run specifics
    parser.add_argument("--num_sensors", type=int, default=5)
    parser.add_argument("--num_colloc", type=int, default=50)
    parser.add_argument("--res_weight", type=float, default=1.0)
    parser.add_argument("--pos_weight", type=float, default=1.0)
    parser.add_argument("--kld_weight", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    # misc:
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--result_dir", type=str, default="results/lognormal_process")
    parser.add_argument("--version", type=int, default=0)
    main(parser.parse_args())
