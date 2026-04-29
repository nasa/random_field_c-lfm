from argparse import ArgumentParser, BooleanOptionalAction
import torch
import numpy as np
from pathlib import Path

from clfm.problems.poisson_1d_multimodal import Poisson1DMultimodalDataset
from clfm.nn.fully_connected_nets import FlowModel
from clfm.nn.vae import FunctionalVAE
from clfm.utils.latent_fm import sample_lfm
from poisson_utils import get_result_and_model_path
from poisson_plotting import (
    compare_samples,
    compare_mean_std_vs_x,
    compare_pt_wise_histograms,
)


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    NUM_SAMPLES = 1000
    NUM_SAMPLES_PLOT = 500
    SHOW_PLOTS = args.show_plots
    X_TEST_GRID = 101

    result_dir = Path(args.result_dir)
    case_params = vars(args)
    result_path, model_path = get_result_and_model_path(case_params, result_dir)

    # Get true u/h samples and x coords for sensors and plotting
    test_data = Poisson1DMultimodalDataset(NUM_SAMPLES, X_TEST_GRID)
    u_true = test_data.u_samples
    h_true = test_data.h_samples
    x_sensor = (
        torch.linspace(0, torch.pi, case_params["num_sensors"])
        .reshape(1, -1, 1)
        .to(args.device)
    )
    x_grid = torch.linspace(0, torch.pi, X_TEST_GRID).reshape(-1, 1).to(args.device)

    # Load VAE & flow matching models and generate samples
    vae = FunctionalVAE.load_from_checkpoint(model_path).to(args.device)

    fm_model_path = Path(result_path) / "fm.pth"
    checkpoint = torch.load(fm_model_path, weights_only=True)
    flow_model = FlowModel(**checkpoint["architecture"])
    flow_model.load_state_dict(checkpoint["state_dict"])

    u_h_gen, _ = sample_lfm(
        NUM_SAMPLES, x_grid, flow_model, vae, args.num_time_steps_fm, args.device
    )
    u_hat, h_hat = u_h_gen.chunk(2, dim=2)
    u_hat, h_hat = u_hat.squeeze(2).cpu(), h_hat.squeeze(2).cpu()

    plot_name = None
    compare_samples(
        x_grid,
        u_true,
        h_true,
        u_hat,
        h_hat,
        x_sensor,
        samples_to_plot=NUM_SAMPLES_PLOT,
        plot_name=plot_name,
        show_plot=SHOW_PLOTS,
    )
    compare_mean_std_vs_x(
        x_grid, u_true, u_hat, variable="u", plot_name=plot_name, show_plot=SHOW_PLOTS
    )
    compare_mean_std_vs_x(
        x_grid, h_true, h_hat, variable="h", plot_name=plot_name, show_plot=SHOW_PLOTS
    )

    # Compare histograms for u at x=pi/2
    u_true_samples = u_true[:, 50]
    u_gen_samples = u_hat[:, 50]
    compare_pt_wise_histograms(
        u_true_samples,
        u_gen_samples,
        variable="u(pi/2)",
        plot_name=plot_name,
        show_plot=SHOW_PLOTS,
    )
    # Compare histograms for h at x=pi
    h_true_samples = h_true[:, -1]
    h_gen_samples = h_hat[:, -1]
    compare_pt_wise_histograms(
        h_true_samples,
        h_gen_samples,
        variable="h(pi)",
        plot_name=plot_name,
        show_plot=SHOW_PLOTS,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    # flow matching parameters:
    parser.add_argument("--num_time_steps_fm", type=int, default=100)
    # problem set up
    parser.add_argument("--N_data", type=int, default=1000)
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
    parser.add_argument("--num_sensors", type=int, default=25)
    parser.add_argument("--num_colloc", type=int, default=50)
    parser.add_argument("--res_weight", type=float, default=0.1)
    parser.add_argument("--kld_weight", type=float, default=1e-6)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    # misc:
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--result_dir", type=str, default="results/poisson_1d_multimodal"
    )
    parser.add_argument("--version", type=int, default=0)
    parser.add_argument("--show_plots", action=BooleanOptionalAction, default=True)
    main(parser.parse_args())
