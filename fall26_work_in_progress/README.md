# Fall 2026 work in progress

Additions to c-LFM (constrained latent flow matching) for digital image correlation (DIC) data of welded tensile coupons, from a
semester of research by Lucas Bucci. This is work in progress.

## What is here

| item | contents |
|---|---|
| `clfm/` | model package: VAE with DeepONet decoder, plane-stress physics losses, the whitened data term, stiffness priors, dataset |
| `train/` | trainer, its launchers, and the runner that starts a run from a configuration file |
| `configs/` | settings of the three final runs: test problem E(x, y), real coupons E(x, y), real coupons E(x) |
| `baselines/` | Bayesian FEMU and infinite-dimensional IDIC, used for comparison. `baselines/fit_measured_coupon.py` fits one coupon |
| `CHANGES_FROM_ORIGINAL_CLFM.md` | what was added to, or changed in, the original c-LFM code, file by file, and why |

The baselines are an independent reimplementation written for this project from the published papers. They are not the papers'
authors' code.

## What is not here

Data, the fitted noise covariance, trained weights and the evaluation and comparison tools are not in this folder.
`CHANGES_FROM_ORIGINAL_CLFM.md` mentions some of them; they will follow.

The configuration files name data folders that are not included, so training does not run from this folder as it stands.
`python train/run_from_config.py configs/test_problem_exy.json --print` prints the training command without starting it.
