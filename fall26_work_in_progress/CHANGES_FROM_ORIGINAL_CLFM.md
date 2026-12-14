# What the final E(x, y) and E(x) models add to the original c-LFM

This report describes the two final models of this repository and lists what was added to, or changed in, the original c-LFM
code to arrive at them.

- "Original c-LFM" means the main branch of the c-LFM repository (its `clfm/` package and `scripts/`)
  as of December 2026. The four base files that this repository shares with it were compared line by line: `vae.py` (101 lines differ),
  `fully_connected_nets.py` (52), `utils.py` (5), `grid.py` (identical).
- This repository is self-contained: `clfm/` is its own copy of the package, with the changes listed in section 2. The
  examples of the c-LFM repository do not run with this copy (the loss interface differs, see section 2).
- "Final models" are the three runs in `configs/`: the test problem with E(x, y), the real coupons with E(x, y), and the real
  coupons with E(x). All three use the same code and the same settings except where section 3 says otherwise.

## 1. What the final model is

One model is trained on all training coupons at once. Per coupon it sees the measured displacement field per unit load (u_x, u_y on
44 x 21 sensors) and returns three fields: u_x, u_y and the stiffness E.

| part | final setting |
|---|---|
| Encoder | fully connected, 3 hidden layers of 128; each displacement channel standardised point by point before encoding |
| Latent code | 8 dimensions; KL weight 1.0, ramped in over the first 2,000 epochs |
| Decoder | DeepONet: branch (2 hidden layers of 128) and trunk (3 hidden layers of 128), 256 basis functions, three output fields |
| Data term | whitened misfit of the displacements under the fitted noise covariance (white + Matern-5/2 + 11 drift modes) |
| Physics terms | plane-stress equilibrium at 100 random interior points (tolerance 0.3); load condition (section 3); gauge; Poisson ratio fixed at 0.387 |
| Prior on E | total variation, weight 3 (smoothing 0.01, 24 x 8 quadrature points) |
| Optimiser | Adam, learning rate 1e-3 with cosine decay, gradient clipping 0.5, 60,000 full-batch epochs, seed 0 |
| Generation | flow matching fitted on the latent codes of the training coupons, then the frozen decoder |
| Test-time refinement | optional refit of a coupon's latent code through an exact finite-element solve, decoder frozen |

## 2. What was added or changed, by file

### Changed in the base files of the package
`clfm/nn/vae.py` (101 lines differ from the c-LFM repository):
- a deterministic warm-up phase (`det_epochs`: no sampling and no KL term, a checkpoint at its end); off in the final runs;
- a linear ramp of the KL weight (`kl_ramp_epochs`, default 2000); used in the final runs;
- an optional cap on the encoder's standard deviation (`sigma_max`); off in the final runs;
- optional normalisation of the input by a stored mean and standard deviation (`u_mean`, `u_std`); not used in the final runs,
  whose encoder standardises each displacement channel point by point instead;
- a learning-rate schedule option (`lr_schedule`); the final runs use the cosine schedule;
- per-dimension diagnostics of the latent code logged every epoch, and renamed log entries;
- **interface change:** the loss object's `reconstruction` now returns the loss and a dictionary of metrics, where the c-LFM
  repository returns the loss only. Loss classes written for it need that change to work with this copy.

`clfm/nn/fully_connected_nets.py` (52 lines): a `FourierFeatures` class and trunk options to use it (off in the final runs); the
branch network records its input size.

`clfm/utils/utils.py` (5 lines): the checkpoint lookup only accepts files named with an epoch and a step.

`clfm/utils/grid.py`: identical.

### Added: problem definition for DIC coupons (`clfm/problems/`)
| file | what it adds |
|---|---|
| `dic_dataset.py` | loader for coupon data folders; keeps the training and held-out coupons strictly apart |
| `plane_stress_loss.py` | the base loss: strain-stencil data term, interior equilibrium, section force, free-edge and gauge terms for plane stress |
| `flat_plate_prior_loss.py` | optional prior that the plates are flat (off in the final runs) |
| `pointwise_traction_loss.py` | load condition applied point by point at the section stations; needed for a stable E(x, y) |
| `noise_covariance_loss.py`, `whitened_data_term.py` | the whitened data term and the covariance model behind it |
| `stiffness_priors.py` | total-variation prior on E (used), H1 and across-width priors (not used) |
| `section_and_edge_terms.py`, `log_stiffness_prior.py`, `noise_floor.py`, `random_traction_stations.py` | options tried and not used in the final runs |

### Added: decoder variants (`clfm/nn/`)
| file | what it adds | final runs |
|---|---|---|
| `split_trunk.py` | separate trunk for E that sees x only | E(x) model |
| `fusion_decoder.py` | model class with an optional Fusion-DeepONet decoder; with the option off it decodes as the original | class used, option off |
| `fourier_features.py`, `shared_shift_decoder.py`, `per_basis_shift_decoder.py` | Fourier features and shift decoders | not used |

### Added: training (`train/`)
- `trainer.py` builds the model and loss, trains, and writes the fits and loss terms. It contains the displacement encoder with
  point-by-point standardisation.
- Three launchers each add one thing and run the next: `train_tv_prior.py` (total variation) -> `launch_whitened_data_term.py`
  (whitened data term, check of the noise levels) -> `launch_kl_ramp_and_traction.py` (KL ramp, pointwise traction, checkpoints)
  -> `trainer.py`.
- `run_from_config.py` starts a run from one configuration file.

### Added: everything around the model
- `data_prep/`: test-problem generator with a ragged weld and its own FE solver; fit of the noise covariance on no-load fields;
  noise levels per coupon from its own no-load fields.
- `evaluate/`: exact-FE refit, flow-matching sampler and scoring, generation of populations, evaluation on unseen coupons.
- `compare/` and `baselines/`: Bayesian FEMU and infinite-dimensional IDIC run on the same coupons (independent reimplementation).

### In the c-LFM repository and not in this copy
- `clfm/nn/unet1d.py`, `clfm/utils/latent_fm.py`, and the problem files of the other examples (Gaussian process, lognormal
  process, materials, the three Poisson variants, wind). Flow matching on the latent codes is done here by
  `evaluate/score_and_flow_matching.py`.

### Added: 1D tension-bar generators (September 2026)
- `clfm/problems/tension_bar_1d.py`: 1D bar with spatially varying modulus; four generators, among them the three-zone weld
  (`generate_U_and_E_three_zone`: separate left and right plate levels and a weld zone), and datasets with measurement noise.
  `legacy_1d/test_three_zone_generator.py` tests it. The 2D test problem of the final runs (`data_prep/make_test_problem.py`) is a
  later generator and does not use this file.

## 3. E(x, y) against E(x)

The two models differ in three settings and nothing else.

| | E(x, y) model | E(x) model |
|---|---|---|
| Stiffness field | varies along and across the coupon | constant across the width (`--e_x_only`, split trunk) |
| Load condition | pointwise traction at the stations, tolerance 0.0447 | section force at the stations, tolerance 0.01 |
| Section-force term | off (tolerance 1e6) | on |

Why: with E(x, y), a section-force condition alone leaves the stiffness across the width undetermined and the fits collapse across
the width (`history/`, late November, sections L9 and L10). The pointwise condition removes that freedom. E(x) has no such freedom.

## 4. Why each main addition was made

| addition | problem it answers | where the evidence is |
|---|---|---|
| Point-by-point standardisation of the encoder input | largest single factor in the 1D known-truth tests | `history/` October O2 |
| Whitened data term with a fitted noise covariance | DIC noise is correlated in space and has slow drift; a per-point misfit over-counts the data | `docs/HISTORY.md` A2 |
| Noise levels from each coupon's own no-load fields | stored variances were off by coupon | `docs/HISTORY.md` A2 |
| Pointwise traction | collapse of E(x, y) across the width | `history/` late November L9, L10 |
| Total-variation prior | roughness of the fitted stiffness at real noise; chosen among the spatial priors tried | `history/` late November L2 |
| Basis of 256 | with a basis of 64 the fits showed no weld dip on a narrow-weld test (reading, not isolated by a run) | `history/` late November L8 |
| Exact-FE refit | separates encoder error from decoder limits on unseen coupons | `docs/HISTORY.md` B4 |

## 5. Names inside the code that still carry working codes

Two kinds of names inside the files keep their working codes, because existing results depend on them:
- command-line options of the launchers (`--pb56_lamtv`, `--x54_whiten`, ...): the evaluation tools replay the recorded command of
  a run to rebuild its model;
- files that a training run writes into its results folder (`pb56_options_<run>.json`, `x54_options_<run>.json`) and the marker
  `x53_levels.json` in a data folder: the evaluation tools look for them by name.

`clfm/former_names.py` lets checkpoints that were saved before the files were renamed still load.
