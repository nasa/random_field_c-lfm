"""
Names that the modules of this package had before they were renamed.

Checkpoints written before the renaming store objects under the former module names. Importing this package installs a redirect,
so that those checkpoints still load. Nothing else uses the former names.
"""
import importlib
import importlib.abc
import importlib.util
import sys

FORMER_NAMES = {
    "clfm.nn.fusion2d_x32": "clfm.nn.fusion_decoder",
    "clfm.nn.split_trunk2d": "clfm.nn.split_trunk",
    "clfm.nn.fourier2d": "clfm.nn.fourier_features",
    "clfm.nn.gshift2d_x41": "clfm.nn.shared_shift_decoder",
    "clfm.nn.sshift2d_x43": "clfm.nn.per_basis_shift_decoder",
    "clfm.problems.dic_2d_dataset": "clfm.problems.dic_dataset",
    "clfm.problems.dic_plane_stress_loss_x32_flat": "clfm.problems.flat_plate_prior_loss",
    "clfm.problems.dic_plane_stress_loss_x33_trac": "clfm.problems.pointwise_traction_loss",
    "clfm.problems.dic_plane_stress_loss": "clfm.problems.plane_stress_loss",
    "clfm.problems.floor2d_x43": "clfm.problems.noise_floor",
    "clfm.problems.pb56log_terms": "clfm.problems.log_stiffness_prior",
    "clfm.problems.trac_random_x44": "clfm.problems.random_traction_stations",
    "clfm.problems.whitened_dic_loss_x50": "clfm.problems.noise_covariance_loss",
    "clfm.problems.x48_terms": "clfm.problems.section_and_edge_terms",
    "clfm.problems.x53_whiten": "clfm.problems.whitened_data_term",
    "clfm.problems.x56_terms": "clfm.problems.stiffness_priors",
}


class _FormerNameFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name in FORMER_NAMES:
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        return importlib.import_module(FORMER_NAMES[spec.name])

    def exec_module(self, module):
        return None


def install():
    if not any(isinstance(f, _FormerNameFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _FormerNameFinder())
