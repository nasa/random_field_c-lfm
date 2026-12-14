"""Read only the acquisition or model-input fields needed by the estimators."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from coupon_femu import WIDTH, calibration


LEVELS = (.25, 1.)
X_AXIS = np.linspace(0., 1., 44)
Y_AXIS = np.linspace(0., WIDTH, 21)
X, Y = np.meshgrid(X_AXIS, Y_AXIS, indexing="ij")
POINTS = np.column_stack((X.ravel(), Y.ravel()))
PRIMARY_NET = "exy_p256_trac"


def tag(k):
    return format(k, "g")


def extract_export(archive, directory):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    names = ["x52_cohort_k1.npz", "x52_cohort_k0.25.npz", "noload_traces.npz",
             "stratified_15.json", "manifest.json"]
    with ZipFile(archive) as z:
        for name in names:
            if z.namelist().count(name) != 1:
                raise ValueError(f"Expected exactly one {name} in the export.")
            (directory / name).write_bytes(z.read(name))


class Acquisitions:
    def __init__(self, directory, include_neural=False):
        self.directory = Path(directory)
        self.data = {}
        self.keys = None
        for k in LEVELS:
            with np.load(self.directory / f"x52_cohort_k{tag(k)}.npz", allow_pickle=False) as inp:
                if float(inp["noise_level"]) != k:
                    raise ValueError("Incorrect noise level.")
                np.testing.assert_allclose(inp["xs"], X_AXIS, rtol=0, atol=1e-7)
                np.testing.assert_allclose(inp["ys"], Y_AXIS, rtol=0, atol=1e-7)
                keys = inp["keys"]
                if self.keys is None:
                    self.keys = keys
                else:
                    np.testing.assert_array_equal(self.keys, keys)
                self.data[k] = {a: inp[a] for a in
                                ("in_ux", "in_uy", "in_mask", "trace_index", "source_coupon")}
                if include_neural:
                    self.data[k]["neural_field"] = inp[f"pred__{PRIMARY_NET}__E"]
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("Duplicate coupon keys.")
        for key in ("trace_index", "source_coupon", "in_mask"):
            np.testing.assert_array_equal(self.data[1.][key], self.data[.25][key])
        with np.load(self.directory / "noload_traces.npz", allow_pickle=False) as inp:
            self.traces = {a: inp[a] for a in ("key", "pair", "tr")}
        self.noise = {}
        for t in set(self.data[1.]["trace_index"]):
            source = self.traces["key"][t]
            where = np.flatnonzero(self.traces["key"] == source)
            repeat_data = dict(noload_repeat_index=where, noload_repeat_pair=self.traces["pair"][where],
                               noload_repeats=self.traces["tr"][where])
            self.noise[t] = calibration(repeat_data, {"noise": {"trace_index": int(t)}})

    def get(self, k, row):
        data = self.data[k]
        t = data["trace_index"][row]
        if self.traces["key"][t] != data["source_coupon"][row]:
            raise ValueError("Trace source does not match the coupon's noise metadata.")
        coefficients = [(k * sd, rx, ry) for sd, rx, ry in self.noise[t]["coefficients"]]
        measured = np.stack((data["in_ux"][row], data["in_uy"][row]), axis=-1).astype(float)
        return measured, data["in_mask"][row], coefficients

    def processing_order(self):
        quick = json.loads((self.directory / "stratified_15.json").read_text())
        first = [v["row"] for v in quick["coupons"]]
        return first + [i for i in range(len(self.keys)) if i not in set(first)]
