import hashlib
import warnings
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .lab import LabWindows

PU_CONDITIONS = ("N09_M07_F10", "N15_M07_F10", "N15_M01_F10", "N15_M07_F04")


class PUBearingDataset(LabWindows):
    domain = "PU"

    def configure(self, args):
        tt = args.pu_task_type
        if tt == "3class_artificial":
            self.class_mapping = {
                **{f"K00{i}": 0 for i in range(1, 7)},
                **{f"KI{i:02}": 1 for i in (1, 3, 5, 7, 8)},
                **{f"KA{i:02}": 2 for i in (1, 3, 5, 6, 7, 8, 9)},
            }
            self.class_names = ["normal", "inner", "outer"]
        elif tt == "5class_artificial":
            self.class_mapping = {
                "K001": 0,
                "KA05": 1,
                "KA07": 1,
                "KA03": 2,
                "KA06": 2,
                "KA08": 2,
                "KA09": 2,
                "KI01": 3,
                "KI03": 3,
                "KI05": 3,
                "KI07": 4,
                "KI08": 4,
            }
            self.class_names = [
                "normal",
                "outer_ring_1",
                "outer_ring_2",
                "inner_ring_1",
                "inner_ring_2",
            ]
            self.num_classes = 5
            self.required_types = list(self.class_mapping.keys())
        elif tt == "9class_artificial":
            self.class_mapping = {
                "K001": 0,
                "KA01": 1,
                "KA03": 2,
                "KA07": 3,
                "KA05": 4,
                "KA09": 5,
                "KI01": 6,
                "KI03": 7,
                "KI08": 8,
            }
            self.class_names = [
                "normal",
                "KA01",
                "KA03",
                "KA07",
                "KA05",
                "KA09",
                "KI01",
                "KI03",
                "KI08",
            ]
            self.num_classes = 9
            self.required_types = list(self.class_mapping.keys())
        else:
            raise ValueError(f"Unknown pu_task_type: {tt}")

    def files(self, args):
        for bearing, label in self.class_mapping.items():
            directory = Path(args.root_path) / self.domain / bearing
            for condition in args.pu_workloads:
                files = sorted(directory.glob(f"{condition}_{bearing}_*.mat"))
                if not files:
                    raise FileNotFoundError(f"{directory}/{condition}")
                valid = 0
                for path in files:
                    # The public KA08 archive contains one zero-filled MAT tail.
                    if path.name == "N15_M01_F10_KA08_2.mat" and hashlib.sha256(
                        path.read_bytes()
                    ).hexdigest() == (
                        "e137cbb2368caa8bd56889eff8609d2569d2c196a85107e16aa4740437f2ccb3"
                    ):
                        warnings.warn(f"Excluding verified corrupt PU recording: {path}")
                        continue
                    valid += 1
                    yield path, label, 64000, args.pu_signal_type
                if valid == 0:
                    raise ValueError(f"No valid {bearing} recording at {condition}")

    def read(self, p):
        channels = {v["Name"]: v["Data"] for v in loadmat(p, simplify_cells=True)[p.stem]["Y"]}
        if self.args.pu_signal_type == "vibration":
            return channels["vibration_1"]
        names = ["phase_current_1", "phase_current_2"]
        if self.args.pu_signal_type == "both":
            names.insert(0, "vibration_1")
        return np.stack([channels[k] for k in names])
