from pathlib import Path

from scipy.io import loadmat

from .lab import LabWindows


class MFPTBearingDataset(LabWindows):
    domain = "MFPT"
    FOLDER_MAP = {
        "1 - Three Baseline Conditions": {
            "fault_type": "normal",
            "label": 0,
            "sampling_rate": 97656,
        },
        "2 - Three Outer Race Fault Conditions": {
            "fault_type": "outer_race",
            "label": 2,
            "sampling_rate": 97656,
        },
        "3 - Seven More Outer Race Fault Conditions": {
            "fault_type": "outer_race",
            "label": 2,
            "sampling_rate": 48828,
        },
        "4 - Seven Inner Race Fault Conditions": {
            "fault_type": "inner_race",
            "label": 1,
            "sampling_rate": 48828,
        },
    }

    def configure(self, args):
        self.class_names = ["normal", "inner", "outer"]

    def files(self, args):
        for folder, config in self.FOLDER_MAP.items():
            files = sorted((Path(args.root_path) / self.domain / folder).glob("*.mat"))
            if not files:
                raise FileNotFoundError(folder)
            for p in files:
                yield p, config["label"], config["sampling_rate"], "gs"

    def read(self, p):
        bearing = loadmat(p, simplify_cells=True)["bearing"]
        if int(bearing["sr"]) != self.FOLDER_MAP[p.parent.name]["sampling_rate"]:
            raise ValueError(f"Unexpected sampling rate in {p}")
        return bearing["gs"].reshape(-1)
