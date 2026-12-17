import re
from pathlib import Path

import numpy as np
import pandas as pd

from .lab import LabWindows


class JNUBearingDataset(LabWindows):
    domain = "JNU"

    def configure(self, args):
        self.class_names = ["normal", "inner", "outer", "ball"]

    def files(self, args):
        for speed in args.jnu_workloads:
            found = set()
            for p in sorted((Path(args.root_path) / self.domain).glob("*.csv")):
                m = re.fullmatch(r"(n|ib|ob|tb)(600|800|1000)(?:_\d+)*", p.stem.lower())
                if m and m[2] == str(speed):
                    label = ["n", "ib", "ob", "tb"].index(m[1])
                    found.add(label)
                    yield p, label, 50000, "vibration"
            if len(found) != 4:
                raise ValueError(f"Incomplete JNU {speed} rpm: {found}")

    @staticmethod
    def read(p):
        data = pd.read_csv(p, header=None, usecols=[0]).iloc[:, 0]
        if not pd.api.types.is_numeric_dtype(data):
            data = data.iloc[1:]
        return data.to_numpy(dtype=np.float32)
