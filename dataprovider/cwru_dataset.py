import re
from pathlib import Path

from scipy.io import loadmat

from .lab import LabWindows


class CWRUBearingDataset(LabWindows):
    domain = "CWRU"

    def configure(self, args):
        self.class_names = ["normal", "inner", "outer", "ball"]
        if args.task_type == "10class":
            self.class_names = ["normal"] + [
                f"{kind}_{size}" for size in (7, 14, 21) for kind in ("inner", "ball", "outer")
            ]

    def files(self, args):
        for src in ["12k_DE", "48k_DE"] if args.data_source == "both" else [args.data_source]:
            for load in args.workloads:
                found = set()
                for p in sorted((Path(args.root_path) / self.domain / src / load).glob("*.mat")):
                    match = re.match(r"^(normal|IR|OR|B)(007|014|021)?(?=[_@.]|$)", p.name, re.I)
                    if not match:
                        continue
                    kind, size = match.groups()
                    kind = {"NORMAL": "normal", "IR": "inner", "OR": "outer", "B": "ball"}[
                        kind.upper()
                    ]
                    if kind != "normal" and not size:
                        continue
                    if self.num_classes == 10 and size:
                        kind += f"_{int(size)}"
                    label = self.class_names.index(kind)
                    found.add(label)
                    yield p, label, int(src[:2]) * 1000, "DE"
                if len(found) != self.num_classes:
                    raise ValueError(f"Incomplete CWRU {src}/{load}: found labels {found}")

    @staticmethod
    def read(p):
        mat = loadmat(p)
        channels = {k: v for k, v in mat.items() if k.lower().endswith("de_time")}
        if len(channels) > 1 and p.stem.lower().startswith("normal"):
            # normal_2 may also contain X098 from the preceding load.
            return channels[f"X{97 + int(p.parent.name[0]):03d}_DE_time"].reshape(-1)
        if len(channels) != 1:
            raise ValueError(f"Ambiguous DE channel in {p}")
        return next(iter(channels.values())).reshape(-1)
