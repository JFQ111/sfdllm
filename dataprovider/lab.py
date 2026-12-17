"""Split raw recordings before indexing windows. No statistics cross a split."""

import hashlib
import os
import tempfile
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from transforms.signal_transforms import apply_transform


def cached_signal(path, reader, cache_dir, channel):
    if not cache_dir:
        return reader(path)
    stat = path.stat()
    key = f"raw-v1:{channel}:{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    dest = Path(cache_dir) / ("raw_" + hashlib.sha256(key.encode()).hexdigest() + ".npy")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        signal = np.asarray(reader(path), dtype=np.float32)
        if signal.ndim not in (1, 2) or not np.isfinite(signal).all():
            raise ValueError(f"Invalid signal in {path}")
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            np.save(tmp, signal, allow_pickle=False)
        os.replace(tmp.name, dest)
    return np.load(dest, allow_pickle=False)


class LabWindows(Dataset):
    def __init__(self, args, flag="train", cache_dir=None, records=None):
        self.args, self.flag = args, flag
        self.configure(args)
        self.num_classes = len(self.class_names)
        self.records = [] if records is None else records
        if records is None:
            for path, label, rate, channel in self.files(args):
                signal = cached_signal(path, self.read, cache_dir, channel)
                self.records.append(
                    (path.relative_to(args.root_path).as_posix(), signal, label, rate)
                )
        self.spans, self.ends, labels = [], [], []
        train, val = args.train_ratio, args.val_ratio
        if min(train, val, 1 - train - val) <= 0 or min(args.window_size, args.stride) <= 0:
            raise ValueError("Invalid split or window")
        for name, signal, label, rate in self.records:
            n = signal.shape[-1]
            a, b = int(n * train), int(n * (train + val) + 1e-8)
            start, stop = {"train": (0, a), "val": (a, b), "test": (b, n)}[flag]
            count = 1 + (stop - start - args.window_size) // args.stride
            if count < 1:
                raise ValueError(f"{name}: {flag} segment too short for one window")
            self.spans.append((name, start, stop, rate))
            self.ends.append((self.ends[-1] if self.ends else 0) + count)
            labels.append(np.full(count, label, dtype=np.int64))
        if not labels:
            raise ValueError(f"No {self.domain} files. Check root and conditions.")
        self.labels = np.concatenate(labels)
        missing = set(range(self.num_classes)) - set(self.labels)
        if missing:
            raise ValueError(f"{self.domain} missing labels {missing}")

    def __len__(self):
        return len(self.labels)

    def get_class_names(self):
        return self.class_names

    def __getitem__(self, index):
        i = int(index)
        if not 0 <= i < len(self):
            raise IndexError(i)
        j = bisect_right(self.ends, i)
        name, signal, label, rate = self.records[j]
        start = self.spans[j][1] + (i - (self.ends[j - 1] if j else 0)) * self.args.stride
        x = np.array(
            signal[..., start : start + self.args.window_size], dtype=np.float32, copy=True
        )
        raw = x
        if self.args.normalize:
            x = (x - x.mean(axis=-1, keepdims=True)) / (
                x.std(axis=-1, ddof=1, keepdims=True) + 1e-5
            )
        if self.args.transform_type not in (None, "None"):
            x = np.stack([apply_transform(row, rate, self.args) for row in np.atleast_2d(x)])
        return {
            "data": torch.as_tensor(x, dtype=torch.float32),
            "raw": torch.as_tensor(raw),
            "label": torch.tensor(label),
            "sampling_rate": float(rate),
            "record_id": name,
            "start": start,
            "domain": self.domain,
        }
