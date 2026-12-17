"""Single sampling path for every method, including the episodic baselines."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler

from .cwru_dataset import CWRUBearingDataset
from .jnu_dataset import JNUBearingDataset
from .mfpt_dataset import MFPTBearingDataset
from .pu_dataset import PUBearingDataset
from .sca_dataset import SCAWindowDataset, split_sca_records

DATASET_CLASSES = {
    "CWRU": CWRUBearingDataset,
    "JNU": JNUBearingDataset,
    "MFPT": MFPTBearingDataset,
    "PU": PUBearingDataset,
}


def budget_indices(labels, ratio, seed):
    """Draw a fixed-size, class-stratified subset of the target training pool."""
    labels = np.asarray(labels)
    if not 0 < ratio <= 1 or not len(labels):
        raise ValueError("Invalid label budget")
    classes, counts = np.unique(labels, return_counts=True)
    total = max(len(classes), int(len(labels) * ratio))
    quota = counts * (total / len(labels))
    allocation = np.maximum(1, np.floor(quota).astype(int))
    while allocation.sum() != total:
        residual = quota - allocation
        if allocation.sum() < total:
            allocation[np.where(allocation < counts, residual, -np.inf).argmax()] += 1
        else:
            allocation[np.where(allocation > 1, residual, np.inf).argmin()] -= 1
    rng = np.random.default_rng(seed)
    return np.sort(
        np.concatenate(
            [
                rng.choice(np.flatnonzero(labels == label), count, replace=False)
                for label, count in zip(classes, allocation, strict=True)
            ]
        )
    )


def labels_of(dataset):
    if isinstance(dataset, Subset):
        return labels_of(dataset.dataset)[dataset.indices]
    if isinstance(dataset, ConcatDataset):
        return np.concatenate([labels_of(d) for d in dataset.datasets])
    return dataset.labels


def subset(dataset, ratio, seed):
    if ratio == 1:
        return dataset
    return Subset(dataset, budget_indices(labels_of(dataset), ratio, seed))


def create_dataloaders(args, cache_dir="./datasets/cache"):
    names = [args.dataset] if isinstance(args.dataset, str) else args.dataset
    ratio = getattr(args, "label_ratio", 1)
    seed = getattr(args, "seed", 42)
    if names == ["SCA"]:
        if ratio != 0.1:
            raise ValueError("SCA uses 120 of 1200 development records")
        datasets = [
            SCAWindowDataset(r, max_cached_files=10) for r in split_sca_records(args.sca_root, seed)
        ]
    else:
        splits = [[], [], []]
        for name in names:
            cls = DATASET_CLASSES[name]
            train = cls(args, cache_dir=cache_dir)
            for i, ds in enumerate(
                [
                    train,
                    cls(args, "val", records=train.records),
                    cls(args, "test", records=train.records),
                ]
            ):
                if getattr(args, "shared_classes", None) == 3 and ds.num_classes == 4:
                    ds = Subset(ds, np.flatnonzero(ds.labels < 3))
                if i == 0 and name == "PU":
                    ds = subset(ds, getattr(args, "pu_reduction_ratio", 1), 42)
                splits[i].append(ds)
        datasets = [ConcatDataset(parts) if len(parts) > 1 else parts[0] for parts in splits]
        datasets[0] = subset(datasets[0], ratio, seed)
    sampler = None
    if getattr(args, "dataset_weights", None) not in (None, "None"):
        weights = dict(item.split(":") for item in args.dataset_weights.split(","))
        if not isinstance(datasets[0], ConcatDataset):
            raise ValueError("Dataset weights require a pooled source")
        sample_weights = np.concatenate(
            [
                np.full(len(d), float(weights.get(n, 1)))
                for n, d in zip(names, datasets[0].datasets, strict=True)
            ]
        )
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    return tuple(
        DataLoader(
            d,
            batch_size=args.batch_size,
            shuffle=i == 0 and sampler is None and getattr(args, "shuffle", True),
            sampler=sampler if i == 0 else None,
            num_workers=getattr(args, "num_workers", 0),
            pin_memory=getattr(args, "pin_memory", True) and torch.cuda.is_available(),
            drop_last=i == 0 and getattr(args, "drop_last", False),
        )
        for i, d in enumerate(datasets)
    )


def clear_cache(cache_dir="./datasets/cache"):
    for pattern in ("raw_*.npy", "datasets_*.pkl"):
        for f in Path(cache_dir).glob(pattern):
            f.unlink()
