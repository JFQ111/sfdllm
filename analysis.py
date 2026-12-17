"""Analyze trained checkpoints. No refitting of the diagnostic model."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dataprovider.sca_dataset import SCAWindowDataset, split_sca_records
from experiment import build_model, loaders, restore, seed_all, short_loader
from model.anchors import descriptions
from reconstruction_metrics import overlap_average, window_metrics


def load(directory):
    args = argparse.Namespace(**json.loads((directory / "config.json").read_text()))
    if args.method != "sfdllm":
        raise ValueError("Expected an SFDLLM checkpoint")
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.amp = args.amp and args.device == "cuda"
    seed_all(args.seed)
    model = build_model(args.method, args).to(args.device)
    ckpt = directory / "best_adapt.pt"
    if not ckpt.exists():
        ckpt = directory / "best_source.pt"
    restore(model, torch.load(ckpt, weights_only=True, map_location="cpu"))
    return model.eval(), args


def states(model, a, batch):
    with torch.autocast("cuda", enabled=a.amp, dtype=torch.bfloat16):
        return model.backbone.signal_states(batch["data"].to(a.device), batch["sampling_rate"], 3)


@torch.no_grad()
def probe(model, a):
    # Fit a new linear readout by streamed ridge regression on adaptation records.
    train, _, test = split_sca_records(a.sca_root, a.seed)

    def loader(records):
        data = DataLoader(SCAWindowDataset(records, max_cached_files=10), batch_size=a.batch_size)
        return short_loader(data, False) if a.smoke else data

    width = model.backbone.d_llm + 1
    gram = torch.zeros(width, width, device=a.device, dtype=torch.double)
    cross = gram.new_zeros(width, a.patch_len)
    n = 0
    for batch in loader(train):
        h, x = states(model, a, batch)
        design = F.pad(h.flatten(0, 1), (0, 1), value=1).double()
        y = x.unfold(1, a.patch_len, a.p_stride).flatten(0, 1).double()
        gram += design.T @ design
        cross += design.T @ y
        n += len(design)
    gram.diagonal()[:-1] += n * 1e-3
    weights = torch.linalg.solve(gram, cross).float()
    records = defaultdict(list)
    for batch in loader(test):
        h, x = states(model, a, batch)
        rec = (h @ weights[:-1] + weights[-1]).cpu().numpy()
        for key, original, patches, rate in zip(
            batch["record_id"], x.cpu().numpy(), rec, batch["sampling_rate"].tolist(), strict=True
        ):
            reconstructed = overlap_average(patches, a.p_stride, len(original))
            records[key].append(window_metrics(original, reconstructed, rate))
    means = {
        key: {metric: float(np.nanmean([w[metric] for w in windows])) for metric in windows[0]}
        for key, windows in records.items()
    }
    return {
        "records": means,
        "median": {
            k: float(np.nanmedian([r[k] for r in means.values()]))
            for k in next(iter(means.values()))
        },
    }


@torch.no_grad()
def profile(model, a):
    result = {"trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    for batch in (1, 32):
        x = torch.randn(batch, a.seq_len, device=a.device)

        def infer():
            with torch.autocast("cuda", enabled=a.amp, dtype=torch.bfloat16):
                model.predict(x, descriptions(a.target_classes, a.variant), 64000)

        infer()
        if a.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        n = 1 if a.smoke else 20
        start = time.perf_counter()
        for _ in range(n):
            infer()
        if a.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        result[batch] = {
            "ms_per_batch": 1000 * elapsed / n,
            "samples_per_second": n * batch / elapsed,
            "peak_MiB": torch.cuda.max_memory_allocated() / 2**20 if a.device == "cuda" else None,
        }
    return result


@torch.no_grad()
def embedding(model, a, directory):
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score

    data = loaders(a, "target" if a.transfer else "")[2].dataset
    idx = np.random.default_rng(a.seed).choice(len(data), min(len(data), 2000), replace=False)
    features, labels = [], []
    with torch.autocast("cuda", enabled=a.amp, dtype=torch.bfloat16):
        for batch in DataLoader(torch.utils.data.Subset(data, idx), batch_size=a.batch_size):
            x = batch.get("raw", batch["data"]).to(a.device)
            z, _, _ = model.backbone.encode_signal(x, batch["sampling_rate"], a.target_classes)
            features.append(z.float())
            labels.extend(batch["label"].tolist())
        anchors = model.backbone.get_text_embedding(descriptions(a.target_classes, a.variant))
    data = F.normalize(torch.cat([*features, anchors.float()])).cpu().numpy()
    xy = TSNE(random_state=a.seed, perplexity=min(30, len(data) - 1)).fit_transform(data)
    n = len(labels)
    fig, ax = plt.subplots()
    ax.scatter(*xy[:n].T, c=labels, s=8, cmap="tab10")
    ax.scatter(
        *xy[n:].T, c=range(a.target_classes), marker="*", edgecolors="k", s=160, cmap="tab10"
    )
    fig.savefig(directory / "tsne.png", dpi=220)
    plt.close(fig)
    return {
        "silhouette_original_space": float(silhouette_score(data[:n], labels))
        if 1 < len(set(labels)) < n
        else None
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("analysis", choices=("probe", "profile", "tsne"))
    cli = parser.parse_args()
    model, a = load(cli.run)
    if cli.analysis == "probe":
        if not a.transfer or a.target_dataset != ["PU"] or a.seed != 42:
            raise ValueError("Probe requires seed 42 PU transfer")
        report = probe(model, a)
    elif cli.analysis == "tsne":
        if a.variant != "full":
            raise ValueError("Plot the full model with expert anchors")
        report = embedding(model, a, cli.run)
    else:
        report = profile(model, a)
    (cli.run / (cli.analysis + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False))
