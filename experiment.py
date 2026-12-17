"""Shared selection, checkpoints and evaluation for all experiment entry points."""

import copy
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset

from dataprovider import create_dataloaders
from dataprovider.data_factory import labels_of
from dataprovider.sca_dataset import SCAWindowDataset
from metrics import aggregate, evaluate_scores
from model import DANNModel, DataBasedLLM, FeatureBasedLLM, FEDformer, SemanticFaultAligner
from model.anchors import APPENDIX_CLASSES, descriptions
from options import domain_args


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def short_loader(loader, train):
    ds = loader.dataset
    y = labels_of(ds)
    if isinstance(ds, ConcatDataset):
        # Exercise every source domain, including both sample rates in mixed batches.
        selected = []
        for domain in ds.datasets:
            labels = labels_of(domain)
            selected.append(
                Subset(
                    domain,
                    np.concatenate([np.flatnonzero(labels == k)[:2] for k in np.unique(labels)]),
                )
            )
        chosen = ConcatDataset(selected)
    elif isinstance(ds, SCAWindowDataset):
        records = [
            min((r for r in ds.records if r.label_id == c), key=lambda r: r.signal_length)
            for c in np.unique(y)
        ]
        chosen = SCAWindowDataset(records, max_cached_files=4)
    else:
        chosen = Subset(ds, np.concatenate([np.flatnonzero(y == k)[:2] for k in np.unique(y)]))
    return DataLoader(chosen, batch_size=loader.batch_size, shuffle=train)


def loaders(a, prefix):
    result = create_dataloaders(domain_args(a, prefix))
    if a.smoke:
        result = tuple(short_loader(loader, i == 0) for i, loader in enumerate(result))
    return result


def manifest(dataset):
    if isinstance(dataset, Subset):
        return {"indices": dataset.indices.tolist(), "parent": manifest(dataset.dataset)}
    if isinstance(dataset, ConcatDataset):
        return [manifest(d) for d in dataset.datasets]
    if isinstance(dataset, SCAWindowDataset):
        return [r.record_id for r in dataset.records]
    return dataset.spans


def build_model(method, a):
    if method == "dann":
        return DANNModel(a.num_classes)
    if method in ("sc_mambafew", "fsamlm"):
        from model.baselines.episodic import build

        return build(method, a)
    return {
        "sfdllm": SemanticFaultAligner,
        "data": DataBasedLLM,
        "feature": FeatureBasedLLM,
        "fedformer": FEDformer,
    }[method](a)


def forward(model, batch, a, classes, train=False):
    x = (batch.get("raw", batch["data"]) if a.method == "sfdllm" else batch["data"]).to(a.device)
    y = batch["label"].to(a.device)
    rates = batch["sampling_rate"]
    with torch.autocast("cuda", enabled=a.amp, dtype=torch.bfloat16):
        if a.method == "sfdllm":
            text = descriptions(classes, a.variant)
            loss, scores, _ = model(x, text, y, rates)
            return loss, scores
        if a.method == "feature":
            model.set_class_names(APPENDIX_CLASSES[:classes])
            if train:
                return model(x, y, rates), None
            pred = model.generate_diagnosis(x, rates)
            # Unparseable generations abstain. An all-abstention record is an error.
            return None, (pred[:, None] == torch.arange(classes, device=x.device)).float()
        if a.method == "dann":
            scores = model(x)[0]
        elif a.method in ("sc_mambafew", "fsamlm"):
            scores = model.scores(x)
        else:
            scores = model(x)
        scores = scores[:, :classes]
        return F.cross_entropy(scores, y), scores


@torch.no_grad()
def evaluate(model, loader, a, classes, path=None, field=False):
    model.eval()
    labels, scores, ids = [], [], []
    for batch in loader:
        _, logits = forward(model, batch, a, classes)
        scores.extend(logits.float().cpu().numpy())
        labels.extend(batch["label"].tolist())
        ids.extend(
            batch["record_id"]
            if field
            else [f"{r}@{i}" for r, i in zip(batch["record_id"], batch["start"].tolist())]
        )
    y, values, keys = aggregate(labels, scores, ids, field)
    tau = a.temperature if a.method == "sfdllm" and a.variant != "no_semantic" else None
    return evaluate_scores(y, values, keys, path, tau, votes=a.method == "feature")


def snapshot(model):
    trainable = {k for k, p in model.named_parameters() if p.requires_grad}
    buffers = {k for k, _ in model.named_buffers()}
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k in trainable or k in buffers
    }


def restore(model, state):
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    if not expected.issubset(state):
        raise ValueError("Checkpoint missing trainable tensors")
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise ValueError(result.unexpected_keys)


def joint_loss(model, source, target, a, alpha):
    # SS-DANN trains with labeled source and a limited labeled target sample.
    xs, xt = source["data"].to(a.device), target["data"].to(a.device)
    logits, domains = model(torch.cat((xs, xt)), alpha)
    ys, yt = source["label"].to(a.device), target["label"].to(a.device)
    n = len(xs)
    return (
        F.cross_entropy(logits[:n], ys)
        + F.cross_entropy(logits[n:, : a.target_classes], yt)
        + F.cross_entropy(domains[:n], torch.zeros_like(ys))
        + F.cross_entropy(domains[n:], torch.ones_like(yt))
    ) / 2


def fit(model, train, val, a, stage, classes, epochs, lr, out, joint=None):
    if epochs < 1 or len(train) == 0:
        raise ValueError("Training needs at least one batch and epoch")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    best = -1
    ckpt = out / f"best_{stage}.pt"
    history = []
    field = a.field and stage != "source"
    for epoch in range(epochs):
        model.train()
        losses = []
        optimizer.zero_grad(set_to_none=True)
        if joint:
            target_iter = iter(joint)
        for step, batch in enumerate(train):
            if joint:
                target = next(target_iter, None)
                if target is None:
                    target_iter = iter(joint)
                    target = next(target_iter)
                progress = (epoch + step / len(train)) / epochs
                loss = joint_loss(model, batch, target, a, 2 / (1 + np.exp(-10 * progress)) - 1)
            else:
                # The DANN dense heads contain BatchNorm1d; keep a singleton tail.
                singleton = a.method == "dann" and len(batch["label"]) == 1
                if singleton:
                    for module in model.modules():
                        if isinstance(module, torch.nn.BatchNorm1d):
                            module.eval()
                loss, _ = forward(model, batch, a, classes, True)
                if singleton:
                    model.train()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at {stage} {epoch} {step}")
            losses.append(loss.detach().item())
            n = a.accumulation_steps
            group = min(n, len(train) - (step // n) * n)
            (loss / group).backward()
            if (step + 1) % n == 0 or step + 1 == len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        metrics = evaluate(model, val, a, classes, field=field)
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val": metrics})
        if metrics["accuracy"] > best:
            best = metrics["accuracy"]
            torch.save(snapshot(model), ckpt)
        (out / f"{stage}_history.json").write_text(json.dumps(history, indent=2))
        print(
            stage,
            epoch + 1,
            history[-1]["train_loss"],
            metrics["accuracy"],
            metrics["macro_f1"],
            flush=True,
        )
    restore(model, torch.load(ckpt, map_location="cpu", weights_only=True))
    return best


def run_method(a, source, target, out):
    seed_all(a.seed)
    a.num_classes = int(max(labels_of(source[0].dataset))) + 1
    a.target_classes = int(max(labels_of(target[0].dataset))) + 1 if target else a.num_classes
    if a.target_classes > a.num_classes:
        raise ValueError("Target outside source label set")
    a.class_names = list(APPENDIX_CLASSES[: a.num_classes])
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    for name, group in (("source", source), ("target", target)):
        if group:
            splits = {k: manifest(d.dataset) for k, d in zip(("train", "val", "test"), group)}
            (out / f"{name}_split.json").write_text(json.dumps(splits))
    start = time.monotonic()
    model = build_model(a.method, a).to(a.device)
    summary = {"trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    if a.method in ("sc_mambafew", "fsamlm"):
        from model.baselines.episodic import run_episodes

        summary.update(run_episodes(model, source, target, a, out, evaluate))
    else:
        summary["best_source_val"] = fit(
            model, *source[:2], a, "source", a.num_classes, a.source_epochs, a.source_lr, out
        )
        summary["source_seconds"] = time.monotonic() - start
        summary["source_test"] = evaluate(
            model, source[2], a, a.num_classes, out / "source_test.csv"
        )
        if target:
            summary["target_before"] = evaluate(
                model, target[2], a, a.target_classes, out / "target_before.csv", a.field
            )
            if a.target_finetune_ratio > 0:
                start = time.monotonic()
                joint = a.method == "dann"
                summary["best_target_val"] = fit(
                    model,
                    source[0] if joint else target[0],
                    target[1],
                    a,
                    "adapt",
                    a.target_classes,
                    a.finetune_epochs,
                    a.finetune_lr,
                    out,
                    target[0] if joint else None,
                )
                summary["adapt_seconds"] = time.monotonic() - start
            summary["target_after"] = evaluate(
                model, target[2], a, a.target_classes, out / "target_after.csv", a.field
            )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(out, summary.get("target_after", summary.get("source_test")), flush=True)


def run(a):
    a.device = "cuda" if torch.cuda.is_available() else "cpu"
    a.amp = a.use_amp and a.device == "cuda" and torch.cuda.is_bf16_supported()
    source = loaders(a, "source" if a.transfer else "")
    target = loaders(a, "target") if a.transfer else None
    for method in a.models:
        a.method = method
        stamp = time.strftime("%Y%m%d_%H%M%S") + "_" + str(time.time_ns() % 1000000)
        out = Path(a.save_root) / f"{'smoke_' if a.smoke else ''}{method}_{a.seed}_{stamp}"
        run_method(copy.copy(a), source, target, out)
        gc.collect()
        torch.cuda.empty_cache()
