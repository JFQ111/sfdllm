"""Episodic comparison implementations for the common laboratory and SCA protocol."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from dataprovider.data_factory import labels_of
from model.prompt import NAMES


def spectrogram(x, n_fft, hop, size):
    window = torch.hann_window(n_fft, device=x.device)
    power = (
        torch.stft(x, n_fft, hop, window=window, center=False, return_complex=True).abs().log1p()
    )
    power = power - power.amin((1, 2), keepdim=True)
    power = power / power.amax((1, 2), keepdim=True).clamp_min(1e-8)
    return F.interpolate(power[:, None], (size, size), mode="bicubic", align_corners=False)


class SCMambaFew(nn.Module):
    """Time-frequency spatial scan, channel attention and a learned covariance metric."""

    def __init__(self, count):
        super().__init__()
        from mamba_ssm import Mamba

        self.count = count
        self.stem = nn.Sequential(nn.Conv2d(1, 64, 4, 4), nn.BatchNorm2d(64), nn.GELU())
        self.spatial = Mamba(d_model=64, d_state=16)
        self.channel = nn.Sequential(
            nn.Conv2d(64, 64, 7, padding=3, groups=64), nn.GELU(), nn.Conv2d(64, 64, 1)
        )
        self.gates = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(64, 64, 1), nn.Sigmoid())
        self.metric = nn.Sequential(
            nn.LeakyReLU(0.2), nn.Dropout(0.5), nn.Linear(256, 1, bias=False)
        )

    def embed(self, x):
        features = self.stem(spectrogram(x, 512, 512, 64))
        flat = features.flatten(2).transpose(1, 2)
        forward = self.spatial(flat)
        backward = self.spatial(flat.flip(1)).flip(1)
        channel = self.channel(features)
        return (forward + backward).transpose(1, 2) * 0.5 + (channel * self.gates(channel)).flatten(
            2
        )

    def compare(self, features, cov):
        q = F.normalize(features, dim=-1)
        relation = torch.einsum("bcl,kcd,bdl->bkl", q, cov, q)
        return self.metric(relation).squeeze(-1)

    def episode(self, sx, sy, qx):
        feat = self.embed(sx)
        cov = torch.stack(
            [torch.cov(feat[sy == k].transpose(0, 1).flatten(1)) for k in range(self.count)]
        )
        return self.compare(self.embed(qx), cov)

    @torch.no_grad()
    def support(self, loader, device, steps):
        # Sufficient statistics bound the memory cost even for full PU.
        counts = torch.zeros(self.count, device=device, dtype=torch.float64)
        sums = torch.zeros(self.count, 64, device=device, dtype=torch.float64)
        gram = torch.zeros(self.count, 64, 64, device=device, dtype=torch.float64)
        for batch in loader:
            z = self.embed(batch["data"].to(device)).double()
            labels = batch["label"].to(device)
            for k in range(self.count):
                v = z[labels == k].transpose(0, 1).flatten(1)
                counts[k] += v.shape[1]
                sums[k] += v.sum(1)
                gram[k] += v @ v.T
        if (counts < 2).any():
            raise ValueError("Missing support class")
        n = counts[:, None, None]
        self.cov = ((gram - sums[:, :, None] * sums[:, None, :] / n) / (n - 1)).float()

    def scores(self, x):
        return self.compare(self.embed(x), self.cov)


class LowRankUpdate(nn.Module):
    def __init__(self, weight, rank=16):
        super().__init__()
        self.down = nn.Parameter(torch.randn(rank, weight.size(1)) * 0.01)
        self.up = nn.Parameter(torch.zeros(weight.size(0), rank))

    def forward(self, weight):
        return weight + self.up @ self.down


class FSAMLM(nn.Module):
    """CLIP ViT-B/16 episodic LoRA adaptation with trainable target cache keys."""

    def __init__(self, count, path):
        super().__init__()
        import clip

        if not Path(path).is_file():
            raise FileNotFoundError(path)
        self.clip = clip.load(str(path), device="cpu", jit=False)[0].float()
        self.clip.requires_grad_(False)
        for layer in list(self.clip.modules()):
            if isinstance(layer, nn.MultiheadAttention):
                parametrize.register_parametrization(
                    layer, "in_proj_weight", LowRankUpdate(layer.in_proj_weight)
                )
        for name, p in self.clip.named_parameters():
            if name.endswith("bias"):
                p.requires_grad = True
        self.count = count
        self.register_buffer(
            "tokens", clip.tokenize([f"a machine with {name.lower()}" for name in NAMES[:count]])
        )
        self.register_buffer(
            "mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
        )

    def embed(self, x):
        image = (spectrogram(x, 256, 64, 224) - self.mean) / self.std
        return F.normalize(self.clip.encode_image(image), dim=-1)

    def text(self):
        return F.normalize(self.clip.encode_text(self.tokens), dim=-1).T

    def episode(self, sx, sy, qx):
        with torch.no_grad():
            q = self.embed(qx)
        kernel = (3 * q @ self.embed(sx).T - 1).exp()
        return 100 * q @ self.text() + 3 * kernel @ F.one_hot(sy, self.count).float()

    def support(self, loader, device, steps):
        with torch.no_grad():
            self.weights = self.text()
            feats, labels = [], []
            for batch in loader:
                feats.append(self.embed(batch["data"].to(device)))
                labels.append(batch["label"].to(device))
            x, y = torch.cat(feats), torch.cat(labels)
            self.values = F.one_hot(y, self.count).float()
        keys = nn.Parameter(x.clone())
        opt = torch.optim.AdamW([keys], lr=0.001, eps=1e-4)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for q, label in zip(x.split(128), y.split(128), strict=True):
                logits = 100 * q @ self.weights + 10 * (q @ keys.T - 1).exp() @ self.values
                (F.cross_entropy(logits, label, reduction="sum") / len(y)).backward()
            opt.step()
        self.keys = keys.detach()

    def scores(self, x):
        q = self.embed(x)
        return 100 * q @ self.weights + 10 * (q @ self.keys.T - 1).exp() @ self.values


def build(method, a):
    return (
        SCMambaFew(a.target_classes)
        if method == "sc_mambafew"
        else FSAMLM(a.target_classes, a.clip_path)
    )


def episodes(loader, count, smoke):
    labels = labels_of(loader.dataset)
    groups = [np.flatnonzero(labels == k) for k in range(count)]

    def sample(rng, device):
        support, queries = (1, 1) if smoke else (5, 8)
        chosen = np.stack([rng.choice(g, support + queries, replace=False) for g in groups])

        def pack(indices):
            return torch.stack([loader.dataset[int(i)]["data"] for i in indices.ravel()]).to(
                device
            ), torch.arange(count, device=device).repeat_interleave(indices.shape[1])

        return (*pack(chosen[:, :support]), *pack(chosen[:, support:]))

    return sample


def run_episodes(model, source, target, a, out, evaluate):
    from experiment import restore, snapshot

    if target is None:
        raise ValueError("Episodic comparison requires transfer")
    count = a.target_classes
    train, val = [episodes(loader, count, a.smoke) for loader in source[:2]]
    best = -1
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    history = []
    for epoch in range(1 if a.smoke else 50):
        model.train()
        rng = np.random.default_rng([a.seed, epoch, 0])
        for _ in range(1 if a.smoke else 64):
            sx, sy, qx, qy = train(rng, a.device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model.episode(sx, sy, qx), qy)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite episode loss")
            loss.backward()
            opt.step()
        model.eval()
        rng = np.random.default_rng([a.seed, 1])
        with torch.no_grad():
            acc = []
            for _ in range(1 if a.smoke else 8):
                sx, sy, qx, qy = val(rng, a.device)
                acc.append((model.episode(sx, sy, qx).argmax(1) == qy).float().mean().item())
        score = float(np.mean(acc))
        history.append({"epoch": epoch + 1, "val_accuracy": score})
        if score > best:
            best = score
            torch.save(snapshot(model), out / "best_source.pt")
    (out / "source_history.json").write_text(json.dumps(history, indent=2))
    restore(model, torch.load(out / "best_source.pt", map_location="cpu", weights_only=True))
    # A fixed 5-shot source episode supplies the source-only classifier.
    sx, sy, _, _ = train(np.random.default_rng(a.seed), a.device)
    model.support([{"data": sx, "label": sy}], a.device, 0)
    before = evaluate(model, target[2], a, count, out / "target_before.csv", a.field)
    if a.target_finetune_ratio:
        model.support(target[0], a.device, 1 if a.smoke else 25)
    after = evaluate(model, target[2], a, count, out / "target_after.csv", a.field)
    return {"target_before": before, "target_after": after, "best_source_val": best}
