"""Compute prompt statistics from vibration windows shaped [batch, samples]."""

import torch

FIELDS = (
    "mean",
    "standard deviation",
    "root mean square",
    "absolute mean",
    "square root amplitude",
    "skewness",
    "kurtosis",
    "impulse factor",
    "spectral amplitude mean",
    "spectral amplitude variance",
    "gravity frequency (Hz)",
    "frequency standard deviation (Hz)",
)
NAMES = ("Normal", "Inner Race Fault", "Outer Race Fault", "Rolling Element Fault")


def statistics(x, rates):
    x = x.detach().double()
    rates = torch.as_tensor(rates, dtype=x.dtype, device=x.device).reshape(-1, 1)
    if rates.shape[0] not in (1, len(x)) or not torch.all(rates > 0):
        raise ValueError("Provide the native sampling rate per window")
    mean = x.mean(1)
    std = x.std(1, correction=1)
    z = (x - mean[:, None]) / std[:, None].clamp_min(1e-12)
    absolute = x.abs().mean(1)
    amp = torch.fft.rfft(x).abs()
    freq = torch.fft.rfftfreq(x.size(1), device=x.device, dtype=x.dtype) * rates
    weights = amp / amp.sum(1, keepdim=True).clamp_min(1e-12)
    center = (weights * freq).sum(1)
    spread = (weights * (freq - center[:, None]).square()).sum(1).sqrt()
    return torch.stack(
        (
            mean,
            std,
            x.square().mean(1).sqrt(),
            absolute,
            x.abs().sqrt().mean(1).square(),
            z.pow(3).mean(1),
            z.pow(4).mean(1),
            x.abs().amax(1) / absolute.clamp_min(1e-12),
            amp.mean(1),
            amp.var(1, correction=1),
            center,
            spread,
        ),
        dim=1,
    )


def prompts(x, rates, classes):
    prefix = (
        "<|start_prompt|>\n###\n[System Role]: You are an expert in industrial prognostic health "
        "management (PHM). Your specific task is to diagnose rotating machinery faults based on "
        "vibration signal characteristics.\n###\n[Instruction]: Please analyze the provided signal "
        "patch embeddings combined with the following statistical features. Identify the health "
        f"state from: <{', '.join(NAMES[:classes])}>.\n###\n[Statistical Context Input]: "
        "The analyzed vibration signal exhibits specific statistical characteristics indicative "
        "of its health state. "
    )
    result = []
    for row in statistics(x, rates).cpu().tolist():
        fields = [f"{name} {value:.6g}" for name, value in zip(FIELDS, row, strict=True)]
        result.append(
            prefix
            + "In the time domain, "
            + ", ".join(fields[:8])
            + ". Furthermore, frequency-domain analysis reveals "
            + ", ".join(fields[8:])
            + ".\n<|end_prompt|>"
        )
    return result
