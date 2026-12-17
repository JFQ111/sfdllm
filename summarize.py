"""Summarize complete runs. Reject smoke, duplicate seeds and incomplete paired grids."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind


def stats(values):
    return dict(mean=float(np.mean(values)), sample_sd=float(np.std(values, ddof=1)))


def collect(root):
    rows = defaultdict(dict)
    for path in sorted(Path(root).glob("*/*/summary.json")):
        cfg = json.loads((path.parent / "config.json").read_text())
        if cfg["smoke"]:
            continue
        key = (path.parent.parent.name, cfg["method"])
        seed = cfg["seed"]
        if seed in rows[key]:
            raise ValueError(f"Duplicate run {key} {seed}")
        summary = json.loads(path.read_text())
        rows[key][seed] = summary["target_after" if cfg["transfer"] else "source_test"]
    if not rows:
        raise ValueError("No full runs")
    for k, runs in rows.items():
        if set(runs) != {42, 43, 44}:
            raise ValueError(f"Incomplete seeds: {k}")
    return rows


def summarize(rows, welch=False):
    output = {}
    for metric in ("accuracy", "macro_f1"):
        scores = {
            k: np.array([runs[s][metric] * 100 for s in (42, 43, 44)]) for k, runs in rows.items()
        }
        report = {"tasks": {f"{task}/{method}": stats(v) for (task, method), v in scores.items()}}
        if welch:
            tasks = sorted({task for task, _ in rows})
            methods = sorted({method for _, method in rows})
            if "sfdllm" not in methods or len(methods) < 2:
                raise ValueError("Welch comparison requires SFDLLM and at least one baseline")
            missing = [(t, m) for t in tasks for m in methods if (t, m) not in scores]
            if missing:
                raise ValueError(f"Missing tasks for paired grid: {missing}")
            runs = {
                method: np.mean([scores[t, method] for t in tasks], axis=0) for method in methods
            }
            best = max((m for m in methods if m != "sfdllm"), key=lambda m: runs[m].mean())
            test = ttest_ind(runs["sfdllm"], runs[best], equal_var=False, alternative="two-sided")
            report.update(
                averages={m: stats(v) for m, v in runs.items()},
                baseline=best,
                p=float(test.pvalue) if np.isfinite(test.pvalue) else None,
            )
        output[metric] = report
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("suite_directory")
    p.add_argument("--welch", action="store_true")
    a = p.parse_args()
    print(json.dumps(summarize(collect(a.suite_directory), a.welch), indent=2, allow_nan=False))
