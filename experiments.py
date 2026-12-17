"""Explicit task lists from Tables 6–12 and Figures 10–14."""

import argparse
import os
import shlex
from pathlib import Path

from options import LAB, VARIANTS, parse_args

SUITES = (
    "intra",
    "cwru",
    "jnu",
    "cross",
    "full",
    "field",
    "backbones",
    "ablations",
    "sensitivity",
    "ratios",
)


def cross(target):
    return [
        "--transfer_type",
        "cross_dataset",
        "--source_dataset",
        *(d for d in LAB if d != target),
        "--target_dataset",
        target,
    ]


def tasks(suite):
    if suite == "intra":
        for name in LAB:
            yield name, ["--dataset", name]
    if suite == "cwru":
        for loads, target in (
            ("0", "1"),
            ("0", "2"),
            ("0", "3"),
            ("3", "0"),
            ("3", "1"),
            ("3", "2"),
            ("123", "0"),
            ("03", "1"),
            ("012", "3"),
        ):
            yield (
                f"{loads}_to_{target}",
                [
                    "--source_workloads",
                    *(k + "hp" for k in loads),
                    "--target_workloads",
                    target + "hp",
                ],
            )
    if suite == "jnu":
        for target in ["1000", "600", "800"]:
            yield (
                target,
                [
                    "--source_dataset",
                    "JNU",
                    "--target_dataset",
                    "JNU",
                    "--source_jnu_workloads",
                    *(s for s in ["600", "800", "1000"] if s != target),
                    "--target_jnu_workloads",
                    target,
                ],
            )
    if suite in ("cross", "full"):
        for target in LAB:
            yield (
                target,
                cross(target) + ["--target_finetune_ratio", "1" if suite == "full" else ".1"],
            )
    if suite == "field":
        yield "SCA", ["--target_dataset", "SCA"]
    if suite == "backbones":
        for name in ["gpt2", "bert-base-uncased", "qwen2.5_0.5b", "qwen2.5_1.5b", "qwen2.5_7b"]:
            root = Path(os.getenv("SFDLLM_WEIGHTS", "../weights_of_models"))
            yield name, cross("PU") + ["--model_path", str(root / name), "--model_name", name]
    if suite == "ablations":
        for variant in VARIANTS:
            yield variant, cross("PU") + ["--variant", variant]
        yield "no_reconstruction", cross("PU") + ["--lambda_rec", "0"]
    if suite == "sensitivity":
        yield "reference", cross("PU")
        for name, values in (
            ("lambda_rec", [0, 0.3, 0.5, 1.0]),
            ("temperature", [0.03, 0.05, 0.10, 0.20]),
        ):
            for value in values:
                yield f"{name}_{value}", cross("PU") + ["--" + name, str(value)]
        for p in (8, 32, 64):
            yield f"patch_{p}", cross("PU") + ["--patch_len", str(p), "--p_stride", str(p // 2)]
    if suite == "ratios":
        for percent in (1, 2, 3, 5, 7, 10, 15, 20, 50, 100):
            yield f"{percent}pct", cross("PU") + ["--target_finetune_ratio", str(percent / 100)]


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--task")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", default="results")
    args, extra = parser.parse_known_args()
    if not args.seeds:
        args.seeds = [42] if "--smoke" in extra else [42, 43, 44]
    matrix = dict(tasks(args.suite))
    if args.task:
        matrix = {args.task: matrix[args.task]}
    for name, cmd in matrix.items():
        for seed in args.seeds:
            root = Path(args.output) / args.suite / name
            flags = cmd + ["--seed", str(seed), "--use_amp", "--save_root", str(root), *extra]
            transfer = args.suite != "intra"
            a = parse_args(flags, transfer=transfer)
            if args.dry_run:
                print(shlex.join(["python", "transfer.py" if transfer else "train.py", *flags]))
            else:
                from experiment import run

                run(a)


if __name__ == "__main__":
    main()
