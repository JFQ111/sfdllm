import argparse
import os
from copy import copy

from dataprovider.pu_dataset import PU_CONDITIONS

LAB = ("CWRU", "JNU", "MFPT", "PU")
LOADS = ("0hp", "1hp", "2hp", "3hp")
SPEEDS = ("600", "800", "1000")
VARIANTS = (
    "full",
    "no_prompt",
    "no_lora",
    "no_semantic",
    "random_backbone",
    "random_embeddings",
    "lightweight",
    "paraphrase",
    "long_description",
    "class_names",
    "learnable",
    "swapped_mechanisms",
    "simple",
)
BASELINES = ("data", "feature", "fedformer", "dann", "sc_mambafew", "fsamlm")


def boolean(v):
    if v.lower() not in ("true", "false", "1", "0"):
        raise argparse.ArgumentTypeError("Expected true or false")
    return v.lower() in ("true", "1")


def parse_args(argv=None, *, transfer=True, methods=("sfdllm",)):
    p = argparse.ArgumentParser(description="SFDLLM bearing diagnosis")

    def add(name, default, **kwargs):
        p.add_argument(
            "--" + name,
            type=boolean if isinstance(default, bool) else type(default),
            default=default,
            **kwargs,
        )

    p.add_argument("--models", nargs="+", default=list(methods), choices=("sfdllm", *BASELINES))
    add("variant", "full", choices=VARIANTS)
    add("root_path", os.getenv("SFDLLM_DATA", "./datasets"))
    add("sca_root", os.getenv("SFDLLM_SCA", ""))
    add("model_path", os.getenv("SFDLLM_MODEL", "../weights_of_models/qwen2.5_0.5b"))
    add("model_name", "qwen_0.5b")
    add("clip_path", os.getenv("SFDLLM_CLIP", "ViT-B-16.pt"))
    add("save_root", "results")
    add("seed", 42)
    add("window_size", 1024)
    add("seq_len", 1024)
    add("stride", 512)
    add("train_ratio", 0.7)
    add("val_ratio", 0.1)
    add("normalize", True)
    add("transform_type", "None", choices=["None"])
    add("batch_size", 4)
    add("num_workers", 0)
    add("pin_memory", True)
    add("shuffle", True)
    add("drop_last", False)
    add("patch_len", 16)
    add("p_stride", 8)
    add("n_heads", 4)
    add("d_model", 128, help="FEDformer width. SFDLLM uses the backbone width.")
    p.add_argument("--d_keys", type=int)
    add("num_mapping", 1000)
    add("dropout", 0.1)
    add("redimension", 64)
    add("llm_layers", 6)
    add("lambda_rec", 0.1)
    add("temperature", 0.07)
    add("learning_rate", 1e-4)
    add("sampling_rate", 50000, help="Fallback only for model calls outside data loaders")
    add("d_ff", 512)
    add("modes", 32)
    add("moving_avg", 25)
    add("input_dim", 1)
    p.add_argument("--use_custom_pos", action="store_true")
    p.add_argument("--use_amp", action="store_true")
    p.add_argument(
        "--smoke", action="store_true", help="One short epoch per stage on stratified subsets"
    )
    p.add_argument("--accumulation_steps", type=int)
    p.add_argument("--dataset_weights")
    if transfer:
        add(
            "transfer_type",
            "cross_condition",
            choices=("cross_condition", "cross_dataset", "field"),
        )
        add("source_epochs", 30)
        p.add_argument("--finetune_epochs", type=int)
        p.add_argument("--source_lr", type=float)
        p.add_argument("--finetune_lr", type=float)
        add("finetune_lr_factor", 1.0)
        add("target_finetune_ratio", 0.1)
        for side in ("source", "target"):
            p.add_argument(f"--{side}_dataset_weights")
            add(f"{side}_reduction_ratio", 1.0)
            add(f"{side}_pu_reduction_ratio", 1.0)
    else:
        add("epochs", 30)
        add("reduction_ratio", 1.0)
    for prefix in ("source_", "target_") if transfer else ("",):
        p.add_argument(
            "--" + prefix + "dataset",
            nargs="+",
            default=["CWRU"] if transfer else ["MFPT"],
            choices=(*LAB, "SCA") if prefix == "target_" else LAB,
        )
        p.add_argument("--" + prefix + "workloads", nargs="+", choices=LOADS)
        p.add_argument(
            "--" + prefix + "jnu_workloads", nargs="+", default=list(SPEEDS), choices=SPEEDS
        )
        p.add_argument(
            "--" + prefix + "pu_workloads",
            nargs="+",
            default=list(PU_CONDITIONS),
            choices=PU_CONDITIONS,
        )
        for key, default in (
            ("data_source", "12k_DE"),
            ("task_type", "4class"),
            ("pu_task_type", "3class_artificial"),
            ("pu_signal_type", "vibration"),
        ):
            add(prefix + key, default, choices=[default])
    a = p.parse_args(argv)
    a.transfer = transfer
    a.field = transfer and "SCA" in a.target_dataset
    a.seq_len = a.window_size
    a.sca_root = a.sca_root or os.path.join(a.root_path, "SCA")
    if not 0 < a.p_stride <= a.patch_len <= a.seq_len or a.batch_size < 1:
        p.error("Invalid patch or batch size")
    if a.accumulation_steps is None:
        a.accumulation_steps = max(1, 64 // a.batch_size)
    if a.accumulation_steps < 1:
        p.error("Invalid accumulation_steps")
    if not transfer:
        a.workloads = a.workloads or list(LOADS)
        a.source_epochs = a.epochs
        a.source_lr = a.learning_rate
    else:
        if len(a.target_dataset) != 1:
            p.error("Choose one target dataset")
        if a.field:
            a.transfer_type = "field"
            a.source_dataset = list(LAB)
            a.source_pu_reduction_ratio = 0.1
            if a.target_finetune_ratio != 0.1 or a.window_size != 1024:
                p.error("SCA requires 10% and 1024 samples")
        elif a.transfer_type == "field":
            p.error("Use --target_dataset SCA")
        if a.transfer_type == "cross_dataset" and a.target_dataset[0] in a.source_dataset:
            p.error("Target appears in sources")
        across = a.transfer_type != "cross_condition"
        a.source_workloads = a.source_workloads or list(LOADS if across else LOADS[:3])
        a.target_workloads = a.target_workloads or list(LOADS if across else LOADS[3:])
        for ds, key in (("CWRU", "workloads"), ("JNU", "jnu_workloads"), ("PU", "pu_workloads")):
            if (
                ds in a.source_dataset
                and ds in a.target_dataset
                and set(getattr(a, "source_" + key)) & set(getattr(a, "target_" + key))
            ):
                p.error(f"Overlapping {ds} source and target conditions")
        a.source_lr = a.source_lr or a.learning_rate
        a.finetune_epochs = (
            a.finetune_epochs if a.finetune_epochs is not None else (30 if a.field else 10)
        )
        a.finetune_lr = a.finetune_lr or (
            1e-5 if a.field else a.learning_rate * a.finetune_lr_factor
        )
        if not 0 <= a.target_finetune_ratio <= 1:
            p.error("Label ratio must be in [0,1]")
    if a.smoke:
        a.source_epochs = a.finetune_epochs = a.accumulation_steps = 1
    return a


def domain_args(args, prefix):
    a = copy(args)
    if not prefix:
        a.label_ratio = a.reduction_ratio
        return a
    for key, value in vars(args).items():
        if key.startswith(prefix + "_"):
            setattr(a, key[len(prefix) + 1 :], value)
    a.dataset_weights = a.dataset_weights or (args.dataset_weights if prefix == "source" else None)
    a.label_ratio = a.reduction_ratio
    if prefix == "target":
        a.label_ratio *= a.finetune_ratio or 1
    if args.field and prefix == "source":
        a.shared_classes = 3
    return a
