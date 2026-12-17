# Semantic-Anchored Signal Reprogramming with Large Language Models for Limited-Label Cross-Domain Fault Diagnosis

SFDLLM matches vibration windows to expert descriptions in a shared language-model space. The training objective combines temperature-scaled cross-entropy over cosine similarities with reconstruction of normalized signal patches. Inference uses the class scores. See [the model](model/sfdllm.py), [statistical prompt](model/prompt.py), [anchor text](model/anchors.py) and [data protocol](datasets/README.md).

This release provides runnable experiments. It does not ship trained weights, raw recordings or published performance measurements. Smoke tests check execution only.

## Setup

Use Python 3.10 or newer. Install PyTorch for your CUDA version first. The development smoke tests used Python 3.12, PyTorch 2.9.1 with CUDA 13.0, Transformers 4.57.1 and PEFT 0.17.1 on an RTX 4090.

```bash
python -m pip install -r requirements.txt
export SFDLLM_DATA=/path/to/datasets
export SFDLLM_SCA=/path/to/SCA
export SFDLLM_WEIGHTS=/path/to/weights_of_models
export SFDLLM_MODEL="$SFDLLM_WEIGHTS/qwen2.5_0.5b"
python -m unittest discover -s tests -v
```

Use a local [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) checkpoint with tokenizer files. The backbone suite uses folders named `gpt2`, `bert-base-uncased`, `qwen2.5_0.5b`, `qwen2.5_1.5b` and `qwen2.5_7b` under `SFDLLM_WEIGHTS`. Larger checkpoints may need a smaller microbatch. The [companion dataset repository](https://github.com/JFQ111/fd_datasets) provides additional background. Use this release's loaders for the splits below.

## Quick checks

```bash
python train.py --dataset MFPT --use_amp --smoke
bash scripts/cross_condition_cwru.sh --task 0_to_3 --smoke
bash scripts/cross_condition_jnu.sh --task 600 --smoke
bash scripts/cross_dataset_fewshot.sh --task PU --smoke
bash scripts/cross_dataset_full_finetune.sh --task PU --smoke
bash scripts/lab_to_field.sh --smoke
```

`--smoke` uses one short epoch per stage, two windows per available laboratory class and domain, and one complete SCA record per class per partition. It still checks the input files and builds the splits. For a quick command preview without files or model initialization, use `--dry-run` with the shell wrappers or `experiments.py`.

## Experiment matrix

`python experiments.py SUITE` runs the listed tasks with seeds 42, 43 and 44. Select one task with `--task`, a subset of seeds with `--seeds`, or a separate result root with `--output`. Smoke mode uses seed 42 by default. All training entry points share [the same options](options.py) and [evaluation code](experiment.py).

| Suite | Tasks | Manuscript |
|---|---|---|
| intra | CWRU, JNU, MFPT, PU | Table 6 |
| cwru | Six single-source and three multi-source load transfers | Table 7 |
| jnu | Hold out 600, 800 or 1000 rpm | Table 8 |
| cross, full | Hold out each laboratory dataset, use 10% or 100% of its training pool | Table 9, Fig. 10 |
| field | CWRU + JNU + MFPT + fixed 10% of PU training windows → SCA | Figs. 11–13 |
| backbones | Five pretrained checkpoints | Table 10 |
| ablations | Full model plus thirteen controls including Appendix B | Table 11 |
| sensitivity | Reconstruction weight, patch length/stride and temperature | Table 12 |
| ratios | PU label budget from 1% through 100% | Fig. 14 |

Laboratory transfer uses 30 source epochs, 10 adaptation epochs and AdamW at 1e-4. SCA uses 30 adaptation epochs at 1e-5. The default microbatch of four and 16 accumulation steps give 64 windows per full update. The 10% budget applies to the training partition alone. The main method uses only labeled target training examples for adaptation. Validation accuracy selects checkpoints. Test windows stay fixed across budgets and seeds. On SCA the unit of evaluation is the record. The SFDLLM margin in the prediction CSV is the true-class logit minus the largest competing logit, multiplied by the temperature after averaging window logits.

## Comparisons

```bash
python baseline_train.py --dataset MFPT --models data feature fedformer --smoke
python experiments.py cross --task PU --models data feature fedformer dann --smoke
python dann_transfer.py --transfer_type cross_dataset --source_dataset CWRU MFPT JNU --target_dataset PU --smoke
```

The discriminative baselines mask classes absent from the target. SS-DANN combines labeled source and limited labeled target batches with adversarial domain loss. FeatureBasedLLM uses the native rate of each window and aggregates generated labels by one-hot voting. FD-MVLLM in Table 6 is an external published result.

The two optional episodic comparisons require a compatible CUDA build of Mamba and an OpenAI CLIP ViT-B/16 checkpoint. Install [Mamba](https://github.com/state-spaces/mamba) for your PyTorch/CUDA combination and point `SFDLLM_CLIP` at the local `ViT-B-16.pt` file.

```bash
python -m pip install --no-build-isolation -r requirements-fewshot.txt
export SFDLLM_CLIP=/path/to/ViT-B-16.pt
python experiments.py cross --task PU --models sc_mambafew fsamlm --smoke
```

These are local implementations of the comparison methods. SC-MambaFew uses a bidirectional spatial scan, channel attention and class covariances. FSAMLM uses log-STFT images, low-rank updates of CLIP attention, episodic meta-training and a trainable target support cache. The implementations use 5-shot source episodes and select the source model on validation episodes. Their architecture details and hyperparameters have not been verified against the original authors' checkpoints.

## Outputs and analysis

Each run writes its configuration, partition manifest, source checkpoint, validation history and predictions under `results/`. Standard adaptation also writes its best checkpoint. Checkpoints store trainable parameters and buffers. Keep the original pretrained model available. CSV files contain per-window scores for laboratory tasks and per-record scores for SCA. Review unparseable generation counts when using FeatureBasedLLM. Smoke runs are excluded from the summary.

```bash
python summarize.py results/cross --welch
python summarize.py results/field --welch
python analysis.py RUN_DIRECTORY tsne
python analysis.py RUN_DIRECTORY profile
python analysis.py PU_SEED42_RUN_DIRECTORY probe
```

The summary reports percentages, sample standard deviations and optional two-sided Welch tests against the strongest baseline for each metric. Each seed contributes one observation averaged across the same tasks. Use a clean output root per comparison. The analysis commands load an SFDLLM run, plot up to 2,000 test embeddings with anchors, time inference at batch sizes 1 and 32, or fit a frozen-feature linear reconstruction probe. For the probe run both PU checkpoints (λ = 0.1 and 0) separately. The probe uses 120 SCA adaptation records, averages overlapping patches and reports median record-level errors on 397 records.

## Implementation notes

- Each 1,024-sample input yields 127 unpadded patches at 16/8. The patch embedding width matches the backbone. The 1,000 vocabulary-derived bases feed multi-head cross-attention. The 12 prompt fields use the input window and a one-sided FFT magnitude spectrum. The normalized signal supplies the patch tokens and reconstruction target. The text encoder runs without gradients, followed by a trainable text projection. Both temperature (0.07) and reconstruction weight (0.1) are fixed by default.
- Two architectural choices from the previous release are retained. Qwen uses LoRA on Q/K/V/O at rank 8 and alpha 32. Classification reduces all signal tokens to 64 channels, then flattens them for the projection MLP. These differ from the Q/V and last-token descriptions in the manuscript. With the updated patch width, the 0.5B configuration has 164,063,032 trainable parameters, including 1,081,344 LoRA parameters. Older patch/reprogramming checkpoints are shape-incompatible.
- The laboratory label subset is stratified by class and redrawn per training seed. SCA uses case-by-class stratification. See [the recording layout and exclusions](datasets/README.md) for assumptions about acquisition and splitting.

See [LICENSE](LICENSE) for repository licensing. Datasets and pretrained models remain subject to their own terms.
