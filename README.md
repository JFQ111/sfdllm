# Semantic-Anchored Signal Reprogramming with Large Language Models for Limited-Label Cross-Domain Fault Diagnosis

## Setup

Use Python 3.10 or newer. Install PyTorch for your CUDA version, then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Keep datasets and pretrained weights outside the repository. See [dataset layout](datasets/README.md) for the expected files. Set the paths for the datasets and models you plan to use.

```bash
export SFDLLM_DATA=/path/to/datasets
export SFDLLM_SCA=/path/to/SCA
export SFDLLM_WEIGHTS=/path/to/weights_of_models
export SFDLLM_MODEL="$SFDLLM_WEIGHTS/qwen2.5_0.5b"
```

Use a local checkpoint directory containing model weights, configuration and tokenizer files. Older checkpoints with different patch embedding dimensions are incompatible.

## Quick start

Run a short training and evaluation check with a local dataset.

```bash
python train.py --dataset MFPT --use_amp --smoke
```

Use `--help` to inspect individual commands. Run `experiments.py` with `--dry-run` to preview commands without loading a dataset or model.

```bash
python train.py --help
python transfer.py --help
python experiments.py --help
python experiments.py intra --dry-run
```

The [scripts](scripts/) directory contains launchers for transfer tasks. Pass `--smoke` for a short run. Remove it for training with the configured settings.

## Optional dependencies

SC-MambaFew and FSAMLM are local implementations. Install a CUDA build of [Mamba](https://github.com/state-spaces/mamba) compatible with your PyTorch installation for SC-MambaFew. Set the path to an OpenAI CLIP ViT-B/16 checkpoint for FSAMLM.

```bash
python -m pip install --no-build-isolation -r requirements-fewshot.txt
export SFDLLM_CLIP=/path/to/ViT-B-16.pt
```

## Outputs

Runs write configurations, logs, predictions and checkpoints to `results/` by default. Keep the original pretrained weights available when loading checkpoints. Use `python summarize.py --help` and `python analysis.py --help` for the available analysis commands. Summaries skip smoke runs.

## License

See [LICENSE](LICENSE). Datasets and pretrained models remain subject to their own terms.
