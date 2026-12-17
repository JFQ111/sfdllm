# Semantic-Anchored Signal Reprogramming with Large Language Models for Limited-Label Cross-Domain Fault Diagnosis

SFDLLM diagnoses bearing faults from vibration recordings. It divides each signal into short windows and uses a language model to compare their vibration patterns with text descriptions of bearing conditions. Depending on the dataset, it can distinguish normal operation from inner race, outer race and rolling element faults.

You can train and evaluate on one dataset, transfer a model between operating loads or speeds, or adapt it to a different dataset with a limited number of labeled examples. The project also supports field recordings, baseline models and visualization of learned features.

## Environment

Use Python 3.10 or newer and PyTorch 2.6 or newer. A CUDA GPU is recommended for training. The commands below use Bash and Conda.

```bash
git clone https://github.com/JFQ111/sfdllm.git
cd sfdllm
conda create -n sfdllm python=3.12 -y
conda activate sfdllm
```

Install the [PyTorch build](https://pytorch.org/get-started/locally/) for your hardware, then install the remaining packages. The unit tests use small fixtures and require no downloaded datasets or model weights.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Data and model weights

For the first run, prepare the MFPT dataset and a local copy of [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B). Keep the original dataset filenames and subdirectories. The model directory must contain the configuration, tokenizer files and pretrained weights.

Replace the example paths below with your own. Point `SFDLLM_DATA` to the **parent** of `MFPT/` and `SFDLLM_MODEL` to the **directory containing** `config.json`.

```bash
export SFDLLM_DATA=/path/to/datasets
export SFDLLM_MODEL=/path/to/weights_of_models/qwen2.5_0.5b
```

The loaders read raw recordings directly. See the [dataset guide](datasets/README.md) for the required files and subfolders.

| Dataset | Expected location | File format |
| --- | --- | --- |
| MFPT | `$SFDLLM_DATA/MFPT/` | MATLAB files grouped by bearing condition |
| CWRU | `$SFDLLM_DATA/CWRU/12k_DE/` | MATLAB files grouped by motor load |
| JNU | `$SFDLLM_DATA/JNU/` | Single-column CSV files |
| PU | `$SFDLLM_DATA/PU/` | MATLAB files grouped by bearing ID |
| SCA | `$SFDLLM_DATA/SCA/` | A `test.mat` file in each numbered case directory |

If SCA is stored elsewhere, set `SFDLLM_SCA` to the directory containing the numbered case folders. The field transfer launcher also needs all four laboratory datasets.

## Running SFDLLM

Run commands from the repository root. Use `--smoke` to check the full workflow on a small subset. It runs one short epoch per stage. Remove the flag for regular training.

### Train and evaluate on MFPT

```bash
python train.py --dataset MFPT --use_amp --smoke
```

The first run reads the recordings and caches signal arrays under `datasets/cache/`. If GPU memory is limited, try `--batch_size 1`. The `--use_amp` flag enables mixed precision on CUDA devices with BF16 support.

### Transfer between CWRU loads

This example trains on the 0 hp recordings and evaluates on the 3 hp recordings before and after adaptation.

```bash
python transfer.py --source_dataset CWRU --target_dataset CWRU \
  --source_workloads 0hp --target_workloads 3hp --use_amp --smoke
```

### Preview a cross-dataset run

Use `--dry-run` to print commands without loading data or weights. The following example uses PU as the target and the other laboratory datasets as sources.

```bash
python experiments.py cross --task PU --dry-run
```

For more options, run `python train.py --help`, `python transfer.py --help` or `python experiments.py --help`. The [shell scripts](scripts/) provide shortcuts for common transfer tasks.

## Outputs

Each run creates a directory under `results/` by default. Open `summary.json` for accuracy and macro-F1, `config.json` for the run settings and `source_test.csv` for individual predictions. Transfer runs also save `target_before.csv` and `target_after.csv`. Keep the original pretrained weights available when reloading a checkpoint.

Use `python analysis.py --help` for feature visualization and inference profiling. Use `python summarize.py --help` to aggregate completed runs. Summaries skip smoke tests.

## Optional models

The default workflow does not require these packages. For SC-MambaFew and FSAMLM, install the optional dependencies with a CUDA toolkit compatible with PyTorch. FSAMLM also needs a local OpenAI CLIP ViT-B/16 checkpoint.

```bash
python -m pip install --no-build-isolation -r requirements-fewshot.txt
export SFDLLM_CLIP=/path/to/ViT-B-16.pt
```

## License

See [LICENSE](LICENSE). Datasets and pretrained models remain subject to their own terms.
