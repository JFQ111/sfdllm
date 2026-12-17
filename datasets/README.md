# Dataset downloads and preparation

SFDLLM reads the original MATLAB and CSV recordings. Download and extract the datasets you need, then arrange the files as shown below. No manual windowing, normalization or conversion to NumPy is needed.

| Dataset | Download | What to get |
| --- | --- | --- |
| [MFPT](#mfpt) | [MathWorks mirror](https://github.com/mathworks/RollingElementBearingFaultDiagnosis-Data) · [ZIP](https://github.com/mathworks/RollingElementBearingFaultDiagnosis-Data/archive/refs/heads/master.zip) | All 20 MAT files from both folders |
| [CWRU](#cwru) | [Normal baseline](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) · [12 kHz drive-end faults](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data) | Normal, inner race, ball and outer race recordings for each load |
| [JNU](#jnu) | [GitHub mirror](https://github.com/ClarkGableWang/JNU-Bearing-Dataset) · [ZIP](https://github.com/ClarkGableWang/JNU-Bearing-Dataset/archive/refs/heads/main.zip) | 12 CSV files |
| [PU](#pu) | [Paderborn University KAt DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download) · [RAR files](https://groups.uni-paderborn.de/kat/BearingDataCenter/) | The 18 bearing archives listed below |
| [SCA](#sca) | [Mendeley Data, version 2](https://data.mendeley.com/datasets/tdn96mkkpt/2) | `test.mat` from cases 1 through 10 |

For the [quick start](../README.md#train-and-evaluate-on-mfpt), prepare MFPT only. The field transfer launcher requires all five datasets. Follow the usage terms provided by each distributor.

## Paths

Set `SFDLLM_DATA` to the directory **containing** the dataset folders. The default is `./datasets` when running from the repository root. You can also pass `--root_path` on the command line.

```bash
export SFDLLM_DATA=/path/to/datasets
```

The top level should look like this. Remove any extra directory level introduced by the ZIP or RAR extractor.

```text
datasets/
├── MFPT/
│   ├── 1 - Three Baseline Conditions/
│   ├── 2 - Three Outer Race Fault Conditions/
│   ├── 3 - Seven More Outer Race Fault Conditions/
│   └── 4 - Seven Inner Race Fault Conditions/
├── CWRU/
│   └── 12k_DE/
│       ├── 0hp/
│       ├── 1hp/
│       ├── 2hp/
│       └── 3hp/
├── JNU/
│   ├── n600_3_2.csv
│   └── ...
├── PU/
│   ├── K001/
│   ├── KA01/
│   ├── KI01/
│   └── ...
└── SCA/
    ├── 1/test.mat
    ├── 2/test.mat
    ├── ...
    └── 10/test.mat
```

## MFPT

Extract the MathWorks ZIP. Collect files from **both** `train_data/` and `test_data/` and group them by filename. The loader uses the four folder names below to assign labels and check sampling rates. If you already have the original MFPT distribution, copy its first four numbered folders directly into `MFPT/`.

| Destination under `MFPT/` | Filenames | Count |
| --- | --- | ---: |
| `1 - Three Baseline Conditions` | `baseline_1.mat` through `baseline_3.mat` | 3 |
| `2 - Three Outer Race Fault Conditions` | `OuterRaceFault_1.mat` through `OuterRaceFault_3.mat` | 3 |
| `3 - Seven More Outer Race Fault Conditions` | `OuterRaceFault_vload_1.mat` through `OuterRaceFault_vload_7.mat` | 7 |
| `4 - Seven Inner Race Fault Conditions` | `InnerRaceFault_vload_1.mat` through `InnerRaceFault_vload_7.mat` | 7 |

To copy the files in Bash, set `src` to the extracted directory that contains `train_data/` and `test_data/`. The commands leave existing files in place.

```bash
src=/path/to/RollingElementBearingFaultDiagnosis-Data-master
dst="${SFDLLM_DATA:?Set SFDLLM_DATA first}/MFPT"
for file in "$src"/{train_data,test_data}/*.mat; do
    case "${file##*/}" in
        baseline_*.mat)             folder="1 - Three Baseline Conditions" ;;
        OuterRaceFault_[1-3].mat)   folder="2 - Three Outer Race Fault Conditions" ;;
        OuterRaceFault_vload_*.mat) folder="3 - Seven More Outer Race Fault Conditions" ;;
        InnerRaceFault_vload_*.mat) folder="4 - Seven Inner Race Fault Conditions" ;;
        *) continue ;;
    esac
    mkdir -p "$dst/$folder"
    cp -n "$file" "$dst/$folder/"
done
```

## CWRU

Download the normal files and the 12 kHz drive-end fault files from the two Case Western Reserve University links above. For each load, select fault sizes 0.007, 0.014 and 0.021 inches. Use the centered `@6` column for the outer race files in this layout.

**Rename numeric downloads.** The loader uses the filename to identify the fault. In the table, each number is the downloaded MAT file ID. Replace `L` in the first column with the motor load. For example, save `105.mat` as `CWRU/12k_DE/0hp/IR007_0.mat` and `237.mat` as `CWRU/12k_DE/3hp/OR021@6_3.mat`.

| Local filename | `0hp/` | `1hp/` | `2hp/` | `3hp/` |
| --- | ---: | ---: | ---: | ---: |
| `normal_L.mat` | 97 | 98 | 99 | 100 |
| `IR007_L.mat` | 105 | 106 | 107 | 108 |
| `IR014_L.mat` | 169 | 170 | 171 | 172 |
| `IR021_L.mat` | 209 | 210 | 211 | 212 |
| `B007_L.mat` | 118 | 119 | 120 | 121 |
| `B014_L.mat` | 185 | 186 | 187 | 188 |
| `B021_L.mat` | 222 | 223 | 224 | 225 |
| `OR007@6_L.mat` | 130 | 131 | 132 | 133 |
| `OR014@6_L.mat` | 197 | 198 | 199 | 200 |
| `OR021@6_L.mat` | 234 | 235 | 236 | 237 |

This layout gives 10 files per load. Keep the MATLAB variables intact. The loader reads the drive-end channel ending in `DE_time`.

## JNU

Extract the Jiangnan University dataset mirror and place the CSV files directly in `JNU/`. Keep the speed and numeric suffixes in each filename. The loader reads the first column as vibration samples.

```text
JNU/
  n600_3_2.csv   ib600_2.csv   ob600_2.csv   tb600_2.csv
  n800_3_2.csv   ib800_2.csv   ob800_2.csv   tb800_2.csv
  n1000_3_2.csv  ib1000_2.csv  ob1000_2.csv  tb1000_2.csv
```

Each speed needs all four prefixes. They identify normal (`n`), inner race (`ib`), outer race (`ob`) and rolling element (`tb`) recordings.

## PU

Download one `.rar` archive per bearing ID from Paderborn University. Use the following IDs for the default three-class loader.

| Bearing condition | Archive names without `.rar` |
| --- | --- |
| Healthy | `K001`, `K002`, `K003`, `K004`, `K005`, `K006` |
| Inner race | `KI01`, `KI03`, `KI05`, `KI07`, `KI08` |
| Outer race | `KA01`, `KA03`, `KA05`, `KA06`, `KA07`, `KA08`, `KA09` |

Extract each archive with a RAR-capable tool. Place its MAT files directly in `PU/<bearing ID>/`. Preserve the filenames because each must match a variable inside the MAT file. Keep all repetitions of the four operating conditions shown here for `K001`.

```text
PU/K001/
  N09_M07_F10_K001_1.mat
  N15_M07_F10_K001_1.mat
  N15_M01_F10_K001_1.mat
  N15_M07_F04_K001_1.mat
  ...
```

The loader reads `vibration_1`. It warns and skips a known damaged copy of `N15_M01_F10_KA08_2.mat` by checksum. A corrected file with that name loads normally.

## SCA

Download version 2 of the SCA bearing dataset from Mendeley Data. Keep the numbered case directories and the original MATLAB metadata. The field loader reads `1/test.mat` through `10/test.mat`. You can leave the `train.mat` files and case 11 in place. The loader ignores them for this task.

By default the loader looks in `$SFDLLM_DATA/SCA/`. If the data is elsewhere, point `SFDLLM_SCA` or `--sca_root` directly to the directory containing the numbered folders.

```bash
export SFDLLM_SCA="/path/to/SCA bearing dataset"
```

## Check the files

After [installing the dependencies](../README.md#environment), run this check from the repository root. Replace `MFPT` with `CWRU`, `JNU` or `PU` to check another laboratory dataset. It reads the recordings without loading a language model or starting training.

```bash
python - <<'PY'
from dataprovider.data_factory import DATASET_CLASSES
from options import parse_args

name = "MFPT"
args = parse_args(["--dataset", name], transfer=False)
dataset = DATASET_CLASSES[name](args)
print(name, len(dataset.records), "recordings", dataset.get_class_names())
PY
```

For SCA, run the following check to load the case files and validate their metadata.

```bash
python - <<'PY'
from dataprovider.sca_dataset import split_sca_records
from options import parse_args

args = parse_args(["--target_dataset", "SCA"])
split_sca_records(args.sca_root, args.seed)
print("SCA files loaded successfully")
PY
```

If a file is missing, check letter case, extensions and nested archive folders first. During training, the laboratory loaders cache arrays in `./datasets/cache/` relative to the working directory. Keep raw data and generated caches out of version control.
