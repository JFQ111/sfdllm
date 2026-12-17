# Recordings

Set `SFDLLM_DATA` to the parent directory of the four laboratory datasets or use `--root_path`. The field dataset can live elsewhere. Set `SFDLLM_SCA` to its root or use `--sca_root`. The loaders read original files directly.

```text
datasets/
  CWRU/12k_DE/{0hp,1hp,2hp,3hp}/
    normal_0.mat, IR007_0.mat, OR007@6_0.mat, B007_0.mat, ...
  JNU/
    n600_3_2.csv, ib600_2.csv, ob600_2.csv, tb600_2.csv, ...
  MFPT/
    1 - Three Baseline Conditions/
    2 - Three Outer Race Fault Conditions/
    3 - Seven More Outer Race Fault Conditions/
    4 - Seven Inner Race Fault Conditions/
  PU/
    K001/N09_M07_F10_K001_1.mat
    ...
  SCA/
    1/test.mat
    ...
    10/test.mat
```

Preserve the original file names and folder structure. Point `SFDLLM_DATA` at the directory containing the laboratory dataset folders and `SFDLLM_SCA` directly at the SCA folder.

- **CWRU** uses drive-end channels from the 12 kHz subset.
- **JNU** reads single-column CSV files. The loader uses the speed in the file name.
- **MFPT** reads the vibration signal and sampling rate from `bearing.gs` and `bearing.sr`.
- **PU** reads the `vibration_1` channel. The loader skips a known damaged copy of `N15_M01_F10_KA08_2.mat` by checksum and warns when it does so. A corrected copy loads normally. Source [KAt DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download), Christian Lessmeier et al., Chair of Design and Drive Technology, Paderborn University.
- **SCA** expects version 2 with a `test.mat` file in each numbered case directory.

Native arrays are cached in `./datasets/cache/raw_*.npy`. Splits are rebuilt on each run. Keep recordings and caches outside version control.
