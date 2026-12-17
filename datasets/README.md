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

The class order is normal, inner race, outer race, then rolling element when available. Each example carries a native sampling rate, record ID and start offset. Laboratory training, validation and test partitions are contiguous 70%, 10% and 20% segments within each recording. The manuscript specifies the proportions and order of operations. Using contiguous segments is an implementation choice that supports single-file classes in cross-condition tasks. Segments share no raw samples. Record identity can be shared within a laboratory task. Evaluation windows are never subsampled by the label budget.

- **CWRU** uses drive-end channels for loads 0–3 hp and sizes 007, 014 and 021. In a multi-channel normal file the matching experiment identifier is selected explicitly. Use the 12 kHz subset under the layout above.
- **JNU** uses 50 kHz single-column CSV files at 600, 800 and 1000 rpm. The speed precedes the first underscore. A numeric first row is retained.
- **MFPT** reads `bearing.gs` and verifies `bearing.sr`. Both 97,656 Hz and 48,828 Hz are kept. Use the four folders above with 3, 3, 7 and 7 files respectively.
- **PU** uses the 64 kHz vibration_1 channel. The three-class subset includes K001–K006, KI01/03/05/07/08 and KA01/03/05/06/07/08/09. The four conditions are N09_M07_F10, N15_M07_F10, N15_M01_F10 and N15_M07_F04. In the [KAt DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download) archive from Christian Lessmeier et al., Chair of Design and Drive Technology, Paderborn University, one copy of `N15_M01_F10_KA08_2.mat` has a zero-filled tail. Only that exact SHA-256 is excluded with a warning, yielding 1,439 valid recordings across 18 bearings. A corrected copy is read normally.
- **SCA** uses version 2. Following the retained field cohort, the loader takes the fault-origin position in the official test files of cases 1–10, positive speed and sampling rate, and raw labels 0, 1 and 3. These files provide the study pool, which has its own temporal split. The latest quarter per case and class (rounded per group) supplies 397 test records. From the 1,200 earlier records, 120 are drawn for adaptation (57/28/35), then 120 separate records for validation. Other development records do not enter fitting. All windows from a record stay together. Record-level z-scoring precedes non-overlapping 1,024-sample windows.

Only native arrays are cached in `./datasets/cache/raw_*.npy`. Keys include the source path, size, modification time, channel and reader version. Splits are always rebuilt. Legacy pickles are ignored. Keep original recordings and checkpoints outside version control.
