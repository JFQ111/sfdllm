"""SCA 工业轴承数据集的记录级加载与固定迁移协议。"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset

SCA_CLASS_NAMES = ("normal", "inner", "outer", "ball")
SCA_RAW_LABEL_TO_ID = {-1: -1, 0: 0, 1: 1, 2: 3, 3: 2}
SCA_RAW_LABEL_TO_NAME = {
    -1: "invalid",
    0: "normal",
    1: "inner",
    2: "ball",
    3: "outer",
}


@dataclass(frozen=True)
class SCARecord:
    """SCA 中一条位置特定的原始测量记录。"""

    path: Path
    case_id: int
    official_split: str
    position: str
    record_index: int
    fault_origin: str
    fault_type: int
    asset_description: str
    asset_name: str
    raw_label: int
    label_name: str
    label_id: int
    sampling_rate: float
    rpm: float
    timestamp: str
    signal_length: int

    @property
    def record_id(self) -> str:
        return f"sca:case{self.case_id}:{self.official_split}:{self.position}:{self.record_index}"


def resolve_sca_root(root: str | Path) -> Path:
    """兼容传入 datasets 根目录或具体的 datasets/SCA 目录。"""

    root_path = Path(root)
    if root_path.name.lower() == "sca":
        return root_path
    candidate = root_path / "SCA"
    return candidate if candidate.exists() else root_path


def _scalar(value: Any) -> Any:
    array = np.asarray(value)
    if array.size == 0:
        return None
    item = array.reshape(-1)[0]
    return item.item() if hasattr(item, "item") else item


def _raw_records(raw_data: Any) -> list[np.ndarray]:
    array = np.asarray(raw_data)
    if array.dtype == object:
        return [np.asarray(item, dtype=np.float64).reshape(-1) for item in array.reshape(-1)]
    numeric = np.asarray(raw_data, dtype=np.float64)
    if numeric.ndim == 1:
        return [numeric.reshape(-1)]
    return [numeric[index].reshape(-1) for index in range(numeric.shape[0])]


def _raw_record_at(raw_data: Any, record_index: int) -> np.ndarray:
    array = np.asarray(raw_data)
    if array.dtype == object:
        flattened = array.reshape(-1)
        if not 0 <= record_index < len(flattened):
            raise IndexError(record_index)
        return np.asarray(flattened[record_index], dtype=np.float64).reshape(-1)
    numeric = np.asarray(raw_data, dtype=np.float64)
    if numeric.ndim == 1:
        if record_index != 0:
            raise IndexError(record_index)
        return numeric.reshape(-1)
    if not 0 <= record_index < numeric.shape[0]:
        raise IndexError(record_index)
    return numeric[record_index].reshape(-1)


def _metadata_values(value: Any) -> np.ndarray:
    return np.asarray(value).reshape(-1)


def _mat_sort_key(path: Path) -> tuple[int, int]:
    case_id = int(path.parent.name)
    split_order = 0 if path.stem.lower() == "train" else 1
    return case_id, split_order


def discover_sca_records(root: str | Path, *, test_cases_only=False) -> list[SCARecord]:
    """扫描全部 SCA MAT 文件，不隐式应用实验筛选。"""

    root_path = resolve_sca_root(root)
    if not root_path.exists():
        raise FileNotFoundError(f"SCA root does not exist: {root_path}")
    paths = [
        path
        for path in root_path.glob("*/*.mat")
        if path.parent.name.isdigit()
        and (not test_cases_only or (int(path.parent.name) <= 10 and path.stem.lower() == "test"))
        and path.stem.lower() in {"train", "test"}
    ]
    paths.sort(key=_mat_sort_key)
    if not paths:
        raise FileNotFoundError(f"No SCA MAT files found under {root_path}")

    records: list[SCARecord] = []
    for path in paths:
        case_id = int(path.parent.name)
        official_split = path.stem.lower()
        payload = loadmat(path, simplify_cells=True)
        fault_origin = str(_scalar(payload.get("faultOrigin", "")))
        fault_type = int(_scalar(payload.get("faultType", 0)))
        asset_description = str(_scalar(payload.get("assetDescription", "")))

        for position, block in payload.items():
            if not isinstance(block, dict) or "rawData" not in block:
                continue
            raw_records = _raw_records(block["rawData"])
            labels = _metadata_values(block.get("label", []))
            rpms = _metadata_values(block.get("RPM", []))
            sampling_rates = _metadata_values(block.get("samplingRate", []))
            timestamps = _metadata_values(block.get("time", []))
            counts = {
                "rawData": len(raw_records),
                "label": len(labels),
                "RPM": len(rpms),
                "samplingRate": len(sampling_rates),
                "time": len(timestamps),
            }
            if len(set(counts.values())) != 1:
                detail = " ".join(f"{field_name}={count}" for field_name, count in counts.items())
                raise ValueError(
                    f"Misaligned SCA block: case{case_id} file={path.name} "
                    f"position={position} {detail}"
                )

            asset_name = str(_scalar(block.get("assetName", "")))
            for record_index, signal in enumerate(raw_records):
                raw_label = int(labels[record_index])
                if raw_label not in SCA_RAW_LABEL_TO_ID:
                    raise ValueError(
                        f"Unsupported SCA label {raw_label}: case{case_id} "
                        f"file={path.name} position={position} record={record_index}"
                    )
                records.append(
                    SCARecord(
                        path=path,
                        case_id=case_id,
                        official_split=official_split,
                        position=str(position),
                        record_index=record_index,
                        fault_origin=fault_origin,
                        fault_type=fault_type,
                        asset_description=asset_description,
                        asset_name=asset_name,
                        raw_label=raw_label,
                        label_name=SCA_RAW_LABEL_TO_NAME[raw_label],
                        label_id=SCA_RAW_LABEL_TO_ID[raw_label],
                        sampling_rate=float(sampling_rates[record_index]),
                        rpm=float(rpms[record_index]),
                        timestamp=str(timestamps[record_index]),
                        signal_length=int(signal.size),
                    )
                )
    if not records:
        raise FileNotFoundError(f"No SCA position records found under {root_path}")
    return records


def select_sca_records(
    records: Sequence[SCARecord],
    *,
    cases: Collection[int] | None = None,
    official_split: str | None = None,
    fault_origin_only: bool = False,
    allowed_raw_labels: Collection[int] | None = None,
    require_positive_speed: bool = False,
) -> list[SCARecord]:
    """显式应用 Case、官方 split、测点、标签和转速筛选。"""

    case_set = None if cases is None else {int(case_id) for case_id in cases}
    label_set = None if allowed_raw_labels is None else {int(label) for label in allowed_raw_labels}
    return [
        record
        for record in records
        if (case_set is None or record.case_id in case_set)
        and (official_split is None or record.official_split == official_split)
        and (not fault_origin_only or record.position == record.fault_origin)
        and (label_set is None or record.raw_label in label_set)
        and (not require_positive_speed or (record.rpm > 0 and record.sampling_rate > 0))
    ]


def load_sca_signal(
    record: SCARecord,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """按记录读取波形，并可执行记录内 z-score。"""

    payload = loadmat(record.path, simplify_cells=True)
    return _signal_from_payload(record, payload, normalize=normalize)


class _SCAMatCache:
    """小型 MAT 文件 LRU，避免同一文件按记录重复反序列化。"""

    def __init__(self, max_files: int = 2) -> None:
        if max_files <= 0:
            raise ValueError("max_cached_files must be positive")
        self.max_files = int(max_files)
        self._files: OrderedDict[Path, dict[str, Any]] = OrderedDict()

    def get(self, path: Path) -> dict[str, Any]:
        payload = self._files.pop(path, None)
        if payload is None:
            payload = loadmat(path, simplify_cells=True)
        self._files[path] = payload
        while len(self._files) > self.max_files:
            self._files.popitem(last=False)
        return payload


def _signal_from_payload(
    record: SCARecord,
    payload: dict[str, Any],
    *,
    normalize: bool,
) -> np.ndarray:
    block = payload.get(record.position)
    if not isinstance(block, dict) or "rawData" not in block:
        raise ValueError(f"Missing SCA position {record.position}: {record.record_id}")
    try:
        raw_signal = _raw_record_at(block["rawData"], record.record_index)
    except IndexError as exc:
        raise IndexError(
            f"SCA record index {record.record_index} is out of range for {record.record_id}"
        ) from exc
    signal = np.asarray(raw_signal, dtype=np.float32).reshape(-1)
    if normalize:
        mean = float(signal.mean())
        std = max(float(signal.std()), 1e-8)
        signal = (signal - mean) / std
    return np.ascontiguousarray(signal, dtype=np.float32)


@dataclass(frozen=True)
class SCATemporalSplit:
    support: tuple[SCARecord, ...]
    buffer: tuple[SCARecord, ...]
    test: tuple[SCARecord, ...]


def temporal_split_records(records: Sequence[SCARecord]) -> SCATemporalSplit:
    """在每个 Case/类别时间线中保留早 25% 与晚 25%。"""

    groups: dict[tuple[int, int], list[SCARecord]] = defaultdict(list)
    for record in records:
        groups[(record.case_id, record.label_id)].append(record)

    support: list[SCARecord] = []
    buffer: list[SCARecord] = []
    test: list[SCARecord] = []
    for key in sorted(groups):
        ordered = sorted(
            groups[key],
            key=lambda record: (record.timestamp, record.record_index),
        )
        if len(ordered) < 4:
            raise ValueError(f"SCA temporal group {key} has fewer than four records")
        endpoint = max(1, int(round(0.25 * len(ordered))))
        if 2 * endpoint > len(ordered):
            raise ValueError(f"SCA temporal endpoints overlap for group {key}")
        support.extend(ordered[:endpoint])
        buffer.extend(ordered[endpoint : len(ordered) - endpoint])
        test.extend(ordered[len(ordered) - endpoint :])

    support_ids = {record.record_id for record in support}
    test_ids = {record.record_id for record in test}
    if support_ids & test_ids:
        raise ValueError("SCA support/test record overlap detected")
    return SCATemporalSplit(tuple(support), tuple(buffer), tuple(test))


def build_case_class_stratified_ids(
    records: Sequence[SCARecord],
    *,
    total_records: int,
    seed: int = 42,
) -> list[str]:
    """按 Case×类别分层抽取固定数量记录，并优先覆盖每个已有组合。

    SCA 的 Case 与故障类型高度相关。只按类别抽样可能遗漏整个 Case，导致
    目标域适配结果被工况覆盖而非模型能力主导。这里先为每个已有组合保留
    一条记录，再按组合规模的最大余数法分配剩余名额。
    """

    groups: dict[tuple[int, int], list[SCARecord]] = defaultdict(list)
    for record in records:
        groups[(record.case_id, record.label_id)].append(record)
    if not groups:
        raise ValueError("Cannot stratify an empty record collection")
    if total_records < len(groups):
        raise ValueError(
            "total_records must cover every Case×class group: "
            f"required={len(groups)}, got={total_records}"
        )
    if total_records > len(records):
        raise ValueError(f"total_records={total_records} exceeds available={len(records)}")

    ordered_keys = sorted(groups)
    shuffled: dict[tuple[int, int], list[SCARecord]] = {}
    for case_id, label_id in ordered_keys:
        candidates = sorted(
            groups[(case_id, label_id)],
            key=lambda record: record.record_id,
        )
        rng = np.random.default_rng(int(seed) + 1009 * int(case_id) + 9176 * int(label_id))
        shuffled[(case_id, label_id)] = [
            candidates[int(index)] for index in rng.permutation(len(candidates))
        ]

    available = len(records)
    exact_quotas = {key: total_records * len(groups[key]) / available for key in ordered_keys}
    counts = {
        key: min(len(groups[key]), max(1, int(np.floor(exact_quotas[key])))) for key in ordered_keys
    }

    while sum(counts.values()) < total_records:
        candidates = [key for key in ordered_keys if counts[key] < len(groups[key])]
        if not candidates:
            raise RuntimeError("Unable to allocate all stratified record slots")
        key = max(
            candidates,
            key=lambda item: (
                exact_quotas[item] - counts[item],
                len(groups[item]) - counts[item],
                -item[0],
                -item[1],
            ),
        )
        counts[key] += 1

    while sum(counts.values()) > total_records:
        candidates = [key for key in ordered_keys if counts[key] > 1]
        if not candidates:
            raise RuntimeError("Unable to reduce stratified record allocation")
        key = min(
            candidates,
            key=lambda item: (
                exact_quotas[item] - counts[item],
                -(len(groups[item]) - counts[item]),
                item[0],
                item[1],
            ),
        )
        counts[key] -= 1

    selected = [record.record_id for key in ordered_keys for record in shuffled[key][: counts[key]]]
    if len(selected) != total_records or len(set(selected)) != total_records:
        raise RuntimeError("Stratified selection produced invalid record IDs")
    return sorted(selected)


def records_to_manifest_rows(
    records: Sequence[SCARecord],
) -> list[dict[str, Any]]:
    """将不可变记录转换为稳定、可 JSON 序列化的清单行。"""

    rows: list[dict[str, Any]] = []
    for record in records:
        row = asdict(record)
        row["path"] = str(record.path)
        row["record_id"] = record.record_id
        rows.append(row)
    return rows


@dataclass(frozen=True)
class SCAWindowRef:
    record: SCARecord
    window_index: int
    start: int


class SCAWindowDataset(Dataset):
    """只在记录划分完成后生成定长、非重叠 SCA 窗口。"""

    class_names = list(SCA_CLASS_NAMES[:3])
    num_classes = 3

    def __init__(
        self,
        records: Sequence[SCARecord],
        *,
        window_size: int = 1024,
        stride: int = 1024,
        max_windows_per_record: int | None = None,
        max_cached_files: int = 2,
        max_cached_records: int = 128,
    ) -> None:
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")
        if stride <= 0:
            raise ValueError(f"stride must be positive, got {stride}")
        if max_windows_per_record is not None and max_windows_per_record <= 0:
            raise ValueError("max_windows_per_record must be positive when provided")
        if max_cached_records <= 0:
            raise ValueError("max_cached_records must be positive")

        self.records = list(records)
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.max_windows_per_record = max_windows_per_record
        self.max_cached_records = int(max_cached_records)
        self._mat_cache = _SCAMatCache(max_cached_files)
        self._record_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.windows = self._build_windows()
        self.labels = np.array([w.record.label_id for w in self.windows])
        if not self.windows:
            raise ValueError("No SCA windows available for selected records")

    def _build_windows(self) -> list[SCAWindowRef]:
        windows: list[SCAWindowRef] = []
        for record in self.records:
            if record.signal_length < self.window_size:
                raise ValueError(
                    f"SCA record {record.record_id} has {record.signal_length} "
                    f"samples, below window_size={self.window_size}"
                )
            starts = list(
                range(
                    0,
                    record.signal_length - self.window_size + 1,
                    self.stride,
                )
            )
            if (
                self.max_windows_per_record is not None
                and len(starts) > self.max_windows_per_record
            ):
                selected_indices = np.linspace(
                    0,
                    len(starts) - 1,
                    num=self.max_windows_per_record,
                    dtype=np.int64,
                )
                starts = [starts[int(index)] for index in selected_indices]
            for window_index, start in enumerate(starts):
                windows.append(
                    SCAWindowRef(
                        record=record,
                        window_index=window_index,
                        start=int(start),
                    )
                )
        return windows

    def __len__(self) -> int:
        return len(self.windows)

    def _load_record(self, record: SCARecord) -> np.ndarray:
        cached = self._record_cache.pop(record.record_id, None)
        if cached is None:
            cached = _signal_from_payload(
                record,
                self._mat_cache.get(record.path),
                normalize=True,
            )
        self._record_cache[record.record_id] = cached
        while len(self._record_cache) > self.max_cached_records:
            self._record_cache.popitem(last=False)
        return cached

    def __getitem__(self, index: int) -> dict[str, Any]:
        window = self.windows[int(index)]
        record = window.record
        signal = self._load_record(record)
        data = np.ascontiguousarray(
            signal[window.start : window.start + self.window_size],
            dtype=np.float32,
        )
        return {
            "data": torch.from_numpy(data),
            "label": torch.tensor(record.label_id, dtype=torch.long),
            "record_id": record.record_id,
            "domain": "SCA",
            "case_id": record.case_id,
            "position": record.position,
            "record_index": record.record_index,
            "sampling_rate": record.sampling_rate,
            "rpm": record.rpm,
            "timestamp": record.timestamp,
            "window_index": window.window_index,
            "start": window.start,
        }


def split_sca_records(root, seed):
    pool = select_sca_records(
        discover_sca_records(root, test_cases_only=True),
        cases=range(1, 11),
        official_split="test",
        fault_origin_only=True,
        allowed_raw_labels=(0, 1, 3),
        require_positive_speed=True,
    )
    split = temporal_split_records(pool)
    development = split.support + split.buffer

    def select(rows, seed):
        ids = set(build_case_class_stratified_ids(rows, total_records=120, seed=seed))
        return tuple(r for r in rows if r.record_id in ids)

    train = select(development, seed)
    seen = set(train)
    val = select([r for r in development if r not in seen], seed + 1)

    def counts(rows):
        return np.bincount([r.label_id for r in rows], minlength=3).tolist()

    if counts(pool) != [772, 372, 453] or counts(train) != [57, 28, 35] or len(split.test) != 397:
        raise ValueError(
            f"SCA protocol mismatch: {counts(pool)}, {counts(train)}, {len(split.test)} tests"
        )
    return train, val, split.test
