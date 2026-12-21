from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import subprocess
import sys
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None
try:
    from sklearn.metrics import (
        average_precision_score,
        roc_auc_score,
    )
except ImportError:
    average_precision_score = None
    roc_auc_score = None

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


EEG_MODALITIES = ["EEG_RAW"]
MODALITIES = EEG_MODALITIES + ["ECG", "EMG"]

X_SUFFIX = "_X.npy"
META_SUFFIX = "_meta.npz"
NPZ_KEY_Y = "y"
NPZ_KEY_WINDOW_STARTS = "window_starts_sec"
NPZ_KEY_X = "X"

TRAIN_PATIENTS_FILE = "train_patients.json"
VAL_PATIENTS_FILE = "val_patients.json"
INTERNAL_VAL_PATIENTS_FILE = "internal_val_patients.json"
EXTERNAL_CENTER1_PATIENTS_FILE = "external_center1_patients.json"
EXTERNAL_CENTER2_PATIENTS_FILE = "external_center2_patients.json"
NORM_STATS_FILE = "norm_stats.npz"
FOLD_DIR_PREFIX = "fold_"

NORM_KEYS = {
    "EEG_AVG": ("eeg_avg_mu", "eeg_avg_sigma", "eeg_avg_shape_tail"),
    "EEG_LONG": ("eeg_long_mu", "eeg_long_sigma", "eeg_long_shape_tail"),
    "EEG_TRAN": ("eeg_tran_mu", "eeg_tran_sigma", "eeg_tran_shape_tail"),
    "EEG_RAW": ("eeg_raw_mu", "eeg_raw_sigma", "eeg_raw_shape_tail"),
    "ECG": ("ecg_mu", "ecg_sigma", "ecg_shape_tail"),
    "EMG": ("emg_mu", "emg_sigma", "emg_shape_tail"),
}

CONFIG_FILE = "temporal_state_boundary_config.json"
LAST_CHECKPOINT = "temporal_state_boundary_last.pt"
EPOCH_CHECKPOINT_TEMPLATE = "temporal_state_boundary_epoch_{epoch:03d}.pt"
TRAIN_LOG_FILE = "temporal_state_boundary_train_log.csv"
REPORT_FILE = "temporal_state_boundary_report.json"
PREDICTION_DIR = "temporal_state_boundary_predictions"
EVENT_DIR = "temporal_state_boundary_events"
EVALUATION_SPLITS = ("val",)

EPS = 1e-6

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE_NPZ_DIR = Path(__file__).resolve().parents[1] / "data" / "STFT"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "STFT_npy_auto"
DEFAULT_SPLIT_DIR = Path(__file__).resolve().parents[1] / "data" / "splits"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "runs" / "ablations" / "ablation_02_eeg_raw_stft_only"
DEFAULT_EVENT_NPZ_DIR = Path(__file__).resolve().parents[1] / "data" / "npz_for_STFT"

MONOPOLAR_19 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
LONG_BIPOLAR_18 = ["Fp1-F7", "F7-T3", "T3-T5", "T5-O1", "Fp1-F3", "F3-C3", "C3-P3", "P3-O1", "Fz-Cz", "Cz-Pz", "Fp2-F4", "F4-C4", "C4-P4", "P4-O2", "Fp2-F8", "F8-T4", "T4-T6", "T6-O2"]
TRAN_BIPOLAR_18 = ["F7-Fp1", "Fp1-Fp2", "Fp2-F8", "F7-F3", "F3-Fz", "Fz-F4", "F4-F8", "T3-C3", "C3-Cz", "Cz-C4", "C4-T4", "T5-P3", "P3-Pz", "Pz-P4", "P4-T6", "T5-O1", "O1-O2", "O2-T6"]
REGION_NAMES = ["left_frontal", "right_frontal", "left_central", "right_central", "left_temporal", "right_temporal", "left_parietal", "right_parietal", "left_occipital", "right_occipital", "midline"]
BASE_ELECTRODE_POS = {
    "FP1": (-0.45, 0.95),
    "FP2": (0.45, 0.95),
    "F7": (-0.85, 0.55),
    "F3": (-0.45, 0.50),
    "FZ": (0.0, 0.55),
    "F4": (0.45, 0.50),
    "F8": (0.85, 0.55),
    "T3": (-1.0, 0.0),
    "C3": (-0.50, 0.0),
    "CZ": (0.0, 0.0),
    "C4": (0.50, 0.0),
    "T4": (1.0, 0.0),
    "T5": (-0.85, -0.55),
    "P3": (-0.45, -0.50),
    "PZ": (0.0, -0.55),
    "P4": (0.45, -0.50),
    "T6": (0.85, -0.55),
    "O1": (-0.35, -0.95),
    "O2": (0.35, -0.95),
}
BASE_ELECTRODE_REGION = {
    "FP1": "left_frontal",
    "FP2": "right_frontal",
    "F7": "left_frontal",
    "F3": "left_frontal",
    "FZ": "midline",
    "F4": "right_frontal",
    "F8": "right_frontal",
    "T3": "left_temporal",
    "T4": "right_temporal",
    "T5": "left_temporal",
    "T6": "right_temporal",
    "C3": "left_central",
    "CZ": "midline",
    "C4": "right_central",
    "P3": "left_parietal",
    "PZ": "midline",
    "P4": "right_parietal",
    "O1": "left_occipital",
    "O2": "right_occipital",
}


def _bool_arg(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"无法解析布尔值：{value}")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [_json_safe(x) for x in value.tolist()]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(requested)


def _parse_folds(folds_text: str, split_dir: Path) -> list[int]:
    text = folds_text.strip()
    if text.lower() == "all":
        folds = []
        for fold_dir in sorted(split_dir.glob(f"{FOLD_DIR_PREFIX}*")):
            if not fold_dir.is_dir():
                continue
            suffix = fold_dir.name[len(FOLD_DIR_PREFIX):]
            if suffix.isdigit():
                folds.append(int(suffix))
        if not folds:
            raise RuntimeError(f"{split_dir} 下没有找到 {FOLD_DIR_PREFIX}* 目录。")
        return sorted(set(folds))
    folds = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        folds.append(int(part))
    if not folds:
        raise RuntimeError("--folds 至少需要包含一个 fold。")
    return sorted(set(folds))


def _parse_int_list(text: str) -> list[int]:
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise RuntimeError(f"整数列表为空：{text}")
    return values


def _base_patient_id(patient_id: str) -> str:
    return re.sub(r"[a-z]+$", "", patient_id)


def _assert_no_patient_leakage(split_to_patients: dict[str, list[str]]) -> None:
    base_sets = {
        split: {_base_patient_id(pid) for pid in patients}
        for split, patients in split_to_patients.items()
    }
    names = list(base_sets)
    leaks = []
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = sorted(base_sets[left] & base_sets[right])
            if overlap:
                leaks.append(f"{left} vs {right}: {overlap[:8]}")
    if leaks:
        raise RuntimeError("检测到 patient-level leakage：\n" + "\n".join(leaks))


def _maybe_tqdm(iterable: Any, **kwargs: Any) -> Any:
    if tqdm is None:
        return iterable
    return tqdm(iterable, **kwargs)


def _norm_electrode_name(name: str) -> str:
    return str(name).strip().upper()


def _split_derivation(name: str) -> list[str]:
    return [_norm_electrode_name(part) for part in str(name).split("-") if part.strip()]


def _channel_names_for_modality(modality: str, channels: int) -> list[str]:
    expected = {
        "EEG_AVG": MONOPOLAR_19,
        "EEG_RAW": MONOPOLAR_19,
        "EEG_LONG": LONG_BIPOLAR_18,
        "EEG_TRAN": TRAN_BIPOLAR_18,
    }.get(modality)
    if expected is not None:
        if channels != len(expected):
            raise RuntimeError(f"{modality} 通道数为 {channels}，但当前导联定义要求 {len(expected)}。")
        return list(expected)
    return [f"{modality}_{idx:02d}" for idx in range(channels)]


def _channel_position(name: str) -> tuple[float, float]:
    parts = _split_derivation(name)
    coords = [BASE_ELECTRODE_POS[p] for p in parts if p in BASE_ELECTRODE_POS]
    if not coords:
        raise RuntimeError(f"无法定位导联：{name}")
    xs, ys = zip(*coords)
    return (float(np.mean(xs)), float(np.mean(ys)))


def _channel_region_weights(name: str) -> np.ndarray:
    parts = _split_derivation(name)
    regions = [BASE_ELECTRODE_REGION[part] for part in parts if part in BASE_ELECTRODE_REGION]
    weights = np.zeros((len(REGION_NAMES),), dtype=np.float32)
    if not regions:
        raise RuntimeError(f"无法映射导联脑区：{name}")
    for region in regions:
        weights[REGION_NAMES.index(region)] += 1.0 / len(regions)
    return weights


def _build_topology_arrays(channel_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n_channels = len(channel_names)
    adjacency = np.eye(n_channels, dtype=np.float32)
    endpoints = [set(_split_derivation(name)) for name in channel_names]
    positions = [_channel_position(name) for name in channel_names]
    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            shared_endpoint = bool(endpoints[i] & endpoints[j])
            distance = math.dist(positions[i], positions[j])
            if shared_endpoint or distance <= 0.62:
                adjacency[i, j] = 1.0
                adjacency[j, i] = 1.0
    region_mask = np.stack([_channel_region_weights(name) for name in channel_names], axis=1)
    return adjacency, region_mask


def _spatial_channel_names(channels_by_modality: dict[str, int]) -> dict[str, list[str]]:
    return {
        mod: _channel_names_for_modality(mod, int(channels_by_modality[mod]))
        for mod in EEG_MODALITIES
    }


def _prefixed_stft_channel_names(channels_by_modality: dict[str, int]) -> list[str]:
    names: list[str] = []
    for mod, ch_names in _spatial_channel_names(channels_by_modality).items():
        names.extend([f"{mod}:{name}" for name in ch_names])
    return names


@dataclass
class ModalityNorm:
    mu: np.ndarray
    sigma: np.ndarray
    shape_tail: tuple[int, int, int]


@dataclass
class NormStats:
    by_modality: dict[str, ModalityNorm]
    eps: float
    sigma_floor: float

    @classmethod
    def load(cls, path: Path) -> "NormStats":
        if not path.exists():
            raise RuntimeError(f"缺少归一化统计文件：{path}")
        by_modality: dict[str, ModalityNorm] = {}
        with np.load(path, allow_pickle=True) as ns:
            eps = float(ns["eps"]) if "eps" in ns.files else EPS
            sigma_floor = float(ns["sigma_floor"]) if "sigma_floor" in ns.files else 1e-3
            for mod in MODALITIES:
                mu_key, sigma_key, shape_key = NORM_KEYS[mod]
                if mu_key not in ns.files or sigma_key not in ns.files:
                    raise RuntimeError(f"{path} 缺少 {mod} 归一化字段：{mu_key}/{sigma_key}")
                if shape_key not in ns.files:
                    raise RuntimeError(f"{path} 缺少 {mod} shape_tail 字段：{shape_key}")
                mu = np.asarray(ns[mu_key], dtype=np.float32)
                sigma = np.maximum(np.asarray(ns[sigma_key], dtype=np.float32), sigma_floor)
                shape_tail = tuple(int(x) for x in np.asarray(ns[shape_key]).tolist())
                by_modality[mod] = ModalityNorm(
                    mu=mu,
                    sigma=sigma.astype(np.float32),
                    shape_tail=shape_tail,
                )
        return cls(by_modality=by_modality, eps=eps, sigma_floor=sigma_floor)


@dataclass(frozen=True)
class ModalityPaths:
    x_path: Path
    meta_path: Path


@dataclass
class PatientRecord:
    patient_id: str
    split: str
    modality_paths: dict[str, ModalityPaths | None]
    n_windows: int
    window_starts_sec: np.ndarray
    window_centers_sec: np.ndarray
    window_index: np.ndarray
    y_window: np.ndarray
    event_intervals: np.ndarray
    state_target: np.ndarray
    stft_win_sec: float
    stft_step_sec: float

    @property
    def duration_sec(self) -> float:
        if self.n_windows == 0:
            return 0.0
        return max(
            0.0,
            float(self.window_starts_sec[-1] + self.stft_win_sec - self.window_starts_sec[0]),
        )


@dataclass(frozen=True)
class ChunkSpec:
    record_idx: int
    start_idx: int
    kind: str


def _state_from_events(
    window_starts_sec: np.ndarray,
    stft_win_sec: float,
    events: np.ndarray,
    min_overlap_sec: float = 0.50,
    min_event_coverage: float = 0.35,
    min_window_coverage: float = 0.10,
) -> np.ndarray:
    state = np.zeros((window_starts_sec.shape[0],), dtype=np.float32)
    events = _valid_event_intervals(events)
    if events.size == 0:
        return state
    window_starts_sec = window_starts_sec.astype(np.float64)
    window_ends_sec = window_starts_sec + float(stft_win_sec)
    for onset, offset in events.reshape(-1, 2):
        onset = float(onset)
        offset = float(offset)
        event_dur = max(offset - onset, EPS)
        overlap = np.maximum(
            0.0,
            np.minimum(window_ends_sec, offset) - np.maximum(window_starts_sec, onset),
        )
        hit = (
            (overlap >= min_overlap_sec)
            & (
                (overlap / event_dur >= min_event_coverage)
                | (overlap / float(stft_win_sec) >= min_window_coverage)
            )
        )
        state[hit] = 1.0
    return state


def _valid_event_intervals(intervals: np.ndarray) -> np.ndarray:
    intervals = np.asarray(intervals, dtype=np.float64).reshape(-1, 2)
    if intervals.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    valid = np.isfinite(intervals).all(axis=1) & (intervals[:, 1] > intervals[:, 0])
    return intervals[valid].astype(np.float64)


def _scalar_str(value: np.ndarray) -> str:
    arr = np.asarray(value)
    if arr.shape == ():
        return str(arr.item())
    return str(arr.tolist())


def _read_event_intervals_from_file(
    event_npz_dir: Path | None,
    patient_id: str,
    event_file_template: str,
    event_modality: str,
    event_key: str,
) -> np.ndarray:
    if event_npz_dir is None:
        return np.empty((0, 2), dtype=np.float64)
    path = event_npz_dir / event_file_template.format(
        patient_id=patient_id,
        event_modality=event_modality,
    )
    if not path.exists():
        return np.empty((0, 2), dtype=np.float64)
    with np.load(path, allow_pickle=True) as npz:
        if event_key not in npz.files:
            return np.empty((0, 2), dtype=np.float64)
        return _valid_event_intervals(np.asarray(npz[event_key], dtype=np.float64))


def _load_event_intervals_csv(event_csv: Path | None) -> dict[str, np.ndarray] | None:
    if event_csv is None:
        return None
    if not event_csv.exists():
        raise RuntimeError(f"事件 CSV 不存在：{event_csv}")
    by_pid: dict[str, list[tuple[float, float]]] = {}
    with event_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"patient_id", "onset_sec", "offset_sec"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise RuntimeError(f"{event_csv} 需要字段：patient_id,onset_sec,offset_sec")
        for row in reader:
            patient_id = str(row["patient_id"]).strip()
            if not patient_id:
                continue
            onset_text = str(row["onset_sec"]).strip()
            offset_text = str(row["offset_sec"]).strip()
            by_pid.setdefault(patient_id, [])
            if onset_text == "" and offset_text == "":
                continue
            if onset_text == "" or offset_text == "":
                raise RuntimeError(f"{event_csv} patient_id={patient_id} 存在不完整事件区间。")
            by_pid[patient_id].append((float(onset_text), float(offset_text)))
    return {
        patient_id: _valid_event_intervals(np.asarray(intervals, dtype=np.float64).reshape(-1, 2))
        for patient_id, intervals in by_pid.items()
    }


def _scan_converted_paths(data_dir: Path) -> dict[str, dict[str, ModalityPaths]]:
    if not data_dir.exists():
        raise RuntimeError(f"converted STFT data-dir 不存在：{data_dir}")
    patient_to_paths: dict[str, dict[str, ModalityPaths]] = {}
    for mod in MODALITIES:
        suffix = f"_{mod}{X_SUFFIX}"
        for x_path in sorted(data_dir.glob(f"*_{mod}{X_SUFFIX}")):
            if x_path.name.startswith("."):
                continue
            if not x_path.name.endswith(suffix):
                continue
            patient_id = x_path.name[: -len(suffix)]
            patient_id_parts = patient_id.rsplit("_", 2)
            if len(patient_id_parts) == 3 and patient_id_parts[1:] == ["RAW", "EEG"]:
                continue
            meta_path = data_dir / f"{patient_id}_{mod}{META_SUFFIX}"
            if not meta_path.exists():
                raise RuntimeError(f"缺少 converted STFT meta：{meta_path}")
            with np.load(meta_path, allow_pickle=True) as meta:
                if "modality" in meta.files and _scalar_str(meta["modality"]) != mod:
                    raise RuntimeError(f"{meta_path} modality 字段不是 {mod}")
            patient_to_paths.setdefault(patient_id, {})[mod] = ModalityPaths(x_path, meta_path)
    return patient_to_paths


def _load_meta_for_modality(meta_path: Path) -> dict[str, np.ndarray | None]:
    with np.load(meta_path, allow_pickle=True) as meta:
        if NPZ_KEY_Y not in meta.files:
            raise RuntimeError(f"{meta_path} 缺少字段 '{NPZ_KEY_Y}'")
        for key in (NPZ_KEY_WINDOW_STARTS, "window_size_sec", "step_size_sec"):
            if key not in meta.files:
                raise RuntimeError(f"{meta_path} 缺少字段 '{key}'")
        y = np.asarray(meta[NPZ_KEY_Y], dtype=np.float32)
        starts = np.asarray(meta[NPZ_KEY_WINDOW_STARTS], dtype=np.float64)
        event_intervals = (
            _valid_event_intervals(np.asarray(meta["event_intervals"], dtype=np.float64))
            if "event_intervals" in meta.files
            else None
        )
        win_sec = float(meta["window_size_sec"])
        step_sec = float(meta["step_size_sec"])
    return {
        "y": y,
        "starts": starts,
        "event_intervals": event_intervals,
        "window_size_sec": np.asarray(win_sec, dtype=np.float64),
        "step_size_sec": np.asarray(step_sec, dtype=np.float64),
    }


def _build_patient_record(
    patient_id: str,
    split: str,
    paths_by_pid: dict[str, dict[str, ModalityPaths]],
    event_intervals_by_pid: dict[str, np.ndarray] | None,
    args: argparse.Namespace,
) -> PatientRecord:
    available = paths_by_pid.get(patient_id, {})
    missing = [mod for mod in MODALITIES if mod not in available]
    if missing and args.missing_modality_mode == "error":
        raise RuntimeError(f"patient_id={patient_id} 缺少模态文件：{missing}")

    modality_paths: dict[str, ModalityPaths | None] = {}
    metas: dict[str, dict[str, np.ndarray | None]] = {}
    for mod in MODALITIES:
        mod_paths = available.get(mod)
        modality_paths[mod] = mod_paths
        if mod_paths is None:
            continue
        metas[mod] = _load_meta_for_modality(mod_paths.meta_path)

    if not metas:
        raise RuntimeError(f"patient_id={patient_id} 没有任何可用模态。")
    ref_mod = next(mod for mod in MODALITIES if mod in metas)
    ref_y = np.asarray(metas[ref_mod]["y"], dtype=np.float32)
    if ref_y.ndim != 1:
        raise RuntimeError(f"patient_id={patient_id} {ref_mod} y 应为一维，实际 shape={ref_y.shape}")

    for mod, meta in metas.items():
        y = np.asarray(meta["y"], dtype=np.float32)
        if y.shape != ref_y.shape:
            raise RuntimeError(f"patient_id={patient_id} {ref_mod} 与 {mod} y 长度不一致。")
        if not np.array_equal(ref_y, y):
            raise RuntimeError(f"patient_id={patient_id} {ref_mod} 与 {mod} y 标签不一致。")

    starts_by_mod = {
        mod: np.asarray(meta["starts"], dtype=np.float64)
        for mod, meta in metas.items()
    }

    start_ref_mod = next(iter(starts_by_mod))
    starts = starts_by_mod[start_ref_mod]
    for mod, other in starts_by_mod.items():
        if other.shape != starts.shape:
            raise RuntimeError(
                f"patient_id={patient_id} {start_ref_mod} 与 {mod} window_starts_sec 长度不一致。"
            )
        if not np.allclose(starts, other, atol=args.window_starts_tolerance_sec):
            max_diff = float(np.abs(starts - other).max())
            raise RuntimeError(
                f"patient_id={patient_id} {start_ref_mod} 与 {mod} window_starts_sec "
                f"最大差异={max_diff:.6f}s，超过容差 {args.window_starts_tolerance_sec}s。"
            )
    starts = starts.astype(np.float64)

    if starts.shape[0] != ref_y.shape[0]:
        raise RuntimeError(
            f"patient_id={patient_id} window_starts_sec 长度 {starts.shape[0]} "
            f"与 y 长度 {ref_y.shape[0]} 不一致。"
        )
    if starts.shape[0] > 1 and not np.all(np.diff(starts) > 0):
        raise RuntimeError(f"patient_id={patient_id} window_starts_sec 必须严格递增。")

    stft_win_sec = float(metas[ref_mod]["window_size_sec"])
    stft_step_sec = float(metas[ref_mod]["step_size_sec"])

    if event_intervals_by_pid is not None:
        event_intervals = event_intervals_by_pid.get(
            patient_id,
            np.empty((0, 2), dtype=np.float64),
        )
    else:
        event_intervals = None
        for meta in metas.values():
            if meta["event_intervals"] is not None:
                event_intervals = np.asarray(meta["event_intervals"], dtype=np.float64)
                break
        if event_intervals is None:
            event_intervals = _read_event_intervals_from_file(
                args.event_npz_dir,
                patient_id,
                args.event_file_template,
                args.event_modality,
                args.event_key,
            )
    event_intervals = _valid_event_intervals(event_intervals)

    centers = starts + stft_win_sec / 2.0
    state_target = _state_from_events(starts, stft_win_sec, event_intervals)
    return PatientRecord(
        patient_id=patient_id,
        split=split,
        modality_paths=modality_paths,
        n_windows=int(ref_y.shape[0]),
        window_starts_sec=starts.astype(np.float64),
        window_centers_sec=centers.astype(np.float64),
        window_index=np.arange(ref_y.shape[0], dtype=np.int64),
        y_window=ref_y.astype(np.float32),
        event_intervals=event_intervals,
        state_target=state_target,
        stft_win_sec=stft_win_sec,
        stft_step_sec=stft_step_sec,
    )


def _load_split_patients(split_dir: Path, fold: int) -> dict[str, list[str]]:
    fold_dir = split_dir / f"{FOLD_DIR_PREFIX}{fold}"
    required = {
        "train": fold_dir / TRAIN_PATIENTS_FILE,
        "val": fold_dir / VAL_PATIENTS_FILE,
    }
    optional = {
        "internal_val": split_dir / INTERNAL_VAL_PATIENTS_FILE,
        "external_center1": split_dir / EXTERNAL_CENTER1_PATIENTS_FILE,
        "external_center2": split_dir / EXTERNAL_CENTER2_PATIENTS_FILE,
    }
    split_to_patients: dict[str, list[str]] = {}
    for split, path in required.items():
        if not path.exists():
            raise RuntimeError(f"缺少 {split} patient split：{path}")
        split_to_patients[split] = json.loads(path.read_text(encoding="utf-8"))
        if not split_to_patients[split]:
            raise RuntimeError(f"{path} 列表为空。")
    for split, path in optional.items():
        if path.exists():
            patients = json.loads(path.read_text(encoding="utf-8"))
            if patients:
                split_to_patients[split] = patients
    _assert_no_patient_leakage(split_to_patients)
    return split_to_patients


def _load_records_for_split(
    split: str,
    patients: list[str],
    paths_by_pid: dict[str, dict[str, ModalityPaths]],
    event_intervals_by_pid: dict[str, np.ndarray] | None,
    args: argparse.Namespace,
) -> list[PatientRecord]:
    records = []
    iterator = _maybe_tqdm(
        patients,
        desc=f"load {split} patients",
        unit="patient",
        dynamic_ncols=True,
        leave=False,
    )
    for patient_id in iterator:
        records.append(_build_patient_record(patient_id, split, paths_by_pid, event_intervals_by_pid, args))
    return records


def _chunk_len_steps(chunk_len_sec: float, stft_win_sec: float, stft_step_sec: float) -> int:
    if chunk_len_sec < stft_win_sec:
        return 1
    return max(1, int(math.floor((chunk_len_sec - stft_win_sec) / stft_step_sec)) + 1)


def _stride_steps(stride_sec: float, stft_step_sec: float) -> int:
    return max(1, int(round(stride_sec / max(stft_step_sec, EPS))))


def _chunk_starts(length: int, chunk_len: int, stride: int) -> list[int]:
    if length <= chunk_len:
        return [0]
    max_start = length - chunk_len
    starts = list(range(0, max_start + 1, max(1, stride)))
    if starts[-1] != max_start:
        starts.append(max_start)
    return starts


def _centered_start(center_idx: int, length: int, chunk_len: int) -> int:
    if length <= chunk_len:
        return 0
    return int(np.clip(center_idx - chunk_len // 2, 0, length - chunk_len))


def _nearest_time_index(times: np.ndarray, value: float) -> int:
    if times.size == 0:
        return 0
    return int(np.argmin(np.abs(times.astype(np.float64) - float(value))))


def _chunk_time_span(record: PatientRecord, start_idx: int, chunk_len: int) -> tuple[float, float]:
    end_idx = min(start_idx + chunk_len, record.n_windows)
    if end_idx <= start_idx:
        return 0.0, 0.0
    return (
        float(record.window_starts_sec[start_idx]),
        float(record.window_starts_sec[end_idx - 1] + record.stft_win_sec),
    )


def _events_overlap_span(events: np.ndarray, start_sec: float, end_sec: float) -> bool:
    if events.size == 0:
        return False
    return bool(np.any((events[:, 0] < end_sec) & (events[:, 1] > start_sec)))


def _build_chunk_specs(
    records: list[PatientRecord],
    args: argparse.Namespace,
) -> tuple[list[ChunkSpec], int]:
    if not records:
        raise RuntimeError("records 为空，无法构建 chunk。")
    base_step_sec = float(np.median([
        np.median(np.diff(r.window_starts_sec)) if r.n_windows > 1 else r.stft_step_sec
        for r in records
    ]))
    chunk_len = _chunk_len_steps(args.chunk_len_sec, args.stft_win_sec, base_step_sec)
    stride = _stride_steps(args.chunk_stride_sec, base_step_sec)
    epoch = int(getattr(args, "_epoch", 0))
    rng = random.Random(int(args.seed) + 1009 * epoch)
    specs: list[ChunkSpec] = []
    seen: set[tuple[int, int, str]] = set()

    def add(record_idx: int, start_idx: int, kind: str) -> None:
        key = (record_idx, int(start_idx), kind)
        if key not in seen:
            seen.add(key)
            specs.append(ChunkSpec(record_idx, int(start_idx), kind))

    for record_idx, record in enumerate(records):
        if record.n_windows == 0:
            continue
        for onset, offset in record.event_intervals:
            onset_idx = _nearest_time_index(record.window_centers_sec, float(onset))
            offset_idx = _nearest_time_index(record.window_centers_sec, float(offset))
            add(record_idx, _centered_start(onset_idx, record.n_windows, chunk_len), "seizure_onset")
            add(record_idx, _centered_start(offset_idx, record.n_windows, chunk_len), "seizure_offset")

            duration = float(offset - onset)
            center_idx = _nearest_time_index(record.window_centers_sec, (float(onset) + float(offset)) / 2.0)
            if duration <= args.short_event_threshold_sec:
                short_start = _centered_start(center_idx, record.n_windows, chunk_len)
                span_start, span_end = _chunk_time_span(record, short_start, chunk_len)
                if span_start <= float(onset) and span_end >= float(offset):
                    add(record_idx, short_start, "short_seizure")
            elif duration >= args.chunk_len_sec:
                mid_start = _centered_start(center_idx, record.n_windows, chunk_len)
                add(record_idx, mid_start, "seizure_middle")

            if record.split == "train":
                win_starts = record.window_starts_sec.astype(np.float64)
                win_ends = win_starts + record.stft_win_sec
                overlap = np.maximum(
                    0.0,
                    np.minimum(win_ends, float(offset)) - np.maximum(win_starts, float(onset)),
                )
                pos_idx = np.flatnonzero((record.state_target > 0.0) & (overlap > 0.0))
                if pos_idx.size > 0:
                    max_start = max(0, record.n_windows - chunk_len)
                    lo = max(0, int(pos_idx[0]) - chunk_len + 1)
                    hi = min(int(pos_idx[-1]), max_start)
                    if hi < lo:
                        lo = hi = _centered_start(center_idx, record.n_windows, chunk_len)
                    n_inside = int(args.event_inside_views_per_event)
                    for view_idx in range(n_inside):
                        if hi > lo:
                            frac = (view_idx + 0.5) / max(n_inside, 1)
                            frac = float(np.clip(frac + rng.uniform(-0.20, 0.20) / max(n_inside, 1), 0.0, 1.0))
                            inside_start = int(round(lo + frac * (hi - lo)))
                        else:
                            inside_start = lo
                        add(record_idx, inside_start, "seizure_inside")

        for start_idx in _chunk_starts(record.n_windows, chunk_len, stride):
            start_sec, end_sec = _chunk_time_span(record, start_idx, chunk_len)
            if not _events_overlap_span(record.event_intervals, start_sec, end_sec):
                add(record_idx, start_idx, "background")

    if not specs:
        for record_idx, record in enumerate(records):
            for start_idx in _chunk_starts(record.n_windows, chunk_len, stride):
                add(record_idx, start_idx, "background")
    return specs, chunk_len


class ChunkedTemporalSTFTDataset(Dataset):
    def __init__(
        self,
        records: list[PatientRecord],
        specs: list[ChunkSpec],
        norm_stats: NormStats,
        chunk_len_steps: int,
        args: argparse.Namespace,
    ) -> None:
        self.records = records
        self.specs = specs
        self.norm_stats = norm_stats
        self.chunk_len_steps = int(chunk_len_steps)
        self.heatmap_sigma_sec = float(args.heatmap_sigma_sec)
        self.train_chunk_crop = bool(args.train_chunk_crop)
        self.background_crop_prob = float(args.background_crop_prob)
        self.crop_len_sec = [
            float(x.strip())
            for x in str(args.crop_len_sec).split(",")
            if x.strip()
        ]
        crop_probs = [
            float(x.strip())
            for x in str(args.crop_len_probs).split(",")
            if x.strip()
        ]
        self.crop_len_probs = np.asarray(crop_probs, dtype=np.float64)
        self.crop_len_probs = self.crop_len_probs / self.crop_len_probs.sum()
        self.eps = float(norm_stats.eps)
        self.missing_modality_mode = str(args.missing_modality_mode)
        self._x_cache: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.specs)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_x_cache"] = {}
        return state

    def _get_x(self, path: Path) -> np.ndarray:
        key = str(path)
        arr = self._x_cache.get(key)
        if arr is None:
            arr = np.load(path, mmap_mode="r")
            if arr.ndim != 4:
                raise RuntimeError(f"{path} 应为 4 维数组，实际 shape={arr.shape}")
            self._x_cache[key] = arr
        return arr

    def _load_modality(
        self,
        record: PatientRecord,
        mod: str,
        start: int,
        end: int,
        output_start: int = 0,
    ) -> np.ndarray:
        norm = self.norm_stats.by_modality[mod]
        valid_len = max(0, end - start)
        out = np.zeros((self.chunk_len_steps,) + tuple(norm.shape_tail), dtype=np.float32)
        paths = record.modality_paths.get(mod)
        if paths is None:
            if self.missing_modality_mode == "zero":
                return out
            raise RuntimeError(f"patient_id={record.patient_id} 缺少 {mod} 模态。")
        if valid_len <= 0:
            return out
        x = np.asarray(self._get_x(paths.x_path)[start:end], dtype=np.float32)
        x = np.log(x ** 2 + self.eps)
        x = (x - norm.mu[None, :, :, None]) / norm.sigma[None, :, :, None]
        out[output_start:output_start + valid_len] = x.astype(np.float32, copy=False)
        return out

    def _add_peak(
        self,
        heatmap: np.ndarray,
        centers: np.ndarray,
        target_time: float,
        output_start: int = 0,
    ) -> None:
        if centers.size == 0:
            return
        sigma = max(self.heatmap_sigma_sec, EPS)
        values = np.exp(-0.5 * ((centers.astype(np.float64) - float(target_time)) / sigma) ** 2)
        output_end = output_start + centers.size
        heatmap[output_start:output_end] = np.maximum(
            heatmap[output_start:output_end],
            values.astype(np.float32),
        )

    def _make_targets(
        self,
        record: PatientRecord,
        start: int,
        end: int,
        output_start: int = 0,
    ) -> dict[str, np.ndarray]:
        valid_len = max(0, end - start)
        centers = record.window_centers_sec[start:end].astype(np.float64)
        state = np.zeros((self.chunk_len_steps,), dtype=np.float32)
        onset = np.zeros_like(state)
        offset = np.zeros_like(state)
        valid = np.zeros_like(state)
        state_weight = np.ones((self.chunk_len_steps,), dtype=np.float32)
        if valid_len > 0:
            output_end = output_start + valid_len
            state[output_start:output_end] = record.state_target[start:end]
            valid[output_start:output_end] = 1.0
        if valid_len <= 0:
            return {
                "state_mask": state,
                "state_weight": state_weight,
                "onset_heatmap": onset,
                "offset_heatmap": offset,
                "valid_mask": valid,
            }

        win_starts = record.window_starts_sec[start:end].astype(np.float64)
        win_ends = win_starts + record.stft_win_sec
        span_start = float(record.window_starts_sec[start])
        span_end = float(record.window_starts_sec[end - 1] + record.stft_win_sec)
        for ev_onset, ev_offset in record.event_intervals:
            ev_onset = float(ev_onset)
            ev_offset = float(ev_offset)
            overlap = np.maximum(
                0.0,
                np.minimum(win_ends, ev_offset) - np.maximum(win_starts, ev_onset),
            )
            state_slice = state[output_start:output_start + valid_len]
            event_mask = (state_slice > 0.0) & (overlap > 0.0)
            n_pos = int(event_mask.sum())
            if n_pos > 0:
                w = float(np.clip(20.0 / n_pos, 1.0, 8.0))
                target_slice = state_weight[output_start:output_start + valid_len]
                target_slice[event_mask] = np.maximum(
                    target_slice[event_mask],
                    w,
                )
            if span_start <= ev_onset <= span_end:
                self._add_peak(onset, centers, ev_onset, output_start)
            if span_start <= ev_offset <= span_end:
                self._add_peak(offset, centers, ev_offset, output_start)
        return {
            "state_mask": state,
            "state_weight": state_weight,
            "onset_heatmap": onset,
            "offset_heatmap": offset,
            "valid_mask": valid,
        }

    def _crop_window(self, record: PatientRecord, spec: ChunkSpec) -> tuple[int, int, int]:
        base_start = int(spec.start_idx)
        base_end = min(base_start + self.chunk_len_steps, record.n_windows)
        if not self.train_chunk_crop or record.split != "train" or base_end <= base_start:
            return base_start, base_end, 0

        event_kinds = {"seizure_onset", "seizure_inside", "seizure_offset", "seizure_middle", "short_seizure"}
        is_event_chunk = spec.kind in event_kinds
        is_background_chunk = spec.kind == "background"
        if not is_event_chunk and not is_background_chunk:
            return base_start, base_end, 0
        if is_background_chunk and np.random.random() >= self.background_crop_prob:
            return base_start, base_end, 0

        step_sec = record.stft_step_sec
        if record.n_windows > 1:
            step_sec = float(np.median(np.diff(record.window_starts_sec)))
        crop_sec = float(np.random.choice(self.crop_len_sec, p=self.crop_len_probs))
        crop_len = _chunk_len_steps(crop_sec, record.stft_win_sec, step_sec)
        crop_len = int(np.clip(crop_len, 1, self.chunk_len_steps))
        crop_len = min(crop_len, base_end - base_start)
        if crop_len >= base_end - base_start:
            return base_start, base_end, 0

        if is_background_chunk:
            crop_start = int(np.random.randint(base_start, base_end - crop_len + 1))
        else:
            base_state = record.state_target[base_start:base_end] > 0.0
            pos_idx = np.flatnonzero(base_state)
            if pos_idx.size == 0:
                return base_start, base_end, 0
            if spec.kind == "seizure_onset":
                anchor_rel = int(pos_idx[0])
                anchor_frac = np.random.uniform(0.15, 0.40)
            elif spec.kind == "seizure_offset":
                anchor_rel = int(pos_idx[-1])
                anchor_frac = np.random.uniform(0.60, 0.85)
            elif spec.kind == "short_seizure":
                anchor_rel = int(pos_idx[pos_idx.size // 2])
                anchor_frac = np.random.uniform(0.35, 0.65)
            else:
                anchor_rel = int(np.random.choice(pos_idx))
                anchor_frac = np.random.uniform(0.25, 0.75)
            crop_start = base_start + anchor_rel - int(round(anchor_frac * crop_len))
            crop_start = int(np.clip(crop_start, base_start, base_end - crop_len))

        crop_end = crop_start + crop_len
        output_start = int(np.random.randint(0, self.chunk_len_steps - crop_len + 1))
        return crop_start, crop_end, output_start

    def __getitem__(self, index: int) -> dict[str, Any]:
        spec = self.specs[index]
        record = self.records[spec.record_idx]
        start, end, output_start = self._crop_window(record, spec)
        targets_np = self._make_targets(record, start, end, output_start)
        sample = {
            "eeg_raw_seq": torch.from_numpy(self._load_modality(record, "EEG_RAW", start, end, output_start)),
            "ecg_seq": torch.from_numpy(self._load_modality(record, "ECG", start, end, output_start)),
            "emg_seq": torch.from_numpy(self._load_modality(record, "EMG", start, end, output_start)),
            "targets": {
                key: torch.from_numpy(value)
                for key, value in targets_np.items()
            },
            "metadata": {
                "patient_id": record.patient_id,
                "split": record.split,
                "chunk_kind": spec.kind,
                "start_idx": int(start),
                "container_offset_steps": int(output_start),
                "chunk_start_sec": float(record.window_starts_sec[start]) if record.n_windows else 0.0,
            },
        }
        return sample


class STFTWindowEncoder(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, base_channels: int, dropout: float) -> None:
        super().__init__()
        channels = [base_channels, base_channels * 2, base_channels * 4]
        layers: list[nn.Module] = []
        ch = in_channels
        for idx, out_ch in enumerate(channels):
            layers.extend([
                nn.Conv2d(ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
            ])
            if idx < 2:
                layers.append(nn.MaxPool2d(2))
            ch = out_ch
        layers.extend([
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ])
        self.net = nn.Sequential(*layers)
        self.embed_dim = int(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, channels, freq_bins, time_bins = x.shape
        flat = x.reshape(bsz * seq_len, channels, freq_bins, time_bins)
        emb = self.net(flat)
        return emb.reshape(bsz, seq_len, self.embed_dim)


class ChannelSTFTEncoder(nn.Module):
    def __init__(self, embed_dim: int, base_channels: int, dropout: float) -> None:
        super().__init__()
        channels = [base_channels, base_channels * 2, base_channels * 4]
        layers: list[nn.Module] = []
        ch = 1
        for idx, out_ch in enumerate(channels):
            layers.extend([
                nn.Conv2d(ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
            ])
            if idx < 2:
                layers.append(nn.MaxPool2d(2))
            ch = out_ch
        layers.extend([
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ])
        self.net = nn.Sequential(*layers)
        self.embed_dim = int(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, channels, freq_bins, time_bins = x.shape
        flat = x.reshape(bsz * seq_len * channels, 1, freq_bins, time_bins)
        emb = self.net(flat)
        return emb.reshape(bsz, seq_len, channels, self.embed_dim)


class GraphRegionSpatialAggregator(nn.Module):
    def __init__(self, channel_names: list[str], embed_dim: int, dropout: float) -> None:
        super().__init__()
        adjacency, region_mask = _build_topology_arrays(channel_names)
        region_den = np.maximum(region_mask.sum(axis=1, keepdims=True), 1.0)
        region_mask = region_mask / region_den
        self.channel_names = list(channel_names)
        self.register_buffer("adjacency", torch.as_tensor(adjacency, dtype=torch.bool))
        edge_pairs = np.argwhere(np.triu(adjacency, k=1) > 0)
        self.register_buffer("edge_left", torch.as_tensor(edge_pairs[:, 0] if edge_pairs.size else [], dtype=torch.long))
        self.register_buffer("edge_right", torch.as_tensor(edge_pairs[:, 1] if edge_pairs.size else [], dtype=torch.long))
        self.register_buffer("region_mask", torch.as_tensor(region_mask, dtype=torch.float32))
        self.q = nn.Linear(embed_dim, embed_dim)
        self.k = nn.Linear(embed_dim, embed_dim)
        self.v = nn.Linear(embed_dim, embed_dim)
        self.proj = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(embed_dim)
        self.channel_head = nn.Linear(embed_dim, 1)
        self.node_pool = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 1))
        self.region_proj = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Dropout(dropout))
        self.region_head = nn.Linear(embed_dim, 1)
        self.out_norm = nn.LayerNorm(embed_dim)

    def _smoothness_loss(self, probs: torch.Tensor) -> torch.Tensor:
        if self.edge_left.numel() == 0:
            return probs.new_tensor(0.0)
        return (probs[..., self.edge_left] - probs[..., self.edge_right]).pow(2.0).mean()

    def forward(self, node_embeddings: torch.Tensor) -> dict[str, torch.Tensor]:
        q = self.q(node_embeddings)
        k = self.k(node_embeddings)
        v = self.v(node_embeddings)
        scale = math.sqrt(max(q.shape[-1], 1))
        scores = torch.matmul(q, k.transpose(-1, -2)) / scale
        scores = scores.masked_fill(~self.adjacency.view(1, 1, *self.adjacency.shape), -1e4)
        weights = torch.softmax(scores, dim=-1)
        updated = self.norm(node_embeddings + self.proj(torch.matmul(weights, v)))
        channel_logits = self.channel_head(updated).squeeze(-1)
        channel_probs = torch.sigmoid(channel_logits)
        node_weights = torch.softmax(self.node_pool(updated).squeeze(-1), dim=-1)
        global_embedding = torch.sum(updated * node_weights.unsqueeze(-1), dim=2)
        region_embeddings = torch.einsum("rn,bsne->bsre", self.region_mask, updated)
        region_logits = self.region_head(region_embeddings).squeeze(-1)
        region_context = self.region_proj(region_embeddings.mean(dim=2))
        return {
            "embedding": self.out_norm(global_embedding + region_context),
            "channel_logits": channel_logits,
            "region_logits": region_logits,
            "smoothness_loss": self._smoothness_loss(channel_probs),
        }


class ReferenceAttentionFusion(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(self, refs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        stacked = torch.stack(refs, dim=2)
        weights = torch.softmax(self.score(stacked).squeeze(-1), dim=2)
        fused = torch.sum(stacked * weights.unsqueeze(-1), dim=2)
        return fused, weights


class AuxiliaryModalityGate(nn.Module):
    def __init__(self, embed_dim: int, aux_scale: float, dropout: float) -> None:
        super().__init__()
        self.aux_scale = float(aux_scale)
        self.delta = nn.Sequential(
            nn.LayerNorm(embed_dim * 3),
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(embed_dim * 3),
            nn.Linear(embed_dim * 3, embed_dim),
            nn.Sigmoid(),
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, eeg: torch.Tensor, ecg: torch.Tensor, emg: torch.Tensor) -> torch.Tensor:
        x = torch.cat([eeg, ecg, emg], dim=-1)
        aux_delta = torch.tanh(self.delta(x)) * self.gate(x)
        return self.out_norm(eeg + self.aux_scale * aux_delta)


class DilatedTemporalBlock(nn.Module):
    def __init__(self, hidden_dim: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        groups = 8 if hidden_dim % 8 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=padding, dilation=dilation),
            nn.GroupNorm(groups, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=padding, dilation=dilation),
            nn.GroupNorm(groups, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TemporalStateBoundaryDetector(nn.Module):
    def __init__(
        self,
        channels_by_modality: dict[str, int],
        embed_dim: int = 128,
        hidden_dim: int = 192,
        eeg_base_channels: int = 16,
        aux_base_channels: int = 8,
        dropout: float = 0.2,
        aux_scale: float = 0.5,
        tcn_dilations: list[int] | None = None,
        spatial_aggregator: str = "graph_region",
    ) -> None:
        super().__init__()
        if tcn_dilations is None:
            tcn_dilations = [1, 2, 4, 8, 16, 32]
        if spatial_aggregator != "graph_region":
            raise RuntimeError(f"暂只支持 spatial_aggregator=graph_region，实际为 {spatial_aggregator}")
        self.spatial_aggregator = spatial_aggregator
        self.channels_by_modality = {k: int(v) for k, v in channels_by_modality.items()}
        self.channel_names_by_modality = _spatial_channel_names(self.channels_by_modality)
        self.stft_channel_names = _prefixed_stft_channel_names(self.channels_by_modality)
        self.eeg_encoders = nn.ModuleDict({
            mod: ChannelSTFTEncoder(embed_dim, eeg_base_channels, dropout)
            for mod in EEG_MODALITIES
        })
        self.eeg_spatial = nn.ModuleDict({
            mod: GraphRegionSpatialAggregator(self.channel_names_by_modality[mod], embed_dim, dropout)
            for mod in EEG_MODALITIES
        })
        self.ecg_encoder = STFTWindowEncoder(channels_by_modality["ECG"], embed_dim, aux_base_channels, dropout)
        self.emg_encoder = STFTWindowEncoder(channels_by_modality["EMG"], embed_dim, aux_base_channels, dropout)
        self.ref_fusion = ReferenceAttentionFusion(embed_dim)
        self.aux_gate = AuxiliaryModalityGate(embed_dim, aux_scale=aux_scale, dropout=dropout)
        self.input_projection = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.temporal_blocks = nn.ModuleList([
            DilatedTemporalBlock(hidden_dim, kernel_size=3, dilation=int(d), dropout=dropout)
            for d in tcn_dilations
        ])
        self.state_head = nn.Linear(hidden_dim, 1)
        self.onset_head = nn.Linear(hidden_dim, 1)
        self.offset_head = nn.Linear(hidden_dim, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        stft_embeddings = []
        stft_channel_logits = []
        region_logits = []
        smoothness_losses = []
        for mod, key in (
            ("EEG_RAW", "eeg_raw_seq"),
        ):
            channel_embeddings = self.eeg_encoders[mod](batch[key])
            spatial = self.eeg_spatial[mod](channel_embeddings)
            stft_embeddings.append(spatial["embedding"])
            stft_channel_logits.append(spatial["channel_logits"])
            region_logits.append(spatial["region_logits"])
            smoothness_losses.append(spatial["smoothness_loss"])
        eeg_fused, ref_weights = self.ref_fusion(stft_embeddings)
        ecg = self.ecg_encoder(batch["ecg_seq"])
        emg = self.emg_encoder(batch["emg_seq"])
        fused = self.aux_gate(eeg_fused, ecg, emg)
        h = self.input_projection(fused).transpose(1, 2)
        for block in self.temporal_blocks:
            h = block(h)
        h = h.transpose(1, 2)
        return {
            "state_logit": self.state_head(h).squeeze(-1),
            "onset_logit": self.onset_head(h).squeeze(-1),
            "offset_logit": self.offset_head(h).squeeze(-1),
            "reference_weights": ref_weights,
            "stft_channel_logits": torch.cat(stft_channel_logits, dim=-1),
            "region_logits": torch.stack(region_logits, dim=0).mean(dim=0),
            "spatial_smoothness_loss": torch.stack(smoothness_losses).mean(),
        }


class StateBoundaryLoss(nn.Module):
    def __init__(
        self,
        pos_weight: float,
        lambda_state: float,
        lambda_onset: float,
        lambda_offset: float,
        lambda_neg: float,
        lambda_state_bg: float,
        state_bg_topk: int,
        focal_alpha: float,
        focal_gamma: float,
        channel_aux_loss_weight: float,
        region_aux_loss_weight: float,
        spatial_smoothness_weight: float,
    ) -> None:
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight), dtype=torch.float32))
        self.lambda_state = float(lambda_state)
        self.lambda_onset = float(lambda_onset)
        self.lambda_offset = float(lambda_offset)
        self.lambda_neg = float(lambda_neg)
        self.lambda_state_bg = float(lambda_state_bg)
        self.state_bg_topk = int(state_bg_topk)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.channel_aux_loss_weight = float(channel_aux_loss_weight)
        self.region_aux_loss_weight = float(region_aux_loss_weight)
        self.spatial_smoothness_weight = float(spatial_smoothness_weight)

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (values * mask).sum() / mask.sum().clamp_min(1.0)

    def _state_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits,
            target,
            pos_weight=self.pos_weight.to(logits.device),
            reduction="none",
        )
        effective_mask = mask
        if weight is not None:
            effective_mask = mask * weight.to(mask.device).float().clamp_min(0.0)
        bce_loss = self._masked_mean(bce, effective_mask)
        prob = torch.sigmoid(logits) * mask
        target = target * mask
        intersection = (prob * target).sum()
        dice = 1.0 - (2.0 * intersection + EPS) / (prob.sum() + target.sum() + EPS)
        return bce_loss + dice

    def _weak_map_loss(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k = min(4, logits.shape[-1])
        map_logits = logits.topk(k, dim=-1).values.mean(dim=-1)
        return self._state_loss(map_logits, target, mask)

    def _focal_loss(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        pt = torch.exp(-bce)
        alpha = target * self.focal_alpha + (1.0 - target) * (1.0 - self.focal_alpha)
        loss = alpha * (1.0 - pt).pow(self.focal_gamma) * bce
        return self._masked_mean(loss, mask)

    def _negative_peak_suppression(
        self,
        outputs: dict[str, torch.Tensor],
        state: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        background = ((state * mask).sum(dim=1) <= 0.0) & (mask.sum(dim=1) > 0.0)
        if not bool(background.any()):
            return next(iter(outputs.values())).new_tensor(0.0)
        losses = []
        for key in ("onset_logit", "offset_logit"):
            prob = torch.sigmoid(outputs[key][background])
            m = mask[background]
            masked_prob = prob * m
            peak = masked_prob.max(dim=1).values
            losses.append(peak.pow(2.0).mean())
        return torch.stack(losses).mean()

    def _state_background_topk_loss(
        self,
        outputs: dict[str, torch.Tensor],
        state: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        logits = outputs["state_logit"]
        prob = torch.sigmoid(logits)

        bg_mask = (state <= 0.0) & (mask > 0.0)
        pos_mass = (state * mask).sum(dim=1)
        pure_background = (pos_mass <= 0.0) & (mask.sum(dim=1) > 0.0)
        if not bool(pure_background.any()):
            return logits.new_tensor(0.0)

        masked_prob = prob.masked_fill(~bg_mask.bool(), -1.0)
        k = min(int(self.state_bg_topk), masked_prob.shape[1])
        topk = masked_prob.topk(k, dim=1).values.clamp_min(0.0)

        per_row = topk.pow(2.0).mean(dim=1)

        row_weight = pure_background.float()
        return (per_row * row_weight).sum() / row_weight.sum().clamp_min(1.0)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        state = targets["state_mask"]
        onset = targets["onset_heatmap"]
        offset = targets["offset_heatmap"]
        mask = targets["valid_mask"]
        state_weight = targets.get("state_weight")
        losses = {
            "state": self._state_loss(outputs["state_logit"], state, mask, weight=state_weight),
            "onset": self._focal_loss(outputs["onset_logit"], onset, mask),
            "offset": self._focal_loss(outputs["offset_logit"], offset, mask),
            "negative_peak": self._negative_peak_suppression(outputs, state, mask),
            "state_bg_topk": self._state_background_topk_loss(outputs, state, mask),
            "stft_channel_aux": self._weak_map_loss(outputs["stft_channel_logits"], state, mask),
            "region_aux": self._weak_map_loss(outputs["region_logits"], state, mask),
            "spatial_smoothness": outputs.get(
                "spatial_smoothness_loss",
                outputs["state_logit"].new_tensor(0.0),
            ),
        }
        total = (
            self.lambda_state * losses["state"]
            + self.lambda_onset * losses["onset"]
            + self.lambda_offset * losses["offset"]
            + self.lambda_neg * losses["negative_peak"]
            + self.lambda_state_bg * losses["state_bg_topk"]
            + self.channel_aux_loss_weight * losses["stft_channel_aux"]
            + self.region_aux_loss_weight * losses["region_aux"]
            + self.spatial_smoothness_weight * losses["spatial_smoothness"]
        )
        metrics = {k: float(v.detach().cpu()) for k, v in losses.items()}
        metrics["total"] = float(total.detach().cpu())
        return total, metrics


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if key == "targets":
            moved[key] = {k: v.to(device).float() for k, v in value.items()}
        elif torch.is_tensor(value):
            moved[key] = value.to(device).float()
        else:
            moved[key] = value
    return moved


def _compute_pos_weight(records: list[PatientRecord]) -> float:
    positives = float(sum(r.state_target.sum() for r in records))
    total = float(sum(r.state_target.size for r in records))
    negatives = max(total - positives, 0.0)
    if positives <= 0:
        return 2.0
    return float(np.clip(math.sqrt(negatives / positives), 1.0, 20.0))


def _train_one_epoch(
    model: TemporalStateBoundaryDetector,
    loader: DataLoader,
    criterion: StateBoundaryLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    epochs: int,
) -> dict[str, float]:
    model.train()
    sums: dict[str, float] = {}
    batches = 0
    iterator = _maybe_tqdm(
        loader,
        desc=f"train {epoch}/{epochs}",
        unit="batch",
        dynamic_ncols=True,
        leave=False,
    )
    for batch in iterator:
        batch = _move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch)
        loss, metrics = criterion(outputs, batch["targets"])
        loss.backward()
        optimizer.step()
        batches += 1
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + float(value)
        if tqdm is not None:
            iterator.set_postfix({"loss": f"{metrics['total']:.4f}"})
    return {key: value / max(batches, 1) for key, value in sums.items()}


def _evaluate_loss(
    model: TemporalStateBoundaryDetector,
    loader: DataLoader,
    criterion: StateBoundaryLoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    batches = 0
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch_to_device(batch, device)
            outputs = model(batch)
            _, metrics = criterion(outputs, batch["targets"])
            batches += 1
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.0) + float(value)
    return {key: value / max(batches, 1) for key, value in sums.items()}


def _sigmoid_np(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def _release_torch_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _make_single_chunk_batch(
    dataset: ChunkedTemporalSTFTDataset,
    record_idx: int,
    start_idx: int,
    kind: str,
) -> dict[str, Any]:
    tmp_spec = ChunkSpec(record_idx=record_idx, start_idx=start_idx, kind=kind)
    old_specs = dataset.specs
    dataset.specs = [tmp_spec]
    try:
        sample = dataset[0]
    finally:
        dataset.specs = old_specs
    batch = {}
    for key, value in sample.items():
        if key == "targets":
            batch[key] = {k: v.unsqueeze(0) for k, v in value.items()}
        elif torch.is_tensor(value):
            batch[key] = value.unsqueeze(0)
        else:
            batch[key] = value
    return batch


def eval_records(
    model: TemporalStateBoundaryDetector,
    records: list[PatientRecord],
    norm_stats: NormStats,
    chunk_len_steps: int,
    args: argparse.Namespace,
    device: torch.device,
    split: str,
    collect_spatial_maps: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    dataset = ChunkedTemporalSTFTDataset(records, [], norm_stats, chunk_len_steps, args)
    model.eval()
    predictions: dict[str, dict[str, np.ndarray]] = {}
    with torch.no_grad():
        iterator = _maybe_tqdm(
            list(enumerate(records)),
            desc=f"eval {split}",
            unit="record",
            dynamic_ncols=True,
            leave=False,
        )
        for record_idx, record in iterator:
            length = record.n_windows
            sums = {
                "state_logit": np.zeros((length,), dtype=np.float64),
                "onset_logit": np.zeros((length,), dtype=np.float64),
                "offset_logit": np.zeros((length,), dtype=np.float64),
            }
            map_sums: dict[str, np.ndarray] = {}
            counts = np.zeros((length,), dtype=np.float64)
            stride = _stride_steps(args.eval_chunk_stride_sec, record.stft_step_sec)
            for start_idx in _chunk_starts(length, chunk_len_steps, stride):
                end_idx = min(start_idx + chunk_len_steps, length)
                valid_len = max(0, end_idx - start_idx)
                if valid_len <= 0:
                    continue
                batch = _make_single_chunk_batch(dataset, record_idx, start_idx, "eval")
                batch = _move_batch_to_device(batch, device)
                outputs = model(batch)
                for key in sums:
                    logits = outputs[key][0, :valid_len].detach().cpu().numpy().astype(np.float64)
                    sums[key][start_idx:end_idx] += logits
                if collect_spatial_maps:
                    for key in ("stft_channel_logits", "region_logits"):
                        if key not in outputs:
                            continue
                        logits = outputs[key][0, :valid_len].detach().cpu().numpy().astype(np.float64)
                        if key not in map_sums:
                            map_sums[key] = np.zeros((length, logits.shape[-1]), dtype=np.float64)
                        map_sums[key][start_idx:end_idx] += logits
                counts[start_idx:end_idx] += 1.0
            counts = np.maximum(counts, 1.0)
            pred = {}
            for key, value in sums.items():
                logits = (value / counts).astype(np.float32)
                prob_key = key.replace("_logit", "_prob")
                pred[key] = logits
                pred[prob_key] = _sigmoid_np(logits)
            if collect_spatial_maps:
                for key, value in map_sums.items():
                    logits = (value / counts[:, None]).astype(np.float32)
                    prob_key = key.replace("_logits", "_prob")
                    pred[key] = logits
                    pred[prob_key] = _sigmoid_np(logits)
            predictions[record.patient_id] = pred
    return predictions


def _binary_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    labels = labels.astype(np.int64)
    probs = probs.astype(np.float32)
    pred = (probs >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    specificity = tn / (tn + fp) if tn + fp > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    auprc = math.nan
    auroc = math.nan
    if np.unique(labels).size >= 2:
        if average_precision_score is not None:
            auprc = float(average_precision_score(labels, probs))
        if roc_auc_score is not None:
            auroc = float(roc_auc_score(labels, probs))
    return {
        "auprc": auprc,
        "auroc": auroc,
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
    }


def _best_f1_threshold(labels: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    if labels.size == 0 or np.unique(labels.astype(np.int64)).size < 2:
        return 0.5, math.nan
    thresholds = np.linspace(0.01, 0.99, 99)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in thresholds:
        f1 = _binary_metrics(labels, probs, float(thr))["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, float(best_f1)


def _peaks_hit_recall(
    records: list[PatientRecord],
    predictions: dict[str, dict[str, np.ndarray]],
    prob_key: str,
    boundary_kind: str,
    threshold: float,
    tolerance_sec: float,
) -> float:
    total = 0
    hit = 0
    for record in records:
        pred = predictions.get(record.patient_id)
        if pred is None:
            continue
        probs = pred[prob_key].astype(np.float32)
        for onset, offset in record.event_intervals:
            boundary_time = float(onset if boundary_kind == "onset" else offset)
            total += 1
            near = np.abs(record.window_centers_sec - boundary_time) <= tolerance_sec
            if bool(np.any(near & (probs >= threshold))):
                hit += 1
    return hit / total if total > 0 else math.nan


def _overlap_duration(a_onset: float, a_offset: float, b_onset: float, b_offset: float) -> float:
    return max(0.0, min(a_offset, b_offset) - max(a_onset, b_onset))


def _extract_state_segments_hysteresis(
    state_prob: np.ndarray,
    centers_sec: np.ndarray,
    low_threshold: float,
    high_threshold: float,
    step_sec: float,
    min_duration_sec: float,
) -> list[tuple[int, int, float, float]]:
    low_mask = state_prob >= low_threshold
    high_mask = state_prob >= high_threshold
    segments: list[tuple[int, int, float, float]] = []
    i = 0
    n = low_mask.size
    while i < n:
        if not bool(low_mask[i]):
            i += 1
            continue
        start = i
        while i < n and bool(low_mask[i]):
            i += 1
        end = i
        if not bool(high_mask[start:end].any()):
            continue
        onset = float(centers_sec[start] - step_sec / 2.0)
        offset = float(centers_sec[end - 1] + step_sec / 2.0)
        if offset - onset >= min_duration_sec:
            segments.append((start, end, onset, offset))
    return segments


def _refine_boundary(
    centers_sec: np.ndarray,
    prob: np.ndarray,
    around_sec: float,
    search_sec: float,
    threshold: float,
) -> tuple[float, float]:
    if centers_sec.size == 0:
        return around_sec, 0.0
    mask = np.abs(centers_sec - around_sec) <= search_sec
    if not bool(mask.any()):
        idx = _nearest_time_index(centers_sec, around_sec)
        return around_sec, float(prob[idx])
    idxs = np.where(mask)[0]
    best_local = int(idxs[int(np.argmax(prob[idxs]))])
    score = float(prob[best_local])
    if score >= threshold:
        return float(centers_sec[best_local]), score
    return around_sec, score


def _merge_events(events: list[dict[str, float]], merge_gap_sec: float) -> list[dict[str, float]]:
    if not events:
        return []
    events = sorted(events, key=lambda x: (x["onset_sec"], x["offset_sec"]))
    merged = [dict(events[0])]
    for event in events[1:]:
        last = merged[-1]
        if event["onset_sec"] <= last["offset_sec"] + merge_gap_sec:
            last["offset_sec"] = max(last["offset_sec"], event["offset_sec"])
            last["duration_sec"] = max(0.0, last["offset_sec"] - last["onset_sec"])
            for key in ("event_score", "state_score", "onset_score", "offset_score"):
                last[key] = max(float(last[key]), float(event[key]))
        else:
            merged.append(dict(event))
    return merged


def postprocess_patient_events(
    record: PatientRecord,
    pred: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> list[dict[str, float]]:
    centers = record.window_centers_sec.astype(np.float64)
    step_sec = float(np.median(np.diff(record.window_starts_sec))) if record.n_windows > 1 else record.stft_step_sec
    state_prob = pred["state_prob"].astype(np.float32)
    onset_prob = pred["onset_prob"].astype(np.float32)
    offset_prob = pred["offset_prob"].astype(np.float32)
    segments = _extract_state_segments_hysteresis(
        state_prob,
        centers,
        low_threshold=args.state_threshold,
        high_threshold=args.state_high_threshold,
        step_sec=step_sec,
        min_duration_sec=args.min_event_duration_sec,
    )
    events = []
    for start_idx, end_idx, coarse_onset, coarse_offset in segments:
        onset_sec, onset_score = _refine_boundary(
            centers, onset_prob, coarse_onset, args.boundary_refine_sec, args.onset_peak_threshold
        )
        offset_sec, offset_score = _refine_boundary(
            centers, offset_prob, coarse_offset, args.boundary_refine_sec, args.offset_peak_threshold
        )
        if offset_sec <= onset_sec:
            onset_sec = coarse_onset
            offset_sec = coarse_offset
        state_score = float(state_prob[start_idx:end_idx].max()) if end_idx > start_idx else 0.0
        event_score = float(max(state_score, 0.5 * (onset_score + offset_score)))
        events.append({
            "onset_sec": float(onset_sec),
            "offset_sec": float(offset_sec),
            "duration_sec": float(max(0.0, offset_sec - onset_sec)),
            "event_score": event_score,
            "state_score": state_score,
            "onset_score": float(onset_score),
            "offset_score": float(offset_score),
        })
    events = _merge_events(events, args.merge_gap_sec)
    filtered = []
    for ev in events:
        if ev["event_score"] >= args.final_event_score_threshold:
            filtered.append(ev)
    return filtered


def _evaluate_events(
    records: list[PatientRecord],
    predictions: dict[str, dict[str, np.ndarray]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, list[dict[str, float]]]]:
    total_true = 0
    total_hit = 0
    short_true = 0
    short_hit = 0
    long_true = 0
    long_hit = 0
    total_pred = 0
    total_fp = 0
    total_hours = 0.0
    per_patient: dict[str, dict[str, Any]] = {}
    pred_events_by_patient: dict[str, list[dict[str, float]]] = {}

    for record in records:
        pred = predictions.get(record.patient_id)
        if pred is None:
            continue
        pred_events = postprocess_patient_events(record, pred, args)
        pred_events_by_patient[record.patient_id] = pred_events
        true_events = record.event_intervals
        true_hit = [False] * len(true_events)
        pred_hit = [False] * len(pred_events)
        for pred_idx, pred_event in enumerate(pred_events):
            for true_idx, (true_onset, true_offset) in enumerate(true_events):
                overlap = _overlap_duration(
                    pred_event["onset_sec"],
                    pred_event["offset_sec"],
                    float(true_onset),
                    float(true_offset),
                )
                if overlap >= args.event_match_min_overlap_sec:
                    pred_hit[pred_idx] = True
                    true_hit[true_idx] = True

        patient_true = len(true_events)
        patient_hit = int(sum(true_hit))
        patient_pred = len(pred_events)
        patient_fp = patient_pred - int(sum(pred_hit))
        duration_hour = record.duration_sec / 3600.0 if record.duration_sec > 0 else 0.0
        per_patient[record.patient_id] = {
            "true_events": patient_true,
            "hit_events": patient_hit,
            "missed_events": patient_true - patient_hit,
            "predicted_events": patient_pred,
            "false_positive_events": patient_fp,
            "event_recall": patient_hit / patient_true if patient_true > 0 else math.nan,
            "false_positive_events_per_hour": patient_fp / duration_hour if duration_hour > 0 else math.nan,
            "duration_sec": record.duration_sec,
        }

        for idx, (onset, offset) in enumerate(true_events):
            is_short = float(offset - onset) <= args.short_event_threshold_sec
            if is_short:
                short_true += 1
                short_hit += int(true_hit[idx])
            else:
                long_true += 1
                long_hit += int(true_hit[idx])
        total_true += patient_true
        total_hit += patient_hit
        total_pred += patient_pred
        total_fp += patient_fp
        total_hours += duration_hour

    metrics = {
        "true_events": int(total_true),
        "hit_events": int(total_hit),
        "missed_events": int(total_true - total_hit),
        "predicted_events": int(total_pred),
        "false_positive_events": int(total_fp),
        "event_recall": total_hit / total_true if total_true > 0 else math.nan,
        "event_precision": (total_pred - total_fp) / total_pred if total_pred > 0 else math.nan,
        "false_positive_events_per_hour": total_fp / total_hours if total_hours > 0 else math.nan,
        "false_positive_events_per_recording": total_fp / len(records) if records else math.nan,
        "short_seizure_recall": short_hit / short_true if short_true > 0 else math.nan,
        "long_seizure_recall": long_hit / long_true if long_true > 0 else math.nan,
        "short_true_events": int(short_true),
        "long_true_events": int(long_true),
        "total_duration_hours": float(total_hours),
    }
    return metrics, per_patient, pred_events_by_patient


def evaluate_split(
    split: str,
    records: list[PatientRecord],
    predictions: dict[str, dict[str, np.ndarray]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, list[dict[str, float]]]]:
    labels = []
    probs = []
    for record in records:
        pred = predictions.get(record.patient_id)
        if pred is None:
            continue
        labels.append(record.state_target.astype(np.int64))
        probs.append(pred["state_prob"].astype(np.float32))
    if labels:
        y = np.concatenate(labels)
        p = np.concatenate(probs)
    else:
        y = np.asarray([], dtype=np.int64)
        p = np.asarray([], dtype=np.float32)
    state_metrics = _binary_metrics(y, p, args.state_threshold)
    best_thr, best_f1 = _best_f1_threshold(y, p)
    state_metrics["best_threshold"] = best_thr
    state_metrics["f1_at_best_threshold"] = best_f1
    onset_recall = _peaks_hit_recall(
        records,
        predictions,
        "onset_prob",
        "onset",
        args.onset_peak_threshold,
        args.boundary_match_tolerance_sec,
    )
    offset_recall = _peaks_hit_recall(
        records,
        predictions,
        "offset_prob",
        "offset",
        args.offset_peak_threshold,
        args.boundary_match_tolerance_sec,
    )
    event_metrics, per_patient, events = _evaluate_events(records, predictions, args)
    return {
        "split": split,
        "state_metrics": state_metrics,
        "onset_peak_detection_recall": onset_recall,
        "offset_peak_detection_recall": offset_recall,
        "event_metrics": event_metrics,
        "per_patient": per_patient,
    }, events


def _write_window_predictions(
    fold_out: Path,
    split: str,
    records: list[PatientRecord],
    predictions: dict[str, dict[str, np.ndarray]],
) -> None:
    out_dir = fold_out / PREDICTION_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "patient_id",
        "window_index",
        "start_time_sec",
        "center_time_sec",
        "state_target",
        "state_prob",
        "onset_prob",
        "offset_prob",
        "state_logit",
        "onset_logit",
        "offset_logit",
        "stft_channel_peak_prob",
        "channel_support_count",
        "region_peak_prob",
        "dominant_region",
    ]
    for record in records:
        pred = predictions.get(record.patient_id)
        if pred is None:
            continue
        path = out_dir / f"{record.patient_id}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            for i in range(record.n_windows):
                stft_channel = pred.get("stft_channel_prob")
                region = pred.get("region_prob")
                stft_peak = float(stft_channel[i].max()) if stft_channel is not None else math.nan
                channel_support = 0.0
                if stft_channel is not None:
                    channel_support += float((stft_channel[i] >= 0.5).sum())
                if region is not None and region.shape[1] > 0:
                    region_idx = int(np.argmax(region[i]))
                    region_peak = float(region[i, region_idx])
                    dominant_region = REGION_NAMES[region_idx] if region_idx < len(REGION_NAMES) else str(region_idx)
                else:
                    region_peak = math.nan
                    dominant_region = ""
                writer.writerow([
                    record.patient_id,
                    int(record.window_index[i]),
                    float(record.window_starts_sec[i]),
                    float(record.window_centers_sec[i]),
                    int(record.state_target[i]),
                    float(pred["state_prob"][i]),
                    float(pred["onset_prob"][i]),
                    float(pred["offset_prob"][i]),
                    float(pred["state_logit"][i]),
                    float(pred["onset_logit"][i]),
                    float(pred["offset_logit"][i]),
                    stft_peak,
                    channel_support,
                    region_peak,
                    dominant_region,
                ])


def _write_event_csvs(
    fold_out: Path,
    split: str,
    events_by_patient: dict[str, list[dict[str, float]]],
    records: list[PatientRecord],
    args: argparse.Namespace,
) -> None:
    out_dir = fold_out / EVENT_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    true_by_pid = {record.patient_id: record.event_intervals for record in records}
    fields = [
        "patient_id",
        "onset_sec",
        "offset_sec",
        "duration_sec",
        "event_score",
        "state_score",
        "onset_score",
        "offset_score",
        "matched_true",
        "best_overlap_sec",
    ]
    for patient_id, events in events_by_patient.items():
        true_events = true_by_pid.get(patient_id, np.empty((0, 2), dtype=np.float64))
        with (out_dir / f"{patient_id}_events.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            for event in events:
                best_overlap = 0.0
                for true_onset, true_offset in true_events:
                    best_overlap = max(
                        best_overlap,
                        _overlap_duration(
                            event["onset_sec"],
                            event["offset_sec"],
                            float(true_onset),
                            float(true_offset),
                        ),
                    )
                writer.writerow([
                    patient_id,
                    float(event["onset_sec"]),
                    float(event["offset_sec"]),
                    float(event["duration_sec"]),
                    float(event["event_score"]),
                    float(event["state_score"]),
                    float(event["onset_score"]),
                    float(event["offset_score"]),
                    int(best_overlap >= args.event_match_min_overlap_sec),
                    float(best_overlap),
                ])


def _checkpoint_payload(
    model: TemporalStateBoundaryDetector,
    args: argparse.Namespace,
    epoch: int,
    model_kwargs: dict[str, Any],
    chunk_len_steps: int,
    monitor_score: float,
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "model_kwargs": _json_safe(model_kwargs),
        "chunk_len_steps": int(chunk_len_steps),
        "monitor_score": float(monitor_score),
        "config": _json_safe(vars(args)),
    }


def _epoch_checkpoint_path(fold_out: Path, epoch: int) -> Path:
    return fold_out / EPOCH_CHECKPOINT_TEMPLATE.format(epoch=int(epoch))


def _select_best_eval_checkpoint(fold_out: Path, trained_epochs: list[int]) -> tuple[Path, int]:
    if not trained_epochs:
        raise RuntimeError("没有可用于评估的 epoch checkpoint。")
    best_path: Path | None = None
    best_epoch = -1
    best_score = -math.inf
    for epoch in trained_epochs:
        path = _epoch_checkpoint_path(fold_out, epoch)
        if not path.exists():
            continue
        ckpt = torch.load(path, map_location="cpu")
        score = float(ckpt.get("monitor_score", -math.inf))
        score = score if math.isfinite(score) else -math.inf
        if best_path is None or score > best_score:
            best_path = path
            best_epoch = int(epoch)
            best_score = score
    if best_path is None:
        raise RuntimeError("没有找到可用于评估的 epoch checkpoint。")
    print(f"[temporal best checkpoint] epoch={best_epoch} val_AUPRC={best_score:.6f}")
    return best_path, best_epoch


def _sample_weights(specs: list[ChunkSpec], args: argparse.Namespace) -> torch.Tensor:
    by_kind = {
        "seizure_onset": args.sample_weight_onset,
        "seizure_inside": args.sample_weight_inside,
        "seizure_middle": args.sample_weight_middle,
        "seizure_offset": args.sample_weight_offset,
        "short_seizure": args.sample_weight_short,
        "background": args.sample_weight_background,
    }
    return torch.as_tensor([float(by_kind.get(spec.kind, 1.0)) for spec in specs], dtype=torch.double)


def _build_epoch_train_loader(
    train_records: list[PatientRecord],
    norm_stats: NormStats,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[DataLoader, list[ChunkSpec], int]:
    train_specs, chunk_len_steps = _build_chunk_specs(train_records, args)
    train_dataset = ChunkedTemporalSTFTDataset(train_records, train_specs, norm_stats, chunk_len_steps, args)
    sampler = WeightedRandomSampler(
        weights=_sample_weights(train_specs, args),
        num_samples=len(train_specs),
        replacement=True,
    )
    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=args.num_workers > 0,
    )
    return loader, train_specs, chunk_len_steps


def _build_eval_loader(
    records: list[PatientRecord],
    norm_stats: NormStats,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[DataLoader, int]:
    specs, chunk_len_steps = _build_chunk_specs(records, args)
    dataset = ChunkedTemporalSTFTDataset(records, specs, norm_stats, chunk_len_steps, args)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )
    return loader, chunk_len_steps


def _channels_by_modality(norm_stats: NormStats) -> dict[str, int]:
    return {mod: int(norm_stats.by_modality[mod].shape_tail[0]) for mod in MODALITIES}


def _prepare_fold_data(
    fold: int,
    args: argparse.Namespace,
) -> tuple[dict[str, list[PatientRecord]], NormStats, int, dict[str, Any]]:
    fold_dir = args.split_dir / f"{FOLD_DIR_PREFIX}{fold}"
    norm_stats = NormStats.load(fold_dir / NORM_STATS_FILE)
    paths_by_pid = _scan_converted_paths(args.data_dir)
    event_intervals_by_pid = _load_event_intervals_csv(args.event_csv)
    split_to_patients = _load_split_patients(args.split_dir, fold)
    active_splits = {"train", "val", *EVALUATION_SPLITS}
    split_to_patients = {
        split: patients
        for split, patients in split_to_patients.items()
        if split in active_splits
    }
    if int(args.max_patients_per_split) > 0:
        split_to_patients = {
            split: patients[: int(args.max_patients_per_split)]
            for split, patients in split_to_patients.items()
        }
    record_sets = {
        split: _load_records_for_split(split, patients, paths_by_pid, event_intervals_by_pid, args)
        for split, patients in split_to_patients.items()
    }
    train_records = record_sets["train"]
    if not train_records:
        raise RuntimeError(f"fold_{fold} 训练集为空。")
    base_step_sec = float(np.median([
        np.median(np.diff(r.window_starts_sec)) if r.n_windows > 1 else r.stft_step_sec
        for r in train_records
    ]))
    chunk_len_steps = _chunk_len_steps(args.chunk_len_sec, args.stft_win_sec, args.stft_step_sec)
    metadata = {
        "fold": int(fold),
        "record_counts": {split: len(records) for split, records in record_sets.items()},
        "window_counts": {
            split: int(sum(record.n_windows for record in records))
            for split, records in record_sets.items()
        },
        "event_counts": {
            split: int(sum(record.event_intervals.shape[0] for record in records))
            for split, records in record_sets.items()
        },
        "chunk_len_steps": int(chunk_len_steps),
        "channels_by_modality": _channels_by_modality(norm_stats),
        "stft_channel_names": _prefixed_stft_channel_names(_channels_by_modality(norm_stats)),
        "region_names": list(REGION_NAMES),
        "norm_eps": float(norm_stats.eps),
        "norm_sigma_floor": float(norm_stats.sigma_floor),
    }
    return record_sets, norm_stats, chunk_len_steps, metadata


def train_one_fold(fold: int, args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    fold_out = args.output_dir / f"{FOLD_DIR_PREFIX}{fold}" / "temporal_state_boundary_detector"
    fold_out.mkdir(parents=True, exist_ok=True)
    record_sets, norm_stats, chunk_len_steps, metadata = _prepare_fold_data(fold, args)
    train_records = record_sets["train"]
    val_records = record_sets["val"]

    model_kwargs = {
        "channels_by_modality": _channels_by_modality(norm_stats),
        "embed_dim": int(args.embed_dim),
        "hidden_dim": int(args.hidden_dim),
        "eeg_base_channels": int(args.eeg_base_channels),
        "aux_base_channels": int(args.aux_base_channels),
        "dropout": float(args.dropout),
        "aux_scale": float(args.aux_scale),
        "tcn_dilations": _parse_int_list(args.tcn_dilations),
        "spatial_aggregator": str(args.spatial_aggregator),
    }
    model = TemporalStateBoundaryDetector(**model_kwargs).to(device)
    pos_weight = _compute_pos_weight(train_records)
    criterion = StateBoundaryLoss(
        pos_weight=pos_weight,
        lambda_state=args.lambda_state,
        lambda_onset=args.lambda_onset,
        lambda_offset=args.lambda_offset,
        lambda_neg=args.lambda_neg,
        lambda_state_bg=args.lambda_state_bg,
        state_bg_topk=args.state_bg_topk,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        channel_aux_loss_weight=args.channel_aux_loss_weight,
        region_aux_loss_weight=args.region_aux_loss_weight,
        spatial_smoothness_weight=args.spatial_smoothness_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_min=args.lr * 0.01,
    )

    config = {
        "args": _json_safe(vars(args)),
        "metadata": metadata,
        "model_kwargs": _json_safe(model_kwargs),
        "pos_weight": float(pos_weight),
    }
    (fold_out / CONFIG_FILE).write_text(
        json.dumps(_json_safe(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    log_fields = [
        "epoch",
        "train_loss",
        "train_state",
        "train_onset",
        "train_offset",
        "train_negative_peak",
        "train_state_bg_topk",
        "train_stft_channel_aux",
        "train_region_aux",
        "train_spatial_smoothness",
        "val_loss",
        "val_state_auprc",
        "val_state_auroc",
        "val_state_f1",
        "val_state_f1_best",
        "val_onset_peak_recall",
        "val_offset_peak_recall",
        "val_event_recall",
        "val_fp_events_per_hour",
        "val_short_recall",
        "val_long_recall",
        "lr",
    ]
    with (fold_out / TRAIN_LOG_FILE).open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(log_fields)

    print(
        f"[temporal fold {fold}] device={device} train_records={len(train_records)} "
        f"val_records={len(val_records)} chunk_len_steps={chunk_len_steps} pos_weight={pos_weight:.3f}"
    )
    print(f"[temporal fold {fold}] model params={sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    early_stop_reference_score = -math.inf
    no_improve = 0
    trained_epochs: list[int] = []
    for epoch in range(1, args.epochs + 1):
        args._epoch = epoch
        loader, train_specs, chunk_len_steps = _build_epoch_train_loader(
            train_records,
            norm_stats,
            args,
            device,
        )
        train_metrics = _train_one_epoch(model, loader, criterion, optimizer, device, epoch, args.epochs)
        val_loader, _ = _build_eval_loader(val_records, norm_stats, args, device)
        val_loss_metrics = _evaluate_loss(model, val_loader, criterion, device)
        val_predictions = eval_records(
            model, val_records, norm_stats, chunk_len_steps, args, device, split="val", collect_spatial_maps=False
        )
        val_result, _ = evaluate_split("val", val_records, val_predictions, args)
        state_metrics = val_result["state_metrics"]
        event_metrics = val_result["event_metrics"]
        early_stop_score = float(state_metrics["auprc"])
        early_stop_score = early_stop_score if math.isfinite(early_stop_score) else -math.inf
        improved = early_stop_score > early_stop_reference_score
        if improved:
            early_stop_reference_score = early_stop_score
            no_improve = 0
        else:
            no_improve += 1
        checkpoint_payload = _checkpoint_payload(model, args, epoch, model_kwargs, chunk_len_steps, early_stop_score)
        torch.save(
            checkpoint_payload,
            _epoch_checkpoint_path(fold_out, epoch),
        )
        torch.save(
            checkpoint_payload,
            fold_out / LAST_CHECKPOINT,
        )
        trained_epochs.append(epoch)
        row = [
            epoch,
            train_metrics.get("total", math.nan),
            train_metrics.get("state", math.nan),
            train_metrics.get("onset", math.nan),
            train_metrics.get("offset", math.nan),
            train_metrics.get("negative_peak", math.nan),
            train_metrics.get("state_bg_topk", math.nan),
            train_metrics.get("stft_channel_aux", math.nan),
            train_metrics.get("region_aux", math.nan),
            train_metrics.get("spatial_smoothness", math.nan),
            val_loss_metrics.get("total", math.nan),
            state_metrics["auprc"],
            state_metrics["auroc"],
            state_metrics["f1"],
            state_metrics["f1_at_best_threshold"],
            val_result["onset_peak_detection_recall"],
            val_result["offset_peak_detection_recall"],
            event_metrics["event_recall"],
            event_metrics["false_positive_events_per_hour"],
            event_metrics["short_seizure_recall"],
            event_metrics["long_seizure_recall"],
            float(optimizer.param_groups[0]["lr"]),
        ]
        with (fold_out / TRAIN_LOG_FILE).open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(row)
        print(
            f"[temporal epoch {epoch:03d}] loss={train_metrics.get('total', math.nan):.6f} "
            f"val_loss={val_loss_metrics.get('total', math.nan):.6f} "
            f"val_AUPRC={state_metrics['auprc']:.6f} F1={state_metrics['f1']:.4f} "
            f"onsetR={val_result['onset_peak_detection_recall']:.4f} "
            f"offsetR={val_result['offset_peak_detection_recall']:.4f} "
            f"eventR={event_metrics['event_recall']:.4f} "
            f"FP/h={event_metrics['false_positive_events_per_hour']:.4f}"
        )
        scheduler.step()
        del val_loader
        del val_loss_metrics
        del val_predictions
        _release_torch_cache(device)
        if args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
            print(f"[temporal early stop] 连续 {no_improve} 轮无改善。")
            break

    eval_checkpoint, eval_epoch = _select_best_eval_checkpoint(fold_out, trained_epochs)
    report = _evaluate_selected_checkpoint(fold, args, device, checkpoint_path=eval_checkpoint)
    report["eval_epoch"] = int(eval_epoch)
    (fold_out / REPORT_FILE).write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[temporal fold {fold} done] eval_epoch={eval_epoch} output={fold_out}")
    return report


def _evaluate_selected_checkpoint(
    fold: int,
    args: argparse.Namespace,
    device: torch.device,
    checkpoint_path: Path,
) -> dict[str, Any]:
    fold_out = args.output_dir / f"{FOLD_DIR_PREFIX}{fold}" / "temporal_state_boundary_detector"
    fold_out.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_path
    if not ckpt_path.exists():
        raise RuntimeError(f"验证 checkpoint 不存在：{ckpt_path}")
    record_sets, norm_stats, chunk_len_steps, metadata = _prepare_fold_data(fold, args)
    ckpt = torch.load(ckpt_path, map_location=device)
    model_kwargs = dict(ckpt["model_kwargs"])
    model = TemporalStateBoundaryDetector(**model_kwargs).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    chunk_len_steps = int(ckpt.get("chunk_len_steps", chunk_len_steps))

    evaluation_record_sets = {
        split: record_sets[split]
        for split in EVALUATION_SPLITS
        if split in record_sets and record_sets[split]
    }
    split_results: dict[str, Any] = {}
    for split, records in evaluation_record_sets.items():
        predictions = eval_records(
            model,
            records,
            norm_stats,
            chunk_len_steps,
            args,
            device,
            split=split,
            collect_spatial_maps=False,
        )
        result, events = evaluate_split(split, records, predictions, args)
        split_results[split] = result
        _write_window_predictions(fold_out, split, records, predictions)
        _write_event_csvs(fold_out, split, events, records, args)
        _release_torch_cache(device)
    report = {
        "mode": "validation",
        "checkpoint": str(ckpt_path),
        "fold": int(fold),
        "metadata": metadata,
        "results": split_results,
    }
    return report


def _run_conversion_if_requested(args: argparse.Namespace) -> None:
    needs_conversion = bool(args.convert_source_npz) or not args.data_dir.exists()
    if not needs_conversion:
        return
    if args.source_npz_dir is None:
        raise RuntimeError("自动转换需要提供 --source-npz-dir。")
    if args.data_dir is None:
        raise RuntimeError("自动转换需要提供 --data-dir。")
    if not args.source_npz_dir.exists():
        raise RuntimeError(f"原始 STFT NPZ 目录不存在：{args.source_npz_dir}")
    if args.source_npz_dir.resolve() == args.data_dir.resolve():
        raise RuntimeError("--data-dir 不能和 --source-npz-dir 相同。")
    convert_script = Path(__file__).resolve().parents[1] / "preprocessing" / "convert_npz_to_npy_multimodal.py"
    if not convert_script.exists():
        raise RuntimeError(f"缺少转换脚本：{convert_script}")
    cmd = [
        sys.executable,
        str(convert_script),
        "--input-dir",
        str(args.source_npz_dir),
        "--output-dir",
        str(args.data_dir),
    ]
    if args.force_reconvert:
        cmd.append("--no-skip-existing")
    print(f"[info] 转换 STFT NPZ -> NPY/META：{args.source_npz_dir} -> {args.data_dir}")
    subprocess.run(cmd, check=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a temporal state-boundary seizure detector from continuous multimodal STFT chunks."
    )
    parser.add_argument("--source-npz-dir", type=Path, default=DEFAULT_SOURCE_NPZ_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="converted *_X.npy/*_meta.npz 目录。")
    parser.add_argument("--event-csv", type=Path, default=None, help="事件区间 CSV，字段为 patient_id,onset_sec,offset_sec；提供后优先于事件 NPZ。")
    parser.add_argument("--event-npz-dir", type=Path, default=DEFAULT_EVENT_NPZ_DIR, help="包含 onset/offset event_intervals 的患者级 NPZ 目录。")
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--folds", type=str, default="0")
    parser.add_argument("--only-fold0", type=_bool_arg, default=True)
    parser.add_argument("--convert-source-npz", type=_bool_arg, default=False)
    parser.add_argument("--force-reconvert", type=_bool_arg, default=False)
    parser.add_argument("--keep-converted", action="store_true", help="保留本次自动生成的 converted STFT 目录。")
    parser.add_argument("--event-file-template", type=str, default="{patient_id}_{event_modality}.npz")
    parser.add_argument("--event-modality", type=str, default="EEG_raw")
    parser.add_argument("--event-key", type=str, default="event_intervals")
    parser.add_argument("--missing-modality-mode", choices=["error", "zero"], default="error")
    parser.add_argument("--stft-win-sec", type=float, default=4.0)
    parser.add_argument("--stft-step-sec", type=float, default=2.0)
    parser.add_argument("--chunk-len-sec", type=float, default=128.0)
    parser.add_argument("--chunk-stride-sec", type=float, default=32.0)
    parser.add_argument("--eval-chunk-stride-sec", type=float, default=16.0)
    parser.add_argument("--train-chunk-crop", type=_bool_arg, default=True)
    parser.add_argument("--crop-len-sec", type=str, default="32,48,64,96,128")
    parser.add_argument("--crop-len-probs", type=str, default="0.10,0.15,0.20,0.15,0.40")
    parser.add_argument("--background-crop-prob", type=float, default=0.25)
    parser.add_argument("--event-inside-views-per-event", type=int, default=3)
    parser.add_argument("--short-event-threshold-sec", type=float, default=5.0)
    parser.add_argument("--heatmap-sigma-sec", type=float, default=2.0)
    parser.add_argument("--window-starts-tolerance-sec", type=float, default=1e-3)
    parser.add_argument("--sample-weight-onset", type=float, default=3.0)
    parser.add_argument("--sample-weight-inside", type=float, default=2.0)
    parser.add_argument("--sample-weight-middle", type=float, default=2.0)
    parser.add_argument("--sample-weight-offset", type=float, default=3.0)
    parser.add_argument("--sample-weight-short", type=float, default=6.0)
    parser.add_argument("--sample-weight-background", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--eeg-base-channels", type=int, default=16)
    parser.add_argument("--aux-base-channels", type=int, default=8)
    parser.add_argument("--aux-scale", type=float, default=0.5)
    parser.add_argument("--tcn-dilations", type=str, default="1,2,4,8,16,32")
    parser.add_argument("--spatial-aggregator", choices=["graph_region"], default="graph_region")
    parser.add_argument("--lambda-state", type=float, default=1.0)
    parser.add_argument("--lambda-onset", type=float, default=0.5)
    parser.add_argument("--lambda-offset", type=float, default=0.5)
    parser.add_argument("--lambda-neg", type=float, default=0.20)
    parser.add_argument("--lambda-state-bg", type=float, default=1.0)
    parser.add_argument("--state-bg-topk", type=int, default=8)
    parser.add_argument("--channel-aux-loss-weight", type=float, default=0.15)
    parser.add_argument("--region-aux-loss-weight", type=float, default=0.15)
    parser.add_argument("--spatial-smoothness-weight", type=float, default=0.01)
    parser.add_argument("--focal-alpha", type=float, default=0.65)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--state-threshold", type=float, default=0.25)
    parser.add_argument("--state-high-threshold", type=float, default=0.45)
    parser.add_argument("--onset-peak-threshold", type=float, default=0.3)
    parser.add_argument("--offset-peak-threshold", type=float, default=0.3)
    parser.add_argument("--final-event-score-threshold", type=float, default=0.50)
    parser.add_argument("--boundary-refine-sec", type=float, default=8.0)
    parser.add_argument("--boundary-match-tolerance-sec", type=float, default=6.0)
    parser.add_argument("--min-event-duration-sec", type=float, default=2.0)
    parser.add_argument("--merge-gap-sec", type=float, default=1.0)
    parser.add_argument("--event-match-min-overlap-sec", type=float, default=0.1)
    parser.add_argument("--early-stop-patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-patients-per-split", type=int, default=0)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    for name in ("data_dir", "split_dir", "output_dir"):
        if getattr(args, name) is None:
            raise RuntimeError(
                f"缺少 {name}，请显式提供 --{name.replace('_', '-')}。"
            )
    if args.event_csv is None and args.event_npz_dir is None:
        print("[warn] 未提供 --event-csv 或 --event-npz-dir；仅当 converted meta 内已有 event_intervals 时才能继续。")
    if args.batch_size <= 0:
        raise RuntimeError("--batch-size 必须为正数。")
    if args.epochs <= 0:
        raise RuntimeError("--epochs 必须为正数。")
    if args.num_workers < 0:
        raise RuntimeError("--num-workers 不能为负数。")
    if args.max_patients_per_split < 0:
        raise RuntimeError("--max-patients-per-split 不能为负数。")
    for name in ("stft_win_sec", "stft_step_sec", "chunk_len_sec", "chunk_stride_sec", "eval_chunk_stride_sec"):
        if float(getattr(args, name)) <= 0:
            raise RuntimeError(f"--{name.replace('_', '-')} 必须为正数。")
    if args.event_inside_views_per_event < 0:
        raise RuntimeError("--event-inside-views-per-event 不能为负数。")
    crop_lens = [float(x.strip()) for x in str(args.crop_len_sec).split(",") if x.strip()]
    crop_probs = [float(x.strip()) for x in str(args.crop_len_probs).split(",") if x.strip()]
    if not crop_lens:
        raise RuntimeError("--crop-len-sec 不能为空。")
    if len(crop_lens) != len(crop_probs):
        raise RuntimeError("--crop-len-sec 和 --crop-len-probs 数量必须一致。")
    if any(x <= 0 for x in crop_lens):
        raise RuntimeError("--crop-len-sec 必须全部为正数。")
    if any(x < 0 for x in crop_probs) or sum(crop_probs) <= 0:
        raise RuntimeError("--crop-len-probs 必须为非负数，且总和大于 0。")
    if args.background_crop_prob < 0:
        raise RuntimeError("--background-crop-prob 不能为负数。")
    if args.min_event_duration_sec < 0:
        raise RuntimeError("--min-event-duration-sec 不能为负数。")
    for name in ("embed_dim", "hidden_dim", "eeg_base_channels", "aux_base_channels"):
        if int(getattr(args, name)) <= 0:
            raise RuntimeError(f"--{name.replace('_', '-')} 必须为正数。")
    for name in ("channel_aux_loss_weight", "region_aux_loss_weight", "spatial_smoothness_weight"):
        if float(getattr(args, name)) < 0:
            raise RuntimeError(f"--{name.replace('_', '-')} 不能为负数。")
    _parse_int_list(args.tcn_dilations)


def main() -> None:
    args = _build_parser().parse_args()
    _validate_args(args)
    _run_conversion_if_requested(args)
    _set_seed(args.seed)
    device = _resolve_device(args.device)
    folds = [0] if args.only_fold0 else _parse_folds(args.folds, args.split_dir)
    print(f"[info] mode=train device={device} folds={folds}")
    reports: dict[str, Any] = {}
    for fold in folds:
        reports[f"fold_{fold}"] = train_one_fold(fold, args, device)
    if len(reports) > 1:
        summary_path = args.output_dir / "temporal_state_boundary_detector_summary.json"
        summary_path.write_text(json.dumps(_json_safe(reports), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] summary={summary_path}")


if __name__ == "__main__":
    main()
