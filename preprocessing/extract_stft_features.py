"""
Part3:SFTF转换(正式版)
从每个患者六个模态 NPZ 文件中分别提取 STFT 特征。

输入 NPZ 必须包含：
# - EEG_avg data: shape = (19, n_samples), sfreq = 500 Hz
# - EEG_long data: shape = (18, n_samples), sfreq = 500 Hz
# - EEG_tran data: shape = (18, n_samples), sfreq = 500 Hz
# - EEG_raw  data: shape = (19, n_samples), sfreq = 500 Hz
# - ECG data: shape = (1, n_samples), sfreq = 500 Hz
# - EMG data: shape = (2, n_samples), sfreq = 2000 Hz

脚本进行SFTF,每个通道分别计算 STFT, 并堆叠为 (windows, channels, F, T) 幅值谱张量
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.signal import stft

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


BASE_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_INPUT_DIR = BASE_DIR / "npz_for_STFT"
DEFAULT_OUTPUT_DIR = BASE_DIR / "STFT"
DEFAULT_REQUIRED_SFREQ = 500.0
DEFAULT_EMG_REQUIRED_SFREQ = 2000.0
EXPECTED_CHANNELS_BY_MODALITY = {
    "EEG_AVG": 19,
    "EEG_LONG": 18,
    "EEG_TRAN": 18,
    "EEG_RAW": 19,
    "ECG": 1,
    "EMG": 2,
}
FREQ_MAX_BY_MODALITY = {
    "EEG_AVG": 70.0,
    "EEG_LONG": 70.0,
    "EEG_TRAN": 70.0,
    "EEG_RAW": 70.0,
    "ECG": 40.0,
    "EMG": 200.0,
}
DEFAULT_LOG_FILENAME = "extract_stft_features.log"


# 保存单个患者 NPZ 读取后的数据和元信息。
@dataclass
class PatientRecord:
    data: np.ndarray
    sfreq: float
    ch_names: np.ndarray
    patient_id: str
    modality: str
    event_intervals: np.ndarray
    source_path: Path


# 初始化日志系统，同时输出到控制台和 STFT 目录下的日志文件。
def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("extract_stft_features")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


# 读取单个患者模态 NPZ，并把缺失的 patient_id / event_intervals 按约定补齐。
def load_npz(npz_path: Path) -> PatientRecord:
    """Load a patient-level modality NPZ file and normalize optional metadata."""
    with np.load(npz_path, allow_pickle=True) as npz:
        missing_required = [key for key in ("data", "sfreq", "ch_names", "modality") if key not in npz.files]
        if missing_required:
            raise ValueError(f"missing required fields: {missing_required}")

        data = np.asarray(npz["data"], dtype=np.float32)
        sfreq = float(np.asarray(npz["sfreq"]).item())
        ch_names = np.asarray(npz["ch_names"]).astype(str)

        if "patient_id" in npz.files:
            patient_id = str(np.asarray(npz["patient_id"]).item())
        else:
            patient_id = npz_path.stem

        modality = str(np.asarray(npz["modality"]).item()).upper()

        if "event_intervals" in npz.files:
            event_intervals = np.asarray(npz["event_intervals"], dtype=np.float64)
        else:
            event_intervals = np.empty((0, 2), dtype=np.float64)

    event_intervals = normalize_event_intervals(event_intervals)
    return PatientRecord(
        data=data,
        sfreq=sfreq,
        ch_names=ch_names,
        patient_id=patient_id,
        modality=modality,
        event_intervals=event_intervals,
        source_path=npz_path,
    )


# 将事件区间整理成标准的 (n_events, 2) 秒级数组，并丢弃非法区间。
def normalize_event_intervals(event_intervals: np.ndarray) -> np.ndarray:
    """Return event intervals as a clean (n_events, 2) seconds array."""
    if event_intervals.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    event_intervals = np.asarray(event_intervals, dtype=np.float64)
    if event_intervals.ndim == 1:
        if event_intervals.shape[0] != 2:
            raise ValueError(f"event_intervals must have 2 columns, got shape {event_intervals.shape}")
        event_intervals = event_intervals.reshape(1, 2)

    if event_intervals.ndim != 2 or event_intervals.shape[1] != 2:
        raise ValueError(f"event_intervals must have shape (n_events, 2), got {event_intervals.shape}")

    valid = np.isfinite(event_intervals).all(axis=1)
    valid &= event_intervals[:, 1] > event_intervals[:, 0]
    return event_intervals[valid].astype(np.float64, copy=False)


# 核查患者模态数据是否满足 STFT 输入要求。
def validate_record(
    record: PatientRecord,
    required_sfreq: float = DEFAULT_REQUIRED_SFREQ,
) -> None:
    """Validate only the agreed hard requirements before STFT extraction."""
    if record.modality not in EXPECTED_CHANNELS_BY_MODALITY:
        raise ValueError(f"unknown modality={record.modality!r}, source={record.source_path}")
    n_channels = EXPECTED_CHANNELS_BY_MODALITY[record.modality]
    expected_sfreq = DEFAULT_EMG_REQUIRED_SFREQ if record.modality == "EMG" else required_sfreq
    if record.data.ndim != 2:
        raise ValueError(f"data must be 2-D, got shape {record.data.shape}")
    if record.data.shape[0] != n_channels:
        raise ValueError(f"{record.modality} data must have {n_channels} channels, got {record.data.shape[0]}")
    if len(record.ch_names) != n_channels:
        raise ValueError(f"{record.modality} ch_names length must be {n_channels}, got {len(record.ch_names)}")
    if abs(record.sfreq - expected_sfreq) > 1e-6:
        raise ValueError(f"{record.modality} sfreq must be {expected_sfreq:g} Hz, got {record.sfreq:g} Hz")


# 按滑动窗口切分连续数据，只保留完整窗口，尾部不足 4 秒的片段直接丢弃。
def make_windows(
    data: np.ndarray,
    sfreq: float,
    window_size_sec: float,
    step_size_sec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slice continuous data into complete sliding windows with one fixed step.

    Returns:
        windows: shape = (n_windows, n_channels, window_samples)
        window_starts_sec: shape = (n_windows,)
    """
    window_samples = int(round(window_size_sec * sfreq))
    step_samples = int(round(step_size_sec * sfreq))

    if window_samples <= 0:
        raise ValueError("window_size_sec must produce at least 1 sample")
    if step_samples <= 0:
        raise ValueError("step_size_sec must produce at least 1 sample")

    n_samples = data.shape[1]
    if n_samples < window_samples:
        return (
            np.empty((0, data.shape[0], window_samples), dtype=np.float32),
            np.empty((0,), dtype=np.float64),
        )

    starts = np.arange(0, n_samples - window_samples + 1, step_samples, dtype=np.int64)
    windows = np.stack([data[:, start : start + window_samples] for start in starts], axis=0)
    window_starts_sec = starts.astype(np.float64) / float(sfreq)
    return windows.astype(np.float32, copy=False), window_starts_sec


# 对单个窗口内的每个通道分别计算 STFT，并堆叠为 (channels, F, T) 幅值谱张量。
def compute_stft_tensor(
    window_data: np.ndarray,
    sfreq: float,
    nperseg: int,
    noverlap: int,
    nfft: Optional[int] = None,
    boundary: Optional[str] = None,
    padded: bool = False,
    freq_max: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute STFT for each channel independently and stack as (channels, F, T).

    The saved feature is the magnitude spectrum abs(Zxx), not the complex STFT.
    """
    if window_data.ndim != 2:
        raise ValueError(f"window_data must have shape (channels, samples), got {window_data.shape}")
    if nperseg <= 0:
        raise ValueError("nperseg must be positive")
    if noverlap < 0:
        raise ValueError("noverlap must be non-negative")
    if noverlap >= nperseg:
        raise ValueError("noverlap must be smaller than nperseg")
    if nfft is not None and nfft < nperseg:
        raise ValueError("nfft must be None or >= nperseg")

    channel_features = []
    freqs_ref = None
    times_ref = None

    for ch_idx in range(window_data.shape[0]):
        freqs, times, zxx = stft(
            window_data[ch_idx],
            fs=sfreq,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            boundary=boundary,
            padded=padded,
        )
        if freq_max is not None:
            freq_mask = freqs <= float(freq_max)
            freqs = freqs[freq_mask]
            zxx = zxx[freq_mask]
        magnitude = np.abs(zxx).astype(np.float32, copy=False)
        channel_features.append(magnitude)

        if freqs_ref is None:
            freqs_ref = freqs.astype(np.float32, copy=False)
            times_ref = times.astype(np.float32, copy=False)
        elif magnitude.shape != channel_features[0].shape:
            raise RuntimeError("STFT output shape differs between channels")

    tensor = np.stack(channel_features, axis=0).astype(np.float32, copy=False)
    return tensor, freqs_ref, times_ref


# 对一个患者单个模态的全部窗口逐个计算 STFT，并堆叠为 (n_windows, channels, F, T)。
def compute_all_stft(
    windows: np.ndarray,
    sfreq: float,
    nperseg: int,
    noverlap: int,
    nfft: Optional[int],
    freq_max: Optional[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute STFT tensors for all windows and stack as (n_windows, channels, F, T)."""
    tensors = []
    freqs_ref = None
    times_ref = None

    for window_idx in range(windows.shape[0]):
        tensor, freqs, times = compute_stft_tensor(
            windows[window_idx],
            sfreq=sfreq,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            freq_max=freq_max,
        )
        tensors.append(tensor)

        if freqs_ref is None:
            freqs_ref = freqs
            times_ref = times
        elif tensor.shape != tensors[0].shape:
            raise RuntimeError(f"STFT tensor shape differs at window {window_idx}")

    X = np.stack(tensors, axis=0).astype(np.float32, copy=False)
    return X, freqs_ref, times_ref


# 根据检测任务规则生成窗口标签：短事件看事件覆盖比例，长事件允许较低窗口覆盖比例。
def label_windows_detection(
    window_starts_sec: np.ndarray,
    window_size_sec: float,
    event_intervals: np.ndarray,
    min_overlap_sec: float = 0.25,
    min_event_coverage: float = 0.30,
    min_window_coverage_for_long_event: float = 0.10,
) -> np.ndarray:
    y = np.zeros((len(window_starts_sec),), dtype=np.int64)
    if event_intervals.size == 0:
        return y

    event_intervals = np.asarray(event_intervals, dtype=np.float64).reshape(-1, 2)
    event_dur = np.maximum(event_intervals[:, 1] - event_intervals[:, 0], 1e-6)

    for i, ws in enumerate(window_starts_sec):
        we = ws + float(window_size_sec)
        overlap = np.maximum(
            0.0,
            np.minimum(we, event_intervals[:, 1]) - np.maximum(ws, event_intervals[:, 0]),
        )

        hit = (
            (overlap >= min_overlap_sec)
            & (
                (overlap / event_dur >= min_event_coverage)
                | (overlap / float(window_size_sec) >= min_window_coverage_for_long_event)
            )
        )
        if np.any(hit):
            y[i] = 1
    return y


# 保存单个患者的 STFT 特征、标签和复现实验所需参数。
def save_stft_npz(
    output_path: Path,
    X: np.ndarray,
    y: np.ndarray,
    sfreq: float,
    ch_names: np.ndarray,
    patient_id: str,
    window_size_sec: float,
    step_size_sec: float,
    freqs: np.ndarray,
    stft_times: np.ndarray,
    window_starts_sec: np.ndarray,
    nperseg: int,
    noverlap: int,
    nfft: Optional[int],
) -> None:
    """Save STFT features and metadata for one patient."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X=X.astype(np.float32, copy=False),
        y=y.astype(np.int64, copy=False),
        sfreq=np.float64(sfreq),
        ch_names=np.asarray(ch_names, dtype=str),
        patient_id=np.array(patient_id, dtype=str),
        window_size_sec=np.float64(window_size_sec),
        step_size_sec=np.float64(step_size_sec),
        freqs=freqs.astype(np.float32, copy=False),
        stft_times=stft_times.astype(np.float32, copy=False),
        window_starts_sec=window_starts_sec.astype(np.float64, copy=False),
        nperseg=np.int64(nperseg),
        noverlap=np.int64(noverlap),
        nfft=np.array(-1 if nfft is None else nfft, dtype=np.int64),
    )


# 处理单个患者模态 NPZ：读取、核查、切窗、打标签、计算 STFT 并保存结果。
def process_patient_npz(
    npz_path: Path,
    output_dir: Path,
    window_size_sec: float,
    step_size_sec: float,
    required_sfreq: float,
    nperseg: int,
    noverlap: int,
    nfft: Optional[int],
    overwrite: bool,
    logger: logging.Logger,
) -> list[Path]:
    """Process one patient NPZ. Returns output paths when saved."""
    record = load_npz(npz_path)
    validate_record(record, required_sfreq=required_sfreq)

    output_path = output_dir / f"{record.patient_id}_{record.modality}_stft.npz"
    if output_path.exists() and not overwrite:
        logger.info(
            "SKIP | patient=%s | modality=%s | output exists: %s",
            record.patient_id,
            record.modality,
            output_path,
        )
        return []

    windows, window_starts_sec = make_windows(
        record.data,
        sfreq=record.sfreq,
        window_size_sec=window_size_sec,
        step_size_sec=step_size_sec,
    )
    if windows.shape[0] == 0:
        duration_sec = record.data.shape[1] / record.sfreq
        logger.info(
            "SKIP | patient=%s | modality=%s | duration=%.3fs < window_size=%.3fs",
            record.patient_id,
            record.modality,
            duration_sec,
            window_size_sec,
        )
        return []

    y = label_windows_detection(window_starts_sec, window_size_sec, record.event_intervals)
    X, freqs, stft_times = compute_all_stft(
        windows,
        sfreq=record.sfreq,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        freq_max=FREQ_MAX_BY_MODALITY[record.modality],
    )

    save_stft_npz(
        output_path=output_path,
        X=X,
        y=y,
        sfreq=record.sfreq,
        ch_names=record.ch_names,
        patient_id=record.patient_id,
        window_size_sec=window_size_sec,
        step_size_sec=step_size_sec,
        freqs=freqs,
        stft_times=stft_times,
        window_starts_sec=window_starts_sec,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
    )

    logger.info(
        "OK | patient=%s | modality=%s | data=%s | windows=%d | X=%s | positive_windows=%d | saved=%s",
        record.patient_id,
        record.modality,
        record.data.shape,
        windows.shape[0],
        X.shape,
        int(y.sum()),
        output_path,
    )
    return [output_path]


# 解析命令行参数，允许配置输入输出目录、窗口、步长和 STFT 参数。
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract per-window, per-channel STFT magnitude features from patient NPZ files."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--window-size-sec", type=float, default=4.0)
    parser.add_argument("--step-size-sec", type=float, default=2.0)
    parser.add_argument("--sfreq-required", type=float, default=DEFAULT_REQUIRED_SFREQ)
    parser.add_argument("--nperseg", type=int, default=256)
    parser.add_argument("--noverlap", type=int, default=128)
    parser.add_argument("--nfft", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


# 主入口：批量遍历输入目录中的 NPZ 文件，并逐个患者执行 STFT 特征提取。
def main() -> None:
    args = parse_args()
    log_path = args.output_dir / DEFAULT_LOG_FILENAME
    logger = setup_logging(log_path)
    npz_files = sorted(args.input_dir.glob("*.npz"))
    if not npz_files:
        logger.warning("no npz files found in %s", args.input_dir)
        return

    logger.info("input_dir=%s", args.input_dir)
    logger.info("output_dir=%s", args.output_dir)
    logger.info(
        "window_size_sec=%s, step_size_sec=%s, nperseg=%s, noverlap=%s, nfft=%s",
        args.window_size_sec,
        args.step_size_sec,
        args.nperseg,
        args.noverlap,
        args.nfft,
    )

    saved_count = 0
    skipped_or_failed = 0
    for npz_path in npz_files:
        try:
            saved = process_patient_npz(
                npz_path=npz_path,
                output_dir=args.output_dir,
                window_size_sec=args.window_size_sec,
                step_size_sec=args.step_size_sec,
                required_sfreq=args.sfreq_required,
                nperseg=args.nperseg,
                noverlap=args.noverlap,
                nfft=args.nfft,
                overwrite=args.overwrite,
                logger=logger,
            )
            if not saved:
                skipped_or_failed += 1
            else:
                saved_count += len(saved)
        except Exception as exc:
            skipped_or_failed += 1
            logger.exception("ERROR | file=%s | %s", npz_path, exc)

    logger.info(
        "DONE | saved=%d, skipped_or_failed=%d, total=%d, log=%s",
        saved_count,
        skipped_or_failed,
        len(npz_files),
        log_path,
    )


if __name__ == "__main__":
    main()
