"""
从患者级 EEG NPZ 中按 STFT 脚本相同规则切分原始波形窗口。
为使用原始 EEG 波形的基线模型导出 mmap 文件：
    {patient_id}_RAW_EEG_{modality}_X.npy
    {patient_id}_RAW_EEG_{modality}_meta.npz
X 的形状为 (windows, channels, 1, window_samples)。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from extract_stft_features import (
    BASE_DIR,
    DEFAULT_INPUT_DIR,
    DEFAULT_REQUIRED_SFREQ,
    EXPECTED_CHANNELS_BY_MODALITY,
    label_windows_detection,
    load_npz,
    make_windows,
    setup_logging,
    validate_record,
)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


DEFAULT_OUTPUT_DIR = BASE_DIR / "STFT_npy_auto"
DEFAULT_LOG_FILENAME = "extract_raw_eeg_windows.log"
EEG_MODALITIES = ("EEG_AVG", "EEG_LONG", "EEG_TRAN", "EEG_RAW")


def save_raw_window_mmap(
    output_path: Path,
    meta_path: Path,
    X: np.ndarray,
    y: np.ndarray,
    sfreq: float,
    ch_names: np.ndarray,
    patient_id: str,
    modality: str,
    window_size_sec: float,
    step_size_sec: float,
    window_starts_sec: np.ndarray,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, X.astype(np.float32, copy=False))
    np.savez(
        meta_path,
        y=y.astype(np.int64, copy=False),
        sfreq=np.float64(sfreq),
        ch_names=np.asarray(ch_names, dtype=str),
        patient_id=np.array(patient_id, dtype=str),
        modality=np.array(modality, dtype=str),
        feature_type=np.array("raw_waveform", dtype=str),
        window_size_sec=np.float64(window_size_sec),
        step_size_sec=np.float64(step_size_sec),
        window_starts_sec=window_starts_sec.astype(np.float64, copy=False),
        raw_times=(np.arange(X.shape[-1], dtype=np.float32) / np.float32(sfreq)),
    )


def process_patient_npz(
    npz_path: Path,
    output_dir: Path,
    window_size_sec: float,
    step_size_sec: float,
    required_sfreq: float,
    modalities: set[str],
    overwrite: bool,
    logger: logging.Logger,
) -> list[Path]:
    record = load_npz(npz_path)
    if record.modality not in modalities:
        return []

    validate_record(record, required_sfreq=required_sfreq)
    if record.modality not in EEG_MODALITIES:
        raise ValueError(f"本脚本仅处理 EEG 四种参考，当前 modality={record.modality!r}")

    stem = f"{record.patient_id}_RAW_EEG_{record.modality}"
    output_path = output_dir / f"{stem}_X.npy"
    meta_path = output_dir / f"{stem}_meta.npz"
    if output_path.exists() and meta_path.exists() and not overwrite:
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
    X = windows[:, :, None, :]
    save_raw_window_mmap(
        output_path=output_path,
        meta_path=meta_path,
        X=X,
        y=y,
        sfreq=record.sfreq,
        ch_names=record.ch_names,
        patient_id=record.patient_id,
        modality=record.modality,
        window_size_sec=window_size_sec,
        step_size_sec=step_size_sec,
        window_starts_sec=window_starts_sec,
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


def parse_modalities(value: str) -> set[str]:
    modalities = {item.strip().upper() for item in value.split(",") if item.strip()}
    unknown = sorted(modalities - set(EXPECTED_CHANNELS_BY_MODALITY))
    if unknown:
        raise argparse.ArgumentTypeError(f"未知 modality: {unknown}")
    non_eeg = sorted(modalities - set(EEG_MODALITIES))
    if non_eeg:
        raise argparse.ArgumentTypeError(f"本脚本仅支持 EEG 四种参考，不支持: {non_eeg}")
    return modalities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Slice EEG patient NPZ files into raw waveform windows using the same window rules as STFT extraction."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--window-size-sec", type=float, default=4.0)
    parser.add_argument("--step-size-sec", type=float, default=2.0)
    parser.add_argument("--sfreq-required", type=float, default=DEFAULT_REQUIRED_SFREQ)
    parser.add_argument("--modalities", type=parse_modalities, default=set(EEG_MODALITIES))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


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
    logger.info("modalities=%s", sorted(args.modalities))
    logger.info(
        "window_size_sec=%s, step_size_sec=%s",
        args.window_size_sec,
        args.step_size_sec,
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
                modalities=args.modalities,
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
