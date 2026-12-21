from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


# ==========================================================
# 可调参数区
# ==========================================================

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_INPUT_DIR = DATA_DIR / "STFT"
DEFAULT_OUTPUT_DIR = DATA_DIR / "STFT_npy_auto"

EEG_MODALITIES = ["EEG_AVG", "EEG_LONG", "EEG_TRAN", "EEG_RAW"]
MODALITIES = EEG_MODALITIES + ["ECG", "EMG"]
# 兼容旧版三模态 STFT 文件名，正式六模态流程使用 EEG_AVG/LONG/TRAN/RAW。
LEGACY_MODALITIES = ["EEG", "ECG", "EMG"]
ALL_KNOWN_MODALITIES = MODALITIES + LEGACY_MODALITIES
NPZ_GLOB = "*.npz"
NPZ_KEY_X = "X"
NPZ_KEY_PATIENT_ID = "patient_id"
X_SUFFIX = "_X.npy"
META_SUFFIX = "_meta.npz"
EXPECTED_FLOAT_DTYPE = np.float32
BYTES_PER_MB = 1024 * 1024
BYTES_PER_GB = 1024 * 1024 * 1024
EXPECTED_CHANNELS_BY_MODALITY = {
    "EEG_AVG": 19,
    "EEG_LONG": 18,
    "EEG_TRAN": 18,
    "EEG_RAW": 19,
    "EEG": 19,
    "ECG": 1,
    "EMG": 2,
}


def parse_stft_name(path: Path) -> tuple[str, str] | tuple[None, None]:
    # 文件名约定：{patient_id}_{modality}_stft.npz。
    stem_upper = path.stem.upper()
    for modality in ALL_KNOWN_MODALITIES:
        suffix = f"_{modality}_STFT"
        if stem_upper.endswith(suffix):
            return path.stem[: -len(suffix)], modality
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert multimodal STFT npz files to mmap-friendly npy + meta.npz."
    )
    parser.add_argument("--input-dir", type=Path, default=Path(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="强制重新转换已存在的输出文件（默认跳过）",
    )
    args = parser.parse_args()

    if not args.input_dir.exists():
        raise RuntimeError(f"输入目录不存在：{args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 扫描所有 npz，按 patient_id 分组并解析 modality
    all_npz = sorted(path for path in args.input_dir.glob(NPZ_GLOB) if not path.name.startswith("."))
    if not all_npz:
        raise RuntimeError(f"输入目录没有 npz 文件：{args.input_dir}")

    patient_modality: dict[str, dict[str, Path]] = defaultdict(dict)
    unrecognized: list[str] = []

    for npz_path in all_npz:
        patient_id, modality = parse_stft_name(npz_path)
        if patient_id is None or modality is None:
            unrecognized.append(npz_path.name)
            continue
        if modality in patient_modality[patient_id]:
            raise RuntimeError(
                f"patient_id={patient_id} 有重复的 {modality} 文件，请检查 {args.input_dir}"
            )
        patient_modality[patient_id][modality] = npz_path

    if unrecognized:
        print(f"[warn] 无法解析 modality 的文件（已跳过）：{unrecognized}")

    if not patient_modality:
        raise RuntimeError("没有找到任何可识别的 STFT npz 文件。")

    has_six_modality = any(
        any(mod in mods for mod in EEG_MODALITIES) for mods in patient_modality.values()
    )
    required_modalities = MODALITIES if has_six_modality else LEGACY_MODALITIES

    # 过滤缺少完整模态的 patient
    incomplete: list[str] = []
    for pid in list(patient_modality.keys()):
        missing = [mod for mod in required_modalities if mod not in patient_modality[pid]]
        if missing:
            incomplete.append(pid)
            print(f"[warn] {pid}: 缺少模态 {missing}，已跳过。")
    for pid in incomplete:
        del patient_modality[pid]

    if not patient_modality:
        raise RuntimeError("所有 patient 都缺少完整模态文件，无法转换。")

    patient_ids = sorted(patient_modality.keys())
    skip_existing = not args.no_skip_existing

    print(f"[info] input_dir  = {args.input_dir}")
    print(f"[info] output_dir = {args.output_dir}")
    print(f"[info] modalities={required_modalities}")
    print(f"[info] patients={len(patient_ids)}, skip_existing={skip_existing}")

    n_success = 0
    n_skipped = 0
    n_failed = 0
    written_bytes = 0

    patient_iter: any = patient_ids
    if tqdm is not None:
        patient_iter = tqdm(
            patient_ids, desc="converting patients", unit="patient", dynamic_ncols=True
        )

    for patient_id in patient_iter:
        modality_npz = patient_modality[patient_id]

        # 若所有模态输出文件均已存在，且启用 skip，则跳过
        if skip_existing and all(
            (args.output_dir / f"{patient_id}_{mod}{X_SUFFIX}").exists()
            and (args.output_dir / f"{patient_id}_{mod}{META_SUFFIX}").exists()
            for mod in required_modalities
        ):
            n_skipped += 1
            continue

        try:
            # 第一遍：只读 N（窗口数），验证各模态一致性
            n_by_mod: dict[str, int] = {}
            for mod in required_modalities:
                with np.load(modality_npz[mod], allow_pickle=True) as npz:
                    if NPZ_KEY_X not in npz.files:
                        raise RuntimeError(f"{mod} npz 缺少字段 '{NPZ_KEY_X}'")
                    x_shape = npz[NPZ_KEY_X].shape
                    if len(x_shape) != 4:
                        raise RuntimeError(f"{mod} X 应为 4 维，实际 shape={x_shape}")
                    expected_channels = EXPECTED_CHANNELS_BY_MODALITY[mod]
                    if int(x_shape[1]) != expected_channels:
                        raise RuntimeError(
                            f"{mod} X 通道数应为 {expected_channels}，实际 shape={x_shape}"
                        )
                    n_by_mod[mod] = int(x_shape[0])

            n_values = list(n_by_mod.values())
            if len(set(n_values)) > 1:
                detail = ", ".join(f"{mod}={n}" for mod, n in n_by_mod.items())
                raise RuntimeError(
                    f"patient_id={patient_id} 各模态窗口数不一致：{detail}"
                )

            # 第二遍：逐模态转换 X -> .npy，其余字段 -> meta.npz
            for mod in required_modalities:
                x_out = args.output_dir / f"{patient_id}_{mod}{X_SUFFIX}"
                meta_out = args.output_dir / f"{patient_id}_{mod}{META_SUFFIX}"

                with np.load(modality_npz[mod], allow_pickle=True) as npz:
                    x = np.asarray(npz[NPZ_KEY_X], dtype=EXPECTED_FLOAT_DTYPE)
                    if x.ndim != 4:
                        raise RuntimeError(
                            f"{mod} X 应为 4 维，实际 shape={x.shape}"
                        )
                    expected_channels = EXPECTED_CHANNELS_BY_MODALITY[mod]
                    if int(x.shape[1]) != expected_channels:
                        raise RuntimeError(
                            f"{mod} X 通道数应为 {expected_channels}，实际 shape={x.shape}"
                        )
                    meta = {k: npz[k] for k in npz.files if k != NPZ_KEY_X}
                    if NPZ_KEY_PATIENT_ID not in meta:
                        meta[NPZ_KEY_PATIENT_ID] = np.array(patient_id)
                    meta["modality"] = np.array(mod)

                # X 不压缩，确保 mmap_mode="r" 可按需读取
                np.save(x_out, x)
                np.savez(meta_out, **meta)
                written_bytes += x.nbytes

            n_success += 1
            if tqdm is None:
                print(f"[ok] {patient_id}: n_windows={n_values[0]}")

        except Exception as exc:
            n_failed += 1
            msg = f"[error] {patient_id}: {exc}"
            if tqdm is not None:
                tqdm.write(msg)
            else:
                print(msg)

    written_gb = written_bytes / BYTES_PER_GB
    print(
        f"[done] success={n_success}, skipped={n_skipped}, failed={n_failed}, "
        f"written={written_gb:.3f} GB"
    )


if __name__ == "__main__":
    main()
