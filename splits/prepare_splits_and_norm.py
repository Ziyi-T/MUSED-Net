from __future__ import annotations

import argparse
import json
import logging
import math
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from tqdm import tqdm

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


DEFAULT_STFT_DIR = Path(__file__).resolve().parents[1] / "data" / "STFT"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "splits"
EPS = 1e-6
SIGMA_FLOOR = 1e-3
# 通过命令行指定各中心记录编号前缀。
INTERNAL_TRAIN_PREFIXES = ("DEV",)
EXTERNAL_CENTER1_PREFIXES = ("EXT1",)
EXTERNAL_CENTER2_PREFIXES = ("EXT2",)
INTERNAL_VAL_PATIENTS_FILE = "internal_val_patients.json"
EXTERNAL_CENTER1_PATIENTS_FILE = "external_center1_patients.json"
EXTERNAL_CENTER2_PATIENTS_FILE = "external_center2_patients.json"
# 四种 EEG 参考类型（大写，与 STFT NPZ 文件名中的 modality 字段一致）。
EEG_MODALITIES = ["EEG_AVG", "EEG_LONG", "EEG_TRAN", "EEG_RAW"]
MODALITIES = EEG_MODALITIES + ["ECG", "EMG"]


def parse_stft_name(path: Path) -> tuple[str, str] | tuple[None, None]:
    # 文件名约定：{patient_id}_{modality}_stft.npz。
    stem = path.stem
    for modality in MODALITIES:
        suffix = f"_{modality}_stft"
        if stem.endswith(suffix):
            return stem[: -len(suffix)], modality
    return None, None


def split_group_patient_id(patient_id: str) -> str:
    # 同一患者的记录共享基础编号；下划线后的数字属于基础编号的一部分。
    return re.sub(r"[a-z]+$", "", patient_id)


def group_patient_ids(patient_ids: list[str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for patient_id in patient_ids:
        grouped.setdefault(split_group_patient_id(patient_id), []).append(patient_id)
    return {group_id: sorted(members) for group_id, members in grouped.items()}


def expand_patient_groups(group_ids: list[str], members_by_group: dict[str, list[str]]) -> list[str]:
    return sorted(patient_id for group_id in group_ids for patient_id in members_by_group[group_id])


def read_npz_array_shape(path: Path, key: str) -> tuple[int, ...]:
    with zipfile.ZipFile(path) as zf:
        with zf.open(f"{key}.npy") as fp:
            version = np.lib.format.read_magic(fp)
            if version == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(fp)
            elif version == (2, 0):
                shape, _, _ = np.lib.format.read_array_header_2_0(fp)
            else:
                shape, _, _ = np.lib.format._read_array_header(fp, version)
    return tuple(int(v) for v in shape)


def scan_patients(stft_dir: Path, excluded_record_ids: set[str]) -> dict[str, dict[str, object]]:
    # 扫描 STFT 目录，保留六模态齐全、窗口数一致、标签一致的全部病人。
    candidates: dict[str, dict[str, object]] = {}
    patients: dict[str, dict[str, object]] = {}

    paths = sorted(stft_dir.glob("*.npz"))
    for path in tqdm(paths, desc="扫描 STFT NPZ", unit="file"):
        patient_id, modality = parse_stft_name(path)
        if patient_id is None or modality is None:
            logging.warning("跳过 %s：文件名不符合 {patient_id}_{modality}_stft.npz", path)
            continue

        try:
            with np.load(path, allow_pickle=True) as npz:
                if "X" not in npz.files or "y" not in npz.files:
                    logging.warning("跳过 %s：缺少 X 或 y", path)
                    continue

                x_shape = read_npz_array_shape(path, "X")
                y = npz["y"]
                if len(x_shape) != 4 or y.ndim != 1 or y.shape[0] != x_shape[0]:
                    logging.warning("跳过 %s：X/y shape 不符合要求，X=%s, y=%s", path, x_shape, y.shape)
                    continue

                patient_entry = candidates.setdefault(patient_id, {})
                if modality in patient_entry:
                    logging.warning("跳过重复模态文件：patient=%s, modality=%s, path=%s", patient_id, modality, path)
                    continue
                patient_entry[modality] = {
                    "path": path,
                    "n_windows": int(x_shape[0]),
                    "n_positive": int(np.asarray(y, dtype=np.int64).sum()),
                    "shape_tail": tuple(int(v) for v in x_shape[1:]),
                    "y": np.asarray(y, dtype=np.int64),
                }
        except Exception as exc:
            logging.warning("跳过 %s：读取失败，%s", path, exc)

    for patient_id, entry in candidates.items():
        if patient_id in excluded_record_ids:
            logging.warning("跳过 patient=%s：记录 ID 在固定排除名单中", patient_id)
            continue

        missing = [modality for modality in MODALITIES if modality not in entry]
        if missing:
            logging.warning("跳过 patient=%s：缺少模态 %s", patient_id, missing)
            continue

        n_windows_set = {int(entry[modality]["n_windows"]) for modality in MODALITIES}
        if len(n_windows_set) != 1:
            logging.warning("跳过 patient=%s：六模态窗口数不一致 %s", patient_id, sorted(n_windows_set))
            continue

        y_ref = entry["EEG_AVG"]["y"]
        if any(not np.array_equal(y_ref, entry[modality]["y"]) for modality in MODALITIES if modality != "EEG_AVG"):
            logging.warning("跳过 patient=%s：各模态 y 标签不一致", patient_id)
            continue
        patients[patient_id] = {
            modality: entry[modality]["path"] for modality in MODALITIES
        }
        patients[patient_id]["n_windows"] = int(entry["EEG_AVG"]["n_windows"])
        patients[patient_id]["n_positive"] = int(entry["EEG_AVG"]["n_positive"])
        patients[patient_id]["shape_tail"] = {
            modality: list(entry[modality]["shape_tail"]) for modality in MODALITIES
        }

    if not patients:
        raise RuntimeError(f"没有找到合法的 STFT NPZ：{stft_dir}")

    logging.info(
        "扫描完成：患者数=%d，记录数=%d，总窗口=%d",
        len({split_group_patient_id(pid) for pid in patients}),
        len(patients),
        sum(int(v["n_windows"]) for v in patients.values()),
    )
    return patients


def make_splits(
    patients: dict[str, dict[str, object]],
    output_dir: Path,
    val_ratio: float,
    n_folds: int,
    seed: int,
    internal_prefixes: tuple[str, ...],
    external1_prefixes: tuple[str, ...],
    external2_prefixes: tuple[str, ...],
) -> tuple[list[dict[str, list[str]]], list[str], list[str]]:
    # 开发队列患者按患者组做 n-fold：每折拿 1 个 fold 做 internal validation；
    # 其余 n-1 个 fold 再按患者组拆 90% train / 10% val。
    rng = np.random.default_rng(seed)
    internal_members_by_group = group_patient_ids(
        sorted(pid for pid in patients if pid.startswith(internal_prefixes))
    )
    patient_group_ids = [str(group_id) for group_id in rng.permutation(sorted(internal_members_by_group))]
    internal_pool_patients = expand_patient_groups(patient_group_ids, internal_members_by_group)
    external_center1_patients = sorted(pid for pid in patients if pid.startswith(external1_prefixes))
    external_center2_patients = sorted(pid for pid in patients if pid.startswith(external2_prefixes))
    external_center1_groups = {split_group_patient_id(pid) for pid in external_center1_patients}
    external_center2_groups = {split_group_patient_id(pid) for pid in external_center2_patients}

    if len(patient_group_ids) < n_folds:
        raise RuntimeError(f"内部训练患者组少于折数：groups={len(patient_group_ids)}, folds={n_folds}")

    (output_dir / EXTERNAL_CENTER1_PATIENTS_FILE).write_text(
        json.dumps(external_center1_patients, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / EXTERNAL_CENTER2_PATIENTS_FILE).write_text(
        json.dumps(external_center2_patients, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    buckets = [[] for _ in range(n_folds)]
    for i, group_id in enumerate(patient_group_ids):
        buckets[i % n_folds].append(group_id)  # 轮流分桶，保证同一患者组只出现在一个验证折。

    folds = []
    for k in range(n_folds):
        internal_val_groups = sorted(buckets[k])
        train_val_groups = [group_id for group_id in patient_group_ids if group_id not in set(internal_val_groups)]
        fold_rng = np.random.default_rng(seed + 1009 * k)
        train_val_groups = [str(group_id) for group_id in fold_rng.permutation(train_val_groups)]
        n_val = min(max(1, math.ceil(len(train_val_groups) * val_ratio)), len(train_val_groups) - 1)
        val_groups = sorted(train_val_groups[:n_val])
        train_groups = sorted(train_val_groups[n_val:])
        internal_val_patients = expand_patient_groups(internal_val_groups, internal_members_by_group)
        val_patients = expand_patient_groups(val_groups, internal_members_by_group)
        train_patients = expand_patient_groups(train_groups, internal_members_by_group)

        fold_dir = output_dir / f"fold_{k}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        (fold_dir / "train_patients.json").write_text(json.dumps(train_patients, ensure_ascii=False, indent=2), encoding="utf-8")
        (fold_dir / "val_patients.json").write_text(json.dumps(val_patients, ensure_ascii=False, indent=2), encoding="utf-8")
        (fold_dir / INTERNAL_VAL_PATIENTS_FILE).write_text(
            json.dumps(internal_val_patients, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        folds.append({"train": train_patients, "val": val_patients, "internal_val": internal_val_patients})

    logging.info(
        "划分完成：内部训练池=%d患者/%d记录，folds=%d，每折 1 fold internal_val、其余按 %.2f val ratio 拆 train/val，external_center1=%d患者/%d记录，external_center2=%d患者/%d记录",
        len(patient_group_ids),
        len(internal_pool_patients),
        n_folds,
        val_ratio,
        len(external_center1_groups),
        len(external_center1_patients),
        len(external_center2_groups),
        len(external_center2_patients),
    )
    return folds, external_center1_patients, external_center2_patients


def compute_norm(
    fold_id: int,
    train_patients: list[str],
    patients: dict[str, dict[str, object]],
    fold_dir: Path,
) -> dict[str, int]:
    # 只读取当前折训练病人，按模态分别流式计算 log(X**2+eps) 后的 mu 和 sigma。
    # 四种 EEG 参考各自独立统计，保证各参考的 (channel, freq) 分布都被正确归一化。
    n_train_patient_groups = len({split_group_patient_id(pid) for pid in train_patients})
    save_data: dict[str, object] = {
        "eps": np.float64(EPS),
        "sigma_floor": np.float64(SIGMA_FLOOR),
        "log_transform": np.array("log(x**2 + eps)"),
        "n_patients_used": np.int64(n_train_patient_groups),
        "n_records_used": np.int64(len(train_patients)),
    }
    n_windows_by_modality: dict[str, int] = {}

    for modality in MODALITIES:
        count = 0
        mean = None
        m2 = None
        n_windows = 0
        shape_tail = None

        for patient_id in tqdm(train_patients, desc=f"fold_{fold_id} {modality} 归一化", unit="record"):
            with np.load(Path(patients[patient_id][modality]), allow_pickle=True) as npz:
                x = np.asarray(npz["X"], dtype=np.float32)

            if shape_tail is None:
                shape_tail = tuple(int(v) for v in x.shape[1:])
            elif tuple(x.shape[1:]) != shape_tail:
                raise RuntimeError(
                    f"fold_{fold_id} {modality} shape_tail 不一致："
                    f"expected={shape_tail}, got={tuple(x.shape[1:])}, patient={patient_id}"
                )

            z = np.log(np.square(x, dtype=np.float32) + EPS, dtype=np.float32)
            n = int(z.shape[0] * z.shape[3])
            batch_mean = z.mean(axis=(0, 3), dtype=np.float64)
            batch_m2 = np.square(z.astype(np.float64) - batch_mean[None, :, :, None]).sum(axis=(0, 3), dtype=np.float64)

            if count == 0:
                count = n
                mean = batch_mean
                m2 = batch_m2
            else:
                delta = batch_mean - mean
                new_count = count + n
                mean = mean + delta * (n / new_count)
                m2 = m2 + batch_m2 + delta**2 * count * n / new_count  # Welford 批量合并。
                count = new_count

            n_windows += int(z.shape[0])

        sigma = np.sqrt(m2 / count, dtype=np.float64)
        sigma = np.maximum(sigma, SIGMA_FLOOR)  # 防止除零。
        mu = mean.astype(np.float32)
        sigma = sigma.astype(np.float32)

        if not np.isfinite(mu).all() or not np.isfinite(sigma).all():
            raise RuntimeError(f"fold_{fold_id} {modality} 的 mu/sigma 出现 NaN 或 Inf")

        # key 规则：modality 全小写，下划线保留（EEG_AVG → eeg_avg，ECG → ecg，EMG → emg）。
        key = modality.lower()
        save_data[f"{key}_mu"] = mu
        save_data[f"{key}_sigma"] = sigma
        save_data[f"{key}_shape_tail"] = np.array(shape_tail, dtype=np.int64)
        save_data[f"{key}_n_windows_used"] = np.int64(n_windows)
        n_windows_by_modality[modality] = n_windows

    np.savez_compressed(fold_dir / "norm_stats.npz", **save_data)

    logging.info(
        "fold_%d 归一化完成：训练患者=%d，训练记录=%d，训练窗口=%s",
        fold_id,
        n_train_patient_groups,
        len(train_patients),
        n_windows_by_modality,
    )
    return {
        "n_windows": n_windows_by_modality["EEG_AVG"],
        "n_patients": n_train_patient_groups,
        "n_records": len(train_patients),
    }


def main() -> None:
    # 串联扫描、划分、归一化和 summary 输出。
    parser = argparse.ArgumentParser(description="Prepare fixed splits and normalization stats.")
    parser.add_argument("--stft-dir", type=Path, default=DEFAULT_STFT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--n-folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--development-prefixes", nargs="+", default=INTERNAL_TRAIN_PREFIXES)
    parser.add_argument("--external-center1-prefixes", nargs="+", default=EXTERNAL_CENTER1_PREFIXES)
    parser.add_argument("--external-center2-prefixes", nargs="+", default=EXTERNAL_CENTER2_PREFIXES)
    parser.add_argument("--exclude-records", type=Path, help="Optional private JSON list of excluded recording IDs.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.n_folds <= 1:
        raise RuntimeError("--n-folds 必须大于 1。")
    if not 0.0 < args.val_ratio < 1.0:
        raise RuntimeError("--val-ratio 必须在 0 到 1 之间。")

    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError(f"输出目录非空，请加 --overwrite：{args.output_dir}")
    if args.output_dir.exists() and args.overwrite:
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    log_path = args.output_dir / "prepare_splits_and_norm.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")],
    )

    excluded_record_ids = set(json.loads(args.exclude_records.read_text(encoding="utf-8"))) if args.exclude_records else set()
    internal_prefixes = tuple(args.development_prefixes)
    external1_prefixes = tuple(args.external_center1_prefixes)
    external2_prefixes = tuple(args.external_center2_prefixes)
    patients = scan_patients(args.stft_dir, excluded_record_ids)
    folds, external_center1_patients, external_center2_patients = make_splits(
        patients, args.output_dir, args.val_ratio, args.n_folds, args.seed,
        internal_prefixes, external1_prefixes, external2_prefixes,
    )
    internal_pool_patient_ids = [pid for pid in patients if pid.startswith(internal_prefixes)]
    internal_pool_groups = {split_group_patient_id(pid) for pid in internal_pool_patient_ids}
    external_center1_groups = {split_group_patient_id(pid) for pid in external_center1_patients}
    external_center2_groups = {split_group_patient_id(pid) for pid in external_center2_patients}

    summary = {
        "n_patients": len({split_group_patient_id(pid) for pid in patients}),
        "n_records": len(patients),
        "n_windows": int(sum(int(v["n_windows"]) for v in patients.values())),
        "internal_train_prefixes": list(internal_prefixes),
        "external_center1_prefixes": list(external1_prefixes),
        "external_center2_prefixes": list(external2_prefixes),
        "split_strategy": f"{args.n_folds}-fold internal validation; each fold uses one bucket as internal_val and splits the remaining buckets into train/val",
        "val_ratio": args.val_ratio,
        "n_internal_pool_patients": len(internal_pool_groups),
        "n_internal_pool_records": len(internal_pool_patient_ids),
        "fold_internal_val_patients_file": f"fold_*/{INTERNAL_VAL_PATIENTS_FILE}",
        "external_center1_patients_file": EXTERNAL_CENTER1_PATIENTS_FILE,
        "external_center2_patients_file": EXTERNAL_CENTER2_PATIENTS_FILE,
        "n_external_center1_patients": len(external_center1_groups),
        "n_external_center1_records": len(external_center1_patients),
        "n_external_center2_patients": len(external_center2_groups),
        "n_external_center2_records": len(external_center2_patients),
        "eeg_modalities": EEG_MODALITIES,
        "modalities": MODALITIES,
        "shape_tail": {
            modality: next(iter(patients.values()))["shape_tail"][modality]
            for modality in MODALITIES
        },
        "folds": [],
    }

    for fold_id, fold in enumerate(folds):
        train_patients = fold["train"]
        val_patients = fold["val"]
        internal_val_patients = fold["internal_val"]
        norm_info = compute_norm(fold_id, train_patients, patients, args.output_dir / f"fold_{fold_id}")

        train_windows = int(sum(int(patients[pid]["n_windows"]) for pid in train_patients))
        val_windows = int(sum(int(patients[pid]["n_windows"]) for pid in val_patients))
        internal_val_windows = int(sum(int(patients[pid]["n_windows"]) for pid in internal_val_patients))
        train_pos = int(sum(int(patients[pid]["n_positive"]) for pid in train_patients))
        val_pos = int(sum(int(patients[pid]["n_positive"]) for pid in val_patients))
        internal_val_pos = int(sum(int(patients[pid]["n_positive"]) for pid in internal_val_patients))

        summary["folds"].append(
            {
                "fold": fold_id,
                "n_train_patients": len({split_group_patient_id(pid) for pid in train_patients}),
                "n_train_records": len(train_patients),
                "n_val_patients": len({split_group_patient_id(pid) for pid in val_patients}),
                "n_val_records": len(val_patients),
                "n_internal_val_patients": len({split_group_patient_id(pid) for pid in internal_val_patients}),
                "n_internal_val_records": len(internal_val_patients),
                "n_train_windows": train_windows,
                "n_val_windows": val_windows,
                "n_internal_val_windows": internal_val_windows,
                "train_positive_ratio": train_pos / train_windows if train_windows else 0.0,
                "val_positive_ratio": val_pos / val_windows if val_windows else 0.0,
                "internal_val_positive_ratio": internal_val_pos / internal_val_windows if internal_val_windows else 0.0,
                "n_windows_used": norm_info["n_windows"],
            }
        )

    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("全部完成：summary=%s，log=%s", args.output_dir / "summary.json", log_path)


if __name__ == "__main__":
    main()
