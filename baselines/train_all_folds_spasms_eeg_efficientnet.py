from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "STFT_npy_auto"
DEFAULT_SPLIT_DIR = ROOT / "data" / "splits"
DEFAULT_EVENT_NPZ_DIR = ROOT / "data" / "npz_for_STFT"
DEFAULT_OUTPUT_ROOT = ROOT / "runs" / "baselines"


def _base_patient_id(patient_id: str) -> str:
    return re.sub(r"[a-z]+$", "", patient_id)


def _read_split(path: Path) -> list[str]:
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not values:
        raise RuntimeError(f"split 文件为空或格式错误：{path}")
    return [str(x) for x in values]


def load_fold_splits(split_dir: Path, fold: int) -> dict[str, list[str]]:
    fold_dir = split_dir / f"fold_{fold}"
    splits = {
        "train": _read_split(fold_dir / "train_patients.json"),
        "val": _read_split(fold_dir / "val_patients.json"),
    }
    bases = {name: {_base_patient_id(pid) for pid in ids} for name, ids in splits.items()}
    overlap = bases["train"] & bases["val"]
    if overlap:
        raise RuntimeError(f"检测到 train/val patient-level leakage：{sorted(overlap)[:8]}")
    return splits


def parse_folds(value: str) -> list[int]:
    if value.strip().lower() == "all":
        return list(range(10))
    folds = [int(part) for part in value.split(",") if part.strip()]
    if not folds:
        raise ValueError("--folds 不能为空")
    return folds


def valid_event_intervals(intervals: np.ndarray) -> np.ndarray:
    intervals = np.asarray(intervals, dtype=np.float64)
    if intervals.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    intervals = intervals.reshape(-1, 2)
    valid = np.isfinite(intervals).all(axis=1) & (intervals[:, 1] > intervals[:, 0])
    return intervals[valid].astype(np.float64)


def read_event_intervals(event_npz_dir: Path, patient_id: str, event_key: str = "event_intervals") -> np.ndarray:
    path = event_npz_dir / f"{patient_id}_EEG_raw.npz"
    if not path.exists():
        return np.empty((0, 2), dtype=np.float64)
    with np.load(path, allow_pickle=True) as npz:
        if event_key not in npz.files:
            return np.empty((0, 2), dtype=np.float64)
        return valid_event_intervals(np.asarray(npz[event_key], dtype=np.float64))


def load_event_intervals_csv(event_csv: Path | None) -> dict[str, np.ndarray] | None:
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
        patient_id: valid_event_intervals(np.asarray(intervals, dtype=np.float64).reshape(-1, 2))
        for patient_id, intervals in by_pid.items()
    }


def label_windows_from_events(
    window_starts_sec: np.ndarray,
    window_size_sec: float,
    event_intervals: np.ndarray,
    min_overlap_sec: float = 0.25,
    min_event_coverage: float = 0.30,
    min_window_coverage_for_long_event: float = 0.10,
) -> np.ndarray:
    y = np.zeros((len(window_starts_sec),), dtype=np.float32)
    event_intervals = valid_event_intervals(event_intervals)
    if event_intervals.size == 0:
        return y
    event_dur = np.maximum(event_intervals[:, 1] - event_intervals[:, 0], 1e-6)
    for i, ws in enumerate(window_starts_sec.astype(np.float64)):
        we = float(ws) + float(window_size_sec)
        overlap = np.maximum(
            0.0,
            np.minimum(we, event_intervals[:, 1]) - np.maximum(float(ws), event_intervals[:, 0]),
        )
        hit = (
            (overlap >= min_overlap_sec)
            & (
                (overlap / event_dur >= min_event_coverage)
                | (overlap / float(window_size_sec) >= min_window_coverage_for_long_event)
            )
        )
        if np.any(hit):
            y[i] = 1.0
    return y


def build_sources(
    data_dir: Path,
    patient_ids: list[str],
    eeg_modality: str,
    event_npz_dir: Path,
    event_intervals_by_pid: dict[str, np.ndarray] | None,
) -> list[dict[str, Any]]:
    if event_intervals_by_pid is None and not event_npz_dir.exists():
        raise RuntimeError(f"事件 NPZ 目录不存在：{event_npz_dir}")
    sources = []
    missing = []
    for pid in patient_ids:
        stem = f"{pid}_RAW_EEG_{eeg_modality}"
        x_path = data_dir / f"{stem}_X.npy"
        meta_path = data_dir / f"{stem}_meta.npz"
        if not x_path.exists() or not meta_path.exists():
            missing.append(pid)
            continue
        with np.load(meta_path, allow_pickle=True) as meta:
            starts = np.asarray(meta["window_starts_sec"], dtype=np.float64)
            win_sec = float(meta["window_size_sec"])
            if event_intervals_by_pid is not None:
                event_intervals = event_intervals_by_pid.get(pid, np.empty((0, 2), dtype=np.float64))
            else:
                event_intervals = read_event_intervals(event_npz_dir, pid)
            y = label_windows_from_events(starts, win_sec, event_intervals)
        x = np.load(x_path, mmap_mode="r")
        if x.shape[0] != y.shape[0]:
            raise RuntimeError(f"{pid} X/y 窗口数不一致：{x.shape[0]} vs {y.shape[0]}")
        sources.append({"patient_id": pid, "x_path": x_path, "y": y, "starts": starts, "win_sec": win_sec, "n_windows": int(y.shape[0])})
    if missing:
        raise RuntimeError("缺少 EEG 数据文件：" + ", ".join(missing[:20]))
    return sources


class RawEEGWindowDataset(Dataset):
    def __init__(self, sources: list[dict[str, Any]], max_windows: int = 0) -> None:
        self.sources = sources
        self.index = [(si, wi) for si, src in enumerate(sources) for wi in range(src["n_windows"])]
        if max_windows:
            self.index = self.index[: int(max_windows)]
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.index)

    @property
    def labels(self) -> np.ndarray:
        return np.asarray([self.sources[si]["y"][wi] for si, wi in self.index], dtype=np.float32)

    def _get_x(self, source_idx: int) -> np.ndarray:
        arr = self._cache.get(source_idx)
        if arr is None:
            arr = np.load(self.sources[source_idx]["x_path"], mmap_mode="r")
            self._cache[source_idx] = arr
        return arr

    def __getitem__(self, item: int) -> dict[str, Any]:
        source_idx, window_idx = self.index[item]
        src = self.sources[source_idx]
        x = np.asarray(self._get_x(source_idx)[window_idx], dtype=np.float32)
        if x.ndim == 3 and x.shape[1] == 1:
            x = np.squeeze(x, axis=1)
        median = np.median(x, axis=-1, keepdims=True)
        mad = np.median(np.abs(x - median), axis=-1, keepdims=True)
        x = ((x - median) / np.maximum(mad * 1.4826, 1e-6)).astype(np.float32, copy=False)
        return {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "y": torch.tensor(float(src["y"][window_idx]), dtype=torch.float32),
            "patient_id": src["patient_id"],
            "window_idx": int(window_idx),
            "start_time_sec": float(src["starts"][window_idx]),
            "center_time_sec": float(src["starts"][window_idx] + src["win_sec"] / 2.0),
        }


class ConvBNAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, groups: int = 1) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, squeeze_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, squeeze_channels, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(squeeze_channels, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class MBConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, expand_ratio: int) -> None:
        super().__init__()
        hidden = in_channels * expand_ratio
        squeeze = max(1, in_channels // 4)
        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.append(ConvBNAct(in_channels, hidden, 1))
        layers.extend([
            ConvBNAct(hidden, hidden, 3, stride=stride, groups=hidden),
            SqueezeExcite(hidden, squeeze),
            nn.Conv2d(hidden, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.block = nn.Sequential(*layers)
        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_residual else out


class SpasmEEGEfficientNetClassifier(nn.Module):
    """EEG-only adaptation of the epileptic-spasm EEG branch: EfficientNet-B0 style features + MLP."""

    def __init__(self, n_channels: int) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        layers: list[nn.Module] = [ConvBNAct(1, 32, 3, stride=2)]
        cfg = [
            (32, 16, 1, 1, 1),
            (16, 24, 2, 2, 6),
            (24, 40, 2, 2, 6),
            (40, 80, 3, 2, 6),
            (80, 112, 3, 1, 6),
            (112, 192, 4, 2, 6),
            (192, 320, 1, 1, 6),
        ]
        for in_ch, out_ch, repeats, stride, expand in cfg:
            for idx in range(repeats):
                layers.append(MBConv(in_ch if idx == 0 else out_ch, out_ch, stride if idx == 0 else 1, expand))
        layers.append(ConvBNAct(320, 1024, 1))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1024, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise RuntimeError(f"SpasmEEGEfficientNetClassifier 输入应为 (B,C,T)，实际 shape={tuple(x.shape)}")
        x = x.unsqueeze(1)
        feat = self.pool(self.features(x)).flatten(1)
        return self.classifier(feat).squeeze(-1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "x": torch.stack([b["x"] for b in batch]),
        "y": torch.stack([b["y"] for b in batch]),
        "patient_id": [b["patient_id"] for b in batch],
        "window_idx": [b["window_idx"] for b in batch],
        "start_time_sec": [b["start_time_sec"] for b in batch],
        "center_time_sec": [b["center_time_sec"] for b in batch],
    }


def make_loader(dataset: RawEEGWindowDataset, args: argparse.Namespace, train: bool) -> DataLoader:
    sampler = None
    shuffle = train
    if train and args.weighted_sampler:
        labels = dataset.labels
        pos = max(float(labels.sum()), 1.0)
        neg = max(float(labels.shape[0] - labels.sum()), 1.0)
        weights = np.where(labels > 0.5, 0.5 / pos, 0.5 / neg)
        sampler = WeightedRandomSampler(weights.astype(np.float64), len(weights), replacement=True)
        shuffle = False
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, sampler=sampler, num_workers=args.num_workers, collate_fn=collate)


def metrics_from_logits(y_true: np.ndarray, logits: np.ndarray, threshold: float) -> dict[str, float]:
    probs = 1.0 / (1.0 + np.exp(-logits))
    pred = (probs >= threshold).astype(np.int64)
    y_int = y_true.astype(np.int64)
    tp = int(((pred == 1) & (y_int == 1)).sum())
    fp = int(((pred == 1) & (y_int == 0)).sum())
    tn = int(((pred == 0) & (y_int == 0)).sum())
    fn = int(((pred == 0) & (y_int == 1)).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    specificity = tn / (tn + fp) if tn + fp > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    out: dict[str, float] = {
        "auprc": math.nan,
        "auroc": math.nan,
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
    }
    if len(np.unique(y_int)) == 2:
        out["auroc"] = float(roc_auc_score(y_int, probs))
        out["auprc"] = float(average_precision_score(y_int, probs))
    return out


def best_f1_threshold(y_true: np.ndarray, logits: np.ndarray) -> tuple[float, float]:
    if y_true.size == 0 or np.unique(y_true.astype(np.int64)).size < 2:
        return 0.5, math.nan
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.01, 0.99, 99):
        f1 = metrics_from_logits(y_true, logits, float(thr))["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, float(best_f1)


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device, pos_weight: torch.Tensor | None) -> float:
    model.train()
    total_loss = 0.0
    total_n = 0
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach().cpu()) * y.numel()
        total_n += int(y.numel())
    return total_loss / max(total_n, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, pos_weight: torch.Tensor | None, state_threshold: float) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    all_y, all_logits, rows = [], [], []
    total_loss = 0.0
    total_n = 0
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        y_np = y.detach().cpu().numpy().astype(np.float64)
        logits_np = logits.detach().cpu().numpy().astype(np.float64)
        probs = 1.0 / (1.0 + np.exp(-logits_np))
        all_y.append(y_np)
        all_logits.append(logits_np)
        total_loss += float(loss.detach().cpu()) * y.numel()
        total_n += int(y.numel())
        for pid, wi, start, center, yy, logit, prob in zip(batch["patient_id"], batch["window_idx"], batch["start_time_sec"], batch["center_time_sec"], y_np, logits_np, probs, strict=True):
            rows.append({
                "patient_id": pid,
                "window_index": int(wi),
                "start_time_sec": float(start),
                "center_time_sec": float(center),
                "state_target": int(yy),
                "state_prob": float(prob),
                "onset_prob": 0.0,
                "offset_prob": 0.0,
                "state_logit": float(logit),
                "onset_logit": 0.0,
                "offset_logit": 0.0,
                "stft_channel_peak_prob": math.nan,
                "channel_support_count": 0.0,
                "region_peak_prob": math.nan,
                "dominant_region": "",
            })
    y_full = np.concatenate(all_y)
    logits_full = np.concatenate(all_logits)
    metrics = metrics_from_logits(y_full, logits_full, state_threshold)
    best_thr, best_f1 = best_f1_threshold(y_full, logits_full)
    metrics["best_threshold"] = best_thr
    metrics["f1_at_best_threshold"] = best_f1
    metrics["loss"] = total_loss / max(total_n, 1)
    return metrics, rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_window_predictions(output_dir: Path, split: str, rows: list[dict[str, Any]]) -> None:
    out_dir = output_dir / "temporal_state_boundary_predictions" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    by_patient: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_patient.setdefault(str(row["patient_id"]), []).append(row)
    fields = [
        "patient_id", "window_index", "start_time_sec", "center_time_sec",
        "state_target", "state_prob", "onset_prob", "offset_prob",
        "state_logit", "onset_logit", "offset_logit",
        "stft_channel_peak_prob", "channel_support_count", "region_peak_prob", "dominant_region",
    ]
    for patient_id, patient_rows in by_patient.items():
        with (out_dir / f"{patient_id}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(patient_rows)


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train epileptic-spasm EEG-only EfficientNet-B0 baseline on our EEG-only splits.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--event-csv", type=Path, required=True, help="事件区间 CSV，字段为 patient_id,onset_sec,offset_sec。")
    parser.add_argument("--event-npz-dir", type=Path, default=DEFAULT_EVENT_NPZ_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--eeg-modality", default="EEG_AVG", choices=["EEG_AVG", "EEG_LONG", "EEG_TRAN", "EEG_RAW"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", default="all")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--weighted-sampler", action="store_true")
    parser.add_argument("--pos-weight", action="store_true")
    parser.add_argument("--state-threshold", type=float, default=0.25)
    parser.add_argument("--max-train-windows", type=int, default=0)
    parser.add_argument("--max-val-windows", type=int, default=0)
    return parser.parse_args()


def train_one_fold(args: argparse.Namespace, fold: int, device: torch.device) -> dict[str, Any]:
    set_seed(args.seed + int(fold))
    splits = load_fold_splits(args.split_dir, fold)
    event_intervals_by_pid = load_event_intervals_csv(args.event_csv)
    train_ds = RawEEGWindowDataset(build_sources(args.data_dir, splits["train"], args.eeg_modality, args.event_npz_dir, event_intervals_by_pid), args.max_train_windows)
    val_ds = RawEEGWindowDataset(build_sources(args.data_dir, splits["val"], args.eeg_modality, args.event_npz_dir, event_intervals_by_pid), args.max_val_windows)
    n_channels = int(train_ds[0]["x"].shape[0])
    model = SpasmEEGEfficientNetClassifier(n_channels=n_channels).to(device)
    labels = train_ds.labels
    pos_weight = None
    if args.pos_weight:
        pos = max(float(labels.sum()), 1.0)
        neg = max(float(labels.shape[0] - labels.sum()), 1.0)
        pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=device)
    train_loader = make_loader(train_ds, args, train=True)
    val_loader = make_loader(val_ds, args, train=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    run_name = args.run_name.format(fold=fold, eeg_modality=args.eeg_modality) if args.run_name else f"fold{fold}_spasms_eeg_efficientnet_{args.eeg_modality}"
    output_dir = args.output_root / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(json_safe({**vars(args), "fold": fold}), ensure_ascii=False, indent=2), encoding="utf-8")
    history = []
    best_score = -math.inf
    print(json.dumps({"fold": fold, "event": "start", "output_dir": str(output_dir)}, ensure_ascii=False), flush=True)
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device, pos_weight)
        val_metrics, val_rows = evaluate(model, val_loader, device, pos_weight, args.state_threshold)
        row = {"fold": fold, "epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val_metrics": val_metrics}, output_dir / "last.pt")
        score = val_metrics["auprc"] if val_metrics["auprc"] is not None else -float(val_metrics["loss"])
        if float(score) > best_score:
            best_score = float(score)
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val_metrics": val_metrics}, output_dir / "best.pt")
            write_csv(output_dir / "val_predictions.csv", val_rows)
            write_window_predictions(output_dir, "val", val_rows)
    write_csv(output_dir / "train_log.csv", history)
    state_metrics = {k[4:]: v for k, v in history[-1].items() if k.startswith("val_") and k != "val_loss"}
    report = {
        "model": "spasms_eeg_efficientnet",
        "feature": "raw",
        "fold": fold,
        "eeg_modality": args.eeg_modality,
        "metadata": {"n_train_windows": len(train_ds), "n_val_windows": len(val_ds)},
        "splits": {"val": {"split": "val", "state_metrics": state_metrics}},
        "best_score": best_score,
        "last_epoch": history[-1],
        "output_dir": output_dir,
    }
    (output_dir / "report.json").write_text(json.dumps(json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"fold": fold, "event": "done", "best_score": best_score}, ensure_ascii=False), flush=True)
    return report


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    reports = [train_one_fold(args, fold, device) for fold in parse_folds(args.folds)]
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = {"model": "spasms_eeg_efficientnet", "eeg_modality": args.eeg_modality, "reports": reports}
    (args.output_root / f"summary_spasms_eeg_efficientnet_{args.eeg_modality}.json").write_text(json.dumps(json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
