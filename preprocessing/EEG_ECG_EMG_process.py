"""
Part2: ECG/EMG的识别和处理并与处理好的EEG合并(正式处理版)。
主要功能：
1. 读取预处理后的四种参考 EEG（avg/long/tran/raw）与配对原始 EDF。
2. 自动识别 ECG 通道和 2 个 EMG 通道。
3. 提取 eegonset / eegend 并完成事件配对。
4. 对 ECG、EMG 做预处理，并仅对 EMG 应用 ECG-SSP。
5. 按 EEG_avg/EEG_long/EEG_tran/EEG_raw/ECG/EMG 六个模态分别导出患者级 npz。

EEG 参考类型说明：
  avg  — 平均参考，19 导联
  long — 纵向双极，18 导联
  tran — 横向双极，18 导联
  raw  — 原始参考，19 导联
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent

import mne
import numpy as np

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = SCRIPT_DIR.parent / "data"
PROCESSED_EEG_DIR = BASE_DIR / "edf_data_processed"
RAW_EDF_DIR = BASE_DIR / "All_edf_data"
NPZ_DIR = BASE_DIR / "npz_for_STFT"
OUTPUT_DIR = NPZ_DIR
LOG_PATH = OUTPUT_DIR / "pipeline_log.txt"

EEG_19 = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4",
    "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6",
    "Fz", "Cz", "Pz",
]

# 四种参考类型及其期望导联数。
EEG_REF_TYPES: Dict[str, int] = {
    "avg": 19,
    "long": 18,
    "tran": 18,
    "raw": 19,
}
EEG_REF_SUFFIXES: List[str] = list(EEG_REF_TYPES.keys())

FALLBACK_ECG_CHANNELS = ["POL X5", "POL X7"]
FALLBACK_EMG_CHANNELS = ["POL X1", "POL X2"]
N_EMG_CHANNELS = 2
EVENT_ONSET_LABELS = {"eegonset", "eegoset"}
EVENT_END_LABELS = {"eegend", "eeg停止"}
SPECIAL_EVENT_LABELS = {"szonset", "szend"}

LINE_FREQ = 50.0
EEG_TARGET_SFREQ = 500.0
ECG_TARGET_SFREQ = 500.0
EMG_TARGET_SFREQ = 2000.0
ECG_BANDPASS = (0.5, 40.0)
EMG_BANDPASS = (20.0, 200.0)
SSP_N_COMPONENTS = 2
SSP_TMIN = -0.2
SSP_TMAX = 0.4
SSP_MAX_SECONDS = 60.0

# 测试开关：当前只随机处理 10 个患者，方便快速验证 NPZ 生成流程。
# 正式跑全量时，将 TEST_RANDOM_10_PATIENTS 改为 False。
TEST_RANDOM_10_PATIENTS = False
TEST_RANDOM_N_PATIENTS = 10
TEST_RANDOM_SEED = 20260423


@dataclass
class FileInfo:
    sets: Dict[str, Optional[Path]] = field(default_factory=dict)  # ref_type -> .set path
    edf: Optional[Path] = None


@dataclass
class ChannelReport:
    candidates: List[str] = field(default_factory=list)
    selected: Optional[str] = None
    matched: bool = False
    mode: str = ""
    selected_list: List[str] = field(default_factory=list)


@dataclass
class EventReport:
    onset_count: int = 0
    end_count: int = 0
    paired_intervals: List[Tuple[float, float]] = field(default_factory=list)
    orphan_tags: List[str] = field(default_factory=list)


@dataclass
class PreprocessReport:
    ecg_status: str = "SKIPPED"
    emg_status: str = "SKIPPED"
    ssp_status: str = "SKIPPED"
    n_projs_removed: int = 0
    errors: List[str] = field(default_factory=list)


@dataclass
class NpzReport:
    saved: Optional[Dict[str, Path]] = None
    shape: Optional[Dict[str, Tuple[int, int]]] = None
    status: str = "SKIPPED"
    error: Optional[str] = None


@dataclass
class PatientReport:
    patient_id: str
    files: FileInfo
    ecg: ChannelReport = field(default_factory=ChannelReport)
    emg: ChannelReport = field(default_factory=ChannelReport)
    events: EventReport = field(default_factory=EventReport)
    preprocessing: PreprocessReport = field(default_factory=PreprocessReport)
    npz: NpzReport = field(default_factory=NpzReport)
    errors: List[str] = field(default_factory=list)


# 确保输出目录存在，不存在时递归创建。
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


# 初始化日志系统，同时输出到控制台和 pipeline_log.txt。
def setup_logging(log_path: Path = LOG_PATH) -> logging.Logger:
    ensure_dir(log_path.parent)
    logger = logging.getLogger("eeg_ecg_emg_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    return logger


# 归一化通道名，便于匹配不同写法的 EEG/EDF 标签。
def norm_label(label: str) -> str:
    s = label.strip().lower()
    s = re.sub(r"[-_]\d+$", "", s)
    for pat in ["eeg", "pol", "ref", "-ref", " av", "-av", "avg", "ref.", "refe", "reference"]:
        s = s.replace(pat, "")
    return s.replace(" ", "").replace("-", "").replace("_", "").replace("$", "")


# 按候选优先级返回第一个存在的通道名。
def match_first_present(candidates: Sequence[str], all_ch_names: Sequence[str]) -> Optional[str]:
    norm_map: Dict[str, str] = {}
    for ch in all_ch_names:
        norm_map.setdefault(norm_label(ch), ch)
    for cand in candidates:
        if cand in all_ch_names:
            return cand
        hit = norm_map.get(norm_label(cand))
        if hit:
            return hit
    return None


# 用多种编码尝试读取 EDF，提升中文或非 UTF-8 文件兼容性。
def read_edf_robust(edf_path: Path, preload: bool = True, verbose: str = "WARNING") -> mne.io.BaseRaw:
    last_err: Optional[Exception] = None
    for enc in ("utf-8", "gb18030", "cp936", "big5", "latin1", "cp1252"):
        try:
            return mne.io.read_raw_edf(str(edf_path), preload=preload, verbose=verbose, encoding=enc)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"无法读取 EDF: {edf_path}") from last_err


# 将路径格式化为日志友好的短路径字符串。
def short_path(path: Optional[Path]) -> str:
    if path is None:
        return "None"
    try:
        return str(path.relative_to(OUTPUT_DIR))
    except ValueError:
        return str(path)


# 解析 .set 文件名，兼容：
# {patient_id}_avg_ref.set
# {patient_id}_long_bip.set
# {patient_id}_tran_bip.set
# {patient_id}_raw19.set
# 同时也兼容旧格式：
# {patient_id}_avg.set / _long.set / _tran.set / _raw.set
def parse_set_stem(stem: str) -> Tuple[Optional[str], Optional[str]]:
    patterns = [
        (r"^(.+)_avg_ref$", "avg"),
        (r"^(.+)_avg$", "avg"),

        (r"^(.+)_long_bip$", "long"),
        (r"^(.+)_long$", "long"),

        (r"^(.+)_tran_bip$", "tran"),
        (r"^(.+)_tran$", "tran"),

        (r"^(.+)_raw19$", "raw"),
        (r"^(.+)_raw$", "raw"),
    ]

    for pattern, ref_type in patterns:
        m = re.match(pattern, stem)
        if m:
            base_id = m.group(1)
            return base_id, ref_type

    return None, None


# 遍历 EEG .set 与原始 EDF，按 base patient_id 生成患者文件配对表。
# 支持文件命名：
# {patient_id}_avg_ref.set / {patient_id}_long_bip.set / {patient_id}_tran_bip.set / {patient_id}_raw19.set
# 也兼容：
# {patient_id}_avg.set / {patient_id}_long.set / {patient_id}_tran.set / {patient_id}_raw.set
def collect_patient_files(
    processed_dir: Path = PROCESSED_EEG_DIR,
    raw_edf_dir: Path = RAW_EDF_DIR,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, FileInfo]:
    set_files = sorted(processed_dir.rglob("*.set"))
    edf_by_stem: Dict[str, List[Path]] = {}

    for edf_path in raw_edf_dir.rglob("*.edf"):
        stem = edf_path.stem
        edf_by_stem.setdefault(stem, []).append(edf_path)

    patient_files: Dict[str, FileInfo] = {}

    for set_path in set_files:
        stem = set_path.stem

        base_id, ref_type = parse_set_stem(stem)

        if ref_type is None or base_id is None:
            if logger:
                logger.warning(
                    "unrecognized .set suffix "
                    "(expected _avg_ref/_long_bip/_tran_bip/_raw19 or _avg/_long/_tran/_raw): %s",
                    set_path,
                )
            continue

        if base_id not in patient_files:
            edf_path = choose_best_match(set_path, edf_by_stem.get(base_id, []))
            patient_files[base_id] = FileInfo(sets={}, edf=edf_path)
            if logger and edf_path is None:
                logger.warning("patient=%s | original EDF not found", base_id)

        patient_files[base_id].sets[ref_type] = set_path

    for patient_id, info in patient_files.items():
        for ref in EEG_REF_SUFFIXES:
            if ref not in info.sets and logger:
                logger.warning("patient=%s | missing EEG ref type: %s", patient_id, ref)

    return patient_files


# 在同名候选文件中选择与参考路径最接近的一项。
def choose_best_match(reference_path: Path, candidates: Sequence[Path]) -> Optional[Path]:
    if not candidates:
        return None
    ref_parts = set(reference_path.parent.parts)
    scored = []
    for cand in candidates:
        same_parent = cand.parent == reference_path.parent
        overlap = len(ref_parts.intersection(cand.parent.parts))
        scored.append((not same_parent, -overlap, str(cand), cand))
    scored.sort()
    return scored[0][3]


# 按 ECG/EKG 名称优先、患者编号规则回退的规则识别 ECG 通道。
def identify_ecg_channel(
    raw: mne.io.BaseRaw,
    patient_id: str = "",
    x5_prefixes: Tuple[str, ...] = ("DEV",),
    force_x5: bool = False,
) -> ChannelReport:
    report = ChannelReport()
    name_hits = [ch for ch in raw.ch_names if re.search(r"(ecg|ekg)", ch, re.IGNORECASE)]
    report.candidates = name_hits.copy()
    if name_hits:
        report.selected = name_hits[0]
        report.matched = True
        report.mode = "NAME_ECG_EKG"
        return report

    present_fallbacks = [ch for ch in FALLBACK_ECG_CHANNELS if ch in raw.ch_names]
    report.candidates = present_fallbacks
    patient_prefix = patient_id.upper()
    fallback = "POL X5" if force_x5 or patient_prefix.startswith(x5_prefixes) else "POL X7"
    report.selected = fallback if fallback in raw.ch_names else None
    if report.selected is not None:
        report.matched = True
        report.mode = f"{fallback.replace(' ', '_')}_FIXED_BY_PATIENT_ID"
        return report

    report.matched = False
    report.mode = "UNMATCHED"
    return report


# 按 EMG 标识优先、POL X1-X2 回退的规则识别 2 个 EMG 通道。
def identify_emg_channels(raw: mne.io.BaseRaw, patient_id: str = "") -> ChannelReport:
    report = ChannelReport()
    emg_hits = [ch for ch in raw.ch_names if re.search(r"emg", ch, re.IGNORECASE)]
    if len(emg_hits) >= N_EMG_CHANNELS:
        report.mode = "NAME_EMG"
        report.selected_list = emg_hits[:N_EMG_CHANNELS]
        report.candidates = emg_hits
        report.matched = True
        return report

    fallback_hits = []
    for candidate in FALLBACK_EMG_CHANNELS:
        hit = match_first_present([candidate], raw.ch_names)
        if hit:
            fallback_hits.append(hit)
    report.mode = "POL_X1_X2"
    report.candidates = fallback_hits
    report.selected_list = fallback_hits[:N_EMG_CHANNELS]
    report.matched = len(report.selected_list) == N_EMG_CHANNELS
    return report


# 从预处理 EEG 中按标准 10-20 体系顺序挑选 19 个通道。
def pick_eeg_19(raw_eeg: mne.io.BaseRaw) -> List[str]:
    found: List[str] = []
    for want in EEG_19:
        labels = [want]
        if want == "O2":
            labels.append("02")
        if want == "Fp1":
            labels.append("FPI")
        candidates: List[str] = []
        for label in labels:
            candidates.extend([f"EEG {label}-Ref", f"EEG {label}-AV", f"{label}-Ref", f"{label}-AV", label])
        hit = match_first_present(candidates, raw_eeg.ch_names)
        if hit and hit not in found:
            found.append(hit)
    return found


# 按病例修正少数非标准或误写事件标注。
def classify_special_event(normalized: str, label_index: int, label_overrides: dict) -> Optional[str]:
    # 私有配置可指定某标记的全部出现次数，或仅指定第几次出现。
    return label_overrides.get(f"{normalized}:{label_index}", label_overrides.get(normalized))


# 从处理后的 .set 注释中只读取指定开始/结束标签，并按结束点向前配对。
# 同一段发作在同一个结束点之前可能同时有 EEGonset/eegonset 等重复开始标记，只保留最早开始。
def read_eeg_events_from_set(set_path: Path, record_overrides: dict) -> EventReport:
    manual_intervals = record_overrides.get("manual_event_intervals")
    if manual_intervals is not None:
        return EventReport(
            onset_count=len(manual_intervals),
            end_count=len(manual_intervals),
            paired_intervals=list(manual_intervals),
        )

    raw = mne.io.read_raw_eeglab(str(set_path), preload=False, verbose="WARNING")
    anns = raw.annotations
    report = EventReport()
    onsets: List[Tuple[float, str]] = [
        (float(time), str(label)) for time, label in record_overrides.get("manual_event_onsets", [])
    ]
    label_overrides = record_overrides.get("label_overrides", {})
    if anns is None or len(anns) == 0:
        return report

    ends: List[Tuple[float, str]] = []
    label_counts: Dict[str, int] = {}
    for onset, desc in zip(anns.onset, anns.description):
        normalized = str(desc).strip().lower().replace(" ", "")
        if normalized in EVENT_ONSET_LABELS or normalized in EVENT_END_LABELS or normalized in SPECIAL_EVENT_LABELS:
            label_counts[normalized] = label_counts.get(normalized, 0) + 1

        special_kind = classify_special_event(normalized, label_counts.get(normalized, 0), label_overrides)
        if special_kind == "onset":
            onsets.append((float(onset), str(desc)))
        elif special_kind == "end":
            ends.append((float(onset), str(desc)))
        elif normalized in EVENT_ONSET_LABELS:
            onsets.append((float(onset), str(desc)))
        elif normalized in EVENT_END_LABELS:
            ends.append((float(onset), str(desc)))

    onsets.sort(key=lambda x: x[0])
    ends.sort(key=lambda x: x[0])
    report.onset_count = len(onsets)
    report.end_count = len(ends)

    onset_idx = 0
    for end, _ in ends:
        first_candidate_idx = onset_idx
        while onset_idx < len(onsets) and onsets[onset_idx][0] <= end:
            onset_idx += 1
        if first_candidate_idx == onset_idx:
            report.orphan_tags.append(f"orphan eegend at {end:.3f}s")
            continue

        start = onsets[first_candidate_idx][0]
        report.paired_intervals.append((start, end))
        for duplicate_onset, _ in onsets[first_candidate_idx + 1 : onset_idx]:
            report.orphan_tags.append(
                f"重复 eegonset 已并入同一事件: eegonset={duplicate_onset:.3f}, eegend={end:.3f}"
            )

    for onset, _ in onsets[onset_idx:]:
        report.orphan_tags.append(f"orphan eegonset at {onset:.3f}s")
    return report


# 在考虑 Nyquist 频率后安全执行 MNE 带通滤波。
def safe_filter(raw: mne.io.BaseRaw, l_freq: float, h_freq: float, picks: Optional[Sequence[str]] = None) -> None:
    nyquist = float(raw.info["sfreq"]) / 2.0
    adjusted_high = min(h_freq, nyquist - 1.0)
    if adjusted_high <= l_freq:
        raise ValueError(f"invalid bandpass {l_freq}-{h_freq} for sfreq={raw.info['sfreq']}")
    if picks is None:
        picks = raw.ch_names
    raw.filter(l_freq, adjusted_high, picks=picks, verbose="WARNING")


# 提取 ECG 通道并执行重采样、50Hz 陷波和 0.5-40Hz 带通。
def preprocess_ecg(raw_edf: mne.io.BaseRaw, ecg_channel: str) -> mne.io.BaseRaw:
    raw_ecg = raw_edf.copy().pick([ecg_channel])
    raw_ecg.set_channel_types({ecg_channel: "ecg"}, verbose="WARNING")
    raw_ecg.load_data()
    if abs(float(raw_ecg.info["sfreq"]) - ECG_TARGET_SFREQ) > 1e-6:
        raw_ecg.resample(ECG_TARGET_SFREQ, npad="auto", verbose="WARNING")
    raw_ecg.notch_filter([LINE_FREQ], picks=raw_ecg.ch_names, verbose="WARNING")
    safe_filter(raw_ecg, ECG_BANDPASS[0], ECG_BANDPASS[1], picks=raw_ecg.ch_names)
    return raw_ecg


# 提取 EMG 通道并执行重采样、50Hz 陷波和 20-200Hz 带通。
def preprocess_emg(raw_edf: mne.io.BaseRaw, emg_channels: Sequence[str]) -> mne.io.BaseRaw:
    raw_emg = raw_edf.copy().pick(list(emg_channels))
    raw_emg.set_channel_types({ch: "emg" for ch in raw_emg.ch_names}, verbose="WARNING")
    raw_emg.load_data()
    if abs(float(raw_emg.info["sfreq"]) - EMG_TARGET_SFREQ) > 1e-6:
        raw_emg.resample(EMG_TARGET_SFREQ, npad="auto", verbose="WARNING")
    raw_emg.notch_filter([LINE_FREQ], picks=raw_emg.ch_names, verbose="WARNING")
    safe_filter(raw_emg, EMG_BANDPASS[0], EMG_BANDPASS[1], picks=raw_emg.ch_names)
    return raw_emg


# 读取指定参考类型的 EEG，做重采样到 500Hz 和通道选择，不做滤波或 SSP。
# avg/raw：按 10-20 名称匹配 19 导联；long/tran：直接取文件中全部导联。
def prepare_eeg_raw(set_path: Path, ref_type: str) -> mne.io.BaseRaw:
    n_expected = EEG_REF_TYPES[ref_type]
    raw_eeg = mne.io.read_raw_eeglab(str(set_path), preload=False, verbose="WARNING")

    if ref_type in ("avg", "raw"):
        eeg_channels = pick_eeg_19(raw_eeg)
        if len(eeg_channels) != len(EEG_19):
            missing = [ch for ch in EEG_19 if not any(norm_label(ch) == norm_label(f) for f in eeg_channels)]
            raise RuntimeError(f"EEG {ref_type} 19通道不完整: found={len(eeg_channels)}, missing={missing}")
        raw_eeg.pick(eeg_channels)
    else:
        # long/tran 文件已包含正确的双极导联，直接验证数量。
        if len(raw_eeg.ch_names) != n_expected:
            raise RuntimeError(
                f"EEG {ref_type} 期望 {n_expected} 导联，实际为 {len(raw_eeg.ch_names)}"
            )

    raw_eeg.load_data()
    raw_eeg.set_channel_types({ch: "eeg" for ch in raw_eeg.ch_names}, verbose="WARNING")
    if abs(float(raw_eeg.info["sfreq"]) - EEG_TARGET_SFREQ) > 1e-6:
        raw_eeg.resample(EEG_TARGET_SFREQ, npad="auto", verbose="WARNING")
    return raw_eeg


# 基于预处理 ECG 为 EMG 目标通道计算 SSP 投影器。
def make_ecg_projectors_for_target(
    target_raw: mne.io.BaseRaw,
    ecg_raw: mne.io.BaseRaw,
    n_components: int = SSP_N_COMPONENTS,
) -> List[mne.Projection]:
    target = target_raw.copy().load_data()
    ecg = ecg_raw.copy().load_data()
    if abs(float(ecg.info["sfreq"]) - float(target.info["sfreq"])) > 1e-6:
        ecg.resample(float(target.info["sfreq"]), npad="auto", verbose="WARNING")

    n_times = min(target.n_times, ecg.n_times)
    max_times = int(round(SSP_MAX_SECONDS * float(target.info["sfreq"])))
    if max_times > 0:
        n_times = min(n_times, max_times)
    target.crop(tmin=0, tmax=(n_times - 1) / float(target.info["sfreq"]), include_tmax=True)
    ecg.crop(tmin=0, tmax=(n_times - 1) / float(target.info["sfreq"]), include_tmax=True)

    ecg_name = "ECG_SSP"
    ch_names = list(target.ch_names) + [ecg_name]
    ch_types = ["eeg"] * len(target.ch_names) + ["ecg"]
    data = np.vstack([target.get_data(), ecg.get_data()[0:1]])
    info = mne.create_info(ch_names, sfreq=float(target.info["sfreq"]), ch_types=ch_types)
    combined = mne.io.RawArray(data, info, verbose="WARNING")

    # SSP 分量数必须低于目标通道数；EMG 只有 2 通道，最多只能投影 1 个分量。
    n_eeg = min(n_components, max(1, len(target.ch_names) - 1))
    projs, _ = mne.preprocessing.compute_proj_ecg(
        combined,
        ch_name=ecg_name,
        n_grad=0,
        n_mag=0,
        n_eeg=n_eeg,
        tmin=SSP_TMIN,
        tmax=SSP_TMAX,
        reject=None,
        avg_ref=False,
        no_proj=True,
        verbose="WARNING",
    )
    return list(projs)


# 将 ECG-SSP 投影器加载到 EMG Raw 并立即应用。
def apply_ecg_ssp(target_raw: mne.io.BaseRaw, projs: Sequence[mne.Projection]) -> int:
    if not projs:
        return 0
    target_raw.add_proj(list(projs), remove_existing=False, verbose="WARNING")
    target_raw.apply_proj(verbose="WARNING")
    return len(projs)


# 串联 ECG/EMG 预处理，并只对 EMG 执行 ECG-SSP。
def preprocess_modalities(
    raw_edf: mne.io.BaseRaw,
    ecg_channel: str,
    emg_channels: Sequence[str],
    report: PreprocessReport,
) -> Tuple[mne.io.BaseRaw, mne.io.BaseRaw]:
    raw_ecg = preprocess_ecg(raw_edf, ecg_channel)
    report.ecg_status = "resample→500 Hz, notch 50, bandpass 0.5–40 — OK"

    raw_emg = preprocess_emg(raw_edf, emg_channels)
    report.emg_status = "resample→2000 Hz, notch 50, bandpass 20–200 — OK"

    n_removed = 0
    try:
        emg_projs = make_ecg_projectors_for_target(raw_emg, raw_ecg)
        n_removed += apply_ecg_ssp(raw_emg, emg_projs)
        report.n_projs_removed = n_removed
        report.ssp_status = f"EMG only, n_projs_removed = {n_removed} — OK"
    except Exception as exc:
        report.ssp_status = "FAILED"
        report.errors.append(f"SSP failed: {exc}")
    return raw_ecg, raw_emg


# 保存单个模态的患者级 NPZ。
def save_modality_npz(
    save_path: Path,
    raw: mne.io.BaseRaw,
    patient_id: str,
    modality: str,
    event_intervals: Sequence[Tuple[float, float]],
) -> Tuple[int, int]:
    data = raw.get_data().astype(np.float32, copy=False)
    data *= 1e6  # volts → microvolts
    np.savez_compressed(
        save_path,
        data=data,
        sfreq=np.float64(float(raw.info["sfreq"])),
        ch_names=np.array(raw.ch_names, dtype=str),
        patient_id=np.array(patient_id, dtype=str),
        modality=np.array(modality, dtype=str),
        event_intervals=np.array(event_intervals, dtype=np.float64),
    )
    return tuple(data.shape)


# 将四种参考 EEG、ECG 和 EMG 分别保存为 STFT 输入 NPZ。
# 输出文件命名：{patient_id}_EEG_avg.npz / _EEG_long.npz / _EEG_tran.npz / _EEG_raw.npz
#              {patient_id}_ECG.npz / {patient_id}_EMG.npz
def save_patient_npz(
    patient_id: str,
    raw_eegs: Dict[str, mne.io.BaseRaw],   # ref_type -> raw_eeg
    raw_ecg: mne.io.BaseRaw,
    raw_emg: mne.io.BaseRaw,
    event_intervals: Sequence[Tuple[float, float]],
    out_dir: Path = NPZ_DIR,
) -> NpzReport:
    report = NpzReport()
    ensure_dir(out_dir)

    if raw_ecg.n_times <= 1 or raw_emg.n_times <= 1:
        raise RuntimeError("ECG/EMG 数据长度不足。")
    for ref_type, raw_eeg in raw_eegs.items():
        if raw_eeg.n_times <= 1:
            raise RuntimeError(f"EEG {ref_type} 数据长度不足。")

    saved: Dict[str, Path] = {}
    shapes: Dict[str, Tuple[int, int]] = {}

    # 保存四种参考 EEG。
    for ref_type in EEG_REF_SUFFIXES:
        raw_eeg = raw_eegs.get(ref_type)
        if raw_eeg is None:
            continue
        n_expected = EEG_REF_TYPES[ref_type]
        if len(raw_eeg.ch_names) != n_expected:
            raise RuntimeError(
                f"EEG {ref_type} 通道数应为 {n_expected}，实际为 {len(raw_eeg.ch_names)}"
            )
        modality_str = f"EEG_{ref_type}"
        save_path = out_dir / f"{patient_id}_EEG_{ref_type}.npz"
        shapes[modality_str] = save_modality_npz(
            save_path, raw_eeg, patient_id, modality_str.upper(), event_intervals
        )
        saved[modality_str] = save_path

    # 保存 ECG。
    if len(raw_ecg.ch_names) != 1:
        raise RuntimeError(f"ECG 通道数应为 1，实际为 {len(raw_ecg.ch_names)}")
    save_path = out_dir / f"{patient_id}_ECG.npz"
    shapes["ECG"] = save_modality_npz(save_path, raw_ecg, patient_id, "ECG", event_intervals)
    saved["ECG"] = save_path

    # 保存 EMG。
    if len(raw_emg.ch_names) != N_EMG_CHANNELS:
        raise RuntimeError(f"EMG 通道数应为 {N_EMG_CHANNELS}，实际为 {len(raw_emg.ch_names)}")
    save_path = out_dir / f"{patient_id}_EMG.npz"
    shapes["EMG"] = save_modality_npz(save_path, raw_emg, patient_id, "EMG", event_intervals)
    saved["EMG"] = save_path

    report.saved = saved
    report.shape = shapes
    report.status = "OK"
    return report


# 将事件配对区间格式化为 A-B 秒的一行摘要。
def format_event_intervals(intervals: Sequence[Tuple[float, float]]) -> str:
    if not intervals:
        return "None"
    return "; ".join(f"{start:.3f}-{end:.3f}s" for start, end in intervals)


# 将通道列表格式化为简洁日志文本。
def format_channel_list(channels: Sequence[str]) -> str:
    return ", ".join(channels) if channels else "None"


# 将预处理状态压缩成成功/失败。
def success_label(ok: bool) -> str:
    return "成功" if ok else "失败"


# 将患者处理结果格式化为单行日志摘要。
def format_patient_report(report: PatientReport) -> str:
    ecg_ok = report.preprocessing.ecg_status.endswith("OK")
    emg_filter_ok = report.preprocessing.emg_status.endswith("OK")
    emg_ssp_ok = report.preprocessing.ssp_status.endswith("OK")
    emg_ok = emg_filter_ok and emg_ssp_ok
    eeg_refs = list(report.files.sets.keys())
    return (
        f"【{report.patient_id}】"
        f"EEG参考：{eeg_refs}"
        f"ECG：【{report.ecg.selected or 'None'}】"
        f"EMG：【{format_channel_list(report.emg.selected_list)}】"
        f"[Events]:{format_event_intervals(report.events.paired_intervals)}"
        f"[预处理]：ECG【{success_label(ecg_ok)}】"
        f"EMG（包括滤波和SSP）:【{success_label(emg_ok)}】"
        f"[NPZ]：{report.npz.status}"
        f"{' ' + str(report.npz.shape) if report.npz.shape else ''}"
    )


# 将患者分块日志逐行写入 logging 系统。
def log_patient_report(logger: logging.Logger, report: PatientReport) -> None:
    logger.info(format_patient_report(report))
    for error in report.preprocessing.errors:
        logger.warning("patient=%s | preprocess_error=%s", report.patient_id, error)
    for error in report.errors:
        logger.warning("patient=%s | error=%s", report.patient_id, error)


# 处理单个患者的完整流程，捕获阶段性错误并返回报告。
def process_patient(
    patient_id: str,
    paths: FileInfo,
    record_overrides: dict,
    x5_prefixes: Tuple[str, ...],
    out_dir: Path,
) -> PatientReport:
    report = PatientReport(patient_id=patient_id, files=paths)

    if not paths.sets:
        report.errors.append("无任何 EEG 参考类型文件，跳过该患者。")
        return report
    if paths.edf is None:
        report.errors.append("缺少对应原始 EDF，跳过该患者。")
        return report

    raw_edf: Optional[mne.io.BaseRaw] = None
    try:
        raw_edf = read_edf_robust(paths.edf, preload=False, verbose="WARNING")
    except Exception as exc:
        report.errors.append(f"EDF 读取失败: {exc}")
        return report

    try:
        report.ecg = identify_ecg_channel(
            raw_edf, patient_id, x5_prefixes, record_overrides.get("force_x5", False)
        )
    except Exception as exc:
        report.errors.append(f"ECG 通道识别失败: {exc}")

    try:
        report.emg = identify_emg_channels(raw_edf, patient_id)
    except Exception as exc:
        report.errors.append(f"EMG 通道识别失败: {exc}")

    # 从任意一个可用的 .set 文件读取事件标注（各参考类型的 annotation 相同）。
    events_set_path = paths.sets.get("avg") or next(iter(paths.sets.values()), None)
    try:
        report.events = read_eeg_events_from_set(events_set_path, record_overrides)
    except Exception as exc:
        report.errors.append(f"事件读取失败: {exc}")

    if not report.ecg.matched or report.ecg.selected is None:
        report.errors.append("未成功匹配 ECG 通道，跳过预处理与 NPZ 保存。")
        return report
    if not report.emg.matched or len(report.emg.selected_list) != N_EMG_CHANNELS:
        report.errors.append(f"未成功匹配 {N_EMG_CHANNELS} 个 EMG 通道，跳过预处理与 NPZ 保存。")
        return report

    # 加载四种参考类型的 EEG。
    raw_eegs: Dict[str, mne.io.BaseRaw] = {}
    for ref_type in EEG_REF_SUFFIXES:
        set_path = paths.sets.get(ref_type)
        if set_path is None:
            continue
        try:
            raw_eegs[ref_type] = prepare_eeg_raw(set_path, ref_type)
        except Exception as exc:
            report.errors.append(f"EEG {ref_type} 准备失败: {exc}")

    if not raw_eegs:
        report.errors.append("所有 EEG 参考类型加载均失败，跳过 NPZ 保存。")
        return report

    try:
        raw_ecg, raw_emg = preprocess_modalities(
            raw_edf,
            report.ecg.selected,
            report.emg.selected_list,
            report.preprocessing,
        )
    except Exception as exc:
        report.errors.append(f"ECG/EMG 预处理失败: {exc}")
        report.preprocessing.errors.append(str(exc))
        return report

    try:
        report.npz = save_patient_npz(
            patient_id,
            raw_eegs,
            raw_ecg,
            raw_emg,
            report.events.paired_intervals,
            out_dir=out_dir,
        )
    except Exception as exc:
        report.npz.status = "FAILED"
        report.npz.error = str(exc)
        report.errors.append(f"NPZ 保存失败: {exc}")

    return report


# Pipeline 主入口：遍历所有患者并逐个处理。
def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and export synchronized EEG, ECG and EMG.")
    parser.add_argument("--raw-edf-dir", type=Path, default=RAW_EDF_DIR)
    parser.add_argument("--processed-eeg-dir", type=Path, default=PROCESSED_EEG_DIR)
    parser.add_argument("--output-dir", type=Path, default=NPZ_DIR)
    parser.add_argument("--x5-prefixes", nargs="+", default=["DEV"])
    parser.add_argument("--record-overrides", type=Path, help="Optional private JSON of record-specific corrections.")
    args = parser.parse_args()

    overrides = json.loads(args.record_overrides.read_text(encoding="utf-8")) if args.record_overrides else {}
    x5_prefixes = tuple(prefix.upper() for prefix in args.x5_prefixes)
    ensure_dir(args.output_dir)
    logger = setup_logging(args.output_dir / "pipeline_log.txt")
    logger.info("Pipeline started")
    logger.info("Processed EEG dir: %s", args.processed_eeg_dir)
    logger.info("Raw EDF dir: %s", args.raw_edf_dir)
    logger.info("NPZ output dir: %s", args.output_dir)

    patient_files = collect_patient_files(args.processed_eeg_dir, args.raw_edf_dir, logger=logger)
    logger.info("Collected patients from .set files: %d", len(patient_files))

    patient_ids = sorted(patient_files)
    if TEST_RANDOM_10_PATIENTS:
        rng = random.Random(TEST_RANDOM_SEED)
        sample_size = min(TEST_RANDOM_N_PATIENTS, len(patient_ids))
        patient_ids = sorted(rng.sample(patient_ids, sample_size))
        logger.info(
            "TEST MODE: randomly selected %d patients with seed=%d: %s",
            sample_size,
            TEST_RANDOM_SEED,
            ", ".join(patient_ids),
        )

    for patient_id in patient_ids:
        try:
            report = process_patient(
                patient_id, patient_files[patient_id], overrides.get(patient_id.upper(), {}),
                x5_prefixes, args.output_dir,
            )
        except Exception as exc:
            report = PatientReport(patient_id=patient_id, files=patient_files[patient_id])
            report.errors.append(f"未捕获异常: {exc}")
        log_patient_report(logger, report)

    logger.info("Pipeline finished")


if __name__ == "__main__":
    main()
