"""Event reconstruction, one-to-one event matching and calibration used in the final analysis."""
from __future__ import annotations
import math
from typing import Any, Optional
import numpy as np

CALIBRATION_PARAM_NAMES = [
    "state_threshold",
    "state_high_threshold",
    "onset_peak_threshold",
    "offset_peak_threshold",
    "final_event_score_threshold",
    "boundary_refine_sec",
    "min_event_duration_sec",
    "merge_gap_sec",
]


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else math.nan


def _f1(precision: float, sensitivity: float) -> float:
    if not math.isfinite(precision) or not math.isfinite(sensitivity) or precision + sensitivity <= 0:
        return math.nan
    return float(2.0 * precision * sensitivity / (precision + sensitivity))


def _target_intervals(patient: dict[str, Any]) -> np.ndarray:
    if "true_events" in patient:
        return np.asarray(patient["true_events"], dtype=np.float64).reshape(-1, 2)
    starts = np.asarray(patient["starts_sec"], dtype=np.float64)
    labels = np.asarray(patient["state_target"], dtype=np.int64)
    win_sec = float(patient["window_sec"])
    intervals: list[tuple[float, float]] = []
    idx = 0
    while idx < labels.size:
        if labels[idx] == 0:
            idx += 1
            continue
        start_idx = idx
        while idx < labels.size and labels[idx] == 1:
            idx += 1
        end_idx = idx
        intervals.append((float(starts[start_idx]), float(starts[end_idx - 1] + win_sec)))
    return np.asarray(intervals, dtype=np.float64).reshape(-1, 2)


def _window_labels(patient: dict[str, Any]) -> np.ndarray:
    if "true_events" not in patient:
        return np.asarray(patient["state_target"], dtype=np.int64)
    starts = np.asarray(patient["starts_sec"], dtype=np.float64)
    ends = starts + float(patient["window_sec"])
    labels = np.zeros((starts.shape[0],), dtype=np.int64)
    for onset, offset in _target_intervals(patient):
        overlap = np.minimum(ends, float(offset)) - np.maximum(starts, float(onset))
        labels[overlap > 0.0] = 1
    return labels


def _overlap_duration(a_onset: float, a_offset: float, b_onset: float, b_offset: float) -> float:
    return float(max(0.0, min(a_offset, b_offset) - max(a_onset, b_onset)))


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
    idx = 0
    while idx < low_mask.size:
        if not bool(low_mask[idx]):
            idx += 1
            continue
        start = idx
        while idx < low_mask.size and bool(low_mask[idx]):
            idx += 1
        end = idx
        if not bool(high_mask[start:end].any()):
            continue
        onset = float(centers_sec[start] - step_sec / 2.0)
        offset = float(centers_sec[end - 1] + step_sec / 2.0)
        if offset - onset >= min_duration_sec:
            segments.append((start, end, onset, offset))
    return segments


def _nearest_time_index(centers_sec: np.ndarray, target_sec: float) -> int:
    return int(np.argmin(np.abs(centers_sec - float(target_sec))))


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
    best_idx = int(idxs[int(np.argmax(prob[idxs]))])
    score = float(prob[best_idx])
    if score >= threshold:
        return float(centers_sec[best_idx]), score
    return around_sec, score


def _merge_events(events: list[dict[str, float]], merge_gap_sec: float) -> list[dict[str, float]]:
    if not events:
        return []
    merged = [dict(event) for event in sorted(events, key=lambda item: (item["onset_sec"], item["offset_sec"]))]
    out = [merged[0]]
    for event in merged[1:]:
        last = out[-1]
        if event["onset_sec"] <= last["offset_sec"] + merge_gap_sec:
            last["offset_sec"] = max(last["offset_sec"], event["offset_sec"])
            last["duration_sec"] = max(0.0, last["offset_sec"] - last["onset_sec"])
            for key in ("event_score", "state_score", "onset_score", "offset_score"):
                last[key] = max(float(last[key]), float(event[key]))
        else:
            out.append(event)
    return out


def _candidate_events(patient: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, float]]:
    centers = np.asarray(patient["centers_sec"], dtype=np.float64)
    state_prob = np.asarray(patient["state_prob"], dtype=np.float64)
    onset_prob = np.asarray(patient["onset_prob"], dtype=np.float64)
    offset_prob = np.asarray(patient["offset_prob"], dtype=np.float64)
    step_sec = float(patient["step_sec"])
    segments = _extract_state_segments_hysteresis(
        state_prob,
        centers,
        low_threshold=float(cfg["state_threshold"]),
        high_threshold=float(cfg["state_high_threshold"]),
        step_sec=step_sec,
        min_duration_sec=float(cfg["min_event_duration_sec"]),
    )
    events: list[dict[str, float]] = []
    for start_idx, end_idx, coarse_onset, coarse_offset in segments:
        onset_sec, onset_score = _refine_boundary(
            centers,
            onset_prob,
            coarse_onset,
            float(cfg["boundary_refine_sec"]),
            float(cfg["onset_peak_threshold"]),
        )
        offset_sec, offset_score = _refine_boundary(
            centers,
            offset_prob,
            coarse_offset,
            float(cfg["boundary_refine_sec"]),
            float(cfg["offset_peak_threshold"]),
        )
        if offset_sec <= onset_sec:
            onset_sec = coarse_onset
            offset_sec = coarse_offset
        state_score = float(np.max(state_prob[start_idx:end_idx])) if end_idx > start_idx else 0.0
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
    return _merge_events(events, float(cfg["merge_gap_sec"]))


def _event_counts_at_threshold(
    patients: list[dict[str, Any]],
    event_candidates: dict[str, list[dict[str, float]]],
    threshold: float,
) -> dict[str, float]:
    tp = 0
    fp = 0
    fn = 0
    total_days = 0.0
    onset_errors: list[float] = []
    offset_errors: list[float] = []
    for patient in patients:
        pid = str(patient["patient_id"])
        true_events = _target_intervals(patient)
        selected = [
            event for event in event_candidates.get(pid, [])
            if float(event["event_score"]) >= threshold
        ]
        overlap_pairs: list[tuple[float, int, int]] = []
        for pred_idx, event in enumerate(selected):
            for true_idx, (true_onset, true_offset) in enumerate(true_events):
                overlap = _overlap_duration(
                    float(event["onset_sec"]),
                    float(event["offset_sec"]),
                    float(true_onset),
                    float(true_offset),
                )
                if overlap > 0.0:
                    overlap_pairs.append((overlap, pred_idx, true_idx))
        matched_pred: set[int] = set()
        matched_true: set[int] = set()
        matched_pairs: list[tuple[int, int]] = []
        for _, pred_idx, true_idx in sorted(overlap_pairs, reverse=True):
            if pred_idx in matched_pred or true_idx in matched_true:
                continue
            matched_pred.add(pred_idx)
            matched_true.add(true_idx)
            matched_pairs.append((pred_idx, true_idx))
        for pred_idx, true_idx in matched_pairs:
            onset_errors.append(abs(float(selected[pred_idx]["onset_sec"]) - float(true_events[true_idx, 0])))
            offset_errors.append(abs(float(selected[pred_idx]["offset_sec"]) - float(true_events[true_idx, 1])))
        patient_tp = len(matched_true)
        tp += patient_tp
        fp += len(selected) - patient_tp
        fn += int(true_events.shape[0]) - patient_tp
        total_days += float(patient["duration_sec"]) / 86400.0
    precision = _safe_div(tp, tp + fp)
    sensitivity = _safe_div(tp, tp + fn)
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "sensitivity": sensitivity,
        "precision": precision,
        "f1": _f1(precision, sensitivity),
        "false_alarms_per_day": _safe_div(fp, total_days),
        "false_alarms_per_hour": _safe_div(fp, total_days * 24.0),
        "median_onset_error": float(np.median(onset_errors)) if onset_errors else math.nan,
        "median_offset_error": float(np.median(offset_errors)) if offset_errors else math.nan,
        "total_days": total_days,
    }


def _window_count_metrics_for_threshold(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    pred = probs >= float(threshold)
    tp = int(np.sum(pred & (labels == 1)))
    fp = int(np.sum(pred & (labels == 0)))
    fn = int(np.sum((~pred) & (labels == 1)))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return {
        "window_precision": precision,
        "window_recall": recall,
        "window_f1": _f1(precision, recall),
    }


def _calibration_window_metrics_by_threshold(
    patients: list[dict[str, Any]],
    thresholds: list[float] | np.ndarray,
) -> dict[float, dict[str, float]]:
    labels = np.concatenate([_window_labels(patient) for patient in patients])
    probs = np.concatenate([np.asarray(patient["state_prob"], dtype=np.float64) for patient in patients])
    return {
        float(threshold): _window_count_metrics_for_threshold(labels, probs, float(threshold))
        for threshold in thresholds
    }


def _candidate_events_from_segments(
    patient: dict[str, Any],
    segments: list[tuple[int, int, float, float]],
    cfg: dict[str, float],
) -> list[dict[str, float]]:
    centers = np.asarray(patient["centers_sec"], dtype=np.float64)
    state_prob = np.asarray(patient["state_prob"], dtype=np.float64)
    onset_prob = np.asarray(patient["onset_prob"], dtype=np.float64)
    offset_prob = np.asarray(patient["offset_prob"], dtype=np.float64)
    events: list[dict[str, float]] = []
    for start_idx, end_idx, coarse_onset, coarse_offset in segments:
        onset_sec, onset_score = _refine_boundary(
            centers,
            onset_prob,
            coarse_onset,
            float(cfg["boundary_refine_sec"]),
            float(cfg["onset_peak_threshold"]),
        )
        offset_sec, offset_score = _refine_boundary(
            centers,
            offset_prob,
            coarse_offset,
            float(cfg["boundary_refine_sec"]),
            float(cfg["offset_peak_threshold"]),
        )
        if offset_sec <= onset_sec:
            onset_sec = coarse_onset
            offset_sec = coarse_offset
        state_score = float(np.max(state_prob[start_idx:end_idx])) if end_idx > start_idx else 0.0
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
    return _merge_events(events, float(cfg["merge_gap_sec"]))


def _calibration_metric_row(
    cfg: dict[str, float],
    window_metrics: dict[str, float],
    event_metrics: dict[str, float],
) -> dict[str, float]:
    return {
        **{name: float(cfg[name]) for name in CALIBRATION_PARAM_NAMES},
        "window_precision": float(window_metrics["window_precision"]),
        "window_recall": float(window_metrics["window_recall"]),
        "window_f1": float(window_metrics["window_f1"]),
        "event_recall": float(event_metrics["sensitivity"]),
        "event_precision": float(event_metrics["precision"]),
        "event_f1": float(event_metrics["f1"]),
        "fp_per_hour": float(event_metrics["false_alarms_per_hour"]),
        "median_onset_error": float(event_metrics["median_onset_error"]),
        "median_offset_error": float(event_metrics["median_offset_error"]),
    }


def _normalized_higher_is_better(values: np.ndarray) -> np.ndarray:
    low = float(np.min(values))
    high = float(np.max(values))
    if high == low:
        return np.ones_like(values, dtype=np.float64)
    return (values - low) / (high - low)


def _score_calibration_rows(
    rows: list[dict[str, float]],
    weights: dict[str, float],
) -> list[dict[str, float]]:
    finite_indices = [
        index
        for index, row in enumerate(rows)
        if all(
            math.isfinite(float(row[name]))
            for name in ("event_f1", "median_onset_error", "median_offset_error")
        )
    ]
    finite_rows = [rows[index] for index in finite_indices]
    event_f1 = np.asarray([float(row["event_f1"]) for row in finite_rows], dtype=np.float64)
    boundary_error = np.asarray([
        float(row["median_onset_error"]) + float(row["median_offset_error"])
        for row in finite_rows
    ], dtype=np.float64)
    scores = (
        weights["event_f1"] * _normalized_higher_is_better(event_f1)
        + weights["boundary_quality"]
        * (1.0 - _normalized_higher_is_better(boundary_error))
    )
    scored_rows = [dict(row, selection_score=math.nan) for row in rows]
    for index, score in zip(finite_indices, scores):
        scored_rows[index]["selection_score"] = float(score)
    return scored_rows


def _select_calibration_best(
    rows: list[dict[str, float]],
    weights: dict[str, float],
) -> dict[str, float]:
    scored_rows = [
        row
        for row in _score_calibration_rows(rows, weights)
        if math.isfinite(float(row["selection_score"]))
    ]
    return sorted(
        scored_rows,
        key=lambda row: (
            -float(row["selection_score"]),
            -float(row["event_f1"]),
            float(row["median_onset_error"]) + float(row["median_offset_error"]),
            -float(row["event_recall"]),
            float(row["fp_per_hour"]),
            tuple(float(row[name]) for name in CALIBRATION_PARAM_NAMES),
        ),
    )[0]


def _search_validation_grid(
    patients: list[dict[str, Any]],
    state_threshold_candidates: list[float] | np.ndarray,
    state_high_threshold_candidates: list[float] | np.ndarray,
    onset_peak_threshold_candidates: list[float] | np.ndarray,
    offset_peak_threshold_candidates: list[float] | np.ndarray,
    final_event_score_threshold_candidates: list[float] | np.ndarray,
    boundary_refine_sec_candidates: list[float] | np.ndarray,
    min_event_duration_sec_candidates: list[float] | np.ndarray,
    merge_gap_sec_candidates: list[float] | np.ndarray,
) -> list[dict[str, float]]:
    window_by_threshold = _calibration_window_metrics_by_threshold(patients, state_threshold_candidates)
    rows: list[dict[str, float]] = []
    segment_cache: dict[tuple[float, float, float], dict[str, list[tuple[int, int, float, float]]]] = {}
    for state_threshold in state_threshold_candidates:
        for state_high_threshold in state_high_threshold_candidates:
            if not float(state_high_threshold) > float(state_threshold):
                continue
            for min_event_duration_sec in min_event_duration_sec_candidates:
                segment_key = (
                    float(state_threshold),
                    float(state_high_threshold),
                    float(min_event_duration_sec),
                )
                segment_cache[segment_key] = {
                    str(patient["patient_id"]): _extract_state_segments_hysteresis(
                        np.asarray(patient["state_prob"], dtype=np.float64),
                        np.asarray(patient["centers_sec"], dtype=np.float64),
                        float(state_threshold),
                        float(state_high_threshold),
                        float(patient["step_sec"]),
                        float(min_event_duration_sec),
                    )
                    for patient in patients
                }
            for onset_peak_threshold in onset_peak_threshold_candidates:
                for offset_peak_threshold in offset_peak_threshold_candidates:
                    for boundary_refine_sec in boundary_refine_sec_candidates:
                        for min_event_duration_sec in min_event_duration_sec_candidates:
                            segments_by_patient = segment_cache[
                                (
                                    float(state_threshold),
                                    float(state_high_threshold),
                                    float(min_event_duration_sec),
                                )
                            ]
                            for merge_gap_sec in merge_gap_sec_candidates:
                                cfg_base = {
                                    "state_threshold": float(state_threshold),
                                    "state_high_threshold": float(state_high_threshold),
                                    "onset_peak_threshold": float(onset_peak_threshold),
                                    "offset_peak_threshold": float(offset_peak_threshold),
                                    "boundary_refine_sec": float(boundary_refine_sec),
                                    "min_event_duration_sec": float(min_event_duration_sec),
                                    "merge_gap_sec": float(merge_gap_sec),
                                }
                                event_candidates = {
                                    str(patient["patient_id"]): _candidate_events_from_segments(
                                        patient,
                                        segments_by_patient[str(patient["patient_id"])],
                                        cfg_base,
                                    )
                                    for patient in patients
                                }
                                for final_event_score_threshold in final_event_score_threshold_candidates:
                                    cfg = {
                                        **cfg_base,
                                        "final_event_score_threshold": float(final_event_score_threshold),
                                    }
                                    event_metrics = _event_counts_at_threshold(
                                        patients,
                                        event_candidates,
                                        float(final_event_score_threshold),
                                    )
                                    rows.append(_calibration_metric_row(
                                        cfg,
                                        window_by_threshold[float(state_threshold)],
                                        event_metrics,
                                    ))
    return rows
