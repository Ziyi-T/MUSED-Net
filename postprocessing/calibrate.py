"""Select window and event operating points using the fold-specific tuning set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import detector_methods as detector


def best_window_f1(y, scores):
    """Select the highest validation cutoff attaining maximum window F1, including tied scores."""
    order=np.argsort(-scores,kind="stable")
    p=scores[order]
    last=np.r_[np.flatnonzero(p[1:]!=p[:-1]),len(p)-1]
    tp=np.cumsum(y[order],dtype=np.int64)[last]
    f1=2*tp/(last+1+int(y.sum()))
    index=int(np.argmax(f1))
    return dict(window_threshold=float(p[last[index]]),validation_f1=float(f1[index]),
                validation_windows=len(y),validation_positive_windows=int(y.sum()),
                candidate_thresholds=len(last))


def calibrate(records):
    probabilities = np.arange(1,10)/10
    candidates = detector._search_validation_grid(records, probabilities, probabilities,
                     [0.], [0.], [0.], [2.,4.,6.,8.,10.], [0.], [0.])
    weights = {"event_f1":0.5, "boundary_quality":0.5}
    best = detector._select_calibration_best(candidates,weights)
    return {k:best[k] for k in detector.CALIBRATION_PARAM_NAMES}, detector._score_calibration_rows(candidates,weights)


def event_ledger(record, cfg):
    truth = record["true_events"]
    candidates = detector._candidate_events(record,cfg)
    pred = [(e["onset_sec"],e["offset_sec"]) for e in candidates
            if e["event_score"] >= cfg["final_event_score_threshold"]]
    overlaps = []
    for pi,(a,b) in enumerate(pred):
        for ti,(c,d) in enumerate(truth):
            overlap = min(b,d)-max(a,c)
            if overlap > 0:
                overlaps.append((overlap,pi,ti))
    used_pred, used_true = set(), set()
    rows = []
    for _,pi,ti in sorted(overlaps,reverse=True):
        if pi not in used_pred and ti not in used_true:
            used_pred.add(pi)
            used_true.add(ti)
            rows.append(("TP",ti,pi))
    rows.extend(("FN",ti,None) for ti in range(len(truth)) if ti not in used_true)
    rows.extend(("FP",None,pi) for pi in range(len(pred)) if pi not in used_pred)
    result = []
    for status,ti,pi in rows:
        a,b = truth[ti] if ti is not None else (np.nan,np.nan)
        c,d = pred[pi] if pi is not None else (np.nan,np.nan)
        result.append(dict(status=status, reference_event=ti+1 if ti is not None else None,
                           predicted_event=pi+1 if pi is not None else None,
                           reference_onset_s=a, reference_offset_s=b, predicted_onset_s=c,
                           predicted_offset_s=d, onset_error_s=c-a, offset_error_s=d-b))
    return result


def reconstruct_events(record, cfg):
    """Convert one recording's window probabilities to onset and offset intervals."""
    return [event for event in detector._candidate_events(record, cfg)
            if event["event_score"] >= cfg["final_event_score_threshold"]]


def evaluate_events(records, cfg):
    """Calculate the one-to-one event metrics for a fixed operating point."""
    events = {record["patient_id"]: reconstruct_events(record, cfg) for record in records}
    return detector._event_counts_at_threshold(records, events, cfg["final_event_score_threshold"])


def read_records(predictions_dir: Path, event_csv: Path, eligible_records: list[str], *,
                 boundary_heads: bool = True):
    """Read the privately supplied prediction CSVs and reviewed reference intervals."""
    references = pd.read_csv(event_csv, dtype={"patient_id": str})
    intervals = {
        name: group.sort_values(["onset_sec", "offset_sec"])[["onset_sec", "offset_sec"]].to_numpy(np.float64)
        for name, group in references.groupby("patient_id")
    }
    records = []
    for name in sorted(eligible_records):
        frame = pd.read_csv(predictions_dir / f"{name}.csv", dtype={"patient_id": str})
        if not frame["patient_id"].eq(name).all():
            raise ValueError("Prediction CSV contains inconsistent recording identifiers.")
        # Same 4-s window, 2-s grid and microsecond precision as the final analysis.
        starts = frame["start_time_sec"].to_numpy(np.float64).round(6)
        centers = frame["center_time_sec"].to_numpy(np.float64).round(6)
        if not np.allclose(starts, 2 * np.arange(len(starts)), rtol=0, atol=1e-6):
            raise ValueError("Prediction windows must follow the 2-s grid.")
        if not np.allclose(centers, starts + 2, rtol=0, atol=1e-6):
            raise ValueError("Prediction centers must correspond to 4-s windows.")
        duration = starts[-1] + 4
        truth = intervals.get(name, np.empty((0, 2), dtype=np.float64))
        if len(truth) and np.any((truth[:, 0] >= duration) | (truth[:, 1] <= 0)):
            raise ValueError("Reference event outside the scored grid.")
        record = dict(patient_id=name, starts_sec=starts, centers_sec=centers,
                      window_sec=4., step_sec=2., duration_sec=duration,
                      true_events=truth, state_prob=frame["state_prob"].to_numpy(np.float32))
        if boundary_heads:
            record["onset_prob"] = frame["onset_prob"].to_numpy(np.float32)
            record["offset_prob"] = frame["offset_prob"].to_numpy(np.float32)
        else:
            record["onset_prob"] = np.zeros(starts.shape, dtype=np.float32)
            record["offset_prob"] = np.zeros(starts.shape, dtype=np.float32)
        record["label"] = detector._window_labels(record).astype(np.uint8)
        records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description="Calibrate one fold using its tuning predictions only.")
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--event-csv", type=Path, required=True)
    parser.add_argument("--eligible-records", type=Path, required=True,
                        help="Private JSON list of eligible tuning recording IDs.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-only", action="store_true",
                        help="Select the window F1 cutoff for a binary-classification baseline.")
    args = parser.parse_args()

    eligible = json.loads(args.eligible_records.read_text(encoding="utf-8"))
    records = read_records(args.predictions_dir, args.event_csv, eligible,
                           boundary_heads=not args.window_only)
    y = np.concatenate([record["label"] for record in records])
    scores = np.concatenate([record["state_prob"] for record in records])
    operating_point = best_window_f1(y, scores)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.window_only:
        event_parameters, grid = calibrate(records)
        operating_point.update(event_parameters)
        pd.DataFrame(grid).to_csv(args.output_dir / "validation_grid.csv", index=False)
    (args.output_dir / "operating_point.json").write_text(
        json.dumps(operating_point, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
