# MUSED-Net

Research code for *Multimodal event-level seizure detection and onset–offset localization for targeted review of long-term EEG recordings* (Multimodal Unified Seizure Event Detection Network).

## Code layout

| Directory | Contents |
|---|---|
| `preprocessing/` | EDF/EEGLAB preprocessing, ECG/EMG preprocessing, STFT extraction, mmap conversion and raw EEG window extraction |
| `splits/` | Patient-level tenfold partitioning and training-set normalization |
| `model/` | MUSED-Net architecture, objective, training and tuning-set scoring |
| `postprocessing/` | Event reconstruction, window cutoff selection, event parameter grid search and matching |
| `ablations/` | Seven ablation training variants |
| `baselines/` | Six adapted comparison model training scripts |

## Environment

Python 3.14.4 was used in the study. Install the Python dependencies with

```bash
python -m pip install -r requirements.txt
```

EEG preprocessing uses MATLAB R2025b and EEGLAB 2026.0.0 with EDF import, filtering and DIPFIT channel locations available. The Python training scripts support CUDA and CPU through the `--device` argument.

## Local inputs

Use the repository root as the working directory for the commands below. Store authorised inputs and any confidential metadata under `data/` or `private/`. Model outputs go to `runs/`. These directories are excluded from version control. No participant recordings, participant-level labels, original split lists, clinical metadata or trained weights are distributed with this code.

The original study's recording-specific curation must be supplied by an authorised data holder to reproduce the exact cohort and reference annotations. Keep those inputs private. The event CSV format used by the training and post-processing scripts has three columns, `patient_id,onset_sec,offset_sec`, with one row per annotated event. Here `patient_id` refers to the recording identifier. An eligible seizure-free recording has no event rows. Recording identifiers should have a common patient base with optional lowercase recording suffixes, as the split and leakage-check functions use that convention.

## 1. Signal processing and features

Place the EDF files under `data/All_edf_data/`. From MATLAB, set the EEGLAB installation directory and run

```matlab
addpath('preprocessing');
batch_process_epileptic_edf_eeglab('path_to_eeglab', ...
    'data/All_edf_data', 'data/edf_data_processed');
```

The EEG pipeline selects 19 scalp channels, applies 0.1–70 Hz filtering and 49–51 Hz notch filtering, resamples to 500 Hz, and produces the original reference, average reference, longitudinal bipolar and transverse bipolar montages.

```bash
python preprocessing/EEG_ECG_EMG_process.py
python preprocessing/extract_stft_features.py
python preprocessing/convert_npz_to_npy_multimodal.py
```

ECG and EMG are processed and aligned to the four EEG montages. The resulting six-modality signals use 4-s windows and a 2-s step for feature extraction. STFT amplitude arrays are converted to log-power and normalized with training-fold statistics during model loading.

The ECG identification fallback uses POL X5 for recordings with prefixes supplied using `--x5-prefixes` (default `DEV`) and POL X7 otherwise. Supply a private JSON file via `--record-overrides` if record-specific curation is needed. Its top-level keys are uppercase recording IDs. Each entry may specify the following optional fields.

| Field | Meaning |
|---|---|
| `force_x5` | Boolean override of the ECG fallback channel |
| `manual_event_onsets` | List of pairs containing onset time in seconds and annotation label |
| `manual_event_intervals` | List of onset/offset pairs in seconds replacing the parsed annotations |
| `label_overrides` | Map from a normalized annotation label, or a label followed by its occurrence number (e.g. `szend:1`), to `onset` or `end` |

For the waveform-based baselines, also generate the raw EEG windows. The exporter writes the baseline's mmap arrays directly to `data/STFT_npy_auto/`.

```bash
python preprocessing/extract_raw_eeg_windows.py --modalities EEG_AVG
```

## 2. Patient-level splits

```bash
python splits/prepare_splits_and_norm.py \
    --development-prefixes DEV \
    --external-center1-prefixes EXT1 \
    --external-center2-prefixes EXT2
```

Replace these example prefixes with the identifiers used by your authorised dataset. Exclude unwanted recordings by passing an optional private JSON list to `--exclude-records`. The script groups recordings by patient, uses seed 42 to allocate ten held-out folds, takes 10% of the remaining patients for tuning and computes normalization from the training patients of each fold. External cohorts remain separate.

## 3. MUSED-Net training

```bash
python model/train_mused_net.py --folds all \
    --event-csv private/training_events.csv
```

The model uses channel-level CNNs, graph and regional EEG aggregation, reference attention, gated ECG/EMG fusion, a six-block dilated TCN and three state/boundary heads. The script contains the full training objective and early stopping logic. The best tuning-AUPRC epoch's window predictions are stored under each fold's `temporal_state_boundary_predictions/val/` directory for parameter selection. Use `--help` to see path and training arguments.

## 4. Event reconstruction and threshold selection

Use the confirmed reference annotations and eligible recording list for the corresponding tuning fold. The following command calibrates fold 0.

```bash
python -m postprocessing.calibrate \
    --predictions-dir runs/mused_net/fold_0/temporal_state_boundary_detector/temporal_state_boundary_predictions/val \
    --event-csv private/reviewed_events.csv \
    --eligible-records private/fold_0_eligible_tuning_records.json \
    --output-dir runs/calibration/fold_0
```

The eligible-records file is a private JSON list of the reviewed tuning recording IDs, including confirmed seizure-free recordings. Window evaluation labels are positive when a window has any positive-duration overlap with a reference seizure.

The final window cutoff maximizes tuning-window F1, choosing the highest cutoff in case of a tie. The event search enumerates 180 combinations per fold using state thresholds from 0.1 to 0.9 with the high threshold greater than the low threshold, and boundary radii of 2, 4, 6, 8 or 10 s. The objective weights normalized event F1 and boundary localization quality equally. Parameters are selected on the tuning data and then frozen.

`postprocessing/published_operating_points.json` contains the ten fold-specific settings reported in Supplementary Tables 5 and 6. These settings contain no recording-level information. `reconstruct_events`, `event_ledger` and `evaluate_events` in `postprocessing.calibrate` apply a selected operating point to window probabilities and implement one-to-one event matching.

## 5. Ablation experiments

| Variant | Script in `ablations/` |
|---|---|
| Equal-weight EEG reference averaging | `ablation_01_mean_eeg_refs.py` |
| Original EEG reference, with ECG and EMG | `ablation_02_eeg_raw_stft_only.py` |
| No graph-regional spatial aggregation | `ablation_03_no_graph_spatial.py` |
| EEG without ECG/EMG | `ablation_04_eeg_only.py` |
| Per-window MLP without temporal/boundary heads | `ablation_05_mlp_binary.py` |
| Concatenation instead of gated fusion | `ablation_06_concat_aux.py` |
| No seizure-free state background penalty | `ablation_07_no_state_bg_penalty.py` |

Train each variant using the same data partitions.

```bash
python ablations/ablation_01_mean_eeg_refs.py --folds all --only-fold0 false \
    --event-csv private/training_events.csv
```

Repeat for the other variants. Their tuning predictions are exported after selection of the best checkpoint. For the archived tuning-set ablation analysis, `ablations/archived_operating_points.json` holds the shared fold-level event parameters used for those comparisons. The main model's final published calibration is stored separately in `postprocessing/`. When applying the archived ablation settings to the MLP variant, set the boundary radius to zero and use state-only probabilities (`boundary_heads=False` in `read_records`). Training-time event metrics use the original training configuration.

## 6. Baseline models

| Model | Script in `baselines/` | Input |
|---|---|---|
| CA-EEGWaveNet | `train_all_folds_channel_adaptive.py` | Raw EEG |
| DeepSOZ | `train_all_folds_deepsoz.py` | Raw EEG |
| EEGWaveNet | `train_all_folds_eegwavenet.py` | Raw EEG |
| Hybrid EEG branch | `train_all_folds_spasms_eeg_efficientnet.py` | Raw EEG |
| ResBiLSTM | `train_all_folds_resbilstm.py` | Raw EEG |
| vEpiNetV2 | `train_all_folds_vepinetv2.py` | EEG STFT |

The scripts contain the adapted architectures and training loops. The comparative training commands are

```bash
common=(--folds all --epochs 20 --eeg-modality EEG_AVG --weighted-sampler --pos-weight)
python baselines/train_all_folds_channel_adaptive.py "${common[@]}" --batch-size 64
python baselines/train_all_folds_deepsoz.py "${common[@]}" --batch-size 64
python baselines/train_all_folds_eegwavenet.py "${common[@]}" --batch-size 128
python baselines/train_all_folds_spasms_eeg_efficientnet.py "${common[@]}" --batch-size 64 --event-csv private/training_events.csv
python baselines/train_all_folds_resbilstm.py "${common[@]}" --batch-size 128
python baselines/train_all_folds_vepinetv2.py "${common[@]}" --batch-size 32
```

These commands use the same patient-level splits. For each baseline, apply the window calibration procedure with the model's tuning prediction directory and the `--window-only` option.

## License

The original contributions to MUSED-Net for which the study authors hold licensing rights are available under the [PolyForm Noncommercial License 1.0.0](LICENSE). Commercial uses outside the license's permitted purposes require separate authorization from the relevant rights holder.

Third-party materials retain their applicable licenses and copyright notices. See the [baseline model notices](baselines/THIRD_PARTY_NOTICES.md).
