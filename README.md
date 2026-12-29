# ECG-equivalent HRV from PPG by learned beat-timing correction

Code, trained models and results for

> Y. P. Chang and S.-N. Yu, "Toward ECG-Equivalent HRV on Wearables: A Systematic Evaluation of Learned
> Beat-Timing Correction," manuscript in preparation, 2026.
> Extends: Y. P. Chang and S.-N. Yu, "Toward ECG-Equivalent HRV from PPG: A Data-Driven Beat Timing Correction
> Framework," IEEE-EMBS BSN 2026.

Intervals between PPG pulses give pulse rate variability (PRV), which overestimates short-term heart rate variability
(HRV). This library predicts, from the PPG beat times alone, how far each pulse deviates from its R peak, corrects the
beat times and computes HRV from them. Eight learners were compared; none was best everywhere. The default, the *calibrated
linear model* (202 parameters, 0.5 ms per five minutes of beats on an ESP32), had the best mean rank, rarely with a significant lead.

```
PPG waveform ─► validity gate ─► systolic peaks ─► beat-timing correction ─► interval cleaning ─► HRV
```

## Results in brief

RMSSD error (ms) against the ECG, patients or subjects held out:

| Data | Uncorrected | Calibrated linear | Trained on |
|---|---|---|---|
| Clean VitalDB windows, 412 patients (mean) | 8.2 | **1.4** | same cohort, other patients |
| VitalDB, 723 windows in sinus rhythm (median) | 5.5 | **1.5** | same cohort, other patients |
| Finger clip, 22 adults, sitting / walking / running (median) | 5.9 / 71.4 / 36.3 | **3.6 / 9.0 / 4.6** | the other adults |
| Wrist, 15 adults, daily life, gated (mean over subjects) | 18.1 | **8.8** | the other adults |

- Trained on anesthetized patients only, seven of eight learners (all but k-NN) raised the error of seated adults; the calibrated
  model doubled it. Use the model trained on data like yours, or retrain.
- Median-3 after correction lowered the error of most learners during anesthesia, but not that of the default model on clean
  recordings (1.41 to 1.48 ms); interval cleaning is better at rest and on the wrist.
- In irregular rhythm the correction is not reliable. Flag such windows instead of correcting them.
- On the wrist data the validity gate accepted 19 % of the recording time.

## Install

```bash
pip install -e .              # inference (numpy, scipy, pandas, scikit-learn, neurokit2, onnxruntime)
pip install -e ".[train]"     # + torch, to train
pip install -e ".[paper]"     # + everything needed to reproduce the paper
```

## Use

```bash
ppg2ecg predict recording.npz                       # 'ppg' and 'fs'; or .csv with a 'ppg' column and --fs
ppg2ecg predict beats.csv                           # beat times you already have: column 'ppg_time_s'
ppg2ecg predict recording.npz --model pretrained/calibrated_wrist.onnx
```

```python
from ppg2ecg import process_ppg, correct_beat_times
from ppg2ecg.model import load_model

m = load_model("pretrained/calibrated_finger.onnx")
res = process_ppg(m, ppg, fs=100)            # gate -> peaks -> correction -> interval cleaning
res.hrv()                                    # RMSSD, SDNN, HF power, LF/HF, ...
res.beats()                                  # corrected time of every beat, gate decision, runs
res.coverage()                               # share of the recording the HRV is based on
res = correct_beat_times(m, ppg_times_s)     # from beat times
```

The models are listed in [`pretrained/README.md`](pretrained/README.md). To train on your own recordings, store one
`.npz` per recording with `fs`, `ecg_r_idx` and `ppg_peak_idx` (paired sample indices):

```bash
ppg2ecg train --data my_recordings --model calibrated --out my_model.pt      # also writes my_model.onnx
```

**Microcontroller.** [`embedded/esp32`](embedded/esp32) holds both compact models as portable C99 (`ppg2ecg.c`,
`ppg2ecg.h`, `model_data.h`; no dynamic allocation) and the benchmark of the paper (PlatformIO):
`python export_model.py`, `pio run -t upload`, `python read_results.py --port COM3`.

## Reproduce the paper

Get the four data sets (next section), then:

```bash
pip install -e ".[paper]"
python reproduce.py --check      # packages and data in place?
python reproduce.py --quick      # ridge regression and the calibrated linear model on every cohort, about 15 minutes
python reproduce.py              # everything: beat times, all models, tables, figures, comparison with the published numbers
```

The full run takes many hours on a desktop CPU; it can be stopped and started again, and resumes where it was. Results go to `reproduced/`, and
`reproduced/comparison.csv` lists each learner's error next to the published one. `python reproduce.py --help` shows how to run single
steps or learners; `--jobs 1` needs the least memory. Tree ensembles and networks differ slightly between library versions, so expect
the same conclusions but not the same last digit. The cross-validation folds are fixed in `cohorts/folds.csv`. The ESP32 times need the
board ([`embedded/esp32`](embedded/esp32)); the tables use the measured ones.

Without any data, `python reproduce.py --tables` rebuilds Tables II-V, Figs. 1-3 and the extended tables from the published per-window
errors in `results/`.

| Script in `benchmarks/` | Paper |
|---|---|
| `learners.py` | Table II, Fig. 2, loss and model ablations, feature sets, desktop cost (Table IV) |
| `example.py` | Fig. 1, example patient |
| `baselines.py` | Table II, Kubios correction and direct regression of HRV |
| `agreement.py` | Tables II-III, constant and recalibrated baselines; agreement statistics, confidence intervals, paired tests (no data needed; run before `paper_assets.py`) |
| `prepare_beats.py` | beat times of the four cohorts from the raw recordings, the input of the next row |
| `systematic_run.py`, `systematic.py`, `systematic_nets.py`, `systematic_report.py` | Tables III and V, Fig. 3b: all eight learners on all cohorts |
| `less_strict.py`, `wearable_ptt.py`, `wearable_dalia.py` | baselines of Table III and the two compact learners from the raw recordings |
| `gate.py` | validity gate, noise injection, processing stages |
| `sampling_rate.py`, `causal.py`, `window_length.py` | Fig. 3a, window length |
| `polarity.py` | PPG polarity without the ECG |

### Data

All data are public; none are included here. Set the environment variables listed in
[`benchmarks/common.py`](benchmarks/common.py) or use the default folders.

- **VitalDB** (Lee *et al.*, 2022, <https://vitaldb.net>). Strict cohort, only the cases that passed the screening:
  ```bash
  ppg2ecg gather --cases "$(sed -E 's/^case0*([0-9]+)_.*/\1/' cohorts/strict_windows.txt | paste -sd,)" --out data/strict_clean427
  python cohorts/check_cohort.py data/strict_clean427 cohorts/strict_windows.txt
  ```
  Less strict cohort (one random 300-s window per case):
  ```bash
  python cohorts/gather_vitaldb_random_interior_cohort.py --case-list-file cohorts/less_strict_used_caseids.txt \
      --random-seed 42 --min-retained-ratio 0.80 --outdir data/less_strict --metadata-prefix less_strict
  python cohorts/check_cohort.py data/less_strict cohorts/less_strict_windows.txt
  ```
  Use `vitaldb==1.6.0`; version 1.7 returns signals shifted by a few hundred milliseconds. The folders hold 427 and 902
  windows; the scripts keep one per patient (412 and 884).
- **Pulse Transit Time PPG** v1.1.0 (Mehrgardt *et al.*, PhysioNet, <https://physionet.org/content/pulse-transit-time-ppg/1.1.0/>)
  in `data/pulse_transit_time_ppg`.
- **PPG-DaLiA** (Reiss *et al.*, UCI, <https://archive.ics.uci.edu/dataset/495/ppg+dalia>) in `data/PPG_FieldStudy`.

`pytest` runs in seconds without the data and tests more when the strict cohort is present.

## License

MIT (see [`LICENSE`](LICENSE)) for the code. The trained models and the result files derive from the datasets above;
check their terms before commercial use. This is research software, not a medical device.
