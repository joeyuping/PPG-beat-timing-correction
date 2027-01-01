# ECG-like HRV from PPG by learned beat-timing correction

Code, trained models and results for

> Y. P. Chang and S.-N. Yu, "Toward ECG-Equivalent HRV on Wearables: A Systematic Evaluation of Learned Beat-Timing
> Correction," manuscript in preparation, 2026.

A pulse reaches the finger or wrist with a delay that varies from beat to beat. Heart rate variability (HRV) computed from
PPG is therefore too high, above all RMSSD. The models here predict each pulse's timing deviation from the surrounding pulse
intervals and from the shape of the pulse, correct the beat times, and HRV is computed from those.

```
PPG ─► pulse peaks and shape ─► cleaning ─► timing correction ─► corrected intervals ─► HRV (NeuroKit2)
```

## Results in brief

Typical RMSSD error (median, percent of the ECG value) in people who were not used for training:

| | Uncorrected | 3-beat median filter | CNN, intervals | CNN, intervals + pulse shape |
|---|---|---|---|---|
| *Pulses timed at their peak* | | | | |
| Surgery, 2,977 patients | 85 | 34 | 24 | **17** |
| Finger clip at rest and exercising, 22 adults, trained on surgery only | 103 | 24 | 29 | **10** |
| Wrist in daily life, 15 adults, trained on surgery only | 141 | 48 | 52 | 29 |
| *Pulses timed at their steepest upstroke* | | | | |
| Surgery | 90 | 36 | 23 | **16** |
| Finger clip | 19 | 14 | **8** | 12 |
| Wrist | 82 | 28 | **20** | 26 |

- **On wearables, time the pulses at the steepest upstroke.** Without any correction this cuts the error from 103 to 19 % on the
  finger clip and from 141 to 82 % at the wrist. Correction lowers it further; pulse shape then
  gives no consistent gain. In surgery the peak
  and the upstroke are alike, and the foot of the pulse is worse.
- **On the finger clip the gain of learned correction over a 3-beat median filter comes from rest** (sitting: 5 against 16 %). During walking
  and running the median filter is as good (7 and 11 % against 11 and 13 %). At the wrist no method is reliable for every person.
- Of the models trained on surgery, only the CNN and the calibrated linear model transfer well to the finger clip (8-12 %; ridge and boosting: 20-27 %).
  Trained on the finger clip itself, all eight learners reach 5-13 %.
- Pulse shape improved seven of the eight learners in surgery. The CNN needed an RMSSD term in its training loss to profit from it.
- At the wrist, few pulses are usable and errors are larger. Version 2.0 analysed this signal upside down; 2.0.1 corrects it.
- Set the orientation of the signal if you know it (`ppg_polarity`); the automatic choice was wrong for this wrist sensor.
- Corrected SDNN is within 2-4 % of the ECG. HF power is only approximate, and LF/HF is not reliable with any method.
- Correction made RMSSD worse in 14 % of surgical patients, mostly where the uncorrected PPG was already right.
- RMSSD is right for most people, not for everyone: 95 % of surgical patients lie between 0.5 and 2.7 times the ECG value.

## Install

```bash
git clone https://github.com/joeyuping/PPG-beat-timing-correction && cd PPG-beat-timing-correction
pip install -e .              # use the models
pip install -e ".[train]"     # + PyTorch, to train your own
pip install -e ".[paper]"     # + everything needed to reproduce the paper
```

## Use

```python
from ppg2ecg import correct_ppg, correct_beats, load_model

model = load_model("pretrained/upstroke_cnn_intervals.onnx")    # wearables; surgery monitors: upstroke_cnn_shape.onnx
res = correct_ppg(model, ppg, fs=100)    # PPG waveform; gate=True also rejects noisy segments (wrist, motion)
res.hrv()                                # RMSSD, SDNN, HF power, ... of the corrected intervals
res.prv()                                # the same without correction
res.beats                                # time, timing deviation and corrected interval of every pulse
res.coverage()                           # share of the recording that was usable

res = correct_beats(load_model("pretrained/calibrated_intervals.onnx"), pulse_times_s)   # pulse times only
```

```bash
ppg2ecg predict recording.npz            # arrays 'ppg' and 'fs'; or a .csv with a column 'ppg' and --fs
ppg2ecg predict wrist.npz --model pretrained/upstroke_cnn_intervals.onnx --gate     # wearables
ppg2ecg predict beats.csv                # pulse times: column 'ppg_time_s'
```

The correction uses beats before and after each pulse: it is meant for recorded windows of about five minutes, not for
real-time output. Each model knows its timing point, and
`correct_ppg` applies it. The models are described in [`pretrained/README.md`](pretrained/README.md).

**Train on your own data.** One `.npz` per five-minute recording with `ecg`, `ppg` (same clock) and `fs`:

```bash
ppg2ecg train --data my_recordings --model cnn --out my_model.pt      # also writes my_model.onnx
```

**Microcontroller.** [`embedded/esp32`](embedded/esp32) holds the two intervals-only models as portable C99 without dynamic
allocation. On an ESP32 at 240 MHz they take 0.48 ms (calibrated) and 290 ms (CNN) per five minutes of beats. (Measured with
earlier weights of the same two structures.) The versions with pulse shape have not been ported.

## Pair each pulse with the right heartbeat

If you train or evaluate on simultaneous ECG and PPG, check the pairing first. On the VitalDB monitors the PPG lags the ECG by
0.79 s (median), about one cardiac cycle, so the R peak just before a pulse often belongs to the *next* beat.
`ppg2ecg.prepare_recording` estimates one delay per recording and pairs beats around it.

> Version 1 of this repository and our BSN 2026 paper accepted only delays up to 0.55 s and therefore often paired a pulse with
> the next beat on these monitors. Their error values are not comparable with those above, and the models of version 1 should
> no longer be used. Version 1 remains in the git history (commit `73bc2e4`).

## Reproduce the paper

Without any data, from the published scores of every recording and method (`results/`), in seconds:

```bash
python reproduce.py --tables     # Tables II-VI, Figs. 1-2 and every number of the Results section -> paper/
```

From the raw recordings (see below for the data):

```bash
python reproduce.py --check      # packages and data in place?
python reproduce.py --quick      # two of the eight learners on all datasets, compared with the published errors
python reproduce.py              # everything; many hours on a desktop CPU, resumes where it stopped
```

| Script in `benchmarks/` | What it does |
|---|---|
| `prepare_beats.py` | raw ECG and PPG -> reference beats, pairing, pulse shape, folds; `PPG2ECG_TIMING_POINT=slope` for the steepest upstroke |
| `train.py`, `learners.py` | the eight learners with and without pulse shape: cross-validation in surgery, own-dataset training, transfer |
| `low_rate.py` | surgical PPG at 125, 64 and 32 Hz |
| `score.py` | HRV of ECG and PPG, all by NeuroKit2 0.2.13 |
| `paper.py` | tables, figures, confidence intervals and tests |

The networks repeat to the last digit with the same PyTorch version and one thread (`OMP_NUM_THREADS=1`); otherwise rounding grows during
training and a dataset's error can move by one or two points. Tree ensembles differ slightly between scikit-learn versions.
`results/scores_seeds.csv.gz` holds the CNN with two other seeds, `scores_points.csv.gz` the four timing points with all eight learners at the upstroke, and
`scores_variants.csv.gz` the CNN and the calibrated linear model with only the timing or only the form measures, and with other weights of the RMSSD term.

### Data

All data are public and none are included. The default folders can be changed with the environment variables in
[`benchmarks/data.py`](benchmarks/data.py).

- **VitalDB** (Lee *et al.*, 2022, <https://vitaldb.net>): `python cohorts/download_vitaldb_windows.py` fetches the 2,977 windows
  listed in `cohorts/surgery_windows.csv`. Use `vitaldb==1.6.0`; version 1.7 returns signals shifted by a few hundred milliseconds.
- **Pulse Transit Time PPG** v1.1.0 (Mehrgardt *et al.*, PhysioNet, <https://physionet.org/content/pulse-transit-time-ppg/1.1.0/>)
  in `data/pulse_transit_time_ppg`.
- **PPG-DaLiA** (Reiss *et al.*, UCI, <https://archive.ics.uci.edu/dataset/495/ppg+dalia>) in `data/PPG_FieldStudy`. It comes as
  Python pickles; the code reads only NumPy arrays from them.

`pytest` runs in seconds on synthetic recordings.

## License

MIT (see [`LICENSE`](LICENSE)) for the code. The trained models and result files derive from the datasets above; check their terms
before commercial use. Research software, not a medical device.
