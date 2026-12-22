# Trained models

Input: PPG beat times (or a waveform). `.onnx` needs only onnxruntime; `.pt` is the same model in PyTorch. Load with
`ppg2ecg.model.load_model`. Follow the correction with interval cleaning (the default), not median smoothing.

| Model | Trained on | Use for |
|---|---|---|
| `calibrated_finger` (default) | 22 healthy adults sitting, walking, running; finger clip | awake people, finger PPG |
| `calibrated_wrist` | 15 adults in daily life; wrist (Empatica E4), beats accepted by the validity gate | wrist PPG, with the gate |
| `calibrated_anesthesia`, `cnn_anesthesia` | 884 surgical patients, finger oximeter, one 5-min window each | monitoring under anesthesia |
| `calibrated_strict`, `cnn_strict` | 427 artifact-free windows from surgical patients | the models timed on the ESP32 |

`calibrated`: linear in the four neighbouring intervals, weights set per window by a small network (202 parameters).
`cnn`: five dilated convolutions on the interval sequence (20,833 parameters). Both were trained with the Huber loss of the
beat deviation plus twice the absolute RMSSD error (seed 42).

These models use all recordings of their cohort, so their held-out error is that of the cross-validated models in the
paper (table in the main [README](../README.md)). They underestimate HRV that is much larger than in their training data.
