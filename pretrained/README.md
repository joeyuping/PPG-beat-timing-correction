# Trained models

All were trained on 2,977 surgical patients of VitalDB (finger PPG, one five-minute recording each). They are the models
that the paper applies to the wearable datasets as "trained on surgery". Each model stores where it expects a pulse to be timed.

**Timed at the steepest upstroke** (recommended whenever you have the waveform):

| Model | Input | Parameters | Use for |
|---|---|---|---|
| `upstroke_cnn_intervals` | PPG waveform or upstroke times | 20,833 | finger and wrist wearables |
| `upstroke_calibrated_intervals` | PPG waveform or upstroke times | 202 | wearables, where size matters |
| `upstroke_cnn_shape` | PPG waveform | 21,793 | patient monitors |
| `upstroke_calibrated_shape` | PPG waveform | 718 | patient monitors, where size matters |

**Timed at the pulse peak** (the main comparison of the paper):

| Model | Input | Parameters | Use for |
|---|---|---|---|
| `cnn_shape` (default for waveforms) | PPG waveform | 21,793 | patient monitors |
| `calibrated_shape` | PPG waveform | 718 | patient monitors, where size matters |
| `cnn_intervals` | pulse times | 20,833 | peak times without a waveform |
| `calibrated_intervals` (default for pulse times) | pulse times | 202 | peak times; microcontrollers |

`.onnx` files need onnxruntime only; `.pt` files hold the same model for PyTorch. Load either with `ppg2ecg.load_model`.

- `calibrated`: linear in the neighbouring intervals (and pulse shapes); a small network sets the weights per recording.
- `cnn`: five dilated convolutions over the sequence of pulses.
- Loss: Huber loss of the timing deviation plus twice the absolute RMSSD error (seed 42).

These models saw every surgical patient, so their held-out error in surgery is that of the cross-validated models in the paper.
