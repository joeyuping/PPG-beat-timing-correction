from pathlib import Path

import numpy as np
import pytest

from ppg2ecg import cli, correct_beats, correct_ppg, load_model, prepare_recording
from ppg2ecg.networks import KINDS

from .conftest import make_recording

MODELS = Path(__file__).resolve().parents[1] / "pretrained"
NAMES = [u + n for u in ("", "upstroke_") for n in ("cnn_shape", "calibrated_shape", "cnn_intervals", "calibrated_intervals")]


@pytest.mark.parametrize("name", NAMES)
def test_released_models(name, rec):
    m = load_model(MODELS / f"{name}.onnx")
    assert m.shape == name.endswith("shape")
    r = correct_ppg(m, rec["ppg"], rec["fs"])
    h, u = r.hrv(), r.prv()
    assert abs(h["mean_hr_bpm"] - 75) < 1 and r.coverage() > 0.95
    assert 0.4 < h["rmssd_ms"] / u["rmssd_ms"] < 1.1             # synthetic pulses: a plausible value is all we can ask
    pytest.importorskip("torch")
    assert m.timing_point == ("slope" if name.startswith("upstroke") else "peak")
    p = prepare_recording(rec["ecg"], rec["ppg"], rec["fs"], timing_point=m.timing_point)[0].train
    np.testing.assert_allclose(m.predict(p), load_model(MODELS / f"{name}.pt").predict(p), atol=1e-3)


def test_timing_point_moves_the_beat_times(rec):
    m = load_model(MODELS / "calibrated_intervals.onnx")
    peak, slope = (correct_ppg(m, rec["ppg"], rec["fs"], timing_point=p).beats.time_s.to_numpy() for p in ("peak", "slope"))
    assert len(peak) == len(slope) and 0.02 < np.median(peak - slope) < 0.3


def test_pulse_times_without_a_waveform(rec):
    with pytest.raises(ValueError, match="waveform"):
        correct_beats(load_model(MODELS / "cnn_shape.onnx"), rec["p"])
    r = correct_beats(load_model(MODELS / "calibrated_intervals.onnx"), rec["p"])
    assert np.isfinite(r.hrv()["rmssd_ms"]) and len(r.beats) == len(rec["p"])


def test_low_rate_long_and_noisy_recordings():
    m = load_model(MODELS / "cnn_shape.onnx")
    x = make_recording(seconds=700, seed=3)
    r = correct_ppg(m, x["ppg"][::8], 62.5)                      # wrist-sensor rate, more than one window
    assert r.coverage() > 0.95 and abs(r.hrv()["mean_hr_bpm"] - 75) < 1
    noise = np.random.default_rng(0).normal(size=150_000)
    assert correct_ppg(m, noise, 500, gate=True).coverage() < 0.05


@pytest.mark.parametrize("kind", ("cnn", "calibrated"))
@pytest.mark.parametrize("shape", (True, False))
def test_training_saving_and_export(kind, shape, tmp_path):
    pytest.importorskip("torch")
    data = [prepare_recording(*(x[k] for k in ("ecg", "ppg", "fs")))[0].example for x in (make_recording(seed=s) for s in range(3))]
    m = KINDS[kind](shape=shape, epochs=2).fit(data)
    d = m.predict(data[0][0])
    m.save(tmp_path / "m.pt")
    m.export_onnx(tmp_path / "m.onnx")
    np.testing.assert_allclose(load_model(tmp_path / "m.pt").predict(data[0][0]), d, atol=1e-5)
    np.testing.assert_allclose(load_model(tmp_path / "m.onnx").predict(data[0][0]), d, atol=1e-3)


def test_command_line(rec, tmp_path):
    np.savez(tmp_path / "r.npz", ppg=rec["ppg"], ecg=rec["ecg"], fs=rec["fs"])
    cli.main(["predict", str(tmp_path / "r.npz"), "--out", str(tmp_path / "o")])
    assert (tmp_path / "o" / "beats.csv").exists() and (tmp_path / "o" / "hrv.json").exists()
    (tmp_path / "t.csv").write_text("ppg_time_s\n" + "\n".join(f"{t:.4f}" for t in rec["p"]))
    cli.main(["predict", str(tmp_path / "t.csv"), "--out", str(tmp_path / "o2")])
