"""Shipped models on synthetic beats (no data needed): the ONNX and torch versions agree and gaps are respected."""
from pathlib import Path

import numpy as np
import pytest

from ppg2ecg.model import load_model
from ppg2ecg.pipeline import correct_beat_times

MODELS = sorted((Path(__file__).resolve().parents[1] / "pretrained").glob("*.onnx"))


@pytest.fixture(scope="module")
def beats():
    rng = np.random.default_rng(1)
    n = 420
    ibi = 800 + 25 * np.sin(2 * np.pi * 0.25 * np.arange(n) * 0.8) + 10 * rng.standard_normal(n)
    t = np.cumsum(ibi) / 1000.0 + 0.006 * rng.standard_normal(n)
    return np.r_[t[:200], t[204:]]                          # four missed beats: a detection gap


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_onnx_equals_torch(path, beats):
    pytest.importorskip("torch")
    y = load_model(path).predict_deviation(beats[:200])
    assert y.shape == (200,) and np.isfinite(y).all()
    np.testing.assert_allclose(y, load_model(path.with_suffix(".pt")).predict_deviation(beats[:200]), atol=2e-3)


def test_hrv_and_neurokit_agree_and_skip_the_gap(beats):
    nk = pytest.importorskip("neurokit2")
    res = correct_beat_times(load_model(MODELS[0]), beats)
    h, rep, inp = nk.hrv_time(res.neurokit()).iloc[0], res.hrv(), res.neurokit()
    assert np.isclose(h["HRV_RMSSD"], rep["rmssd_ms"]) and np.isclose(h["HRV_SDNN"], rep["sdnn_ms"])
    assert np.isnan(res.final_ibi_ms[199]) and len(inp["RRI"]) == np.isfinite(res.final_ibi_ms).sum()
    assert 0.9 < res.coverage() < 1.0
