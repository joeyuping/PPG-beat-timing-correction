"""Waveform validity gate: pure noise is rejected, real PPG / ECG passes, and the pipeline excludes gated beats."""
import numpy as np
import pytest

from ppg2ecg.dataset import load_segment
from ppg2ecg.detection import bandpass, detect_ecg_r, detect_ppg_peaks
from ppg2ecg.model import DeviationModel
from ppg2ecg.pipeline import correct_beat_times, process_ppg, split_runs
from ppg2ecg.quality import ecg_beat_quality, ppg_beat_quality

from .conftest import DATA


@pytest.fixture(scope="module")
def seg():
    return load_segment(sorted(DATA.glob("*.npz"))[-1], load_waveforms=True)


def _ppg_valid_share(x, fs):
    pk, pol = detect_ppg_peaks(x, fs, return_polarity=True)
    valid, q = ppg_beat_quality(-x if pol == "inverted" else x, fs, pk)
    return valid.mean() if len(valid) else 0.0, q


def test_clean_ppg_and_ecg_accepted(seg):
    share, q = _ppg_valid_share(np.nan_to_num(seg.ppg, nan=float(np.nanmedian(seg.ppg))), seg.fs)
    assert share > 0.85 and {"tmpl_corr", "ok"} <= set(q.columns)
    r = detect_ecg_r(seg.ecg, seg.fs)
    assert ecg_beat_quality(seg.ecg, seg.fs, r)[0].mean() > 0.85


@pytest.mark.parametrize("kind", ["white", "cardiac_band"])
def test_pure_noise_rejected(kind, seg):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(int(120 * seg.fs))
    if kind == "cardiac_band":
        x = bandpass(x, 0.7, 3.0, seg.fs)
    assert _ppg_valid_share(x, seg.fs)[0] < 0.10
    v = ecg_beat_quality(x, seg.fs, detect_ecg_r(x, seg.fs))[0]
    assert (v.mean() if len(v) else 0.0) < 0.05


def test_split_runs_respects_valid_mask():
    t = np.arange(200) * 0.8
    valid = np.ones(200, bool)
    valid[90:110] = False
    rid = split_runs(t, valid=valid)
    assert (rid[90:110] == -1).all()
    assert rid[:90].min() >= 0 and rid[110:].min() >= 0 and rid[0] != rid[-1]
    np.testing.assert_array_equal(split_runs(t), split_runs(t, valid=np.ones(200, bool)))


def test_pipeline_drops_noise_segment(small_table, seg):
    m = DeviationModel("zero")
    x = np.nan_to_num(seg.ppg, nan=float(np.nanmedian(seg.ppg))).copy()
    n = len(x)
    a, b = n // 3, n // 3 + int(40 * seg.fs)
    x[a:b] = np.median(x) + np.random.default_rng(1).standard_normal(b - a) * 3 * np.std(x)
    res = process_ppg(m, x, seg.fs)
    in_noise = (res.ppg_times_s * seg.fs >= a + 2 * seg.fs) & (res.ppg_times_s * seg.fs < b)
    assert res.valid is not None and res.quality is not None
    assert res.valid[in_noise].mean() < 0.2
    assert (res.run_id[in_noise & ~res.valid] == -1).all()
    assert res.valid[~in_noise].mean() > 0.7
    off = process_ppg(m, x, seg.fs, gate=False)
    assert off.valid is None and off.quality is None
    assert "valid" in res.beats().columns
    # beat-time API: the mask passes straight through
    r2 = correct_beat_times(m, res.ppg_times_s, valid=res.valid)
    np.testing.assert_array_equal(r2.run_id, res.run_id)
