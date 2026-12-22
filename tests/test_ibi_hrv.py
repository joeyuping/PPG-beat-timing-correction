import numpy as np

from ppg2ecg.hrv import compare_hrv, hrv_metrics
from ppg2ecg.ibi import adaptive_med3, clean_and_smooth_ibi, clean_ibi_nan, times_from_ibi


def test_clean_ibi_removes_spike_and_out_of_range():
    ibi = np.full(60, 800.0)
    ibi[20] = 1300.0   # isolated spike
    ibi[40] = 100.0    # non-physiological
    cleaned, keep = clean_ibi_nan(ibi)
    assert not keep[20] and not keep[40]
    assert keep.sum() == 58
    assert np.isnan(cleaned[20])


def test_adaptive_med3_leaves_small_deviations_and_replaces_large():
    x = np.array([800.0, 802.0, 800.0, 830.0, 800.0])
    y = adaptive_med3(x, 4.0, 18.0)
    assert y[1] == 802.0          # |802 - 800| = 2 ms < 4 ms: untouched
    assert y[3] == 800.0          # 30 ms > 18 ms: fully replaced by the median


def test_times_from_ibi_roundtrip():
    t = np.cumsum(np.r_[1.0, np.full(10, 0.8)])
    np.testing.assert_allclose(times_from_ibi(t[0], np.diff(t) * 1000.0), t)


def test_hrv_metrics_known_values():
    ibi = np.array([800.0, 820.0, 800.0, 820.0, 800.0])
    m = hrv_metrics(np.cumsum(ibi) / 1000.0, ibi, frequency=False)
    assert np.isclose(m["mean_ibi_ms"], 808.0)
    assert np.isclose(m["rmssd_ms"], 20.0)
    assert m["pnn50_pct"] == 0.0


def test_hrv_metrics_no_difference_across_gap():
    # NeuroKit2 must not take the 810 -> 600 difference across the NaN gap
    ibi = np.array([800.0, 810.0, 800.0, 810.0, np.nan, 600.0, 610.0, 600.0, 610.0])
    t = np.arange(len(ibi)) * 0.8 + 1.0
    m = hrv_metrics(t, ibi, frequency=False)
    assert np.isclose(m["rmssd_ms"], 10.0)
    assert np.isclose(m["sdnn_ms"], np.std(ibi[np.isfinite(ibi)], ddof=1))


def test_hrv_metrics_corrected_intervals_with_raw_time_stamps():
    # corrected intervals stamped at raw beat times that disagree with them by > 10 ms: still all successive
    rng = np.random.default_rng(0)
    ibi = 800 + 30 * rng.standard_normal(200)
    t_raw = np.cumsum(ibi + 40 * rng.standard_normal(200)) / 1000.0
    m = hrv_metrics(t_raw, ibi, frequency=False)
    assert np.isclose(m["rmssd_ms"], np.sqrt(np.mean(np.diff(ibi) ** 2)))


def test_frequency_metrics_detect_respiratory_peak():
    t = np.arange(0, 300, 0.8)
    ibi = 800 + 30 * np.sin(2 * np.pi * 0.25 * t)   # 0.25 Hz: HF band
    m = hrv_metrics(t, ibi)
    assert m["hf_power_ms2"] > 10 * m["lf_power_ms2"]


def test_compare_hrv_zero_error_for_identical_series():
    t = np.arange(0, 300, 0.8)
    ibi = 800 + 10 * np.sin(t)
    row = compare_hrv(t, ibi, t, ibi)
    assert row["abs_err_rmssd_ms"] == 0.0 and row["abs_err_hf_power_ms2"] == 0.0


def test_clean_and_smooth_keeps_length():
    assert len(clean_and_smooth_ibi(np.full(50, 750.0))) == 50
