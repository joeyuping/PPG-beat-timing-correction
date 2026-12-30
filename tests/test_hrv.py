import numpy as np

from ppg2ecg.hrv import hrv_metrics


def test_known_values():
    ibi = np.array([800.0, 820.0, 800.0, 820.0, 800.0])
    m = hrv_metrics(np.cumsum(ibi) / 1000, ibi, frequency=False)
    assert np.isclose(m["mean_ibi_ms"], 808) and np.isclose(m["rmssd_ms"], 20) and m["pnn50_pct"] == 0


def test_no_difference_across_a_gap():
    ibi = np.array([800.0, 810.0, 800.0, 810.0, np.nan, 600.0, 610.0, 600.0, 610.0])
    m = hrv_metrics(np.arange(9) * 0.8 + 1, ibi, frequency=False)
    assert np.isclose(m["rmssd_ms"], 10) and np.isclose(m["sdnn_ms"], np.nanstd(ibi, ddof=1))


def test_respiratory_peak_is_in_hf():
    t = np.arange(0, 300, 0.8)
    m = hrv_metrics(t, 800 + 30 * np.sin(2 * np.pi * 0.25 * t))
    assert m["hf_power_ms2"] > 10 * m["lf_power_ms2"]
