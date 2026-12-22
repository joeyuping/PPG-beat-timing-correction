import numpy as np

from ppg2ecg.detection import detect_ecg_r, detect_ppg_peaks, exact_match_ppg_to_ecg, match_ppg_to_ecg
from ppg2ecg.features import ALL_FEATURES, FEATURES, feature_matrix, ibi_context_features


def test_feature_table_shape_and_semantics():
    t = np.cumsum(np.r_[0.0, 800, 810, 790, 805, 800]) / 1000.0
    f = ibi_context_features(t)
    assert list(f.columns) == ALL_FEATURES and len(f) == len(t)
    assert set(FEATURES) <= set(ALL_FEATURES) and len(FEATURES) == 5
    assert np.isnan(f["raw_prev_ms"].iloc[0]) and f["raw_prev_ms"].iloc[1] == 800.0
    assert f["raw_next_ms"].iloc[1] == 810.0
    assert np.isclose(f["raw_asym_next_minus_prev_ms"].iloc[1], 10.0)
    assert f["time_frac"].iloc[0] == 0.0 and f["time_frac"].iloc[-1] == 1.0
    assert f["raw_prev_ms_centered"].iloc[1] == 800.0 - 800.0   # median IBI is 800


def test_fast_feature_path_matches_table():
    t = np.cumsum(np.random.default_rng(0).normal(0.8, 0.03, 300))
    np.testing.assert_allclose(feature_matrix(t), ibi_context_features(t, FEATURES).to_numpy(), equal_nan=True)


def _synthetic(fs=500.0, duration=60, hr=70):
    import neurokit2 as nk

    ecg = nk.ecg_simulate(duration=duration, sampling_rate=int(fs), heart_rate=hr, noise=0.01, random_state=1)
    ppg = nk.ppg_simulate(duration=duration, sampling_rate=int(fs), heart_rate=hr, random_state=1)
    return ecg, ppg


def test_detectors_find_expected_beat_counts():
    fs = 500.0
    ecg, ppg = _synthetic(fs)
    r = detect_ecg_r(ecg, fs)
    p = detect_ppg_peaks(ppg, fs)
    assert abs(len(r) - 70) <= 3
    assert abs(len(p) - 70) <= 3


def test_matching_is_one_to_one_with_plausible_delay():
    fs = 500.0
    ecg_idx = np.arange(1000, 30000, 400)
    ppg_idx = ecg_idx + 120                   # 240 ms delay
    pairs = match_ppg_to_ecg(ecg_idx, ppg_idx, fs)
    assert len(pairs) == len(ecg_idx)
    assert len(exact_match_ppg_to_ecg(ecg_idx, ppg_idx, fs)) == len(ecg_idx)
    # an extra PPG detection in the middle breaks the strict match
    extra = np.sort(np.r_[ppg_idx, ppg_idx[30] + 150])
    assert len(exact_match_ppg_to_ecg(ecg_idx, extra, fs)) == 0
