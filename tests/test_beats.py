import numpy as np

from ppg2ecg.pairing import VITALDB_DELAYS, delay_in_range, estimate_delay, match_beats, match_drifting
from ppg2ecg.shape import edit_intervals, polarity, pulse_landmarks, pulse_train, spurious_pulses
from ppg2ecg.training import meets_criteria, prepare_recording


def test_delay_close_to_one_cycle_is_paired_with_the_right_beat():
    rng = np.random.default_rng(1)
    r = np.cumsum(rng.normal(0.70, 0.02, 400))                   # the next R peak comes before the pulse
    p = r + 0.79 + rng.normal(0, 0.005, 400)
    for expected in (VITALDB_DELAYS, None):
        d, corr, _ = estimate_delay(r, p, expected)
        assert abs(d - 0.79) < 0.01 and corr > 0.9
    i, j = match_beats(r, p, d)
    assert np.array_equal(i, j) and len(i) == 400


def test_physiological_delay_range():
    rng = np.random.default_rng(3)
    r = np.cumsum(rng.normal(0.6, 0.02, 400))
    assert abs(delay_in_range(r, r + 0.31 + rng.normal(0, 0.01, 400)) - 0.31) < 0.015


def test_drifting_clocks():
    rng = np.random.default_rng(2)
    r = np.cumsum(0.8 + 0.05 * np.sin(np.arange(4000) / 40) + rng.normal(0, 0.03, 4000))
    p = r + 0.3 + 1e-4 * r + rng.normal(0, 0.008, 4000)          # 0.1 ms/s: 0.3 s over the recording
    i, j = match_drifting(r, p)
    assert len(i) > 3950 and np.mean(i == j) > 0.999


def test_landmarks_find_the_pulse(rec):
    assert polarity(rec["ppg"], rec["fs"]) == "as_recorded" and polarity(-rec["ppg"], rec["fs"]) == "inverted"
    P = np.round(rec["p"] * rec["fs"]).astype(int)
    L = pulse_landmarks(rec["ppg"], P, rec["fs"])
    d = L["peak"] - rec["p"]                                     # the filter shifts an asymmetric pulse by a constant
    assert abs(np.nanmedian(d)) < 0.015 and np.nanmedian(np.abs(d - np.nanmedian(d))) < 0.001
    assert (L["foot"] < L["half"])[np.isfinite(L["half"])].all() and (L["half"] < L["peak"])[np.isfinite(L["half"])].all()
    M = pulse_landmarks(-rec["ppg"], P, rec["fs"], inverted=True)
    np.testing.assert_allclose(L["half"], M["half"])


def test_landmarks_do_not_depend_on_the_sampling_rate(rec):
    from scipy.signal import resample_poly

    P = np.round(rec["p"] * rec["fs"]).astype(int)
    a = pulse_landmarks(rec["ppg"], P, 500)
    b = pulse_landmarks(resample_poly(rec["ppg"], 2, 1), 2 * P, 1000)
    assert np.nanmedian(np.abs(a["half"] - b["half"])) < 0.0005


def test_spurious_pulse_is_removed_but_a_premature_beat_is_not():
    t, amp = np.cumsum(np.full(100, 0.8)), np.ones(100)
    extra = np.sort(np.r_[t, t[50] + 0.35])
    bad = spurious_pulses(extra, np.insert(amp, 51, 0.3))
    assert np.flatnonzero(bad).tolist() == [51]
    early = t.copy()
    early[50] -= 0.25                                            # early, full compensatory pause: two intervals of 1.6 s
    assert not spurious_pulses(early, amp).any()


def test_editing_and_pulse_train():
    x = np.full(100, 800.0)
    x[40], x[60] = 1300, 100
    assert np.flatnonzero(np.isnan(edit_intervals(x))).tolist() == [40, 60]
    t = np.r_[0, np.cumsum(x)] / 1000
    L = {k: np.full(101, np.nan) for k in ("peak", "half", "slope", "foot", "amp", "rise", "base", "width")}
    p = pulse_train(t, L, np.ones(101, bool))
    assert p.ok.sum() == 98 and np.allclose(np.diff(p.continuous_s), 0.8)
    assert pulse_train(t[:30], {k: v[:30] for k, v in L.items()}, np.ones(30, bool)) is None


def test_prepare_recording(rec):
    r, info = prepare_recording(rec["ecg"], rec["ppg"], rec["fs"], VITALDB_DELAYS)
    assert meets_criteria(info) and abs(info["delay_s"] - 0.79) < 0.02
    assert sum(map(len, r.runs)) > 300
    true = (rec["p"] - rec["r"] - 0.79) * 1000
    j = np.argmin(np.abs(r.train.times_s[:, None] - rec["p"][None]), 1)
    ok = np.isfinite(r.deviation_ms)
    assert np.corrcoef(r.deviation_ms[ok], true[j][ok])[0, 1] > 0.95
    assert prepare_recording(rec["ecg"] * 0, rec["ppg"], rec["fs"])[0] is None
