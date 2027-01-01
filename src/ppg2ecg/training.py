"""A simultaneous ECG and PPG recording -> what the models are trained on and scored against."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .detection import detect_ecg_r, detect_ppg_peaks
from .pairing import VITALDB_DELAYS, estimate_delay, match_beats, qrs_similarity, reference_beats
from .shape import PulseTrain, edit_intervals, polarity, pulse_landmarks, pulse_train, running_median

MIN_RUN = 30                                                     # shortest stretch of paired beats used in training


@dataclass
class PairedRecording:
    train: PulseTrain
    deviation_ms: np.ndarray       # per pulse: delay after its R peak minus the 61-beat running median (NaN: no pair)
    r_index: np.ndarray            # per pulse: index of its R peak (-9: none)
    ecg_ibi_ms: np.ndarray         # reference intervals; NaN where a beat or the stretch between beats is not clean
    runs: list                     # index arrays of consecutive paired pulses

    @property
    def example(self):
        """(PulseTrain, deviations, runs): one training item for ``fit``."""
        return self.train, self.deviation_ms, self.runs


def pair_recording(t_s, landmarks, r_s, i, j, r_good, valid=None, interval_clean=None, timing_point="peak") -> PairedRecording | None:
    """Combine a pulse train with its reference beats. ``i, j``: paired indices into ``r_s`` and ``t_s``; ``timing_point``: see
    :func:`ppg2ecg.shape.pulse_train`."""
    valid = np.isfinite(landmarks["slope"]) if valid is None else np.asarray(valid, bool)
    if timing_point != "peak":
        valid = valid & np.isfinite(landmarks[timing_point])
    p = pulse_train(t_s, landmarks, valid, timing_point=timing_point)
    if p is None:
        return None
    new = np.full(len(t_s), -1)
    new[p.kept] = np.arange(len(p.kept))
    m = (new[j] >= 0) & r_good[i]
    i, j = i[m], new[j[m]]
    if len(j) < 30:
        return None
    n, valid = len(p.times_s), valid[p.kept]
    d = (p.times_s[j] - r_s[i]) * 1000
    y = np.full(n, np.nan)
    y[j] = d - running_median(d)
    y[~valid] = np.nan
    ri = np.full(n, -9)
    ri[j] = i
    ecg = np.where(r_good[1:] & r_good[:-1], np.diff(r_s) * 1000, np.nan)
    usable = np.isfinite(edit_intervals(ecg))
    a, b, has = ri[:-1], ri[1:], np.isfinite(y)
    link = has[1:] & has[:-1] & (b - a == 1) & p.ok & np.where(a >= 0, usable[np.clip(a, 0, len(ecg) - 1)], False)
    run = np.cumsum(np.r_[True, ~link])
    runs = [v.to_numpy() for _, v in pd.Series(np.arange(n)[has]).groupby(run[has]) if len(v) >= MIN_RUN]
    if interval_clean is not None:
        ecg[~np.asarray(interval_clean, bool)] = np.nan
    return PairedRecording(p, y, ri, ecg, runs)


def prepare_recording(ecg, ppg, fs, expected_delays=None, ppg_polarity="auto", timing_point="peak"):
    """ECG and PPG waveforms (same clock, about five minutes) -> ``(PairedRecording or None, info)``.

    ``expected_delays``: see :func:`ppg2ecg.pairing.estimate_delay`; :data:`~ppg2ecg.pairing.VITALDB_DELAYS` for VitalDB.
    ``info`` holds the delay and the quality measures with which the paper selected recordings.
    """
    ecg, ppg = np.asarray(ecg, float), np.asarray(ppg, float)
    info = {"finite": float(min(np.isfinite(ecg).mean(), np.isfinite(ppg).mean())), "why": ""}
    if info["finite"] < 0.95 or np.nanstd(ecg) < 1e-6 or np.nanstd(ppg) < 1e-6:
        return None, {**info, "why": "signal"}
    pol = polarity(ppg, fs) if ppg_polarity == "auto" else ppg_polarity
    P, R = detect_ppg_peaks(ppg, fs, polarity=pol), detect_ecg_r(ecg, fs)
    if len(R) < 150 or len(P) < 150:
        return None, {**info, "why": "few beats"}
    r_s, good, clean = reference_beats(ecg, R, fs)
    t_s = P / fs
    delay, corr, margin = estimate_delay(r_s[good], t_s, expected_delays)
    if not np.isfinite(delay):
        return None, {**info, "why": "no pairing"}
    i, j = match_beats(r_s, t_s, delay)
    dev = np.abs((t_s[j] - r_s[i] - delay) * 1000)
    ibi = edit_intervals(np.where(clean, np.diff(r_s) * 1000, np.nan))
    info.update(polarity=pol, delay_s=delay, interval_corr=corr, margin=margin, matched_r=len(i) / len(r_s),
                matched_p=len(j) / len(t_s), clean=clean.mean(), covered=np.nansum(ibi) / 1000 / (len(ecg) / fs),
                delay_mad_ms=np.median(dev), delay_p95_ms=np.percentile(dev, 95), unmatched=max(len(r_s), len(t_s)) - len(i))
    sim, amp = qrs_similarity(ecg, r_s, fs)
    L = pulse_landmarks(ppg, P, fs, pol == "inverted")
    return pair_recording(t_s, L, r_s, i, j, good & (sim >= 0.9) & (amp > 0.5) & (amp < 2), interval_clean=clean,
                          timing_point=timing_point), info


def meets_criteria(info: dict) -> bool:
    """The paper's criteria for a surgical recording."""
    return not info["why"] and min(info["matched_r"], info["matched_p"]) >= 0.8 and min(info["clean"], info["covered"]) >= 0.5 \
        and 0.6 <= info["delay_s"] <= 1.2
