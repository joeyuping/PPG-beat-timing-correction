"""HR/HRV indices, computed by NeuroKit2 (Makowski et al., Behav. Res. Methods 53:1689, 2021).

This module computes no HRV index itself. It hands the beat intervals to ``neurokit2.hrv_time`` and
``neurokit2.hrv_frequency`` (Welch PSD with the library's default settings, powers in ms^2) and renames their
outputs. The ECG reference and every PPG estimate go through the same calls.

Gaps: a NaN interval marks a gap. NeuroKit2 treats two intervals as successive only if their time stamps differ by
the second interval (within 10 ms), so the intervals are passed with time stamps rebuilt from the intervals inside
each gap-free run (:func:`neurokit_input`); no successive difference then spans a gap. Passing raw beat times with
corrected intervals instead would make NeuroKit2 drop every successive difference whose correction exceeds 10 ms.
"""
from __future__ import annotations

import warnings

import numpy as np

TIME_METRICS = ["mean_ibi_ms", "mean_hr_bpm", "sdnn_ms", "rmssd_ms", "sdsd_ms", "pnn20_pct", "pnn50_pct"]
FREQ_METRICS = ["vlf_power_ms2", "lf_power_ms2", "hf_power_ms2", "total_power_ms2", "lf_hf_ratio",
                "lf_norm_pct", "hf_norm_pct"]
HRV_METRICS = TIME_METRICS + FREQ_METRICS
# NeuroKit2 output -> our column name (mean_hr_bpm = 60000 / MeanNN)
_NK_TIME = {"HRV_MeanNN": "mean_ibi_ms", "HRV_SDNN": "sdnn_ms", "HRV_RMSSD": "rmssd_ms", "HRV_SDSD": "sdsd_ms",
            "HRV_pNN20": "pnn20_pct", "HRV_pNN50": "pnn50_pct"}
_NK_FREQ = {"HRV_VLF": "vlf_power_ms2", "HRV_LF": "lf_power_ms2", "HRV_HF": "hf_power_ms2", "HRV_TP": "total_power_ms2",
            "HRV_LFHF": "lf_hf_ratio", "HRV_LFn": "lf_norm_pct", "HRV_HFn": "hf_norm_pct"}
MIN_FREQ_SPAN_S = 120.0      # frequency-domain indices need >= 2 min of data and >= 16 intervals


def _nk():
    import neurokit2 as nk
    return nk


def neurokit_input(t_s: np.ndarray, ibi_ms: np.ndarray) -> dict | None:
    """``{"RRI", "RRI_Time"}`` for NeuroKit2 from intervals (ms) stamped at their end beat (s), NaN = gap.

    Within each gap-free run the time stamps are rebuilt from the intervals (anchored at the run's first stamp),
    so NeuroKit2 sees consecutive intervals inside a run and a break across every gap."""
    t = np.asarray(t_s, float)
    x = np.asarray(ibi_ms, float)
    ok = np.isfinite(t) & np.isfinite(x)
    if not ok.any():
        return None
    times = np.full(len(x), np.nan)
    prev = None
    for i in np.flatnonzero(ok):
        times[i] = t[i] if prev is None or not ok[i - 1] else prev + x[i] / 1000.0
        prev = times[i]
    return {"RRI": x[ok], "RRI_Time": times[ok]}


def _n_successive_diffs(ibi_ms: np.ndarray) -> int:
    d = np.diff(np.asarray(ibi_ms, float))
    return int(np.isfinite(d).sum())


def hrv_metrics(t_s: np.ndarray, ibi_ms: np.ndarray, frequency: bool = True) -> dict:
    """HR/HRV indices of intervals ``ibi_ms`` (ms) stamped at times ``t_s`` (s), by NeuroKit2.

    A NaN interval marks a gap: it is excluded, and no successive difference is taken across it. Time-domain
    indices need >= 3 intervals and >= 2 successive differences; frequency-domain ones >= 16 intervals over >= 2 min.
    """
    x = np.asarray(ibi_ms, float)
    inp = neurokit_input(t_s, x)
    n = 0 if inp is None else len(inp["RRI"])
    out = {"n_ibi": n, **{k: np.nan for k in TIME_METRICS}}
    if n >= 3 and _n_successive_diffs(x) >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            h = _nk().hrv_time(inp).iloc[0]
        out.update({v: float(h[k]) for k, v in _NK_TIME.items()})
        out["mean_hr_bpm"] = 60000.0 / out["mean_ibi_ms"]
    if frequency:
        out.update(frequency_metrics(t_s, x, inp))
    return out


def frequency_metrics(t_s: np.ndarray, ibi_ms: np.ndarray, _inp: dict | None = None) -> dict:
    """VLF / LF / HF / total power (ms^2), LF/HF, and LF, HF as % of total power, by ``neurokit2.hrv_frequency``
    (Welch PSD of the interval series interpolated at the library's default rate; library band limits:
    VLF 0.0033-0.04, LF 0.04-0.15, HF 0.15-0.4 Hz; total = ULF..VHF, 0-0.5 Hz)."""
    out = {k: np.nan for k in FREQ_METRICS}
    inp = neurokit_input(t_s, ibi_ms) if _inp is None else _inp
    if inp is None or len(inp["RRI"]) < 16 or np.ptp(inp["RRI_Time"]) < MIN_FREQ_SPAN_S:
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = _nk().hrv_frequency(inp, normalize=False, silent=True).iloc[0]
    out.update({v: float(f[k]) for k, v in _NK_FREQ.items()})
    out["lf_norm_pct"] *= 100.0
    out["hf_norm_pct"] *= 100.0
    return out


def series_rmssd_sdnn(x: np.ndarray) -> tuple[float, float]:
    """RMSSD and SDNN (NeuroKit2) of an evenly stepped series of interval values, e.g. Demirel & Holz's mean
    interval per 8 s window at a 2 s step; NaN entries are dropped and the remaining values treated as consecutive."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = _nk().hrv_time({"RRI": x, "RRI_Time": np.cumsum(x) / 1000.0}).iloc[0]
    return float(h["HRV_RMSSD"]), float(h["HRV_SDNN"])


def compare_hrv(ecg_t: np.ndarray, ecg_ibi: np.ndarray, ppg_t: np.ndarray, ppg_ibi: np.ndarray,
                frequency: bool = True) -> dict:
    """Metrics of both signals plus signed/absolute errors (PPG - ECG)."""
    er = hrv_metrics(ecg_t, ecg_ibi, frequency)
    pr = hrv_metrics(ppg_t, ppg_ibi, frequency)
    row = {}
    for k, ev in er.items():
        pv = pr[k]
        row[f"ecg_{k}"] = ev
        row[f"ppg_{k}"] = pv
        if k == "n_ibi":
            continue
        ok = np.isfinite(ev) and np.isfinite(pv)
        row[f"err_{k}"] = pv - ev if ok else np.nan
        row[f"abs_err_{k}"] = abs(pv - ev) if ok else np.nan
    return row
