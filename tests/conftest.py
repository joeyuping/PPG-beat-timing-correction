"""Synthetic recordings: no download needed."""
import numpy as np
import pytest


def make_recording(seconds=300, fs=500, delay=0.79, jitter_ms=6.0, hr=75, seed=0):
    """ECG and PPG with a known delay and known beat-to-beat timing jitter."""
    rng = np.random.default_rng(seed)
    n = int(seconds * hr / 60) + 5
    ibi = 60 / hr + 0.02 * np.sin(2 * np.pi * 0.25 * np.arange(n) * 60 / hr) + rng.normal(0, 0.006, n)
    r = 1.0 + np.cumsum(ibi)
    p = r + delay + rng.normal(0, jitter_ms / 1000, n)
    t = np.arange(int(seconds * fs)) / fs
    ecg, ppg = rng.normal(0, 0.01, len(t)), rng.normal(0, 0.002, len(t))
    for a, b in zip(r, p):
        i = slice(max(int((a - 0.4) * fs), 0), max(int((a + 0.6) * fs), 0))
        x = t[i] - a
        ecg[i] += np.exp(-0.5 * (x / 0.012) ** 2) - 0.2 * np.exp(-0.5 * ((x - 0.03) / 0.012) ** 2) + 0.2 * np.exp(-0.5 * ((x - 0.25) / 0.04) ** 2)
        i = slice(max(int((b - 0.4) * fs), 0), max(int((b + 0.7) * fs), 0))
        x = t[i] - b
        ppg[i] += np.where(x < 0, np.exp(-0.5 * (x / 0.07) ** 2), np.exp(-0.5 * (x / 0.17) ** 2))
    inside = (r > 0.5) & (p < seconds - 0.5)
    return dict(ecg=ecg, ppg=ppg, fs=float(fs), r=r[inside], p=p[inside])


@pytest.fixture(scope="session")
def rec():
    return make_recording()
