#!/usr/bin/env python3
"""Causal (streaming) variants: how much accuracy is lost when a beat's correction may only use past beats plus
L future beats (L = 0, 1, 2), as a real-time device would?

All models are evaluated on the strict cohort with the usual patient-level 5-fold CV. Nothing in the input of a
causal variant depends on beats after i + L, including the centring of the IBIs:

    calibrated_stream   the offline calibrated model applied, for every beat i, to the trailing window of the last
                        W beats ending at beat i + L (its recording statistics and centring come from that window;
                        IBIs beyond i + L are absent, i.e. filled with the window median)
    cnn_stream          the same for the offline CNN
    rf_causal           random forest retrained on causal features: prev..prev4 (+ next if L >= 1, + next2 if
                        L >= 2), centred on the running median of the last W IBIs up to beat i + L
    cnn_causal          dilated CNN with left-only (causal) padding, retrained; input centred on the running
                        median and shifted by L beats so output i sees IBIs up to beat i + L

Offline models (whole 300 s window, 2-beat lookahead plus window-level statistics) are the reference. Post-
processing is reported both as none (fully causal) and clean (the Hampel cleaner adds a 5-beat latency).

    python benchmarks/causal.py            -> results/causal.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import RESULTS, strict_fold_models, strict_table, strict_folds
from ppg2ecg.cnn import DEV_SCALE, IBI_SCALE
from ppg2ecg.evaluation import score_predictions
from ppg2ecg.model import DeviationModel

W = 120                  # trailing context, beats (about 2 min)
LOOKAHEADS = (0, 1, 2)
STAGES = {"learned_corrected": "none", "learned_corrected_then_clean": "clean"}


# ---------------------------------------------------------------- causal inputs
def ibi_ending(t: np.ndarray) -> np.ndarray:
    """IBI ending at each beat (ms); beat 0 = NaN."""
    return np.r_[np.nan, np.diff(t) * 1000.0]


def running_center(ibi: np.ndarray, L: int) -> np.ndarray:
    """For beat i: median of the last W IBIs up to beat i + L."""
    med = pd.Series(ibi).rolling(W, min_periods=1).median().to_numpy()
    med = pd.Series(med).bfill().to_numpy()            # beat 0 has no IBI yet
    return med[np.minimum(np.arange(len(ibi)) + L, len(ibi) - 1)]


def shifted(x: np.ndarray, k: int) -> np.ndarray:
    """y[i] = x[i + k] (NaN outside)."""
    out = np.full(len(x), np.nan)
    if k >= 0:
        out[: len(x) - k] = x[k:]
    else:
        out[-k:] = x[: len(x) + k]
    return out


def causal_features(t: np.ndarray, L: int) -> np.ndarray:
    ibi = ibi_ending(t)
    c = ibi - running_center(ibi, L)
    cols = [shifted(c, -j) for j in range(4)]           # prev, prev2, prev3, prev4
    cols += [shifted(c, j) for j in range(1, L + 1)]    # next, next2
    return np.column_stack(cols)


class CausalRF:
    def __init__(self, L: int):
        self.L, self.m = L, DeviationModel("random_forest", n_estimators=100)

    def fit(self, table):
        X = np.vstack([causal_features(g.ppg_time_s.to_numpy(float), self.L) for _, g in table.groupby("case", sort=False)])
        y = np.concatenate([g.deviation_ms.to_numpy(float) for _, g in table.groupby("case", sort=False)])
        self.m.estimator.fit(X, y)
        return self

    def predict_deviation(self, t):
        return self.m.estimator.predict(causal_features(np.asarray(t, float), self.L))

    def predict_table(self, table):
        return _per_case(self.predict_deviation, table)


def _per_case(fn, table):
    out = np.zeros(len(table))
    t = table.ppg_time_s.to_numpy(float)
    for _, idx in table.groupby("case", sort=False).indices.items():
        out[idx] = fn(t[idx])
    return out


class CausalCNN:
    """Left-padded dilated CNN; same size and loss as the offline CNN."""

    def __init__(self, L: int, seed: int = 42, epochs: int = 60, lr: float = 3e-3, channels: int = 32, kernel: int = 5,
                 dilations=(1, 2, 4, 8, 16), rmssd_weight: float = 2.0, crop: int = 256, batch: int = 64):
        self.L, self.seed, self.epochs, self.lr, self.rw, self.crop, self.batch = L, seed, epochs, lr, rmssd_weight, crop, batch
        self.channels, self.kernel, self.dilations = channels, kernel, dilations

    def _net(self):
        import torch
        from torch import nn

        ch, k, dil = self.channels, self.kernel, self.dilations

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.convs = nn.ModuleList(nn.Conv1d(1 if i == 0 else ch, ch, k, dilation=d) for i, d in enumerate(dil))
                self.head = nn.Conv1d(ch, 1, 1)
                self.act = nn.GELU()

            def forward(self, x):
                for conv, d in zip(self.convs, dil):
                    x = self.act(conv(nn.functional.pad(x, ((k - 1) * d, 0))))
                return self.head(x).squeeze(1)

        torch.manual_seed(self.seed)
        return Net()

    def _input(self, t):
        ibi = ibi_ending(np.asarray(t, float))
        c = np.nan_to_num(ibi - running_center(ibi, self.L)) / IBI_SCALE
        return np.nan_to_num(shifted(c, self.L)).astype(np.float32)    # x'[i] = x[i + L]; tail = 0

    def fit(self, table):
        import torch
        from torch import nn

        torch.set_num_threads(8)
        xs, ys, ibis = [], [], []
        for _, g in table.groupby("case", sort=False):
            t = g.ppg_time_s.to_numpy(float)
            x, y, ibi = self._input(t), g.deviation_ms.to_numpy(float) / DEV_SCALE, np.nan_to_num(ibi_ending(t))
            for s in range(0, max(1, len(x) - self.crop), self.crop // 2):
                sl = slice(s, s + self.crop)
                if len(x[sl]) == self.crop:
                    xs.append(x[sl]), ys.append(y[sl]), ibis.append(ibi[sl])
        X = torch.tensor(np.array(xs))[:, None]
        Y, I = torch.tensor(np.array(ys), dtype=torch.float32), torch.tensor(np.array(ibis), dtype=torch.float32)
        net = self._net()
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        huber = nn.HuberLoss(delta=1.0)

        def rmssd(v):
            d = torch.diff(v, dim=-1)
            return torch.sqrt(torch.mean(d * d, dim=-1) + 1e-6)

        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(X), self.batch):
                b = perm[i: i + self.batch]
                out = net(X[b])
                loss = huber(out, Y[b])
                ibi = I[b][:, 1:]                       # true IBIs aligned with the (unshifted) targets
                cor = ibi - torch.diff(out, dim=-1) * DEV_SCALE
                ecg = ibi - torch.diff(Y[b], dim=-1) * DEV_SCALE
                loss = loss + self.rw * torch.mean(torch.abs(rmssd(cor) - rmssd(ecg))) / DEV_SCALE
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        self.net = net.eval()
        return self

    def predict_deviation(self, t):
        import torch

        with torch.no_grad():
            return self.net(torch.from_numpy(self._input(t))[None, None]).numpy().ravel().astype(float) * DEV_SCALE

    def predict_table(self, table):
        return _per_case(self.predict_deviation, table)


class Streamed:
    """Offline model applied beat by beat to the trailing window ending at beat i + L."""

    def __init__(self, model, L: int):
        self.model, self.L = model, L

    def predict_deviation(self, t):
        t = np.asarray(t, float)
        n, out = len(t), np.zeros(len(t))
        for i in range(n):
            hi = min(n, i + self.L + 1)
            lo = max(0, hi - W)
            if hi - lo < 8:                                # too short for the recording statistics
                lo = 0
                hi = min(n, max(hi, 8))
            out[i] = self.model.predict_deviation(t[lo:hi])[i - lo]
        return out

    def predict_table(self, table):
        return _per_case(self.predict_deviation, table)


def main():
    import torch

    torch.set_num_threads(4)
    table = strict_table()
    folds = strict_folds(table)
    rows = []

    def score(te, yhat, model, L):
        for r in score_predictions(te, yhat, model):
            if r["stage"] in STAGES:
                rows.append({**r, "model": model, "lookahead": L, "post": STAGES[r["stage"]]})
            elif r["stage"] in ("raw_ppg", "clean_only") and model == "offline_calibrated":
                rows.append({**r, "model": r["stage"], "lookahead": 0, "post": "-"})

    for k in range(5):
        tr, te = table[folds != k], table[folds == k]
        off = strict_fold_models(table, folds, k)
        for name, m in off.items():
            score(te, m.predict_table(te), f"offline_{name}", "offline")
        for L in LOOKAHEADS:
            score(te, Streamed(off["calibrated"], L).predict_table(te), "calibrated_stream", L)
            score(te, Streamed(off["cnn"], L).predict_table(te), "cnn_stream", L)
            score(te, CausalRF(L).fit(tr).predict_table(te), "rf_causal", L)
            score(te, CausalCNN(L).fit(tr).predict_table(te), "cnn_causal", L)
            print(f"  fold {k} L={L}", flush=True)
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)
    s = d.groupby(["post", "model", "lookahead"]).agg(rmssd_mae=("abs_err_rmssd_ms", "mean"),
                                                     sdnn_mae=("abs_err_sdnn_ms", "mean"),
                                                     beat_rmse=("beat_time_rmse_ms", "mean"))
    s.to_csv(RESULTS / "causal.csv", float_format="%.5g")
    print(s.to_string())


if __name__ == "__main__":
    main()
