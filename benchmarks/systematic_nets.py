#!/usr/bin/env python3
"""Neural learners for systematic.py: the paper's CNN and calibrated linear model, with saved networks reused where they exist,
and a causal calibrated model trained for a limited look-ahead."""
from pathlib import Path

import numpy as np
import pandas as pd

from causal import CausalCNN
from ppg2ecg.calibrated import DEV_SCALE, X_SCALE, CalibratedLinearModel, beat_inputs, build_network, descriptors
from ppg2ecg.cnn import CNNDeviationModel
from systematic import SEED, W, running_center, shifted


def as_table(cases):
    return pd.concat([pd.DataFrame({"case": i, "ppg_time_s": t, "deviation_ms": y}) for i, (t, y) in enumerate(cases)], ignore_index=True)


class Net:
    """kind: calibrated or cnn; ``saved``: path of a trained network to load instead of training."""

    def __init__(self, kind, seed=SEED, weight=2.0, saved=None, threads=1):
        self.kind, self.seed, self.weight, self.saved, self.threads = kind, seed, weight, saved, threads

    def fit(self, cases):
        import torch
        torch.set_num_threads(self.threads)
        cls = {"calibrated": CalibratedLinearModel, "cnn": CNNDeviationModel}[self.kind]
        if self.saved and Path(self.saved).exists():
            self.m = cls.load(self.saved)
        else:
            self.m = cls(seed=self.seed, threads=self.threads, rmssd_weight=self.weight).fit(as_table(cases))
        return self

    def predict(self, ts):
        return [self.m.predict_deviation(t) for t in ts]


def saved_path(root, kind, key):
    """Where the paper's networks are (lambda = 2, seed 42), by training set."""
    a, _, b = key.partition("_")
    p = {"strict": f"strict/fs500/{kind}_{b}.pt", "less": f"less_strict/{kind}_{b}.pt", "ptt": f"ptt/{kind}_without_{b}.pt",
         "dalia": f"dalia/in-domain_{kind}_{b}.pt", "daliamix": f"dalia/mixed_{kind}_{b}.pt"}.get(a)
    return Path(root) / p if p else None


class CausalCalibrated:
    """The calibrated linear model for L future beats: four neighbouring intervals (the L next ones and the 4 - L last ones),
    centred on the running median, weights from the six statistics of the trailing W beats up to beat i + L. Same network size,
    loss and schedule as the offline model."""

    def __init__(self, L, seed=SEED, weight=2.0, epochs=150, lr=1e-2, batch=32, threads=1):
        self.L, self.seed, self.weight, self.epochs, self.lr, self.batch, self.threads = L, seed, weight, epochs, lr, batch, threads

    _cache = {}                                                # inputs do not depend on the fold or the seed

    def _xz(self, t):
        key = (self.L, np.asarray(t, float).tobytes())
        if key not in self._cache:
            self._cache[key] = self._inputs(t)
        return self._cache[key]

    def _inputs(self, t):
        t = np.asarray(t, float)
        ibi = np.r_[np.nan, np.diff(t) * 1000.0]
        c = ibi - running_center(ibi, self.L)
        x = np.column_stack([shifted(c, j) for j in range(1, self.L + 1)] + [shifted(c, -j) for j in range(4 - self.L)])
        n, z = len(t), np.zeros((len(t), 6))
        for i in range(n):
            hi = min(n, i + self.L + 1)
            lo = max(0, hi - W)
            if hi - lo < 8:                                    # as causal.py: too short for the statistics
                lo, hi = 0, min(n, 8)
            z[i] = descriptors(t[lo:hi])
        return np.nan_to_num(x) / X_SCALE, z

    def fit(self, cases):
        import torch
        from torch import nn
        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        S = []
        for t, y in cases:
            x, z = self._xz(t)
            S.append((x, z, y / DEV_SCALE, np.r_[0.0, np.diff(t) * 1000.0]))
        Z = np.vstack([s[1] for s in S])
        net = build_network(16)
        net.z_mean.copy_(torch.tensor(Z.mean(0), dtype=torch.float32))
        net.z_std.copy_(torch.tensor(Z.std(0) + 1e-9, dtype=torch.float32))
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        huber = nn.HuberLoss(delta=1.0, reduction="none")

        def pad(a, T):
            out = np.zeros((len(a), T) + a[0].shape[1:], np.float32)
            for i, v in enumerate(a):
                out[i, : len(v)] = v
            return torch.from_numpy(out)

        def rmssd(v, m):
            d = torch.diff(v, dim=1) * m
            return torch.sqrt((d**2).sum(1) / m.sum(1).clamp(min=1) + 1e-6)

        for _ in range(self.epochs):
            order = rng.permutation(len(S))
            for b in range(0, len(S), self.batch):
                bt = [S[i] for i in order[b: b + self.batch]]
                T = max(len(s[2]) for s in bt)
                x, z, y, ibi = (pad([s[j] for s in bt], T) for j in range(4))
                m = pad([np.ones(len(s[2])) for s in bt], T)
                w = net.weights(z)
                out = (x * w[..., :-1]).sum(-1) + w[..., -1]
                loss = (huber(out, y) * m).sum() / m.sum()
                m2 = (m[:, 1:] * m[:, :-1])[:, 1:]
                cor = ibi[:, 1:] - torch.diff(out, dim=1) * DEV_SCALE
                ecg = ibi[:, 1:] - torch.diff(y, dim=1) * DEV_SCALE
                loss = loss + self.weight * torch.mean(torch.abs(rmssd(cor, m2) - rmssd(ecg, m2))) / DEV_SCALE
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        self.net = net.eval()
        return self

    def predict(self, ts):
        import torch
        out = []
        with torch.no_grad():
            for t in ts:
                x, z = self._xz(t)
                w = self.net.weights(torch.tensor(z, dtype=torch.float32))
                out.append(((torch.tensor(x, dtype=torch.float32) * w[:, :-1]).sum(-1) + w[:, -1]).numpy().astype(float) * DEV_SCALE)
        return out


class CausalNet:
    """CausalCNN of causal.py behind the interface of systematic.py."""

    def __init__(self, L, seed=SEED):
        self.m = CausalCNN(L, seed=seed)

    def fit(self, cases):
        import torch
        keep, torch.set_num_threads = torch.set_num_threads, lambda n: None     # causal.py asks for 8 threads
        try:
            self.m.fit(as_table(cases))
        finally:
            torch.set_num_threads = keep
        return self

    def predict(self, ts):
        return [self.m.predict_deviation(t) for t in ts]
