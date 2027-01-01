"""The two learners trained with an HRV term, with or without pulse shape: a dilated CNN and the calibrated linear model.

Both map a :class:`~ppg2ecg.shape.PulseTrain` to the timing deviation of every pulse (ms). ``shape=False`` uses the pulse
intervals only. Training and ``.pt`` files need PyTorch; ``.onnx`` files need onnxruntime only.

Loss: Huber(deviation / 20 ms) + ``rmssd_weight`` x |RMSSD(corrected) - RMSSD(ECG)| / 20 ms.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import feature_matrix

SCALE_MS, SEED = 20.0, 42


NEIGHBOURS = ["raw_prev_ms_centered", "raw_next_ms_centered", "raw_prev2_ms_centered", "raw_next2_ms_centered"]


def beat_inputs(t_s: np.ndarray) -> np.ndarray:
    """(beats, 4): previous, next, second previous and second next interval, minus the median, / 50 ms (0 at the ends)."""
    return np.nan_to_num(feature_matrix(t_s, NEIGHBOURS)) / 50.0


def descriptors(t_s: np.ndarray) -> np.ndarray:
    """Six statistics of the recording: median interval (s), log SD, log RMSSD, lag-1 autocorrelation of the intervals and
    of their differences, log(RMSSD / SD)."""
    ibi = np.diff(np.asarray(t_s, float)) * 1000.0
    if len(ibi) < 4:
        return np.zeros(6)
    c, d = ibi - np.median(ibi), np.diff(ibi)
    sd, rm = max(np.std(ibi, ddof=1), 1e-3), max(np.sqrt(np.mean(d**2)), 1e-3)

    def ac1(v):
        return float(np.corrcoef(v[:-1], v[1:])[0, 1]) if len(v) > 3 and np.std(v) > 0 else 0.0

    return np.array([np.median(ibi) / 1000.0, np.log(sd), np.log(rm), ac1(c), ac1(d), np.log(rm / sd)])


def _torch():
    import torch
    return torch, torch.nn


def cnn_input(t_s, shape, scale) -> np.ndarray:
    """(channels, beats): centred intervals / 50 ms, and the six shape measures in units of their training SD."""
    ib = np.diff(t_s) * 1000
    m = np.median(ib)
    x = [(np.r_[m, ib] - m) / 50.0]
    return np.vstack(x + ([(shape / scale).T] if shape is not None else [])).astype(np.float32)


def linear_input(t_s, shape, scale) -> np.ndarray:
    """(beats, 4 or 22): neighbouring intervals, then the shape of the pulse, the one before and the one after."""
    x = beat_inputs(t_s)
    if shape is not None:
        u = shape / scale
        x = np.c_[x, u, np.r_[u[:1] * 0, u[:-1]], np.r_[u[1:], u[:1] * 0]]
    return x.astype(np.float32)


class _Model:
    """Input scaling shared by both networks. ``meta`` holds the shape scale and, for the linear model, the medians and
    limits of the shape statistics."""
    kind = ""

    def __init__(self, shape: bool = True, rmssd_weight: float = 2.0, epochs: int | None = None, seed: int = SEED):
        self.shape, self.rmssd_weight, self.seed = shape, rmssd_weight, seed
        self.epochs = epochs or self.default_epochs
        self.meta, self.net = {}, None

    # Training sets: a list of (PulseTrain, y, runs); y: deviation per pulse in ms (NaN: none), runs: index arrays of
    # consecutive pulses with a deviation.
    def _fit_meta(self, data):
        self.meta["scale"] = (np.concatenate([p.shape for p, _, _ in data]).std(0) + 1e-9).tolist() if self.shape else None

    def _s(self, p, r=slice(None)):
        return p.shape[r] if self.shape else None

    @property
    def scale(self):
        return np.asarray(self.meta["scale"]) if self.shape else None

    @property
    def timing_point(self) -> str:
        """The point of the pulse whose times the model was trained on: "peak" or "slope" (steepest upstroke)."""
        return self.meta.get("timing_point", "peak")

    def predict(self, train) -> np.ndarray:
        """Timing deviation of every pulse of a PulseTrain (ms)."""
        torch, _ = _torch()
        with torch.no_grad():
            o = self.net(*(torch.from_numpy(a) for a in self.inputs(train)))
        return o.numpy().ravel().astype(float) * SCALE_MS

    def save(self, path):
        torch, _ = _torch()
        torch.save({"kind": self.kind, "shape": self.shape, "meta": self.meta, "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path):
        torch, _ = _torch()
        b = torch.load(path, map_location="cpu", weights_only=True)
        obj = KINDS[b["kind"]](shape=b["shape"])
        obj.meta = b["meta"]
        obj.net = obj.build()
        obj.net.load_state_dict(b["state_dict"])
        obj.net.eval()
        return obj

    def export_onnx(self, path):
        import onnx

        torch, _ = _torch()
        names, dyn, args = self.onnx_signature(torch)
        torch.onnx.export(self.net, args, str(path), input_names=names, output_names=["deviation"], dynamic_axes=dyn,
                          opset_version=17, dynamo=False)
        m = onnx.load(str(path))
        onnx.helper.set_model_props(m, {"ppg2ecg": json.dumps({"kind": self.kind, "shape": self.shape, "meta": self.meta})})
        onnx.save(m, str(path))


class ShapeCNN(_Model):
    """Five dilated convolutions (32 channels, kernel 5, dilations 1-16; receptive field 125 beats)."""
    kind, default_epochs = "cnn", 60

    def build(self):
        torch, nn = _torch()

        class Net(nn.Module):
            def __init__(s, n_in, ch=32, k=5, dilations=(1, 2, 4, 8, 16)):
                super().__init__()
                s.convs = nn.ModuleList(nn.Conv1d(n_in if i == 0 else ch, ch, k, padding=(k - 1) // 2 * d, dilation=d)
                                        for i, d in enumerate(dilations))
                s.head = nn.Conv1d(ch, 1, 1)

            def forward(s, x):
                for c in s.convs:
                    x = nn.functional.gelu(c(x))
                return s.head(x).squeeze(1)
        return Net(7 if self.shape else 1)

    def inputs(self, p):
        return (cnn_input(p.continuous_s, self._s(p), self.scale)[None],)

    def onnx_signature(self, torch):
        return ["x"], {"x": {2: "beats"}, "deviation": {1: "beats"}}, (torch.zeros(1, 7 if self.shape else 1, 400),)

    def fit(self, data, lr=3e-3, batch=64, crop=256):
        torch, nn = _torch()
        self._fit_meta(data)
        X, Y = [], []
        for p, y, runs in data:
            for r in runs:
                x, t = cnn_input(p.times_s[r], self._s(p, r), self.scale), (y[r] - np.median(y[r])) / SCALE_MS
                for c in range(0, max(1, x.shape[1] - crop), crop // 2):
                    a, b = x[:, c:c + crop], t[c:c + crop]
                    pad = crop - a.shape[1]
                    X.append(np.pad(a, ((0, 0), (0, pad)), mode="edge"))
                    Y.append(np.pad(b, (0, pad), mode="edge"))
        X, Y = torch.from_numpy(np.array(X, np.float32)), torch.from_numpy(np.array(Y, np.float32))
        torch.manual_seed(self.seed)
        self.net = net = self.build()
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        huber = nn.HuberLoss()

        def rmssd(v):
            return torch.sqrt(torch.mean(torch.diff(v, dim=-1) ** 2, -1) + 1e-6)

        for _ in range(self.epochs):
            order = torch.randperm(len(X))
            for i in range(0, len(X), batch):
                x, y = X[order[i:i + batch]], Y[order[i:i + batch]]
                opt.zero_grad()
                o = net(x)
                ib = x[:, 0, 1:] * 50
                loss = huber(o, y)
                hrv = torch.abs(rmssd(ib - torch.diff(o) * SCALE_MS) - rmssd(ib - torch.diff(y) * SCALE_MS))
                loss = loss + self.rmssd_weight * torch.mean(hrv) / SCALE_MS
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        return self


class ShapeCalibrated(_Model):
    """Linear in the neighbouring intervals (and pulse shapes); a 16-unit network sets the weights per recording."""
    kind, default_epochs = "calibrated", 150

    def build(self):
        torch, nn = _torch()
        nx, nz = (22, 18) if self.shape else (4, 6)

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.base = nn.Parameter(torch.zeros(nx + 1))
                s.hyper = nn.Sequential(nn.Linear(nz, 16), nn.Tanh(), nn.Linear(16, nx + 1))
                nn.init.zeros_(s.hyper[2].weight)
                nn.init.zeros_(s.hyper[2].bias)
                s.register_buffer("z_mean", torch.zeros(nz))
                s.register_buffer("z_std", torch.ones(nz))

            def forward(s, x, z):
                w = s.base + s.hyper((z - s.z_mean) / s.z_std)
                return (x * w[:, None, :-1]).sum(-1) + w[:, None, -1]
        return Net()

    def _z(self, t_s, p):
        z = descriptors(t_s)
        if self.shape:
            d, m = p.descriptors, {k: np.asarray(self.meta[k]) for k in ("z_median", "z_low", "z_high")}
            z = np.r_[z, np.clip(np.where(np.isfinite(d), d, m["z_median"]), m["z_low"], m["z_high"])]
        return z

    def inputs(self, p):
        t = p.continuous_s
        return linear_input(t, self._s(p), self.scale)[None], self._z(t, p).astype(np.float32)[None]

    def onnx_signature(self, torch):
        nx, nz = (22, 18) if self.shape else (4, 6)
        return ["x", "z"], {"x": {1: "beats"}, "deviation": {1: "beats"}}, (torch.zeros(1, 400, nx), torch.zeros(1, nz))

    def fit(self, data, lr=1e-2, batch=32):
        torch, nn = _torch()
        self._fit_meta(data)
        if self.shape:
            Z = np.array([p.descriptors for p, _, _ in data])
            Z[~np.isfinite(Z)] = np.nan
            low, high = np.nanpercentile(Z, [0.5, 99.5], axis=0)
            self.meta.update(z_median=np.nanmedian(Z, 0).tolist(), z_low=low.tolist(), z_high=high.tolist())
        S = [(linear_input(p.times_s[r], self._s(p, r), self.scale), self._z(p.times_s[r], p),
              np.r_[0, np.diff(p.times_s[r]) * 1000], (y[r] - np.median(y[r])) / SCALE_MS) for p, y, runs in data for r in runs]
        Z = np.array([s[1] for s in S])
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = net = self.build()
        net.z_mean.copy_(torch.tensor(Z.mean(0), dtype=torch.float32))
        net.z_std.copy_(torch.tensor(Z.std(0) + 1e-9, dtype=torch.float32))
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        huber = nn.HuberLoss(reduction="none")

        def pad(a):
            o = np.zeros((len(a), max(map(len, a))) + a[0].shape[1:], np.float32)
            for i, v in enumerate(a):
                o[i, :len(v)] = v
            return torch.from_numpy(o)

        for _ in range(self.epochs):
            order = rng.permutation(len(S))
            for b0 in range(0, len(S), batch):
                b = [S[i] for i in order[b0:b0 + batch]]
                x, ib, y = (pad([s[k] for s in b]) for k in (0, 2, 3))
                mask = pad([np.ones(len(s[3])) for s in b])
                o = net(x, torch.tensor(np.array([s[1] for s in b]), dtype=torch.float32))
                loss = (huber(o, y) * mask).sum() / mask.sum()
                m2 = (mask[:, 1:] * mask[:, :-1])[:, 1:]

                def rmssd(v):
                    return torch.sqrt(((torch.diff(v, dim=1) * m2) ** 2).sum(1) / m2.sum(1).clamp(min=1) + 1e-6)

                hrv = torch.abs(rmssd(ib[:, 1:] - torch.diff(o, dim=1) * SCALE_MS) - rmssd(ib[:, 1:] - torch.diff(y, dim=1) * SCALE_MS))
                loss = loss + self.rmssd_weight * torch.mean(hrv) / SCALE_MS
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        return self


KINDS = {"cnn": ShapeCNN, "calibrated": ShapeCalibrated}


class OnnxModel:
    """Any of the four released models through ONNX Runtime (no PyTorch needed)."""

    def __init__(self, path: str | Path, threads: int = 1):
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        info = json.loads(self.session.get_modelmeta().custom_metadata_map["ppg2ecg"])
        self._m = KINDS[info["kind"]](shape=info["shape"])
        self._m.meta = info["meta"]
        self.kind, self.shape = info["kind"], info["shape"]
        self.timing_point = self._m.timing_point
        self.names = [i.name for i in self.session.get_inputs()]

    def predict(self, train) -> np.ndarray:
        return self.session.run(None, dict(zip(self.names, self._m.inputs(train))))[0].ravel().astype(float) * SCALE_MS


def load_model(path: str | Path):
    return OnnxModel(path) if Path(path).suffix == ".onnx" else _Model.load(path)
