#!/usr/bin/env python3
"""Every learner on every cohort, from beat times only (data/beats.npz from prepare_beats.py; run by systematic_run.py).

A learner has fit(cases) and predict(list of beat-time arrays); ``cases`` is a list of (PPG times in s, deviation in ms).
Scores are RMSSD and SDNN against the ECG with the same definitions and references as less_strict.py, wearable_ptt.py,
wearable_dalia.py and learners.py.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ppg2ecg.dataset import subject_of
from ppg2ecg.detection import match_ppg_to_ecg
from ppg2ecg.features import ALL_FEATURES, FEATURES, _columns
from ppg2ecg.ibi import clean_ibi_nan, postprocess_ibi
from ppg2ecg.pipeline import split_runs, window_ids

SEED, W = 42, 120
POSTS = ("clean", "median3")


# ------------------------------------------------------------------------------------------------ data
class Beats:
    def __init__(self, path):
        z = np.load(path)
        self.d = {}
        for k in z.files:
            c, r, f = k.split("|")
            self.d.setdefault(c, {}).setdefault(r, {})[f] = z[k]

    def names(self, c):
        return list(self.d[c])


def deviation(tp, te):
    d = (tp - te) * 1000.0
    return d - np.median(d)


def run_cases(tp, te, min_run=30):
    """Training cases of a recording with gaps (common.runs_table)."""
    out, run_id = [], split_runs(tp, min_run)
    for r in np.unique(run_id[run_id >= 0]):
        idx = np.flatnonzero(run_id == r)
        ok = clean_ibi_nan(np.diff(te[idx]) * 1000.0)[1]
        b = np.r_[0, np.flatnonzero(~ok) + 1, len(idx)]
        out += [(tp[idx[lo:hi]], deviation(tp[idx[lo:hi]], te[idx[lo:hi]])) for lo, hi in zip(b[:-1], b[1:]) if hi - lo >= min_run]
    return out


def nn_edit(ibi, tol=0.20, tol_lo=0.10, nsig=4.0, k=11, k_scale=91):
    x = np.asarray(ibi, float).copy()
    ok = np.isfinite(x) & (x >= 300) & (x <= 2000)
    med = pd.Series(np.where(ok, x, np.nan)).rolling(k, center=True, min_periods=3).median().to_numpy()
    dev = np.abs(x - med)
    s = 1.4826 * pd.Series(np.where(ok, dev, np.nan)).rolling(k_scale, center=True, min_periods=11).median().to_numpy()
    with np.errstate(invalid="ignore"):
        bad = ~ok | (dev > tol * med) | ((dev > tol_lo * med) & (dev > nsig * s))
    x[bad] = np.nan
    return x


def rmssd_sdnn(x, min_d=2):
    x = np.asarray(x, float)
    d = np.diff(x)
    d, v = d[np.isfinite(d)], x[np.isfinite(x)]
    if len(d) < min_d or len(v) < 3:
        return np.nan, np.nan
    return float(np.sqrt(np.mean(d**2))), float(np.std(v, ddof=1))


# ------------------------------------------------------------------------------------------------ learners
def features(t, cols):
    c = _columns(np.asarray(t, float))
    return np.column_stack([c[k] for k in cols])


class Feature:
    def __init__(self, est, cols=ALL_FEATURES, build=None):
        self.est, self.build = est, build or (lambda t: features(t, cols))

    def fit(self, cases):
        self.dtype = float if isinstance(self.est[-1], RidgeCV) else np.float32
        X = np.vstack([self.build(t) for t, _ in cases]).astype(self.dtype)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.est.fit(X, np.concatenate([y for _, y in cases]))
        return self

    def predict(self, ts):
        if not ts:
            return []
        y = self.est.predict(np.vstack([self.build(t) for t in ts]).astype(self.dtype))      # same precision as fit: k-NN is 4x faster
        return np.split(y, np.cumsum([len(t) for t in ts])[:-1])


def _pipe(m, scaled=False):
    return Pipeline([("imputer", SimpleImputer(strategy="median"))] + ([("scaler", StandardScaler())] if scaled else []) + [("model", m)])


def estimator(name, seed=SEED, jobs=-1):
    return {"ridge": lambda: _pipe(RidgeCV(alphas=np.logspace(-3, 5, 40)), True),
            "knn": lambda: _pipe(KNeighborsRegressor(n_neighbors=25, weights="distance", n_jobs=jobs), True),
            "hgb": lambda: _pipe(HistGradientBoostingRegressor(max_iter=260, max_leaf_nodes=21, learning_rate=0.04, l2_regularization=0.05,
                                                               random_state=seed)),
            "gradient_boosting": lambda: _pipe(GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                                                         random_state=seed)),
            "extra_trees": lambda: _pipe(ExtraTreesRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5, n_jobs=jobs, random_state=seed)),
            "random_forest": lambda: _pipe(RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.5, n_jobs=jobs,
                                                                 random_state=seed))}[name]()


FEATURE_LEARNERS = ("ridge", "knn", "hgb", "gradient_boosting", "extra_trees", "random_forest")


def feature_learner(name, seed=SEED, jobs=-1):
    return Feature(estimator(name, seed, jobs), FEATURES if name == "random_forest" else ALL_FEATURES)


def running_center(ibi, L):
    med = pd.Series(pd.Series(ibi).rolling(W, min_periods=1).median().to_numpy()).bfill().to_numpy()
    return med[np.minimum(np.arange(len(ibi)) + L, len(ibi) - 1)]


def shifted(x, k):
    out = np.full(len(x), np.nan)
    if k >= 0:
        out[: len(x) - k] = x[k:]
    else:
        out[-k:] = x[: len(x) + k]
    return out


def causal_features(t, L):
    """prev..prev4 and the L next intervals, centred on the running median (as causal.py)."""
    t = np.asarray(t, float)
    ibi = np.r_[np.nan, np.diff(t) * 1000.0]
    c = ibi - running_center(ibi, L)
    return np.column_stack([shifted(c, -j) for j in range(4)] + [shifted(c, j) for j in range(1, L + 1)])


def causal_learner(name, L, seed=SEED, jobs=-1):
    return Feature(estimator(name, seed, jobs), build=lambda t: causal_features(t, L))


class Zero:
    def fit(self, cases):
        return self

    def predict(self, ts):
        return [np.zeros(len(t)) for t in ts]


# ------------------------------------------------------------------------------------------------ correction and scoring
def pieces(t, valid=None):
    """Runs of a recording cut into ~300-s windows: [(run indices, [window masks])], as pipeline.correct_beat_times."""
    run_id, out = split_runs(t, 30, valid=valid), []
    for r in np.unique(run_id[run_id >= 0]):
        idx = np.flatnonzero(run_id == r)
        w = window_ids(t[idx])
        out.append((idx, [idx[w == k] for k in np.unique(w) if (w == k).sum() >= 3]))
    return out


def correct_many(model, items):
    """items: [(times, valid or None)] -> per item {post: intervals between consecutive beats, NaN outside runs}."""
    P = [pieces(t, v) for t, v in items]
    ts = [t[w] for (t, _), p in zip(items, P) for _, ws in p for w in ws]
    dev = iter(model.predict(ts))
    out = []
    for (t, _), p in zip(items, P):
        res = {k: np.full(max(len(t) - 1, 0), np.nan) for k in POSTS}
        for idx, ws in p:
            c = t[idx].copy()
            off = np.zeros(len(t))
            for w in ws:
                off[w] = next(dev)
            c = c - off[idx] / 1000.0
            ibi = np.diff(c) * 1000.0
            for k in POSTS:
                res[k][idx[:-1]] = postprocess_ibi(ibi, k) if len(ibi) >= 3 else ibi
        out.append(res)
    return out


class Cohorts:
    def __init__(self, path):
        self.b = b = Beats(path)
        # strict
        self.strict = b.names("strict")
        self.strict_subject = np.array([subject_of(int(n[4:8])) for n in self.strict])
        self.strict_case = [(b.d["strict"][n]["P"] / 500.0, b.d["strict"][n]["R"] / 500.0) for n in self.strict]
        self.strict_fold = self._folds(self.strict_subject, [len(p) for p, _ in self.strict_case])
        # less strict
        self.less = b.names("less")
        self.less_subject = np.array([subject_of(int(n[4:8])) for n in self.less])
        self.less_fold = self._folds(self.less_subject)
        self.less_train = [run_cases(b.d["less"][n]["P"] / 500.0, b.d["less"][n]["R"] / 500.0) for n in self.less]
        self.less_test = {}
        for n in self.less:
            d = b.d["less"][n]
            R, P = d["dR"].astype(int), d["dP"].astype(int)
            if len(R) < 60 or len(P) < 60:
                continue
            nn = nn_edit(np.diff(R) / 500.0 * 1000)
            odd = ~(np.nan_to_num(d["C"], nan=0.0) >= 0.85)
            nn[odd[1:] | odd[:-1]] = np.nan
            pct = 100 * np.mean(~np.isfinite(nn))
            self.less_test[n] = (P / 500.0, rmssd_sdnn(nn), "sinus" if pct <= 5 else "ectopy" if pct <= 20 else "irregular")
        # wearable (finger clip)
        self.ptt = b.names("ptt")
        self.ptt_subject = np.array([r.split("_")[0] for r in self.ptt])
        self.ptt_train = [run_cases(b.d["ptt"][n]["pairs"][:, 1] / 500.0, b.d["ptt"][n]["pairs"][:, 0] / 500.0) for n in self.ptt]
        self.ptt_test = [(b.d["ptt"][n]["dP"] / 500.0, rmssd_sdnn(clean_ibi_nan(np.diff(b.d["ptt"][n]["R"] / 500.0) * 1000)[0])) for n in self.ptt]
        subj = sorted(set(self.ptt_subject), key=lambda s: int(s[1:]))
        self.ptt_fold5 = np.array([subj.index(s) % 5 for s in self.ptt_subject])
        # wrist
        self.dalia = [f"S{i}" for i in range(1, 16)]
        self.dalia_fold = np.repeat(np.arange(5), 3)
        self.dalia_train = [run_cases(b.d["dalia"][n]["pairs"][:, 1] / 512.0, b.d["dalia"][n]["pairs"][:, 0] / 512.0) for n in self.dalia]

    def use_folds(self, folds="cohorts/folds.csv"):
        """The folds of the paper. GroupKFold assigns groups differently in different scikit-learn versions, so never recompute
        folds where saved models are reused."""
        f = pd.read_csv(folds).set_index(["cohort", "window"]).fold
        self.strict_fold, self.less_fold = f["strict"].reindex(self.strict).to_numpy(int), f["less_strict"].reindex(self.less).to_numpy(int)
        return self

    @staticmethod
    def _folds(groups, sizes=None):
        """sizes: beats per window, so that folds equal evaluation.case_folds (grouped over beats)."""
        rows = np.repeat(np.arange(len(groups)), sizes if sizes is not None else 1)
        f = np.zeros(len(groups), int)
        for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(rows)), groups=np.asarray(groups)[rows])):
            f[np.unique(rows[te])] = k
        return f

    def strict_train(self, idx, skew=False):
        out = []
        for i in idx:
            p, e = self.strict_case[i]
            if skew:
                d = self.b.d["strict"][self.strict[i]]
                pr = match_ppg_to_ecg(d["R"].astype(int), d["Pskew"].astype(int), 500.0)
                if len(pr) < 0.8 * len(d["R"]):
                    continue
                out += run_cases(pr[:, 1] / 500.0, pr[:, 0] / 500.0)
            else:
                out.append((p, deviation(p, e)))
        return out

    def score_strict(self, model, idx, post_none=False):
        rows, ts = [], [self.strict_case[i][0] for i in idx]
        for i, t, y in zip(idx, ts, model.predict(ts)):
            e = self.strict_case[i][1]
            ibi = np.diff(t - y / 1000.0) * 1000.0
            r = (t - y / 1000.0 - e) * 1000.0
            rmse = float(np.sqrt(np.mean((r - np.median(r)) ** 2)))
            ref = rmssd_sdnn(np.diff(e) * 1000.0)
            for post in (("none",) if post_none else POSTS):
                got = rmssd_sdnn(postprocess_ibi(ibi, post))
                rows.append({"record": self.strict[i], "group": "clean", "post": post, "ref_rmssd": ref[0], "ref_sdnn": ref[1],
                             "err_rmssd": got[0] - ref[0], "err_sdnn": got[1] - ref[1], "beat_rmse": rmse})
        return rows

    def score_strict_skew(self, model, idx):
        items = [(self.b.d["strict"][self.strict[i]]["Pskew"] / 500.0, None) for i in idx]
        rows = []
        for i, res in zip(idx, correct_many(model, items)):
            ref = rmssd_sdnn(np.diff(self.strict_case[i][1]) * 1000.0)
            rows += self._rows(self.strict[i], "clean, PPG-only polarity", ref, res)
        return rows

    @staticmethod
    def _rows(name, group, ref, res):
        out = []
        for post, x in res.items():
            got = rmssd_sdnn(x)
            out.append({"record": name, "group": group, "post": post, "ref_rmssd": ref[0], "ref_sdnn": ref[1],
                        "err_rmssd": got[0] - ref[0], "err_sdnn": got[1] - ref[1]})
        return out

    def score_less(self, model, names):
        names = [n for n in names if n in self.less_test]
        res = correct_many(model, [(self.less_test[n][0], None) for n in names])
        return [r for n, x in zip(names, res) for r in self._rows(n, self.less_test[n][2], self.less_test[n][1], x)]

    def score_ptt(self, model, idx):
        res = correct_many(model, [(self.ptt_test[i][0], None) for i in idx])
        return [r for i, x in zip(idx, res) for r in self._rows(self.ptt[i], self.ptt[i].split("_")[1], self.ptt_test[i][1], x)]

    def dalia_windows(self, s, sec=300):
        z = self.b.d["dalia"][s]
        R, P = z["R"] / 512.0, z["P"] / 512.0
        ecg_of = dict(zip(z["pairs"][:, 1].tolist(), z["pairs"][:, 0].tolist()))
        for t0 in np.arange(0, R[-1] - sec + 1e-9, sec):
            sel = (P >= t0) & (P < t0 + sec)
            ecg = nn_edit(np.diff(np.array([ecg_of.get(int(x), np.nan) for x in z["P"][sel]], float) / 512.0) * 1000)
            yield t0, P[sel], z["valid"][sel], ecg

    def score_dalia(self, model, subjects):
        if not hasattr(self, "_dw"):
            self._dw = {s: list(self.dalia_windows(s)) for s in self.dalia}
            self._base = {s: [r["clean"] for r in correct_many(Zero(), [(p, v) for _, p, v, _ in w])] for s, w in self._dw.items()}
        rows = []
        for s in subjects:
            w = self._dw[s]
            for (t0, p, v, ecg), base, res in zip(w, self._base[s], correct_many(model, [(p, v) for _, p, v, _ in w])):
                if np.nansum(base) / 1000 / 300 < 0.10:
                    continue
                keep = np.isfinite(base) & np.isfinite(ecg)
                for post, x in res.items():
                    k = keep & np.isfinite(x)
                    ref, got = rmssd_sdnn(np.where(k, ecg, np.nan), 10), rmssd_sdnn(np.where(k, x, np.nan), 10)
                    rows.append({"record": f"{s}_{int(t0)}", "group": "wrist", "post": post, "ref_rmssd": ref[0], "ref_sdnn": ref[1],
                                 "err_rmssd": got[0] - ref[0], "err_sdnn": got[1] - ref[1]})
        return rows


def flat(parts, idx):
    return [c for i in idx for c in parts[i]]


# ------------------------------------------------------------------------------------------------ experiments
def experiment(C, name, make, out, tasks, tag="", log=print):
    """make(kind) -> new learner; kind names the training set (for cached networks). Appends rows to ``out``/<task>_<name>.csv."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def save(task, rows, **info):
        d = pd.DataFrame(rows).assign(learner=name, **info)
        d.to_csv(out / f"{task}_{name}{tag}.csv", index=False, float_format="%.6g")

    def todo(task):
        return task in tasks and not (out / f"{task}_{name}{tag}.csv").exists()

    A, t0 = np.arange(len(C.strict)), time.time()
    if todo("strict"):
        rows = []
        for k in range(5):
            m = make(f"strict_f{k}").fit(C.strict_train(A[C.strict_fold != k]))
            rows += C.score_strict(m, A[C.strict_fold == k])
        save("strict", rows)
        log(f"{name}{tag} strict {time.time() - t0:.0f} s")
    if todo("skew"):
        rows = []
        for k in range(5):
            m = make(f"skew_f{k}").fit(C.strict_train(A[C.strict_fold != k], skew=True))
            rows += C.score_strict_skew(m, A[C.strict_fold == k])
        save("skew", rows)
        log(f"{name}{tag} skew {time.time() - t0:.0f} s")
    L = np.arange(len(C.less))
    if todo("less"):
        rows = []
        for k in range(5):
            m = make(f"less_f{k}").fit(flat(C.less_train, L[C.less_fold != k]))
            rows += C.score_less(m, [C.less[i] for i in L[C.less_fold == k]])
        save("less", rows)
        log(f"{name}{tag} less strict {time.time() - t0:.0f} s")
    Q, S = np.arange(len(C.ptt)), np.array(C.dalia)
    if todo("transfer"):
        m = make("less_all").fit(flat(C.less_train, L))
        save("transfer", [{**r, "regime": "vitaldb"} for r in C.score_ptt(m, Q) + C.score_dalia(m, S)])
        log(f"{name}{tag} transfer {time.time() - t0:.0f} s")
    if todo("indomain"):
        rows = []
        for s in sorted(set(C.ptt_subject)):
            m = make(f"ptt_{s}").fit(flat(C.ptt_train, Q[C.ptt_subject != s]))
            rows += C.score_ptt(m, Q[C.ptt_subject == s])
        for k in range(5):
            m = make(f"dalia_f{k}").fit(flat(C.dalia_train, np.flatnonzero(C.dalia_fold != k)))
            rows += C.score_dalia(m, S[C.dalia_fold == k])
        save("indomain", [{**r, "regime": "in-domain"} for r in rows])
        log(f"{name}{tag} in-domain {time.time() - t0:.0f} s")
    if todo("mixed"):
        rows, V = [], flat(C.less_train, L)
        for k in range(5):
            m = make(f"pttmix_f{k}").fit(V + flat(C.ptt_train, Q[C.ptt_fold5 != k]))
            rows += C.score_ptt(m, Q[C.ptt_fold5 == k])
            m = make(f"daliamix_f{k}").fit(V + flat(C.dalia_train, np.flatnonzero(C.dalia_fold != k)))
            rows += C.score_dalia(m, S[C.dalia_fold == k])
            log(f"{name}{tag} mixed fold {k} {time.time() - t0:.0f} s")
        save("mixed", [{**r, "regime": "mixed"} for r in rows])


def causal(C, name, make, out, tag="", log=print):
    """make(L) -> causal learner for L future beats; strict folds, no post-processing."""
    f, t0, A, rows = Path(out) / f"causal_{name}{tag}.csv", time.time(), np.arange(len(C.strict)), []
    if f.exists():
        return
    for L in (0, 1, 2):
        for k in range(5):
            m = make(L).fit(C.strict_train(A[C.strict_fold != k]))
            rows += [{**r, "lookahead": L} for r in C.score_strict(m, A[C.strict_fold == k], post_none=True)]
        log(f"{name}{tag} causal L={L} {time.time() - t0:.0f} s")
    pd.DataFrame(rows).assign(learner=name).to_csv(f, index=False, float_format="%.6g")
