#!/usr/bin/env python3
"""Signal-free baselines, agreement statistics and paired tests, from the CSV files in results/ (no data or training needed).

    constant        the median ECG index of the training patients, the same value for every held-out window
    recalibrated    a + b log(index) fitted on the training patients, applied to the median-3 index of the held-out window
Bootstrap intervals resample patients (strict cohort: one window each) or subjects (wearable data), 10,000 times.

    python benchmarks/agreement.py            -> results/{agreement,concordance,constant_baseline,paired_tests}.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

from common import RESULTS, show
from ppg2ecg.dataset import subject_of

INDICES = ("rmssd_ms", "sdnn_ms", "hf_power_ms2")
NB = 10000


def ci(x, stat=np.mean, seed=0):
    x = np.asarray(x, float)
    i = np.random.default_rng(seed).integers(0, len(x), (NB, len(x)))
    return np.percentile(stat(x[i], axis=1), [2.5, 97.5])


def ccc(a, b):
    """Lin's concordance correlation coefficient."""
    return 2 * np.cov(a, b, ddof=0)[0, 1] / (np.var(a) + np.var(b) + (np.mean(a) - np.mean(b)) ** 2)


def holm(p):
    p = pd.Series(p).sort_values()
    return (p * np.arange(len(p), 0, -1)).cummax().clip(upper=1)


def subject(window):
    return subject_of(int(window[4:8]))


def strict():
    """{index: (ECG reference, {method: estimate})} on the strict cohort."""
    s = pd.read_csv(RESULTS / "strict_by_window.csv")
    get = lambda m, p: s[(s.model == m) & (s.post == p)].set_index("window")  # noqa: E731
    d = {"uncorrected": get("uncorrected", "none"), "median3": get("uncorrected", "median3"), "cnn": get("cnn_w2", "clean"),
         "calibrated": get("calibrated_w2", "clean")}
    w = d["calibrated"].index
    fold = d["calibrated"].fold
    out = {}
    for x in INDICES:
        ref = d["calibrated"][f"ecg_{x}"]
        est = {k: (v[f"ecg_{x}"] + v[f"err_{x}"]).loc[w] for k, v in d.items()}
        est["constant"], est["recalibrated"] = pd.Series(np.nan, w), pd.Series(np.nan, w)
        for k in range(5):
            tr = fold != k
            est["constant"][~tr] = ref[tr].median()
            b = np.polyfit(np.log(est["median3"][tr]), np.log(ref[tr]), 1)
            est["recalibrated"][~tr] = np.exp(np.polyval(b, np.log(est["median3"][~tr])))
        out[x] = ref, est
    return out


def agreement(d) -> pd.DataFrame:
    rows = []
    for x, (ref, est) in d.items():
        best = (est["calibrated"] - ref).abs()
        for k in ("constant", "recalibrated", "uncorrected", "median3", "cnn", "calibrated"):
            e = est[k] - ref
            a, flat, lo = e.abs(), k == "constant", ci(e.abs())
            rows.append({"index": x, "method": k, "mae": a.mean(), "mae_lo": lo[0], "mae_hi": lo[1], "median": a.median(),
                         "relative_pct": 100 * (a / ref).median(), "bias": e.mean(), "loa_lo": e.mean() - 1.96 * e.std(),
                         "loa_hi": e.mean() + 1.96 * e.std(), "r": np.nan if flat else pearsonr(ref, est[k])[0],
                         "rho": np.nan if flat else spearmanr(ref, est[k])[0], "ccc": np.nan if flat else ccc(ref, est[k]),
                         "p_vs_calibrated": np.nan if k == "calibrated" else wilcoxon(a, best).pvalue})
    return pd.DataFrame(rows)


def learner_tests(d) -> pd.Series:
    """Every row of Table II against the calibrated model (interval cleaning), Holm-adjusted."""
    s = pd.read_csv(RESULTS / "strict_summary.csv")
    s = s[(s.post == "clean") & s.model.isin(["ridge", "knn", "hgb", "gradient_boosting", "extra_trees", "random_forest_21",
                                                  "random_forest_5", "cnn_w2"])].set_index("model").p_vs_calibrated
    ref, est = d["rmssd_ms"]
    best = (est["calibrated"] - ref).abs()
    b = pd.read_csv(RESULTS / "baselines_by_window.csv").pivot(index="case", columns="stage", values="err_rmssd_ms").loc[ref.index].abs()
    p = {**s.to_dict(), **{k: wilcoxon(b[k], best).pvalue for k in ("direct_rf", "kubios")},
         **{k: wilcoxon((est[k] - ref).abs(), best).pvalue for k in ("constant", "recalibrated", "uncorrected", "median3")}}
    return holm(p)


def table_ccc(d) -> pd.Series:
    """RMSSD concordance with the ECG for every row of Table II (interval cleaning unless named otherwise)."""
    ref, est = d["rmssd_ms"]
    s = pd.read_csv(RESULTS / "strict_by_window.csv")
    s = s[s.post == "clean"].assign(x=s.ecg_rmssd_ms + s.err_rmssd_ms).pivot(index="window", columns="model", values="x").loc[ref.index]
    b = pd.read_csv(RESULTS / "baselines_by_window.csv").pivot(index="case", columns="stage", values="err_rmssd_ms").loc[ref.index]
    c = {**{k: ccc(ref, s[k]) for k in s}, **{k: ccc(ref, ref + b[k]) for k in ("kubios", "direct_rf")}}
    c.update(cleaned=c["uncorrected"], **{k: ccc(ref, est[k]) for k in ("uncorrected", "median3", "recalibrated")}, constant=0.0)
    return pd.Series(c, name="ccc_rmssd").rename_axis("model")


def constants():
    """Absolute RMSSD error of a constant on the end-to-end cohorts, one row per window or recording."""
    v = pd.read_csv(RESULTS / "less_strict_by_window.csv")
    v = v[(v.stage == "calibrated") & v.err_rmssd_ms.notna()]
    med = {k: v.ecg_rmssd_ms[v.fold != k].median() for k in range(5)}
    a = pd.DataFrame({"cohort": "less strict", "record": v.window, "group": v.rhythm,
                      "abs": (v.ecg_rmssd_ms - v.fold.map(med)).abs()})
    p = pd.read_csv(RESULTS / "ptt_by_record.csv")
    p = p[(p.stage == "in-domain|calibrated") & p.err_rmssd_ms.notna()]
    s = p.record.str.split("_").str[0]
    e = [abs(p.ecg_rmssd_ms[(s != si) & (p.activity == ai)].median() - x) for si, ai, x in zip(s, p.activity, p.ecg_rmssd_ms)]
    return pd.concat([a, pd.DataFrame({"cohort": "wearable", "record": p.record, "group": p.activity, "abs": e})], ignore_index=True)


def tests(const):
    rows = []

    def add(cohort, group, a, b, x, y, center):
        m = np.isfinite(x) & np.isfinite(y)
        x, y = np.asarray(x[m], float), np.asarray(y[m], float)
        lo, hi = ci(x - y, center)
        rows.append({"cohort": cohort, "group": group, "a": a, "b": b, "n": len(x), "error_a": center(x), "error_b": center(y),
                     "a_better": int((x < y).sum()), "diff_lo": lo, "diff_hi": hi, "p": wilcoxon(x, y).pvalue})

    c = const.set_index("record")["abs"]
    v = pd.read_csv(RESULTS / "less_strict_by_window.csv")
    rh = v.drop_duplicates("window").set_index("window").rhythm
    v = v.assign(e=v.err_rmssd_ms.abs()).pivot(index="window", columns="stage", values="e").join(c.rename("constant"))
    for g in ("sinus", "ectopy", "irregular"):
        for b in ("median3_only", "constant"):
            add("less strict", g, "calibrated", b, v.calibrated[rh == g], v[b][rh == g], np.median)
    p = pd.read_csv(RESULTS / "ptt_by_record.csv")
    p = p.assign(e=p.err_rmssd_ms.abs()).pivot(index="record", columns="stage", values="e").join(c.rename("constant"))
    act = p.index.str.split("_").str[1]
    for g in ("sit", "walk", "run"):
        for b in ("clean_only", "median3_only", "vitaldb|calibrated", "constant"):
            add("wearable", g, "in-domain|calibrated", b, p["in-domain|calibrated"][act == g], p[b][act == g], np.median)
    d = pd.read_csv(RESULTS / "dalia_by_window.csv")
    d = d[(d.minutes == 5) & (d.coverage >= 0.10)]
    n = d[(d.stage == "clean_only") & d.err_rmssd_ms.notna()].groupby("subject").size()
    d = d.assign(e=d.err_rmssd_ms.abs()).groupby(["subject", "stage"]).e.mean().unstack()
    for b in ("clean_only", "median3_only", "vitaldb|calibrated", "in-domain|cnn"):
        add("DaLiA", "all", "in-domain|calibrated", b, d["in-domain|calibrated"], d[b], np.mean)
    k = d.drop(index=n.idxmin())
    add("DaLiA", f"without {n.idxmin()} ({n.min()} windows)", "in-domain|calibrated", "median3_only", k["in-domain|calibrated"], k.median3_only, np.mean)
    return pd.DataFrame(rows)


def shared():
    """Less strict cohort: patients who also appear in the strict cohort against the others."""
    s = {subject(w) for w in pd.read_csv(RESULTS / "strict_by_window.csv").window.unique()}
    v = pd.read_csv(RESULTS / "less_strict_by_window.csv")
    v = v[v.err_rmssd_ms.notna() & v.stage.isin(["clean_only", "median3_only", "cnn", "calibrated"])]
    v = v.assign(e=v.err_rmssd_ms.abs(), patients=np.where(v.window.map(subject).isin(s), "shared", "new"))
    g = v.groupby(["patients", "rhythm", "stage"]).e.agg(["size", "median"]).unstack()
    return g


def main():
    d = strict()
    a, c = agreement(d), constants()
    table_ccc(d).to_csv(RESULTS / "concordance.csv", float_format="%.4g")
    a.to_csv(RESULTS / "agreement.csv", index=False, float_format="%.5g")
    c.to_csv(RESULTS / "constant_baseline.csv", index=False, float_format="%.5g")
    t = tests(c)
    t.to_csv(RESULTS / "paired_tests.csv", index=False, float_format="%.5g")
    show(a.set_index(["index", "method"]), 3)
    print("\nTable II, Holm-adjusted p against the calibrated model")
    print(learner_tests(d).map("{:.2g}".format).to_string())
    print("\nConstant, median |error|\n", c.groupby(["cohort", "group"])["abs"].agg(["size", "median"]))
    show(t, 4)
    show(shared(), 2)


if __name__ == "__main__":
    main()
