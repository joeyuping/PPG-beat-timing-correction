#!/usr/bin/env python3
"""Tables and tests from results/systematic/*.csv (written by systematic.py): every learner on every cohort.

A window counts for a comparison only if every compared method has a score there. Error summaries as in the paper: mean absolute
error on the clean cohort and, for the wrist, mean over subjects of the subject mean; median elsewhere. Tests are Wilcoxon
signed-rank on windows or recordings (wrist: subjects), Holm-adjusted within each use case over the learners compared with the best.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

LEARNERS = ["ridge", "knn", "hgb", "gradient_boosting", "extra_trees", "random_forest", "cnn", "calibrated"]
CASES = [("strict", None, "clean", "mean"), ("skew", None, "clean, PPG-only polarity", "mean"), ("less", None, "sinus", "median"),
         ("less", None, "ectopy", "median"), ("less", None, "irregular", "median"),
         *[(t, r, g, "subject" if g == "wrist" else "median") for g in ("sit", "walk", "run", "wrist")
           for t, r in (("transfer", "vitaldb"), ("indomain", "in-domain"), ("mixed", "mixed"))]]


def load(root, task, learner, tag=""):
    f = Path(root) / f"{task}_{learner}{tag}.csv"
    return pd.read_csv(f) if f.exists() else None


def matrix(root, task, group, tag="", learners=LEARNERS, value="err_rmssd"):
    """windows x (learner, post) of signed errors."""
    parts = {}
    for n in learners:
        d = load(root, task, n, tag)
        if d is None:
            continue
        d = d[d.group == group]
        for p, g in d.groupby("post"):
            parts[(n, p)] = g.set_index("record")[value]
    return pd.DataFrame(parts)


def reference(root, task, group):
    d = load(root, task, "ridge")
    return d[(d.group == group) & (d.post == "clean")].set_index("record").ref_rmssd


def units(m, how):
    m = m.dropna()
    return m.groupby(m.index.str.split("_").str[0]).mean() if how == "subject" else m


def center(m, how):
    return m.median() if how == "median" else m.mean()


def holm(p):
    p = pd.Series(p, dtype=float).sort_values()
    return (p * np.arange(len(p), 0, -1)).cummax().clip(upper=1)


def compare(m, how):
    """Best column against every other: centre, Holm p."""
    c = center(m, how).sort_values()
    best = c.index[0]
    p = {k: (wilcoxon(m[best], m[k]).pvalue if (m[best] != m[k]).any() else 1.0) for k in c.index[1:]}
    return best, c, holm(p)


NAMES = {"ridge": "Ridge", "knn": "$k$-NN", "hgb": "HGB", "gradient_boosting": "Gradient boosting", "extra_trees": "Extra trees",
         "random_forest": "Random forest", "cnn": "CNN", "calibrated": "Calibrated linear", "constant": "Constant",
         "median-3 alone": "Median-3 alone", "uncorrected": "Uncorrected"}
SHORT = {**NAMES, "gradient_boosting": "GB", "extra_trees": "ET", "random_forest": "RF", "calibrated": "CL"}


def baselines(root, group):
    """Stored errors of cleaning alone, median-3 alone and a constant for one group of windows."""
    res = Path(root).parent
    if group == "clean":
        s = pd.read_csv(res / "strict_by_window.csv")
        m = s[s.model == "uncorrected"].pivot(index="window", columns="post", values="err_rmssd_ms").abs()
        r = s.drop_duplicates("window").set_index("window")
        med = {k: r.ecg_rmssd_ms[r.fold != k].median() for k in r.fold.unique()}
        return pd.DataFrame({("uncorrected", "clean"): m["clean"], ("uncorrected", "none"): m["none"], ("median-3 alone", ""): m["median3"],
                             ("constant", ""): (r.ecg_rmssd_ms - r.fold.map(med)).abs()})
    if group == "wrist":
        d = pd.read_csv(res / "dalia_by_window.csv")
        d = d[(d.minutes == 5) & (d.coverage >= 0.10)]
        d = d.assign(record=d.subject + "_" + d.t0.astype(int).astype(str))
    elif group in ("sit", "walk", "run"):
        d = pd.read_csv(res / "ptt_by_record.csv")
    else:
        d = pd.read_csv(res / "less_strict_by_window.csv").rename(columns={"window": "record"})
    m = d[d.stage.isin(["clean_only", "median3_only"])].pivot(index="record", columns="stage", values="err_rmssd_ms").abs()
    out = {("uncorrected", "clean"): m.clean_only, ("median-3 alone", ""): m.median3_only}
    if group != "wrist":
        out[("constant", "")] = pd.read_csv(res / "constant_baseline.csv").set_index("record")["abs"].reindex(m.index)
    return pd.DataFrame(out)


def candidates(root, task, group, how):
    if task == "strict":        # the results of Table II, so that both tables give the same values
        s = pd.read_csv(Path(root).parent / "strict_by_window.csv")
        s["model"] = s.model.replace({"random_forest_5": "random_forest", "cnn_w2": "cnn", "calibrated_w2": "calibrated"})
        e = s[s.model.isin(LEARNERS)].pivot(index="window", columns=["model", "post"], values="err_rmssd_ms").abs()
    else:
        e = matrix(root, task, group).abs()
    b = baselines(root, group).reindex(e.index)
    return units(pd.concat([e, b[[c for c in b if c != ("uncorrected", "none")]]], axis=1), how)


def lookahead(root, beats):
    m = pd.DataFrame({(n, "clean"): load(root, "causal", n).query("lookahead == @beats").set_index("record").err_rmssd.abs() for n in LEARNERS})
    b = baselines(root, "clean")
    return pd.concat([m, b[[("constant", "")]].reindex(m.index)], axis=1), b[("uncorrected", "none")].mean()


def use_cases(root):
    """Best candidate (learner x post-processing, or baseline) per use case, with the best different method and its Holm p."""
    spec = [("Clean PPG, anesthesia", "strict", "clean", "mean"), ("Sinus rhythm, anesthesia", "less", "sinus", "median"),
            ("Ectopic beats", "less", "ectopy", "median"), ("Irregular rhythm", "less", "irregular", "median")]
    for g, lab in (("sit", "Seated rest"), ("walk", "Walking"), ("run", "Running"), ("wrist", "Wrist, daily life")):
        spec += [(lab, "transfer", g, "subject" if g == "wrist" else "median"), ("own", "indomain", g, "subject" if g == "wrist" else "median")]
    rows = []

    def add(lab, m, how, unc):
        best, c, p = compare(m, how)
        nxt = next(k for k in c.index[1:] if k[0] != best[0])
        rows.append({"use_case": lab, "n": len(m), "uncorrected": unc, "best": best, "error": c.iloc[0], "next": nxt, "next_error": c[nxt], "p_holm": p[nxt],
                     "tied": int((p >= 0.05).sum()), "of": len(p)})

    for lab, task, g, how in spec:
        m = candidates(root, task, g, how)
        add(lab, m, how, center(m, how)[("uncorrected", "clean")])
    for beats, lab in ((0, "No look-ahead"), (2, "Two-beat look-ahead")):
        m, unc = lookahead(root, beats)
        add(lab, m, "mean", unc)
    return pd.DataFrame(rows)


def label(k):
    return SHORT[k[0]] + (" + m3" if k[1] == "median3" else "")


def latex(root, tab):
    s = main(root)
    e = {(r.use_case, r.training, r.post, r.learner): r.error for r in s.itertuples()}
    cols = [(g, "same cohort", p, 2) for g in ("sinus", "ectopy", "irregular") for p in ("clean", "median3")] + \
           [(g, t, "clean", 1) for g in ("sit", "walk", "run", "wrist") for t in ("vitaldb", "in-domain", "mixed")]
    low = {c: min(round(e[(*c[:3], n)], c[3]) for n in LEARNERS) for c in cols}
    n = s[s.post == "clean"].groupby("use_case").n.first()
    base = {g: center(candidates(root, k, g, h), h) for k, g, h in (("less", "sinus", "median"), ("less", "ectopy", "median"), ("less", "irregular", "median"),
                                                                      ("transfer", "sit", "median"), ("transfer", "walk", "median"),
                                                                      ("transfer", "run", "median"), ("transfer", "wrist", "subject"))}
    out = [r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}l*{6}{c}*{12}{c}@{}}", r"\toprule",
           r" & \multicolumn{6}{c}{Less strict VitalDB, by rhythm} & \multicolumn{9}{c}{Wearable (PTT), by activity} & \multicolumn{3}{c}{PPG-DaLiA} \\",
           r"\cmidrule(lr){2-7}\cmidrule(lr){8-16}\cmidrule(l){17-19}",
           " & " + " & ".join([rf"\multicolumn{{2}}{{c}}{{{l} ({n[g]})}}" for g, l in (("sinus", "Sinus"), ("ectopy", "Ectopy"), ("irregular", "Irreg."))]
                              + [rf"\multicolumn{{3}}{{c}}{{{l} ({n[g]})}}" for g, l in (("sit", "Sit"), ("walk", "Walk"), ("run", "Run"), ("wrist", "Wrist"))]) + r" \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}\cmidrule(lr){14-16}\cmidrule(l){17-19}",
           " & " + " & ".join(["clean & m3"] * 3 + ["V & D & V+D"] * 4) + r" \\", r"\midrule"]
    f = lambda x, d: "---" if x is None or not np.isfinite(x) else f"{x:.{d}f}"  # noqa: E731
    out.append("Constant$^{a}$ & " + " & ".join([rf"\multicolumn{{2}}{{c}}{{{f(base[g][('constant', '')], 2)}}}" for g in ("sinus", "ectopy", "irregular")]
               + [rf"\multicolumn{{3}}{{c}}{{{f(base[g].get(('constant', '')), 1)}}}" for g in ("sit", "walk", "run", "wrist")]) + r" \\")
    out.append("No learner$^{b}$ & " + " & ".join([f"{f(base[g][('uncorrected', 'clean')], 2)} & {f(base[g][('median-3 alone', '')], 2)}" for g in ("sinus", "ectopy", "irregular")]
               + [rf"\multicolumn{{3}}{{c}}{{{f(base[g][('uncorrected', 'clean')], 1)} / {f(base[g][('median-3 alone', '')], 1)}}}" for g in ("sit", "walk", "run", "wrist")]) + r" \\")
    out.append(r"\midrule")
    for k in LEARNERS:
        v = [e[(*c[:3], k)] for c in cols]
        out.append(NAMES[k] + " & " + " & ".join(rf"\textbf{{{f(x, c[3])}}}" if round(x, c[3]) == low[c] else f(x, c[3]) for x, c in zip(v, cols)) + r" \\")
    (Path(tab) / "robustness.tex").write_text("\n".join(out + [r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")

    u = use_cases(root)
    u.assign(best=u.best.map(label), next=u.next.map(label)).to_csv(Path(root) / "use_cases.csv", index=False, float_format="%.5g")
    mark = {"Ectopic beats": "$^{a}$", "Irregular rhythm": "$^{b}$", "Walking": "$^{a}$", "Running": "$^{a}$", "No look-ahead": "$^{c}$", "Two-beat look-ahead": "$^{c}$"}
    pv = lambda p: r"$<$0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"  # noqa: E731
    out = [r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{@{}lrlrlrr@{}}", r"\toprule", r"Use case & Uncorr. & Best & & Next best & & $p$ \\", r"\midrule"]
    for r in u.itertuples():
        lab = r"\quad matching data" if r.use_case == "own" else r.use_case + mark.get(r.use_case, "")
        d = 2 if r.error < 7 else 1
        out.append(f"{lab} & {'' if r.use_case == 'own' else f(r.uncorrected, 1)} & {label(r.best)} & {f(r.error, d)} & {label(r.next)} & {f(r.next_error, d)} & {pv(r.p_holm)} \\\\")
    (Path(tab) / "usecases.tex").write_text("\n".join(out + [r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
    return u


def main(root):
    rows = []
    for task, regime, group, how in CASES:
        e = matrix(root, task, group)
        if e.empty:
            continue
        a = units(e.abs(), how)
        for post in ("clean", "median3"):
            m = a.xs(post, axis=1, level=1)
            best, c, p = compare(m, how)
            rk = m.rank(axis=1).mean()
            for k in m.columns:
                rows.append({"use_case": group, "training": regime or "same cohort", "post": post, "learner": k, "n": len(m),
                             "error": c[k], "bias": units(e, how)[(k, post)].mean(), "mean_rank": rk[k], "best": k == best,
                             "p_holm_vs_best": np.nan if k == best else p[k]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else Path(os.environ.get("PPG2ECG_RESULTS", "results")) / "systematic"
    d = main(root)
    d.to_csv(Path(root) / "summary.csv", index=False, float_format="%.5g")
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 30):
        for post in ("clean", "median3"):
            x = d[d.post == post]
            print(post, "\n", x.pivot(index=["use_case", "training", "n"], columns="learner", values="error")[LEARNERS].round(2).to_string())
            print(x.pivot(index=["use_case", "training", "n"], columns="learner", values="p_holm_vs_best")[LEARNERS].round(3).to_string())
