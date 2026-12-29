#!/usr/bin/env python3
"""Extended results behind the paper, as LaTeX tables, from the CSV files in results/ (no data or training needed).

    python benchmarks/extended_tables.py [output folder, default paper]      -> <folder>/tables/s_*.tex
"""
import json
import sys
from pathlib import Path

import pandas as pd

from common import RESULTS
from paper_assets import ROOT, num, signed, write
from wearable_dalia import summary as dalia_summary


def table(path, spec, head, rows, sep="3pt"):
    """``rows``: lists of cells, None for a rule, or a string for an italic heading."""
    n = sum(c in "lcr" for c in spec.replace("@{}", ""))
    out = [rf"\setlength{{\tabcolsep}}{{{sep}}}", rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *head, r"\midrule"]
    for r in rows:
        if r is None:
            out.append(r"\midrule")
        elif isinstance(r, str):
            out.append(rf"\multicolumn{{{n}}}{{@{{}}l}}{{\textit{{{r}}}}} \\")
        else:
            out.append(" & ".join(r) + r" \\")
    write(path, out + [r"\bottomrule", r"\end{tabular}"])


def features(tab):
    f = pd.read_csv(RESULTS / "feature_sets.csv")
    f["model"] = f.model.str.replace("rf | ", "", regex=False)
    f = f.set_index(["model", "post"])
    names = {"all 21": "All (21)", "no position (18)": "Without position (18)",
             "raw + position (12)": "Raw intervals, position (12)",
             "centred + position (12)": "Centred intervals, position (12)",
             "4 neighbours raw + centred + position (11)": "4 neighbours raw and centred, position (11)",
             "7 most important + position (10)": "7 most important, position (10)",
             "4 centred neighbours + previous + position (8)": "4 centred, previous raw, position (8)",
             "4 centred neighbours + position (7)": "4 centred neighbours, position (7)",
             "2 centred neighbours + position (5)": "2 centred neighbours, position (5)",
             "4 centred neighbours + fraction (5)": r"\textbf{4 centred neighbours, fraction (5)}",
             "4 centred neighbours (4)": "4 centred neighbours (4)"}
    assert set(names) == set(f.index.get_level_values(0))
    table(tab / "s_features.tex", "@{}lcccc@{}",
          [r" & \multicolumn{3}{c}{Interval cleaning} & Median-3 \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-5}",
           r"Feature set & MAE & bias & beat time & MAE \\"],
          [[v, num(f.loc[(k, "clean"), "rmssd_mae"]), signed(f.loc[(k, "clean"), "rmssd_bias"]),
            num(f.loc[(k, "clean"), "beat_time_rmse_ms"], 1), num(f.loc[(k, "median3"), "rmssd_mae"])]
           for k, v in names.items()])


def learners(tab):
    s = pd.read_csv(RESULTS / "strict_summary.csv").set_index(["model", "post"])
    b = pd.read_csv(RESULTS / "baselines_by_window.csv").set_index("stage").filter(like="err_")
    b, bias = b.abs().groupby("stage").mean(), b.groupby("stage").mean()

    def row(name, m, post="clean"):
        r, ref = s.loc[(m, post)], m == "calibrated_w2" and post == "clean"
        p = "---" if ref else r"$<$0.001" if r.p_vs_calibrated < 0.001 else f"{r.p_vs_calibrated:.2f}"
        return [name, num(r.mae_mean_hr_bpm, 3), num(r.mae_sdnn_ms), signed(r.bias_sdnn_ms), num(r.mae_rmssd_ms),
                signed(r.bias_rmssd_ms), num(r.mae_pnn50_pct), num(r.mae_lf_power_ms2, 1), num(r.mae_hf_power_ms2, 1),
                num(r.mae_lf_hf_ratio), num(r.beat_time_rmse_ms, 1) if (m, post) != ("uncorrected", "median3") else "---", p]

    def base(name, k):
        r, m = b.loc[k], bias.loc[k]
        return [name, num(r.err_mean_hr_bpm, 3), num(r.err_sdnn_ms), signed(m.err_sdnn_ms), num(r.err_rmssd_ms),
                signed(m.err_rmssd_ms), num(r.err_pnn50_pct), "---", num(r.err_hf_power_ms2, 1), num(r.err_lf_hf_ratio), "---", "---"]

    lam = lambda k: [row(rf"\quad $\lambda={w}$", f"{k}_w{w}") for w in ("0", "0.5", "1", "2", "4")]  # noqa: E731
    table(tab / "s_learners.tex", "@{}lccccccccccc@{}",
          [r" & Mean HR & \multicolumn{2}{c}{SDNN (ms)} & \multicolumn{2}{c}{RMSSD (ms)} & pNN50 & LF & HF & LF/HF & Beat time & \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
           r" & (bpm) & MAE & bias & MAE & bias & (\%) & (ms$^2$) & (ms$^2$) & & RMSE (ms) & $p^{a}$ \\"],
          ["Baselines", row("Uncorrected PRV, no cleaning", "uncorrected", "none"), row("Interval cleaning alone", "uncorrected"),
           row("Adaptive median-3 alone", "uncorrected", "median3"), base("Kubios artifact correction", "kubios"),
           base("Kubios + median-3", "kubios+med3"), base("Direct regression, random forest$^{b}$", "direct_rf"),
           base("Direct regression, HGB$^{b}$", "direct_hgb"), None,
           "Feature learners, squared error, interval cleaning", row("Ridge (21)", "ridge"), row("$k$-NN (21)", "knn"),
           row("HGB (21)", "hgb"), row("Gradient boosting (21)", "gradient_boosting"), row("Extra trees (21)", "extra_trees"),
           row("Random forest (21)", "random_forest_21"), row("Random forest (5)", "random_forest_5"), None,
           "Dilated CNN, interval cleaning", *lam("cnn"), None, "Calibrated linear, interval cleaning", *lam("calibrated"), None,
           "Ablation of the calibrated linear model, interval cleaning",
           row(r"Global weights, $\lambda=2$", "global_linear"),
           row("Per-window weights, squared error", "interaction_ridge")])


def agreement(tab):
    a = pd.read_csv(RESULTS / "agreement.csv").set_index(["index", "method"])
    names = (("constant", "Constant"), ("recalibrated", "Recalibrated median-3"), ("uncorrected", "Uncorrected, no cleaning"),
             ("median3", "Adaptive median-3"), ("cnn", "Dilated CNN"), ("calibrated", "Calibrated linear"))
    rows = []
    for x, h in (("rmssd_ms", "RMSSD (ms)"), ("sdnn_ms", "SDNN (ms)"), ("hf_power_ms2", "HF power (ms$^2$)")):
        rows += ([None] if rows else []) + [h]
        for k, lab in names:
            r = a.loc[(x, k)]
            p = r.p_vs_calibrated
            rows.append([lab, f"{num(r.mae)} [{num(r.mae_lo)}--{num(r.mae_hi)}]", num(r["median"]), num(r.relative_pct, 0),
                         signed(r.bias), f"{signed(r.loa_lo, 1)} to {signed(r.loa_hi, 1)}", num(r.r), num(r.rho), num(r.ccc),
                         "---" if pd.isna(p) else r"$<$0.001" if p < 0.001 else num(p, 3 if p < 0.1 else 2)])
    table(tab / "s_agreement.tex", "@{}lccccccccc@{}",
          [r" & MAE [95\% CI] & Median & Relative & Bias & 95\% limits of & $r$ & $\rho$ & CCC & $p$ \\",
           r" & & error & error (\%) & & agreement & & & & \\"], rows)


def post(tab):
    s = pd.read_csv(RESULTS / "strict_summary.csv").set_index(["model", "post"])
    d = dalia_summary(5)
    g = pd.read_csv(RESULTS / "gate_stages.csv")
    g = g[~g.gate].assign(a=g.err.abs()).groupby(["stage", "activity"])["a"].median()
    strict = [("Uncorrected intervals", "uncorrected"), ("HGB (21)", "hgb"), ("Random forest (5)", "random_forest_5"),
              ("Dilated CNN", "cnn_w2"), ("Calibrated linear", "calibrated_w2")]
    rows = ["Strict cohort (mean over windows)"]
    rows += [[n, num(s.loc[(k, "clean"), "mae_rmssd_ms"]), signed(s.loc[(k, "clean"), "bias_rmssd_ms"]),
              num(s.loc[(k, "median3"), "mae_rmssd_ms"]), signed(s.loc[(k, "median3"), "bias_rmssd_ms"])] for n, k in strict]
    rows += [None, "Wearable dataset, calibrated linear (median over recordings)"]
    for a in ("sit", "walk", "run"):
        for n, k in (("VitalDB-trained", "VitalDB"), ("in-domain", "in-domain")):
            rows.append([f"{a.capitalize()}, {n}", num(g[(k, a)], 1), "---", num(g[(f"{k} + median-3", a)], 1), "---"])
    rows += [None, "PPG-DaLiA, 5-min windows (mean over subjects)"]
    for n, k in (("Uncorrected intervals", None), ("HGB (21), VitalDB", "bsn|hgb21"), ("Dilated CNN, VitalDB", "vitaldb|cnn"),
                 ("Calibrated, VitalDB", "vitaldb|calibrated"), ("Dilated CNN, in-domain", "in-domain|cnn"),
                 ("Calibrated, in-domain", "in-domain|calibrated"), ("Dilated CNN, mixed", "mixed|cnn"),
                 ("Calibrated, mixed", "mixed|calibrated")):
        c, m = (d.loc["clean_only"], d.loc["median3_only"]) if k is None else (d.loc[k], d.loc[f"{k}+median3"])
        rows.append([n, num(c.abs_rmssd, 1), signed(c.err_rmssd_ms, 1), num(m.abs_rmssd, 1), signed(m.err_rmssd_ms, 1)])
    table(tab / "s_post.tex", "@{}lcccc@{}",
          [r" & \multicolumn{2}{c}{Interval cleaning} & \multicolumn{2}{c}{Median-3} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
           r" & error & bias & error & bias \\"], rows)


def rhythm(tab):
    v = pd.read_csv(RESULTS / "less_strict_by_window.csv")
    v = v[v.err_rmssd_ms.notna()]
    n = v.drop_duplicates("window").rhythm.value_counts()
    r, sd = v.err_rmssd_ms, v.err_sdnn_ms
    v = v.assign(med=r.abs(), mean=r.abs(), bias=r, sdnn=sd.abs())
    g = v.groupby(["rhythm", "stage"]).agg({"med": "median", "mean": "mean", "bias": "mean", "sdnn": "median"})
    rows = []
    for k, name in (("sinus", "Sinus"), ("ectopy", "Ectopy"), ("irregular", "Irregular")):
        rows += [None] if rows else []
        ref = v[(v.rhythm == k) & (v.stage == "clean_only")].ecg_rmssd_ms.median()
        rows.append(f"{name}, {n[k]} windows, median ECG RMSSD {ref:.1f} ms")
        for s, m in (("raw_ppg", "Uncorrected, no cleaning"), ("clean_only", "Interval cleaning"), ("median3_only", "Median-3"),
                     ("cnn", "Dilated CNN"), ("calibrated", "Calibrated linear")):
            x = g.loc[(k, s)]
            rows.append([m, num(x.med), num(x["mean"]), signed(x.bias), num(x.sdnn)])
    table(tab / "s_rhythm.tex", "@{}lcccc@{}",
          [r" & \multicolumn{3}{c}{RMSSD error (ms)} & SDNN error (ms) \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-5}",
           r" & median $|\cdot|$ & mean $|\cdot|$ & bias & median $|\cdot|$ \\"], rows)


def gate(tab):
    a = pd.read_csv(RESULTS / "gate_accept.csv").groupby("src").accept.agg(["count", "mean", "median"])
    names = [("PPG", [("clean VitalDB", "Clean VitalDB windows"), ("wearable, sit", "Wearable dataset, sitting"),
                      ("wearable, walk", "Wearable dataset, walking"), ("wearable, run", "Wearable dataset, running")]),
             ("Synthetic noise", [("white", "White"), ("pink", "Pink-like"), ("brown", "Brown"), ("bp0.5-8", "Band-passed 0.5--8 Hz"),
                                  ("bp0.7-3", "Band-passed 0.7--3 Hz"), ("bp1-2", "Band-passed 1--2 Hz"),
                                  ("bp1-3", "Band-passed 1--3 Hz"), ("clipped", "Clipped"), ("flat", "Flat, low noise")]),
             ("Other signals", [("accelerometer, sit", "Accelerometer axes, sitting"), ("accelerometer, walk", "Accelerometer axes, walking"),
                                ("accelerometer, run", "Accelerometer axes, running"), ("ECG as PPG", "ECG in place of the PPG")])]
    rows = []
    for h, items in names:
        rows += ([None] if rows else []) + [h]
        rows += [[lab, str(int(a.loc[k, "count"])), num(100 * a.loc[k, "mean"], 1), num(100 * a.loc[k, "median"], 1)] for k, lab in items]
    assert sum(len(i) for _, i in names) == len(a)
    table(tab / "s_gate.tex", "@{}lccc@{}", [r"Signal & Recordings & Mean (\%) & Median (\%) \\"], rows)


def stages(tab):
    g = pd.read_csv(RESULTS / "gate_stages.csv").dropna(subset=["err"])
    full = g.groupby("record").size()
    g = g[g.record.isin(full[full == full.max()].index)]
    n = g.drop_duplicates("record").activity.value_counts()
    m = g.assign(a=g.err.abs()).groupby(["stage", "activity", "gate"])["a"].median()
    acts = ("sit", "walk", "run")
    rows = [[lab] + [num(m[(k, a, q)], 1) for a in acts for q in (False, True)]
            for k, lab in (("uncorrected", "Uncorrected"), ("cleaning", "Interval cleaning"), ("median-3", "Median-3"),
                           ("VitalDB", "Calibrated, VitalDB"), ("VitalDB + median-3", r"\quad + median-3"),
                           ("in-domain", "Calibrated, in-domain"), ("in-domain + median-3", r"\quad + median-3"))]
    table(tab / "s_stages.tex", "@{}lcccccc@{}",
          [" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{a.capitalize()} ({n[a]})}}" for a in acts) + r" \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}", r"Gate & off & on & off & on & off & on \\"], rows)


def regimes(tab):
    a, b = dalia_summary(5), dalia_summary(2)
    rows = []
    for h, items in ((None, (("clean_only", "Uncorrected (cleaning)"), ("median3_only", "Median-3"))),
                     ("Trained on VitalDB", (("bsn|hgb21+median3", "HGB (21) + median-3"), ("vitaldb|cnn", "Dilated CNN"),
                                             ("vitaldb|calibrated", "Calibrated linear"))),
                     ("Trained in domain", (("in-domain|cnn", "Dilated CNN"), ("in-domain|calibrated", "Calibrated linear"))),
                     ("Trained on VitalDB and in domain", (("mixed|cnn", "Dilated CNN"), ("mixed|calibrated", "Calibrated linear")))):
        rows += [None, h] if h else []
        for k, lab in items:
            rows.append([lab] + [f(d.loc[k, c], 1) for d in (a, b) for f, c in ((num, "abs_rmssd"), (signed, "err_rmssd_ms"), (num, "abs_sdnn"))])
    table(tab / "s_dalia.tex", "@{}lcccccc@{}",
          [r" & \multicolumn{3}{c}{5-min windows} & \multicolumn{3}{c}{2-min windows} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
           r" & \multicolumn{2}{c}{RMSSD} & SDNN & \multicolumn{2}{c}{RMSSD} & SDNN \\", r" & MAE & bias & MAE & MAE & bias & MAE \\"], rows)


def sampling(tab):
    s = pd.read_csv(RESULTS / "sampling_rate.csv").set_index(["setting", "model", "interp"])
    rates = ["32", "64", "128", "250", "500"]
    row = lambda lab, *k: [lab] + [num(s.loc[k, r]) for r in rates]  # noqa: E731
    M = (("calibrated", "Calibrated linear"), ("cnn", "Dilated CNN"), ("random_forest", "Random forest (5)"))
    table(tab / "s_sampling.tex", "@{}lccccc@{}", [r"PPG sampling rate (Hz) & " + " & ".join(rates) + r" \\"],
          ["Peaks at integer samples", row("Uncorrected", "-", "raw_ppg", False), row("Median-3", "-", "adaptive_median3_only", False),
           *[row(n, "trained@500", k, False) for k, n in M], None,
           "Parabolic interpolation", row("Uncorrected", "-", "raw_ppg", True), row("Median-3", "-", "adaptive_median3_only", True),
           *[row(n, "trained@500", k, True) for k, n in M], None,
           "Parabolic interpolation, retrained at each rate", *[row(n, "retrained", k, True) for k, n in M]])


def causal(tab):
    c = pd.read_csv(RESULTS / "causal.csv", dtype={"lookahead": str})
    c = c[c.post == "none"].set_index(["model", "lookahead"])
    w = pd.read_csv(RESULTS / "window_length.csv").set_index(["index", "method", "length_s"])
    rows = ["Causal operation: look-ahead 0 / 1 / 2 beats, offline"]
    for k, off, lab in (("calibrated_stream", "calibrated", "Calibrated linear, streamed"), ("cnn_stream", "cnn", "Dilated CNN, streamed"),
                        ("cnn_causal", "cnn", "Dilated CNN, left-only padding"), ("rf_causal", "random_forest", "Random forest (5)")):
        rows.append([lab] + [num(c.loc[(k, str(i)), "rmssd_mae"]) for i in range(3)] + [num(c.loc[(f"offline_{off}", "offline"), "rmssd_mae"])])
    idx = w.index.get_level_values(0).unique()
    sd = [i for i in idx if "sdnn" in i][0]
    rows += [None, "Window length: RMSSD 60 / 120 s, SDNN 60 / 120 s"]
    for k, lab in (("uncorrected", "Uncorrected"), ("median-3 only", "Median-3"), ("random_forest", "Random forest (5)"),
                   ("cnn", "Dilated CNN"), ("calibrated", "Calibrated linear")):
        rows.append([lab] + [num(w.loc[(i, k, L), "mae"]) for i in ("rmssd_ms", sd) for L in (60, 120)])
    table(tab / "s_causal.tex", "@{}lcccc@{}", [r" & \multicolumn{4}{c}{Mean absolute error (ms)} \\"], rows)


def esp32(tab):
    r = [x for x in json.loads((ROOT / "embedded/esp32/results/esp32s.json").read_text(encoding="utf-8")) if x["type"] == "latency"]
    r = pd.DataFrame(r).set_index(["model", "window"])
    table(tab / "s_esp32.tex", "@{}ccccc@{}",
          [r" & \multicolumn{2}{c}{Time (ms)} & \multicolumn{2}{c}{Largest deviation (ms)} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
           r"Beats & Calibrated & CNN & Calibrated & CNN \\"],
          [[str(r.loc[("cnn", w), "beats"]), num(r.loc[("calibrated", w), "median_us"] / 1000), num(r.loc[("cnn", w), "median_us"] / 1000, 0),
            f"{r.loc[('calibrated', w), 'max_abs_err_ms']:.6f}", f"{r.loc[('cnn', w), 'max_abs_err_ms']:.6f}"] for w in range(8)])


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "paper") / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for f in (features, learners, agreement, post, rhythm, gate, stages, regimes, sampling, causal, esp32):
        f(out)
    print("wrote", out)
