import numpy as np
import pytest

from ppg2ecg import cli
from ppg2ecg.dataset import load_segment
from ppg2ecg.evaluation import cross_validate, summarize
from ppg2ecg.model import DeviationModel, create_model, load_model
from ppg2ecg.pipeline import correct_beat_times, process_ppg

from .conftest import DATA


def test_target_is_median_removed(small_table):
    med = small_table.groupby("case")["deviation_ms"].median()
    assert np.allclose(med, 0.0)


def test_cv_learned_correction_beats_raw_ppg(small_table):
    per_case, _ = cross_validate(small_table, ["zero", "random_forest"], n_splits=3, verbose=False, n_estimators=20)
    s = summarize(per_case).set_index(["model", "stage"])
    raw = s.loc[("-", "raw_ppg")]
    # HRV is read after smoothing; beat timing before it (re-integrating smoothed IBIs drifts beat times).
    assert s.loc[("random_forest", "learned_corrected_then_adaptive_median3"), "rmssd_ms_mae"] < raw["rmssd_ms_mae"]
    assert s.loc[("random_forest", "learned_corrected"), "beat_time_rmse_ms"] < raw["beat_time_rmse_ms"]


def test_save_load_roundtrip(small_table, tmp_path):
    m = DeviationModel("random_forest", n_estimators=10).fit(small_table)
    m.save(tmp_path / "m.joblib")
    m2 = load_model(tmp_path / "m.joblib")
    t = small_table.loc[small_table.case == small_table.case.iloc[0], "ppg_time_s"].to_numpy()
    np.testing.assert_allclose(m.predict_deviation(t), m2.predict_deviation(t))


def test_inference_from_raw_ppg_waveform(small_table):
    m = DeviationModel("random_forest", n_estimators=10).fit(small_table)
    seg = load_segment(sorted(DATA.glob("*.npz"))[-1], load_waveforms=True)
    res = process_ppg(m, seg.ppg, seg.fs)
    assert abs(len(res.ppg_times_s) - len(seg.ppg_peak_idx)) <= 5
    hrv = res.hrv()
    assert 300 < hrv["mean_ibi_ms"] < 2000
    # beat-time API gives the same IBI count
    assert len(correct_beat_times(m, res.ppg_times_s).final_ibi_ms) == len(res.ppg_times_s) - 1


def test_cli_train_and_predict(tmp_path):
    model = tmp_path / "rf.joblib"
    cli.main(["train", "--model", "random_forest", "--data", str(DATA), "--limit", "15", "--n-estimators", "10",
              "--out", str(model)])
    npz = sorted(DATA.glob("*.npz"))[-2]
    cli.main(["predict", str(npz), "--model", str(model), "--out", str(tmp_path / "pred")])
    assert (tmp_path / "pred" / "beats.csv").exists() and (tmp_path / "pred" / "hrv.json").exists()


def test_cnn_trains_and_exports(small_table, tmp_path):
    pytest.importorskip("torch")
    m = create_model("cnn", epochs=2).fit(small_table)
    t = small_table.loc[small_table.case == small_table.case.iloc[0], "ppg_time_s"].to_numpy()
    y = m.predict_deviation(t)
    assert y.shape == t.shape and np.isfinite(y).all()
    m.save(tmp_path / "cnn.pt")
    np.testing.assert_allclose(load_model(tmp_path / "cnn.pt").predict_deviation(t), y, rtol=1e-5)
    pytest.importorskip("onnxruntime")
    m.export_onnx(tmp_path / "cnn.onnx")
    np.testing.assert_allclose(load_model(tmp_path / "cnn.onnx").predict_deviation(t), y, rtol=1e-4, atol=1e-3)


def test_pretrained_onnx_improves_hrv_without_torch(tmp_path):
    """Out-of-the-box path: shipped ONNX model, onnxruntime only."""
    from pathlib import Path

    from ppg2ecg.dataset import load_cohort
    from ppg2ecg.hrv import hrv_metrics

    onnx_path = Path(__file__).resolve().parents[1] / "pretrained" / "calibrated_strict.onnx"
    model = load_model(onnx_path)
    raw_err, cor_err = [], []
    for seg in load_cohort(DATA, limit=20):
        ecg_ibi = np.diff(seg.ecg_times_s) * 1000
        ref = hrv_metrics(seg.ecg_times_s[1:], ecg_ibi, frequency=False)["rmssd_ms"]
        raw = hrv_metrics(seg.ppg_times_s[1:], np.diff(seg.ppg_times_s) * 1000, frequency=False)["rmssd_ms"]
        cor = correct_beat_times(model, seg.ppg_times_s).hrv()["rmssd_ms"]
        raw_err.append(abs(raw - ref))
        cor_err.append(abs(cor - ref))
    assert np.mean(cor_err) < 0.5 * np.mean(raw_err)
    # command-line default: a shipped ONNX model
    cli.main(["predict", str(sorted(DATA.glob("*.npz"))[0]), "--out", str(tmp_path / "p")])
    assert (tmp_path / "p" / "hrv.json").exists()


def test_calibrated_linear_trains_saves_and_exports(small_table, tmp_path):
    pytest.importorskip("torch")
    from ppg2ecg.calibrated import XCOLS

    m = create_model("calibrated", epochs=20).fit(small_table)
    t = small_table.loc[small_table.case == small_table.case.iloc[0], "ppg_time_s"].to_numpy()
    y = m.predict_deviation(t)
    assert y.shape == t.shape and np.isfinite(y).all()
    w = m.recording_weights(t)
    assert set(XCOLS) <= set(w) and np.isfinite(list(w.values())).all()
    m.save(tmp_path / "cal.pt")
    np.testing.assert_allclose(load_model(tmp_path / "cal.pt").predict_deviation(t), y, rtol=1e-5, atol=1e-6)
    pytest.importorskip("onnxruntime")
    m.export_onnx(tmp_path / "cal.onnx")
    np.testing.assert_allclose(load_model(tmp_path / "cal.onnx").predict_deviation(t), y, rtol=1e-4, atol=1e-3)


def test_calibrated_linear_cv_beats_raw_ppg(small_table):
    pytest.importorskip("torch")
    per_case, _ = cross_validate(small_table, ["zero", "calibrated"], n_splits=3, verbose=False)
    s = summarize(per_case).set_index(["model", "stage"])
    assert s.loc[("calibrated", "learned_corrected_then_adaptive_median3"), "rmssd_ms_mae"] < \
        s.loc[("-", "raw_ppg"), "rmssd_ms_mae"]


def test_gap_splits_runs_and_does_not_inflate_hrv(small_table):
    from ppg2ecg.pipeline import split_runs

    m = DeviationModel("random_forest", n_estimators=10).fit(small_table)
    t = small_table.loc[small_table.case == small_table.case.iloc[0], "ppg_time_s"].to_numpy()
    gapped = np.delete(t, 200)                      # one missed beat -> a ~2x interval
    run_id = split_runs(gapped)
    assert set(np.unique(run_id)) == {0, 1} and run_id[199] == 0 and run_id[200] == 1
    res = correct_beat_times(m, gapped)
    assert np.isnan(res.final_ibi_ms[199]) and np.isfinite(res.final_ibi_ms[198]) and np.isfinite(res.final_ibi_ms[200])
    clean_rmssd = correct_beat_times(m, t).hrv()["rmssd_ms"]
    # each run is corrected as its own window, so a change of a few ms is expected (more without median-3);
    # a gap-spanning difference (missed beat, ~2x IBI) would add hundreds of ms
    assert abs(res.hrv()["rmssd_ms"] - clean_rmssd) < 5.0


def test_short_runs_are_excluded(small_table):
    m = DeviationModel("random_forest", n_estimators=10).fit(small_table)
    t = small_table.loc[small_table.case == small_table.case.iloc[0], "ppg_time_s"].to_numpy()[:120]
    gapped = np.delete(t, [10, 100])                # runs of 10, ~89 and ~18 beats
    res = correct_beat_times(m, gapped)
    assert (res.run_id[:10] == -1).all() and (res.run_id[-15:] == -1).all()
    assert np.isnan(res.deviation_ms[:10]).all() and np.isfinite(res.deviation_ms[20:80]).all()
