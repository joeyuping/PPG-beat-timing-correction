import numpy as np
import pytest

from ppg2ecg.vitaldb_cohort import qc_window_strict

from .conftest import DATA


@pytest.mark.parametrize("name", [
    "case0002_start003000_dur0300",   # inverted PLETH
    "case0686_start001800_dur0300",   # both polarities pass strict QC; delay rule decides
    "case5051_start001200_dur0300",
])
def test_strict_qc_reproduces_shipped_peaks(name):
    z = np.load(DATA / f"{name}.npz")
    res = qc_window_strict(int(z["caseid"]), int(round(float(z["start_s"]) * 500)),
                           z["ecg"].astype(float), z["ppg"].astype(float))
    assert res is not None
    _, ecg_idx, ppg_idx = res
    np.testing.assert_array_equal(ecg_idx, z["ecg_r_idx"])
    np.testing.assert_array_equal(ppg_idx, z["ppg_peak_idx"])
