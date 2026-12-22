"""ppg2ecg: ECG-like beat timing and HRV from PPG by learned beat-timing correction.

A corrector (ppg2ecg.model: calibrated linear model, dilated CNN or feature-based regressors) predicts the
beat-to-beat deviation between PPG systolic peaks and ECG R peaks from the PPG inter-beat intervals alone; HRV is
computed from the corrected, artifact-cleaned intervals. Waveform input passes a validity gate first
(ppg2ecg.quality).
"""
from .dataset import Segment, build_table, load_cohort, load_segment
from .detection import detect_ecg_r, detect_ppg_peaks, match_ppg_to_ecg
from .hrv import compare_hrv, hrv_metrics
from .ibi import adaptive_med3, clean_and_smooth_ibi, clean_ibi, clean_ibi_nan, postprocess_ibi
from .model import DeviationModel
from .pipeline import CorrectionResult, correct_beat_times, process_ppg
from .quality import ecg_beat_quality, ppg_beat_quality

__version__ = "1.0.0"
