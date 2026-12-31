"""ppg2ecg: ECG-like beat timing and HRV from PPG by learned beat-timing correction.

A pulse arrives with a delay that varies from beat to beat, which inflates short-term HRV. The models predict that timing
deviation from the pulse intervals and the shape of each pulse; HRV is computed from the corrected intervals.
"""
from .correct import Result, correct_beats, correct_ppg
from .hrv import hrv_metrics
from .networks import ShapeCalibrated, ShapeCNN, load_model
from .shape import PulseTrain, pulse_landmarks, pulse_train
from .training import PairedRecording, prepare_recording

__version__ = "2.0.1"
