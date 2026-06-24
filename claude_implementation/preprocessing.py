"""
soundlock/preprocessing.py

Signal preprocessing for pupillary response data.
Applies low-pass filtering and blink interpolation,
matching the paper's approach (Section III-A).
"""

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.interpolate import interp1d


SAMPLING_RATE = 200      # Hz — matches paper's eye tracker
CUTOFF_FREQ   = 40       # Hz — paper's low-pass cutoff
FILTER_ORDER  = 4        # Butterworth order


def lowpass_filter(signal: np.ndarray,
                   fs: int = SAMPLING_RATE,
                   cutoff: float = CUTOFF_FREQ,
                   order: int = FILTER_ORDER) -> np.ndarray:
    """
    Apply a zero-phase Butterworth low-pass filter to remove
    high-frequency electromagnetic noise (>40 Hz).
    """
    nyq = fs / 2.0
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, signal)


def interpolate_blinks(signal: np.ndarray) -> np.ndarray:
    """
    Replace zero-readings (blinks) with linearly interpolated values.
    The eye tracker outputs 0 when the pupil is not detected.
    """
    signal = signal.copy().astype(float)
    zero_mask = signal == 0

    if zero_mask.all():
        # Entire signal is zeros — cannot interpolate
        return signal

    if not zero_mask.any():
        return signal

    indices = np.arange(len(signal))
    valid_idx = indices[~zero_mask]
    valid_val = signal[~zero_mask]

    interp_fn = interp1d(valid_idx, valid_val,
                         kind='linear',
                         bounds_error=False,
                         fill_value=(valid_val[0], valid_val[-1]))
    signal[zero_mask] = interp_fn(indices[zero_mask])
    return signal


def preprocess(signal: np.ndarray,
               fs: int = SAMPLING_RATE) -> np.ndarray:
    """
    Full preprocessing pipeline:
      1. Interpolate blink zero-readings
      2. Low-pass filter to remove noise

    Parameters
    ----------
    signal : np.ndarray
        Raw pupil size time series (pixels), shape (T,)
    fs : int
        Sampling frequency in Hz

    Returns
    -------
    np.ndarray
        Cleaned pupil size time series, same shape as input
    """
    signal = interpolate_blinks(signal)
    signal = lowpass_filter(signal, fs=fs)
    return signal
