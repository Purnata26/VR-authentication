"""
soundlock/features.py

Statistical feature extraction from preprocessed pupillary
response signals. This is the simplified workaround version
that omits morphological features (which require stimulus
onset/offset timestamps). See paper Section III-B for the
full feature set.

Features extracted per signal window:
  mean, variance, median, skewness, kurtosis,
  min, max, root mean square, roughness, sharpness,
  Q1, Q3, interquartile range, mean absolute deviation,
  slope sign changes, mean crossings, Willison amplitude
"""

import numpy as np
from scipy import stats
from typing import List
import pandas as pd


FEATURE_NAMES: List[str] = [
    "mean",
    "variance",
    "median",
    "skewness",
    "kurtosis",
    "minimum",
    "maximum",
    "rms",
    "roughness",
    "sharpness",
    "q1",
    "q3",
    "iqr",
    "mean_absolute_deviation",
    "slope_sign_changes",
    "mean_crossings",
    "willison_amplitude",
]


def _slope_sign_changes(x: np.ndarray) -> float:
    """Count zero-crossings in the first difference (direction changes)."""
    diff = np.diff(x)
    signs = np.sign(diff)
    # Remove zeros so they don't count as sign changes
    signs = signs[signs != 0]
    if len(signs) < 2:
        return 0.0
    return float(np.sum(np.diff(signs) != 0))


def _mean_crossings(x: np.ndarray) -> float:
    """Count how many times the signal crosses its mean value."""
    mean = np.mean(x)
    centered = x - mean
    signs = np.sign(centered)
    signs[signs == 0] = 1   # treat exact mean as positive side
    crossings = np.sum(np.abs(np.diff(signs)) > 0)
    return float(crossings)


def _willison_amplitude(x: np.ndarray, threshold: float = 1.0) -> float:
    """
    Count the number of times the absolute difference between
    adjacent samples exceeds a threshold (EMG-borrowed feature,
    applied here to pupil size dynamics).
    """
    return float(np.sum(np.abs(np.diff(x)) > threshold))


def extract_features(signal: np.ndarray) -> np.ndarray:
    """
    Extract all statistical features from a single pupillary
    response signal.

    Parameters
    ----------
    signal : np.ndarray
        Preprocessed pupil size time series, shape (T,)

    Returns
    -------
    np.ndarray
        Feature vector of length len(FEATURE_NAMES)
    """
    if len(signal) == 0:
        return np.zeros(len(FEATURE_NAMES))

    q1, q3 = np.percentile(signal, [25, 75])

    features = [
        np.mean(signal),
        np.var(signal),
        np.median(signal),
        float(stats.skew(signal)),
        float(stats.kurtosis(signal)),
        np.min(signal),
        np.max(signal),
        np.sqrt(np.mean(signal ** 2)),                         # RMS
        np.mean(np.abs(np.diff(signal, n=2))),                 # roughness (2nd diff)
        np.max(np.abs(np.diff(signal))),                       # sharpness (max 1st diff)
        q1,
        q3,
        q3 - q1,                                               # IQR
        np.mean(np.abs(signal - np.mean(signal))),             # MAD
        _slope_sign_changes(signal),
        _mean_crossings(signal),
        _willison_amplitude(signal),
    ]

    return np.array(features, dtype=float)


def extract_features_batch(signals: List[np.ndarray]) -> pd.DataFrame:
    """
    Extract features from a list of signals.

    Parameters
    ----------
    signals : list of np.ndarray
        Each element is one pupillary response recording.

    Returns
    -------
    pd.DataFrame
        Shape (n_samples, n_features), columns named by FEATURE_NAMES
    """
    rows = [extract_features(s) for s in signals]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)
