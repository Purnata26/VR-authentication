"""
soundlock/pipeline.py

End-to-end SoundLock pipeline (simplified, no-stimulus-label version).

Usage
-----
    from soundlock.pipeline import SoundLockPipeline

    pipe = SoundLockPipeline(selector="mutual_info", k_features=10)
    pipe.fit(signals, labels)            # enrollment
    result = pipe.authenticate("alice", new_signal)
    pipe.update("alice", new_signal, successful=result["accepted"])

Data format expected
--------------------
    signals : list of np.ndarray
        Each array is a 1-D pupil size time series (in pixels),
        sampled at 200 Hz. Variable length is fine.
    labels  : list of str/int
        User identity for each signal.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Literal, Optional, Tuple, Union

from soundlock.preprocessing   import preprocess
from soundlock.features        import extract_features_batch, FEATURE_NAMES
from soundlock.feature_selection import MutualInfoSelector, PCASelector
from soundlock.classifier      import SoundLockClassifier, evaluate_system


SelectorType = Literal["mutual_info", "pca"]


class SoundLockPipeline:
    """
    Simplified SoundLock pipeline that:
      1. Preprocesses raw pupil signals
      2. Extracts statistical features (no morphological, no stimulus labels)
      3. Selects features via mutual information or PCA
      4. Trains one k-NN authenticator per user
      5. Supports adaptive retraining on successful logins

    Parameters
    ----------
    selector : "mutual_info" or "pca"
        Feature selection strategy.
    k_features : int
        Number of features to keep (mutual_info mode only).
    pca_variance : float
        Variance threshold for PCA mode.
    k_neighbors : int
        k for k-NN classifier.
    alpha : float
        Distance threshold for acceptance. Set automatically if you
        call calibrate_thresholds(), otherwise use this default.
    max_reference_size : int
        Max samples kept per user for adaptive retraining (FIFO).
    sampling_rate : int
        Eye tracker sampling rate in Hz.
    """

    def __init__(self,
                 selector: SelectorType = "mutual_info",
                 k_features: int = 10,
                 pca_variance: float = 0.95,
                 k_neighbors: int = 5,
                 alpha: float = 1.0,
                 max_reference_size: int = 50,
                 sampling_rate: int = 200):

        self.selector_type    = selector
        self.k_features       = k_features
        self.pca_variance     = pca_variance
        self.k_neighbors      = k_neighbors
        self.alpha            = alpha
        self.max_reference_size = max_reference_size
        self.sampling_rate    = sampling_rate

        # Set during fit()
        self.selector_: Optional[Union[MutualInfoSelector, PCASelector]] = None
        self.classifiers_: Dict[str, SoundLockClassifier] = {}
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Fit (enrollment)
    # ------------------------------------------------------------------

    def fit(self,
            signals: List[np.ndarray],
            labels: List[str],
            enrollment_fraction: float = 0.6) -> "SoundLockPipeline":
        """
        Full enrollment pipeline.

        Parameters
        ----------
        signals : list of np.ndarray
            Raw pupil size time series, one per recording.
        labels : list of str
            User identity per recording.
        enrollment_fraction : float
            Fraction of each user's samples used for enrollment;
            the rest are returned as a held-out validation set
            (used by calibrate_thresholds if called afterward).

        Returns
        -------
        self
        """
        labels = np.array(labels)

        # 1. Preprocess all signals
        print("Step 1/4 — Preprocessing signals...")
        cleaned = [preprocess(s, fs=self.sampling_rate) for s in signals]

        # 2. Extract features
        print("Step 2/4 — Extracting features...")
        X = extract_features_batch(cleaned)

        # 3. Feature selection — fit on all data using identity labels
        print(f"Step 3/4 — Selecting features ({self.selector_type})...")
        if self.selector_type == "mutual_info":
            self.selector_ = MutualInfoSelector(k=self.k_features)
        else:
            self.selector_ = PCASelector(variance_threshold=self.pca_variance)
        X_selected = self.selector_.fit_transform(X, labels)

        # 4. Per-user enrollment
        print("Step 4/4 — Enrolling users...")
        users = np.unique(labels)
        self._enrollment_data: Dict[str, np.ndarray] = {}

        for user in users:
            idx = np.where(labels == user)[0]
            n_enroll = max(1, int(len(idx) * enrollment_fraction))
            enroll_idx = idx[:n_enroll]
            held_idx   = idx[n_enroll:]

            clf = SoundLockClassifier(
                k=self.k_neighbors,
                alpha=self.alpha,
                max_reference_size=self.max_reference_size,
            )
            clf.enroll(X_selected[enroll_idx])
            self.classifiers_[user] = clf

            # Store held-out data for threshold calibration
            if len(held_idx) > 0:
                self._enrollment_data[user] = X_selected[held_idx]

        self._X_selected_all = X_selected
        self._labels_all     = labels
        self._is_fitted = True
        print(f"Enrolled {len(users)} users.")
        return self

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def authenticate(self,
                     claimed_user: str,
                     signal: np.ndarray) -> Dict:
        """
        Attempt to authenticate a signal as a claimed user.

        Parameters
        ----------
        claimed_user : str
            The identity the person is claiming.
        signal : np.ndarray
            Raw pupil size time series for this login attempt.

        Returns
        -------
        dict with keys:
            accepted (bool), distance (float), claimed_user (str)
        """
        self._check_fitted()
        if claimed_user not in self.classifiers_:
            raise ValueError(f"User '{claimed_user}' is not enrolled.")

        x = self._transform_single(signal)
        clf = self.classifiers_[claimed_user]
        accepted, distance = clf.authenticate(x)

        return {
            "accepted":    accepted,
            "distance":    distance,
            "claimed_user": claimed_user,
        }

    # ------------------------------------------------------------------
    # Adaptive retraining
    # ------------------------------------------------------------------

    def update(self,
               user: str,
               signal: np.ndarray,
               successful: bool) -> None:
        """
        Update a user's reference set after an authentication attempt.
        Only successful attempts are added, per the paper's strategy.

        Parameters
        ----------
        user : str
            User identity.
        signal : np.ndarray
            Raw pupil signal from the authentication attempt.
        successful : bool
            Whether the authentication was accepted.
        """
        self._check_fitted()
        x = self._transform_single(signal)
        self.classifiers_[user].update(x, successful=successful)

    # ------------------------------------------------------------------
    # Threshold calibration
    # ------------------------------------------------------------------

    def calibrate_thresholds(self) -> Dict[str, float]:
        """
        Find per-user optimal alpha thresholds via EER minimisation
        on the held-out validation data captured during fit().

        Returns
        -------
        dict mapping user_id -> optimal alpha
        """
        self._check_fitted()
        optimal_alphas = {}
        users = list(self.classifiers_.keys())

        for user in users:
            if user not in self._enrollment_data:
                continue

            X_legit = self._enrollment_data[user]

            # Impostor samples = held-out data from all OTHER users
            impostor_chunks = [
                self._enrollment_data[u]
                for u in users
                if u != user and u in self._enrollment_data
            ]
            if not impostor_chunks:
                continue
            X_impostors = np.vstack(impostor_chunks)

            alpha = self.classifiers_[user].find_optimal_alpha(X_legit, X_impostors)
            optimal_alphas[user] = alpha

        return optimal_alphas

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self,
                 test_signals: List[np.ndarray],
                 test_labels: List[str]) -> Dict:
        """
        Evaluate authentication performance on a test set.

        Parameters
        ----------
        test_signals : list of np.ndarray
            Raw pupil signals for testing.
        test_labels : list of str
            True user identities.

        Returns
        -------
        dict with FAR, FRR, EER, F1 metrics
        """
        self._check_fitted()
        labels = np.array(test_labels)
        cleaned = [preprocess(s, fs=self.sampling_rate) for s in test_signals]
        X = extract_features_batch(cleaned)
        X_sel = self.selector_.transform(X)

        # Group by user
        X_test_by_user: Dict[str, np.ndarray] = {}
        for user in np.unique(labels):
            X_test_by_user[user] = X_sel[labels == user]

        return evaluate_system(self.classifiers_, X_test_by_user)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _transform_single(self, signal: np.ndarray) -> np.ndarray:
        """Preprocess + feature extract + select for one signal."""
        cleaned = preprocess(signal, fs=self.sampling_rate)
        feat_df = extract_features_batch([cleaned])
        return self.selector_.transform(feat_df)[0]

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Pipeline is not fitted. Call fit() first.")

    def feature_importance(self) -> Optional[pd.DataFrame]:
        """
        Return feature ranking (mutual_info mode only).
        Returns None in PCA mode.
        """
        if isinstance(self.selector_, MutualInfoSelector):
            return self.selector_.feature_ranking(FEATURE_NAMES)
        print("Feature importance is only available in mutual_info mode.")
        return None
