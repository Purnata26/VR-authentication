"""
soundlock/classifier.py

k-NN based authentication classifier with adaptive retraining,
matching the paper's approach (Sections III-C and IV).

The paper found k-NN outperformed SVM, LR, GNB, and RF,
primarily because it works well with small training sets
(as few as 5 samples per user).

Adaptive retraining: on each successful authentication, the
new sample is added to the reference set in a FIFO manner
and the model is retrained — handling long-term biometric
drift (template aging).
"""

import numpy as np
from collections import deque
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    roc_curve,
    confusion_matrix,
    f1_score,
)
from typing import Dict, Optional, Tuple
import warnings


class SoundLockClassifier:
    """
    Per-user one-class k-NN authenticator.

    One instance of this class is created per enrolled user.
    During authentication, a query sample is compared against
    the enrolled user's reference set. If the distance is below
    threshold alpha, access is granted.

    The paper used a distance-threshold approach rather than
    a standard k-NN vote, so we replicate that here.
    """

    def __init__(self,
                 k: int = 5,
                 alpha: float = 1.0,
                 max_reference_size: int = 50):
        """
        Parameters
        ----------
        k : int
            Number of neighbors — paper's optimal was k=5.
        alpha : float
            Distance threshold. Samples closer than alpha to
            the enrolled set are accepted. Tune via EER on
            a held-out validation set.
        max_reference_size : int
            Maximum size of the adaptive reference set (FIFO).
        """
        self.k = k
        self.alpha = alpha
        self.max_reference_size = max_reference_size

        self._reference: deque = deque(maxlen=max_reference_size)
        self._knn: Optional[KNeighborsClassifier] = None

    # ------------------------------------------------------------------
    # Enrollment
    # ------------------------------------------------------------------

    def enroll(self, X: np.ndarray) -> None:
        """
        Enroll a user with their initial set of reference samples.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features).
            Paper used 5 samples; more always helps up to a point.
        """
        for row in X:
            self._reference.append(row)
        self._fit_knn()

    def _fit_knn(self) -> None:
        ref = np.array(self._reference)
        if len(ref) < self.k:
            warnings.warn(
                f"Reference set size ({len(ref)}) < k ({self.k}). "
                "Reducing k to reference set size for this user."
            )
            k_eff = max(1, len(ref))
        else:
            k_eff = self.k

        # Label all enrolled samples as class 1 (legitimate)
        labels = np.ones(len(ref), dtype=int)
        self._knn = KNeighborsClassifier(
            n_neighbors=k_eff,
            metric="euclidean",
            algorithm="auto",
        )
        self._knn.fit(ref, labels)

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def authenticate(self, x: np.ndarray) -> Tuple[bool, float]:
        """
        Attempt authentication for a single query sample.

        Parameters
        ----------
        x : np.ndarray
            Feature vector of shape (n_features,)

        Returns
        -------
        accepted : bool
            True if the sample is within threshold of enrolled set.
        distance : float
            Mean distance to the k nearest enrolled neighbors.
            Lower means more similar to the enrolled user.
        """
        if self._knn is None:
            raise RuntimeError("No enrolled samples. Call enroll() first.")

        x = x.reshape(1, -1)
        distances, _ = self._knn.kneighbors(x, n_neighbors=min(self.k, len(self._reference)))
        mean_dist = float(distances.mean())
        accepted = mean_dist <= self.alpha
        return accepted, mean_dist

    # ------------------------------------------------------------------
    # Adaptive retraining (template aging mitigation)
    # ------------------------------------------------------------------

    def update(self, x: np.ndarray, successful: bool = True) -> None:
        """
        Update the reference set after an authentication attempt.
        Only successful authentications are used to update, as per
        the paper's adaptive strategy (Section IV).

        Parameters
        ----------
        x : np.ndarray
            Feature vector of the authentication sample, shape (n_features,)
        successful : bool
            Whether the authentication was accepted.
        """
        if successful:
            self._reference.append(x)   # FIFO — oldest dropped automatically
            self._fit_knn()

    # ------------------------------------------------------------------
    # Threshold calibration
    # ------------------------------------------------------------------

    def find_optimal_alpha(self,
                           X_legit: np.ndarray,
                           X_impostors: np.ndarray) -> float:
        """
        Find the alpha value that minimises the Equal Error Rate (EER),
        i.e. the point where FAR ≈ FRR.

        Parameters
        ----------
        X_legit : np.ndarray
            Held-out legitimate user samples, shape (n, n_features)
        X_impostors : np.ndarray
            Impostor samples (other users), shape (m, n_features)

        Returns
        -------
        float
            Optimal alpha (EER threshold)
        """
        scores_legit    = [self._mean_distance(x) for x in X_legit]
        scores_impost   = [self._mean_distance(x) for x in X_impostors]

        # Build binary labels: 1 = legitimate, 0 = impostor
        y_true  = np.array([1] * len(scores_legit) + [0] * len(scores_impost))
        # Negate distance so that higher score = more likely legitimate
        y_score = -np.array(scores_legit + scores_impost)

        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        fnr = 1 - tpr

        # EER is where FPR ≈ FNR
        eer_idx = np.argmin(np.abs(fpr - fnr))
        optimal_alpha = -thresholds[eer_idx]   # negate back to distance
        self.alpha = optimal_alpha
        return optimal_alpha

    def _mean_distance(self, x: np.ndarray) -> float:
        x = np.array(x).reshape(1, -1)
        distances, _ = self._knn.kneighbors(x, n_neighbors=min(self.k, len(self._reference)))
        return float(distances.mean())


# ------------------------------------------------------------------
# Evaluation utilities (operate across multiple users)
# ------------------------------------------------------------------

def evaluate_system(classifiers: Dict[str, "SoundLockClassifier"],
                    X_test: Dict[str, np.ndarray]) -> Dict:
    """
    Evaluate the full authentication system across all enrolled users.

    Parameters
    ----------
    classifiers : dict
        Mapping of user_id -> SoundLockClassifier
    X_test : dict
        Mapping of user_id -> feature matrix of test samples

    Returns
    -------
    dict with keys: FAR, FRR, EER, F1, confusion_matrix
    """
    all_true = []
    all_pred = []

    for true_user, X in X_test.items():
        for x in X:
            for enrolled_user, clf in classifiers.items():
                accepted, _ = clf.authenticate(x)
                predicted_legit = accepted and (enrolled_user == true_user)
                gt_legit = (enrolled_user == true_user)
                all_true.append(int(gt_legit))
                all_pred.append(int(accepted))

    all_true = np.array(all_true)
    all_pred = np.array(all_pred)

    tn, fp, fn, tp = confusion_matrix(all_true, all_pred, labels=[0, 1]).ravel()

    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0   # False Acceptance Rate
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0   # False Rejection Rate
    eer = (far + frr) / 2
    f1  = f1_score(all_true, all_pred, zero_division=0)

    return {
        "FAR":              round(far * 100, 4),
        "FRR":              round(frr * 100, 4),
        "EER":              round(eer * 100, 4),
        "F1":               round(f1, 4),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }
