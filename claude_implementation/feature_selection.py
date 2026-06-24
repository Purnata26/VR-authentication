"""
soundlock/feature_selection.py

Feature selection as a substitute for the paper's Fisher score
ranking (Section III-B). Two strategies are provided:

  1. MutualInfoSelector  — ranks features by mutual information
     with the identity label (analogous to Fisher score but
     label-driven rather than stimulus-driven)

  2. PCASelector         — reduces to principal components that
     explain a target variance threshold

Both expose a consistent fit/transform interface so they can
be swapped in the pipeline without changing downstream code.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing import List, Optional


class MutualInfoSelector:
    """
    Select the top-k features by mutual information with class labels.
    This mirrors the Fisher score approach in the paper: features
    that best separate users from each other are preferred.
    """

    def __init__(self, k: int = 10):
        """
        Parameters
        ----------
        k : int
            Number of top features to keep. Paper used top 20 out
            of 60 candidates; tune this to your feature count.
        """
        self.k = k
        self.selected_features_: Optional[List[str]] = None
        self.scores_: Optional[np.ndarray] = None
        self.scaler_ = StandardScaler()

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "MutualInfoSelector":
        """
        Compute mutual information scores and select top-k features.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix, shape (n_samples, n_features)
        y : np.ndarray
            User identity labels, shape (n_samples,)
        """
        X_scaled = self.scaler_.fit_transform(X)
        self.scores_ = mutual_info_classif(X_scaled, y, random_state=42)
        top_k_idx = np.argsort(self.scores_)[::-1][: self.k]
        self.selected_features_ = [X.columns[i] for i in top_k_idx]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.selected_features_ is None:
            raise RuntimeError("Call fit() before transform().")
        X_scaled = self.scaler_.transform(X)
        col_idx = [X.columns.get_loc(f) for f in self.selected_features_]
        return X_scaled[:, col_idx]

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def feature_ranking(self, feature_names: List[str]) -> pd.DataFrame:
        """Return a ranked DataFrame of features and their MI scores."""
        if self.scores_ is None:
            raise RuntimeError("Call fit() first.")
        df = pd.DataFrame({
            "feature": feature_names,
            "mutual_info_score": self.scores_,
        }).sort_values("mutual_info_score", ascending=False).reset_index(drop=True)
        df["selected"] = df["feature"].isin(self.selected_features_)
        return df


class PCASelector:
    """
    Reduce features to principal components that capture a target
    proportion of variance. Acts as an alternative to explicit
    feature selection when the feature space is correlated.
    """

    def __init__(self, variance_threshold: float = 0.95):
        """
        Parameters
        ----------
        variance_threshold : float
            Fraction of total variance to retain (0–1).
        """
        self.variance_threshold = variance_threshold
        self.scaler_ = StandardScaler()
        self.pca_: Optional[PCA] = None
        self.n_components_: Optional[int] = None

    def fit(self, X: pd.DataFrame, y: np.ndarray = None) -> "PCASelector":
        """
        Fit scaler and PCA.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix, shape (n_samples, n_features)
        y : ignored — kept for API consistency
        """
        X_scaled = self.scaler_.fit_transform(X)
        self.pca_ = PCA(n_components=self.variance_threshold, svd_solver="full")
        self.pca_.fit(X_scaled)
        self.n_components_ = self.pca_.n_components_
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.pca_ is None:
            raise RuntimeError("Call fit() before transform().")
        X_scaled = self.scaler_.transform(X)
        return self.pca_.transform(X_scaled)

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray = None) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def explained_variance(self) -> pd.DataFrame:
        """Return per-component explained variance ratios."""
        if self.pca_ is None:
            raise RuntimeError("Call fit() first.")
        return pd.DataFrame({
            "component": range(1, self.n_components_ + 1),
            "explained_variance_ratio": self.pca_.explained_variance_ratio_,
            "cumulative": np.cumsum(self.pca_.explained_variance_ratio_),
        })
