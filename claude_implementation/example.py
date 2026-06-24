"""
soundlock/example.py

End-to-end demonstration of the simplified SoundLock pipeline.
Uses synthetically generated pupil signals (since we have no
real data here), but the exact same code works with real data —
just swap generate_fake_data() with your own loader.

Expected data format
--------------------
    signals : list of 1-D np.ndarray
        Each array is a sequence of pupil size measurements in pixels,
        sampled at 200 Hz. Variable length across recordings is fine.
    labels  : list of str
        User identity for each recording (e.g., "user_01").

Run
---
    python -m soundlock.example
"""

import numpy as np
from sklearn.model_selection import train_test_split

from soundlock.pipeline import SoundLockPipeline


# ----------------------------------------------------------------------
# Synthetic data generator
# Replace this with your own data loader.
# ----------------------------------------------------------------------

def generate_fake_data(n_users: int = 10,
                       n_recordings_per_user: int = 20,
                       signal_length: int = 1800,   # 9 s at 200 Hz
                       fs: int = 200,
                       seed: int = 42) -> tuple:
    """
    Generate synthetic per-user pupil signals.

    Each user gets a unique baseline pupil size and response amplitude
    to simulate inter-subject variability. Gaussian noise + blink
    artifacts are added to simulate realistic measurements.
    """
    rng = np.random.default_rng(seed)
    signals, labels = [], []

    for u in range(n_users):
        user_id = f"user_{u:02d}"
        # Per-user "true" baseline and response amplitude
        baseline    = rng.uniform(20, 30)
        amplitude   = rng.uniform(2, 6)
        decay       = rng.uniform(0.3, 0.8)
        freq        = rng.uniform(0.5, 1.5)

        for _ in range(n_recordings_per_user):
            t = np.linspace(0, signal_length / fs, signal_length)
            # Simulate a damped oscillation around baseline
            signal = (
                baseline
                + amplitude * np.exp(-decay * t) * np.cos(2 * np.pi * freq * t)
                + rng.normal(0, 0.5, signal_length)
            )
            # Inject a few blink artifacts (zeros)
            blink_starts = rng.integers(0, signal_length - 20, size=3)
            for bs in blink_starts:
                blink_len = rng.integers(5, 20)
                signal[bs: bs + blink_len] = 0.0

            signals.append(signal)
            labels.append(user_id)

    return signals, labels


# ----------------------------------------------------------------------
# Main demonstration
# ----------------------------------------------------------------------

def main():
    print("=" * 60)
    print("SoundLock — Simplified Pipeline Demo")
    print("=" * 60)

    # 1. Load (or generate) data
    print("\n[Data] Generating synthetic pupil signals...")
    signals, labels = generate_fake_data(n_users=10,
                                         n_recordings_per_user=20)
    print(f"       {len(signals)} recordings, {len(set(labels))} users")
    print(f"       Signal length: {len(signals[0])} samples "
          f"({len(signals[0])/200:.1f} s at 200 Hz)")

    # 2. Train / test split (stratified by user)
    train_signals, test_signals, train_labels, test_labels = train_test_split(
        signals, labels,
        test_size=0.3,
        stratify=labels,
        random_state=42,
    )

    # 3. Build and fit the pipeline
    print("\n[Pipeline] Fitting with mutual_info feature selection...")
    pipe = SoundLockPipeline(
        selector="mutual_info",
        k_features=10,       # top-10 out of 17 statistical features
        k_neighbors=5,       # paper's optimal
        alpha=1.0,           # will be tuned by calibrate_thresholds()
        max_reference_size=50,
        sampling_rate=200,
    )
    pipe.fit(train_signals, train_labels, enrollment_fraction=0.7)

    # 4. Calibrate per-user thresholds via EER
    print("\n[Calibration] Finding optimal alpha per user...")
    alphas = pipe.calibrate_thresholds()
    for user, alpha in alphas.items():
        print(f"  {user}: alpha = {alpha:.4f}")

    # 5. Feature importance
    print("\n[Features] Top features by mutual information:")
    ranking = pipe.feature_importance()
    if ranking is not None:
        print(ranking.to_string(index=False))

    # 6. Evaluate on held-out test set
    print("\n[Evaluation] Running on test set...")
    results = pipe.evaluate(test_signals, test_labels)
    print("\n  Results:")
    print(f"    FAR  : {results['FAR']:.2f}%  (False Acceptance Rate)")
    print(f"    FRR  : {results['FRR']:.2f}%  (False Rejection Rate)")
    print(f"    EER  : {results['EER']:.2f}%  (Equal Error Rate)")
    print(f"    F1   : {results['F1']:.4f}")
    print(f"    TP={results['TP']}  FP={results['FP']}  "
          f"TN={results['TN']}  FN={results['FN']}")

    # 7. Single authentication example
    print("\n[Auth] Single authentication example:")
    test_user   = test_labels[0]
    test_signal = test_signals[0]
    result = pipe.authenticate(test_user, test_signal)
    print(f"  Claimed user : {result['claimed_user']}")
    print(f"  Distance     : {result['distance']:.4f}")
    print(f"  Accepted     : {result['accepted']}")

    # 8. Adaptive update on successful auth
    pipe.update(test_user, test_signal, successful=result["accepted"])
    print(f"  Reference set updated for {test_user}.")

    # 9. PCA variant for comparison
    print("\n[Pipeline] Fitting with PCA feature selection (95% variance)...")
    pipe_pca = SoundLockPipeline(
        selector="pca",
        pca_variance=0.95,
        k_neighbors=5,
        alpha=1.0,
        sampling_rate=200,
    )
    pipe_pca.fit(train_signals, train_labels)
    pipe_pca.calibrate_thresholds()
    results_pca = pipe_pca.evaluate(test_signals, test_labels)
    print(f"  FAR={results_pca['FAR']:.2f}%  "
          f"FRR={results_pca['FRR']:.2f}%  "
          f"EER={results_pca['EER']:.2f}%  "
          f"F1={results_pca['F1']:.4f}")
    print(f"  PCA retained {pipe_pca.selector_.n_components_} components.")

    print("\nDone.")


if __name__ == "__main__":
    main()
