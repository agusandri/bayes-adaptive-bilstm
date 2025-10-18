# data_generation.py
import numpy as np

def generate_synthetic_data(n_samples=571, n_positive=457, sequence_length=20, n_features=5, seed=42):
    """
    Menghasilkan data sintetis X dan y.
    Return:
        X: np.array shape (n_samples, sequence_length, n_features), dtype float32
        y: np.array shape (n_samples,), values 0 or 1
    """
    rng = np.random.RandomState(seed)
    # Buat label terurut lalu acak bersama X
    y = np.array([1] * n_positive + [0] * (n_samples - n_positive))
    if len(y) != n_samples:
        raise ValueError("n_positive tidak sesuai dengan n_samples")

    X = rng.rand(n_samples, sequence_length, n_features).astype('float32')

    # Shuffle konsisten
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]
