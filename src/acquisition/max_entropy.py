import numpy as np
from typing import Tuple
from models.bt import BTModel


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def select_max_entropy_batch(X: np.ndarray,
                             bt_model: BTModel,
                             n_users: int,
                             batch_size: int,
                             candidate_pool_size: int,
                             rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    M, d = X.shape
    # sample candidate pairs and users
    user_ids = rng.integers(0, n_users, size=candidate_pool_size, dtype=np.int32)
    i_idx = np.zeros(candidate_pool_size, dtype=np.int32)
    k_idx = np.zeros(candidate_pool_size, dtype=np.int32)

    for c in range(candidate_pool_size):
        i = rng.integers(0, M)
        k = rng.integers(0, M - 1)
        if k >= i:
            k += 1
        i_idx[c] = i
        k_idx[c] = k

    p = bt_model.predict_proba_pairs(X, i_idx, k_idx)
    H = _entropy(p)
    top = np.argsort(-H)[:batch_size]  # highest entropy
    return user_ids[top], i_idx[top], k_idx[top]
