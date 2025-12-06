import numpy as np
from typing import Tuple
from models.mobt import MoBTModel


def compute_mixture_information(X: np.ndarray,
                                mobt: MoBTModel,
                                user_ids: np.ndarray,
                                i_idx: np.ndarray,
                                k_idx: np.ndarray,
                                y: np.ndarray,
                                ridge: float = 1e-3) -> np.ndarray:
    """
    I_mix = sum_{t,g} gamma_{u_t,g} * p_tg(1-p_tg) * phi_t phi_t^T
    """
    phi = X[i_idx] - X[k_idx]  # (T, d)
    T, d = phi.shape
    I = np.zeros((d, d), dtype=np.float64)
    # gamma_[u, g]
    for g in range(2):
        theta_g = mobt.theta_[g]
        logits = phi @ theta_g
        p = 1.0 / (1.0 + np.exp(-logits))
        var = p * (1 - p)
        w = mobt.gamma_[user_ids, g] * var  # (T,)
        # accumulate
        for t in range(T):
            I += w[t] * np.outer(phi[t], phi[t])
    I += ridge * np.eye(d)
    return I


def select_mix_d_opt_batch(X: np.ndarray,
                           mobt: MoBTModel,
                           n_users: int,
                           user_ids_hist: np.ndarray,
                           i_idx_hist: np.ndarray,
                           k_idx_hist: np.ndarray,
                           y_hist: np.ndarray,
                           batch_size: int,
                           candidate_pool_size: int,
                           rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mixture-aware D-opt: s_{jk} = w_mix * phi^T I^{-1} phi.
    For simplicity, users for candidate pairs are chosen uniformly at random.
    """
    M, d = X.shape
    if len(y_hist) == 0:
        raise ValueError("Need some history for Fisher information.")

    I_mix = compute_mixture_information(X, mobt, user_ids_hist, i_idx_hist, k_idx_hist, y_hist)
    I_inv = np.linalg.inv(I_mix)

    # candidate pool
    user_ids = rng.integers(0, n_users, size=candidate_pool_size, dtype=np.int32)
    i_idx = np.zeros(candidate_pool_size, dtype=np.int32)
    k_idx = np.zeros(candidate_pool_size, dtype=np.int32)
    scores = np.zeros(candidate_pool_size, dtype=np.float64)

    for c in range(candidate_pool_size):
        i = rng.integers(0, M)
        k = rng.integers(0, M - 1)
        if k >= i:
            k += 1
        i_idx[c] = i
        k_idx[c] = k
        phi = X[i] - X[k]
        # mixture variance for this user
        u = user_ids[c]
        w_mix = 0.0
        for g in range(2):
            theta_g = mobt.theta_[g]
            logit = float(phi @ theta_g)
            p = 1.0 / (1.0 + np.exp(-logit))
            var = p * (1 - p)
            w_mix += float(mobt.gamma_[u, g]) * var
        scores[c] = w_mix * float(phi @ (I_inv @ phi))

    top = np.argsort(-scores)[:batch_size]
    return user_ids[top], i_idx[top], k_idx[top]
