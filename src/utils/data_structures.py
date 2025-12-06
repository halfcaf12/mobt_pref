from dataclasses import dataclass
from typing import Dict, Any
import numpy as np


@dataclass
class PairwiseData:
    X: np.ndarray              # (M, d)
    user_ids: np.ndarray       # (T,)
    i_idx: np.ndarray          # (T,)
    k_idx: np.ndarray          # (T,)
    y: np.ndarray              # (T,) in {0,1}, 1 if i_idx preferred over k_idx
    n_users: int
    env_name: str
    meta: Dict[str, Any]


def make_empty_pairwise(M: int, d: int, n_users: int, env_name: str, X: np.ndarray, meta=None) -> PairwiseData:
    if meta is None:
        meta = {}
    return PairwiseData(
        X=X,
        user_ids=np.zeros(0, dtype=np.int32),
        i_idx=np.zeros(0, dtype=np.int32),
        k_idx=np.zeros(0, dtype=np.int32),
        y=np.zeros(0, dtype=np.int8),
        n_users=n_users,
        env_name=env_name,
        meta=meta,
    )


def append_comparisons(data: PairwiseData,
                       user_ids: np.ndarray,
                       i_idx: np.ndarray,
                       k_idx: np.ndarray,
                       y: np.ndarray) -> PairwiseData:
    """Return a new PairwiseData with appended comparisons."""
    return PairwiseData(
        X=data.X,
        user_ids=np.concatenate([data.user_ids, user_ids]),
        i_idx=np.concatenate([data.i_idx, i_idx]),
        k_idx=np.concatenate([data.k_idx, k_idx]),
        y=np.concatenate([data.y, y]),
        n_users=data.n_users,
        env_name=data.env_name,
        meta=data.meta,
    )
