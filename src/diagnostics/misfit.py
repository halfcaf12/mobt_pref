import numpy as np
from utils.data_structures import PairwiseData
from models.bt import BTModel


def bt_training_nll(bt: BTModel, data: PairwiseData) -> float:
    """
    Negative log-likelihood on training data under single BT.
    """
    X = data.X
    i_idx = data.i_idx
    k_idx = data.k_idx
    y = data.y
    if len(y) == 0:
        return float("nan")

    p = bt.predict_proba_pairs(X, i_idx, k_idx)
    p = np.clip(p, 1e-9, 1 - 1e-9)
    ll = y * np.log(p) + (1 - y) * np.log(1 - p)
    return float(-ll.mean())
