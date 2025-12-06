import numpy as np
from typing import Optional, Dict, Any

from sklearn.metrics import roc_auc_score
from models.bt import BTModel
from models.mobt import MoBTModel


def prediction_metrics_bt(
    bt: BTModel,
    X: np.ndarray,
    i_idx: np.ndarray,
    k_idx: np.ndarray,
    y: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute NLL and AUC for BT on a set of pairwise comparisons.
    """
    if len(y) == 0:
        return {"nll": float("nan"), "auc": float("nan")}

    p = bt.predict_proba_pairs(X, i_idx, k_idx)
    p = np.clip(p, 1e-9, 1 - 1e-9)

    ll = y * np.log(p) + (1 - y) * np.log(1 - p)
    nll = float(-ll.mean())

    try:
        if len(np.unique(y)) == 1:
            auc = float("nan")
        else:
            auc = float(roc_auc_score(y, p))
    except Exception:
        auc = float("nan")

    return {"nll": nll, "auc": auc}


def prediction_metrics_mobt(
    mobt: MoBTModel,
    X: np.ndarray,
    user_ids: np.ndarray,
    i_idx: np.ndarray,
    k_idx: np.ndarray,
    y: np.ndarray,
) -> Dict[str, Any]:
    """
    NLL and AUC for MoBT on pairwise comparisons (user-aware).
    """
    if len(y) == 0:
        return {"nll": float("nan"), "auc": float("nan")}

    p = mobt.predict_proba_pairs(X, user_ids, i_idx, k_idx)
    p = np.clip(p, 1e-9, 1 - 1e-9)

    ll = y * np.log(p) + (1 - y) * np.log(1 - p)
    nll = float(-ll.mean())

    try:
        if len(np.unique(y)) == 1:
            auc = float("nan")
        else:
            auc = float(roc_auc_score(y, p))
    except Exception:
        auc = float("nan")

    return {"nll": nll, "auc": auc}
