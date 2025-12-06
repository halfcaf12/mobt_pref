import numpy as np
from typing import Dict, Any

from sklearn.metrics import adjusted_rand_score
from models.mobt import MoBTModel


def mode_separation_cosine(mobt: MoBTModel) -> float:
    """
    Cosine similarity between the two MoBT components.
    """
    theta1 = mobt.theta_[0]
    theta2 = mobt.theta_[1]
    num = float(theta1 @ theta2)
    den = float((np.linalg.norm(theta1) * np.linalg.norm(theta2)) + 1e-9)
    return num / den


def ari_user_modes(
    mobt: MoBTModel,
    p_users_true: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """
    ARI between true user-dominant mode (p_user >= threshold -> 1, else 0)
    and MoBT responsibilities argmax_g gamma_{i,g}.
    Only meaningful for two-selves-style environments.
    """
    assert p_users_true.shape[0] == mobt.n_users
    true_labels = (p_users_true >= threshold).astype(int)
    pred_labels = np.argmax(mobt.gamma_, axis=1)
    return float(adjusted_rand_score(true_labels, pred_labels))


def contradiction_flag(
    cycle_rate_value: float,
    mode_cosine: float,
    cycle_thresh: float = 1e-3,
    cos_thresh: float = 0.95,
) -> int:
    """
    Simple heuristic flag for 'nontrivial contradictions':
    either nontrivial cycles OR well-separated MoBT modes.
    """
    has_cycles = cycle_rate_value > cycle_thresh
    well_separated = abs(mode_cosine) < cos_thresh
    return int(has_cycles or well_separated)
