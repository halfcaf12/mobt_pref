import numpy as np
from sklearn.linear_model import LogisticRegression


class BTModel:
    """
    Single global BT model: logistic regression on phi = x_i - x_k.
    """
    def __init__(self, d: int, C: float = 1.0, max_iter: int = 200):
        self.d = d
        self.C = C
        self.max_iter = max_iter
        self._clf = LogisticRegression(
            penalty="l2",
            C=self.C,
            fit_intercept=False,
            solver="lbfgs",
            max_iter=self.max_iter,
        )
        self.theta_ = None

    def fit(self,
            X: np.ndarray,
            i_idx: np.ndarray,
            k_idx: np.ndarray,
            y: np.ndarray,
            sample_weight: np.ndarray = None) -> None:
        phi = X[i_idx] - X[k_idx]  # (T, d)
        self._clf.fit(phi, y, sample_weight=sample_weight)
        self.theta_ = self._clf.coef_.reshape(-1)

    def predict_proba_pairs(self,
                            X: np.ndarray,
                            i_idx: np.ndarray,
                            k_idx: np.ndarray) -> np.ndarray:
        phi = X[i_idx] - X[k_idx]
        logits = phi @ self.theta_
        probs = 1.0 / (1.0 + np.exp(-logits))
        return probs

    def utilities(self, X: np.ndarray) -> np.ndarray:
        return X @ self.theta_
