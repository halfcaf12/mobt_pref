import numpy as np
from sklearn.linear_model import LogisticRegression


def _log_sigmoid(z: np.ndarray) -> np.ndarray:
    # log(sigmoid(z)) = -softplus(-z)
    return -np.logaddexp(0.0, -z)


def _log_one_minus_sigmoid(z: np.ndarray) -> np.ndarray:
    # log(1 - sigmoid(z)) = -softplus(z)
    return -np.logaddexp(0.0, z)


class MoBTModel:
    """
    Two-component mixture-of-BT with user-level responsibilities and EM.
    """
    def __init__(self,
                 d: int,
                 n_users: int,
                 C: float = 1.0,
                 max_em_iter: int = 50,
                 tol: float = 1e-4,
                 alpha_min: float = 0.05,
                 random_state: int = 0):
        self.d = d
        self.n_users = n_users
        self.C = C
        self.max_em_iter = max_em_iter
        self.tol = tol
        self.alpha_min = alpha_min
        self.rng = np.random.default_rng(random_state)

        self.theta_ = np.zeros((2, d), dtype=np.float32)
        self.alpha_ = np.array([0.5, 0.5], dtype=np.float32)
        self.gamma_ = np.full((n_users, 2), 0.5, dtype=np.float32)

    def _init_params(self,
                     X: np.ndarray,
                     i_idx: np.ndarray,
                     k_idx: np.ndarray,
                     y: np.ndarray) -> None:
        # simple BT fit for initialization
        from .bt import BTModel
        bt = BTModel(d=self.d, C=self.C, max_iter=200)
        if len(y) >= 10:
            bt.fit(X, i_idx, k_idx, y)
            theta0 = bt.theta_
        else:
            theta0 = self.rng.normal(size=self.d)

        eps = self.rng.normal(scale=0.1, size=self.d)
        self.theta_[0] = (theta0 + eps).astype(np.float32)
        self.theta_[1] = (theta0 - eps).astype(np.float32)
        # user responsibilities in [0.3, 0.7]
        gamma1 = self.rng.uniform(0.3, 0.7, size=self.n_users)
        self.gamma_[:, 0] = gamma1
        self.gamma_[:, 1] = 1.0 - gamma1
        self.alpha_ = self.gamma_.mean(axis=0).astype(np.float32)

    def fit(self,
            X: np.ndarray,
            user_ids: np.ndarray,
            i_idx: np.ndarray,
            k_idx: np.ndarray,
            y: np.ndarray) -> None:
        if len(y) == 0:
            raise ValueError("No data for MoBT fit.")
        self._init_params(X, i_idx, k_idx, y)

        phi = X[i_idx] - X[k_idx]  # (T, d)
        T = phi.shape[0]
        # precompute per-user indices
        user_indices = [[] for _ in range(self.n_users)]
        for t, u in enumerate(user_ids):
            user_indices[u].append(t)
        user_indices = [np.array(idx, dtype=np.int64) for idx in user_indices]

        prev_ll = -np.inf

        for em_iter in range(self.max_em_iter):
            # E-step: compute responsibilities gamma_{i,g}
            log_lik_tg = np.zeros((T, 2), dtype=np.float64)
            for g in range(2):
                logit_g = phi @ self.theta_[g]
                log_lik = np.where(
                    y == 1,
                    _log_sigmoid(logit_g),
                    _log_one_minus_sigmoid(logit_g),
                )
                log_lik_tg[:, g] = log_lik

            log_r = np.zeros((self.n_users, 2), dtype=np.float64)
            for i in range(self.n_users):
                idx = user_indices[i]
                if idx.size == 0:
                    log_r[i, :] = np.log(self.alpha_ + 1e-12)
                    continue
                # sum log-likelihoods for this user's samples
                ll_i = log_lik_tg[idx].sum(axis=0)  # (2,)
                log_r[i] = np.log(self.alpha_ + 1e-12) + ll_i

            # normalize per user
            log_r -= log_r.max(axis=1, keepdims=True)
            r = np.exp(log_r)
            gamma = r / r.sum(axis=1, keepdims=True)
            self.gamma_ = gamma.astype(np.float32)

            # M-step: weighted logistic regression for each component
            sample_weights = np.zeros((T, 2), dtype=np.float64)
            for t in range(T):
                u = user_ids[t]
                sample_weights[t] = self.gamma_[u]

            for g in range(2):
                w_g = sample_weights[:, g]
                # avoid degenerate component
                if w_g.sum() < 1e-6:
                    # reinitialize near the other component
                    other = 1 - g
                    self.theta_[g] = (self.theta_[other] +
                                      self.rng.normal(scale=0.1, size=self.d)).astype(np.float32)
                    continue
                clf = LogisticRegression(
                    penalty="l2",
                    C=self.C,
                    fit_intercept=False,
                    solver="lbfgs",
                    max_iter=200,
                )
                clf.fit(phi, y, sample_weight=w_g)
                self.theta_[g] = clf.coef_.reshape(-1).astype(np.float32)

            self.alpha_ = self.gamma_.mean(axis=0).astype(np.float32)

            # guard against collapse
            if np.any(self.alpha_ < self.alpha_min):
                # simple symmetric reinit
                theta_mean = self.theta_.mean(axis=0)
                eps = self.rng.normal(scale=0.1, size=self.d)
                self.theta_[0] = (theta_mean + eps).astype(np.float32)
                self.theta_[1] = (theta_mean - eps).astype(np.float32)
                self.gamma_[:] = 0.5
                self.alpha_[:] = 0.5

            # compute mixture log-likelihood for stopping
            ll = 0.0
            for t in range(T):
                log_probs = []
                for g in range(2):
                    logit = float(phi[t] @ self.theta_[g])
                    if y[t] == 1:
                        log_l = _log_sigmoid(logit)
                    else:
                        log_l = _log_one_minus_sigmoid(logit)
                    log_probs.append(np.log(self.alpha_[g] + 1e-12) + log_l)
                m = max(log_probs)
                ll += m + np.log(np.exp(log_probs[0]-m) + np.exp(log_probs[1]-m))
            ll = float(ll)

            if em_iter > 0 and (ll - prev_ll) / (abs(prev_ll) + 1e-9) < self.tol:
                break
            prev_ll = ll

    def predict_proba_pairs(self,
                            X: np.ndarray,
                            user_ids: np.ndarray,
                            i_idx: np.ndarray,
                            k_idx: np.ndarray) -> np.ndarray:
        """
        Mixture probability P(i preferred) given user responsibilities gamma.
        """
        phi = X[i_idx] - X[k_idx]
        T = phi.shape[0]
        probs = np.zeros(T, dtype=np.float64)
        for g in range(2):
            logits = phi @ self.theta_[g]
            p_g = 1.0 / (1.0 + np.exp(-logits))
            probs += self.gamma_[user_ids, g] * p_g
        return probs

    def utilities_component(self, X: np.ndarray, g: int) -> np.ndarray:
        return X @ self.theta_[g]

    def mixture_utilities(self, X: np.ndarray) -> np.ndarray:
        # average responsibilities across users as global mixture weights
        alpha = self.alpha_
        return X @ (alpha[0] * self.theta_[0] + alpha[1] * self.theta_[1])
