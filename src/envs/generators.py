import numpy as np
from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class BaseEnvironment:
    X: np.ndarray
    n_users: int
    env_name: str
    meta: Dict[str, Any]

    def sample_preference(self, user_id: int, i: int, k: int, rng: np.random.Generator) -> int:
        raise NotImplementedError

    def true_best_item(self):
        raise NotImplementedError


@dataclass
class SingleBTEnvironment(BaseEnvironment):
    theta: np.ndarray  # (d,)

    def sample_preference(self, user_id: int, i: int, k: int, rng: np.random.Generator) -> int:
        phi = self.X[i] - self.X[k]
        logit = float(self.theta @ phi)
        p = 1.0 / (1.0 + np.exp(-logit))
        return int(rng.random() < p)  # 1 => i preferred, 0 => k

    def true_best_item(self):
        scores = self.X @ self.theta
        return int(np.argmax(scores)), scores


@dataclass
class TwoSelvesEnvironment(BaseEnvironment):
    theta_A: np.ndarray
    theta_B: np.ndarray
    p_users: np.ndarray  # (n_users,) mixing prob for mode A

    def sample_preference(self, user_id: int, i: int, k: int, rng: np.random.Generator) -> int:
        # choose latent self
        use_A = rng.random() < self.p_users[user_id]
        theta = self.theta_A if use_A else self.theta_B
        phi = self.X[i] - self.X[k]
        logit = float(theta @ phi)
        p = 1.0 / (1.0 + np.exp(-logit))
        return int(rng.random() < p)

    def true_best_items(self):
        scores_A = self.X @ self.theta_A
        scores_B = self.X @ self.theta_B
        jA = int(np.argmax(scores_A))
        jB = int(np.argmax(scores_B))
        return (jA, jB), (scores_A, scores_B)


@dataclass
class CloningEnvironment(TwoSelvesEnvironment):
    """Same sampling as TwoSelves; X already contains clones."""
    pass


def generate_items(M: int, d: int, rng: np.random.Generator) -> np.ndarray:
    X = rng.normal(size=(M, d))
    # Optional norm clipping
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    mask = norms[:, 0] > 3.0
    X[mask] = X[mask] * (3.0 / norms[mask])
    return X.astype(np.float32)


def generate_env_A_single_bt(M: int,
                             d: int,
                             n_users: int,
                             seed: int = 0) -> SingleBTEnvironment:
    rng = np.random.default_rng(seed)
    X = generate_items(M, d, rng)
    theta = rng.normal(size=d)
    env = SingleBTEnvironment(
        X=X,
        n_users=n_users,
        env_name="A_single_bt",
        meta={"seed": seed},
        theta=theta.astype(np.float32),
    )
    return env


def generate_env_B_two_selves(M: int,
                              d: int,
                              n_users: int,
                              s: float = 2.0,
                              alpha: float = 1.0,
                              seed: int = 0) -> TwoSelvesEnvironment:
    rng = np.random.default_rng(seed)
    X = generate_items(M, d, rng)
    theta_A = rng.normal(size=d)
    delta = rng.normal(size=d)
    theta_B = theta_A + s * delta
    # normalize norms to similar scale
    for t in (theta_A, theta_B):
        norm = np.linalg.norm(t)
        if norm > 0:
            t /= norm
    # user-level mixing weights from Beta(alpha, alpha)
    p_users = rng.beta(alpha, alpha, size=n_users)
    env = TwoSelvesEnvironment(
        X=X.astype(np.float32),
        n_users=n_users,
        env_name="B_two_selves",
        meta={"seed": seed, "s": s, "alpha": alpha},
        theta_A=theta_A.astype(np.float32),
        theta_B=theta_B.astype(np.float32),
        p_users=p_users.astype(np.float32),
    )
    return env


def generate_env_C_cloning(M: int,
                           d: int,
                           n_users: int,
                           s: float = 2.0,
                           alpha: float = 1.0,
                           n_anchors: int = 5,
                           clones_per_anchor: int = 2,
                           clone_sigma: float = 0.05,
                           seed: int = 0) -> CloningEnvironment:
    rng = np.random.default_rng(seed)
    base_M = M - n_anchors * clones_per_anchor
    if base_M <= 0:
        raise ValueError("M too small for cloning configuration.")
    X_base = generate_items(base_M, d, rng)
    anchor_idx = rng.choice(base_M, size=n_anchors, replace=False)
    clones = []
    for a in anchor_idx:
        for _ in range(clones_per_anchor):
            clones.append(X_base[a] + rng.normal(scale=clone_sigma, size=d))
    X = np.concatenate([X_base, np.stack(clones, axis=0)], axis=0)
    theta_A = rng.normal(size=d)
    delta = rng.normal(size=d)
    theta_B = theta_A + s * delta
    for t in (theta_A, theta_B):
        norm = np.linalg.norm(t)
        if norm > 0:
            t /= norm
    p_users = rng.beta(alpha, alpha, size=n_users)
    env = CloningEnvironment(
        X=X.astype(np.float32),
        n_users=n_users,
        env_name="C_cloning",
        meta={"seed": seed, "s": s, "alpha": alpha,
              "n_anchors": n_anchors, "clones_per_anchor": clones_per_anchor},
        theta_A=theta_A.astype(np.float32),
        theta_B=theta_B.astype(np.float32),
        p_users=p_users.astype(np.float32),
    )
    return env
