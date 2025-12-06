import numpy as np


def simple_regret_single(theta_hat: np.ndarray,
                         theta_true: np.ndarray,
                         X: np.ndarray) -> float:
    """
    Simple regret: u_true(best_true) - u_true(best_hat)
    under a single true utility.
    """
    u_true = X @ theta_true
    j_star = int(np.argmax(u_true))
    u_hat = X @ theta_hat
    j_hat = int(np.argmax(u_hat))
    return float(u_true[j_star] - u_true[j_hat])


def simple_regret_two_modes(theta_hat: np.ndarray,
                            theta_A: np.ndarray,
                            theta_B: np.ndarray,
                            X: np.ndarray,
                            w_A: float = 0.5,
                            w_B: float = 0.5) -> float:
    """
    Simple regret under an aggregate of two true modes:
    R = w_A * R_A + w_B * R_B, where
    R_g = u_g(best_g) - u_g(best_hat).
    """
    u_A = X @ theta_A
    u_B = X @ theta_B
    jA = int(np.argmax(u_A))
    jB = int(np.argmax(u_B))

    u_hat = X @ theta_hat
    j_hat = int(np.argmax(u_hat))

    R_A = float(u_A[jA] - u_A[j_hat])
    R_B = float(u_B[jB] - u_B[j_hat])
    return w_A * R_A + w_B * R_B


def simple_regret_mobt_components(theta_mobt: np.ndarray,
                                  theta_A: np.ndarray,
                                  theta_B: np.ndarray,
                                  X: np.ndarray,
                                  w_A: float = 0.5,
                                  w_B: float = 0.5) -> float:
    """
    Same as above but for a given MoBT mixture utility vector.
    """
    return simple_regret_two_modes(theta_mobt, theta_A, theta_B, X, w_A, w_B)
