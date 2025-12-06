import numpy as np

from envs.generators import generate_env_B_two_selves
from utils.data_structures import make_empty_pairwise, append_comparisons
from acquisition.random import sample_random_batch
from acquisition.mix_d_opt import select_mix_d_opt_batch
from models.bt import BTModel
from models.mobt import MoBTModel
from diagnostics.cycles import cycle_rate
from diagnostics.misfit import bt_training_nll
from metrics.regret import simple_regret_two_modes, simple_regret_mobt_components


def run_sanity(seed: int = 0):
    rng = np.random.default_rng(seed)

    # Environment B: two-selves mixture
    M = 50
    d = 8
    n_users = 100
    env = generate_env_B_two_selves(M=M, d=d, n_users=n_users, s=2.0, alpha=1.0, seed=seed)
    X = env.X

    # Empty dataset
    data = make_empty_pairwise(M=M, d=d, n_users=n_users, env_name=env.env_name, X=X)

    # 1) Warm-up: random comparisons
    warmup_T = 500
    user_ids, i_idx, k_idx = sample_random_batch(M, n_users, warmup_T, rng)
    y = np.zeros(warmup_T, dtype=np.int8)
    for t in range(warmup_T):
        y[t] = env.sample_preference(int(user_ids[t]), int(i_idx[t]), int(k_idx[t]), rng)
    data = append_comparisons(data, user_ids, i_idx, k_idx, y)

    print(f"Warm-up comparisons: {len(data.y)}")

    # 2) Fit BT and MoBT
    bt = BTModel(d=d, C=1.0, max_iter=500)
    bt.fit(X, data.i_idx, data.k_idx, data.y)

    mobt = MoBTModel(d=d, n_users=n_users, C=1.0, max_em_iter=30, random_state=seed)
    mobt.fit(X, data.user_ids, data.i_idx, data.k_idx, data.y)

    # 3) One D-opt batch using MoBT
    dopt_batch_size = 200
    user_dopt, i_dopt, k_dopt = select_mix_d_opt_batch(
        X=X,
        mobt=mobt,
        n_users=n_users,
        user_ids_hist=data.user_ids,
        i_idx_hist=data.i_idx,
        k_idx_hist=data.k_idx,
        y_hist=data.y,
        batch_size=dopt_batch_size,
        candidate_pool_size=2000,
        rng=rng,
    )
    y_dopt = np.zeros(dopt_batch_size, dtype=np.int8)
    for t in range(dopt_batch_size):
        y_dopt[t] = env.sample_preference(int(user_dopt[t]), int(i_dopt[t]), int(k_dopt[t]), rng)

    data = append_comparisons(data, user_dopt, i_dopt, k_dopt, y_dopt)
    print(f"Total comparisons after D-opt batch: {len(data.y)}")

    # 4) Refit MoBT on enlarged dataset
    mobt.fit(X, data.user_ids, data.i_idx, data.k_idx, data.y)

    # 5) Diagnostics
    cyc = cycle_rate(data)
    nll_bt = bt_training_nll(bt, data)

    # 6) Regret metrics
    (jA, jB), (uA, uB) = env.true_best_items()
    print(f"True best items: A={jA}, B={jB}")

    # BT regret (aggregate two modes equally)
    R_bt = simple_regret_two_modes(
        theta_hat=bt.theta_,
        theta_A=env.theta_A,
        theta_B=env.theta_B,
        X=X,
        w_A=0.5,
        w_B=0.5,
    )

    # MoBT mixture decision: use mixture utilities induced by alpha
    theta_mixture = (mobt.alpha_[0] * mobt.theta_[0] + mobt.alpha_[1] * mobt.theta_[1])
    R_mobt = simple_regret_mobt_components(
        theta_mobt=theta_mixture,
        theta_A=env.theta_A,
        theta_B=env.theta_B,
        X=X,
        w_A=0.5,
        w_B=0.5,
    )

    print("=== Sanity check results ===")
    print(f"Cycle rate (approx): {cyc:.4f}")
    print(f"BT training NLL:     {nll_bt:.4f}")
    print(f"Simple regret BT:     {R_bt:.4f}")
    print(f"Simple regret MoBT:   {R_mobt:.4f}")
    print(f"MoBT alpha:           {mobt.alpha_}")
    print(f"MoBT mode separation (cosine):")
    num = mobt.theta_[0] @ mobt.theta_[1]
    den = (np.linalg.norm(mobt.theta_[0]) * np.linalg.norm(mobt.theta_[1]) + 1e-9)
    print(f"  cos(theta1, theta2) = {num/den:.4f}")


if __name__ == "__main__":
    run_sanity(seed=0)
