import os
import argparse
from typing import List, Dict, Any

import numpy as np
import pandas as pd

from envs.generators import (
    generate_env_A_single_bt,
    generate_env_B_two_selves,
    generate_env_C_cloning,
)
from utils.data_structures import make_empty_pairwise, append_comparisons, PairwiseData
from acquisition.random import sample_random_batch
from acquisition.max_entropy import select_max_entropy_batch
from acquisition.mix_d_opt import select_mix_d_opt_batch
from models.bt import BTModel
from models.mobt import MoBTModel
from diagnostics.cycles import cycle_rate
from diagnostics.misfit import bt_training_nll
from metrics.prediction import prediction_metrics_bt, prediction_metrics_mobt
from metrics.regret import (
    simple_regret_single,
    simple_regret_two_modes,
    simple_regret_mobt_components,
)
from metrics.structure import mode_separation_cosine, ari_user_modes, contradiction_flag


def build_env(env_name: str, seed: int) -> Any:
    M = 50
    d = 8
    n_users = 100

    if env_name == "A_single_bt":
        return generate_env_A_single_bt(M=M, d=d, n_users=n_users, seed=seed)
    elif env_name == "B_two_selves":
        return generate_env_B_two_selves(M=M, d=d, n_users=n_users,
                                         s=2.0, alpha=1.0, seed=seed)
    elif env_name == "C_cloning":
        return generate_env_C_cloning(M=M, d=d, n_users=n_users,
                                      s=2.0, alpha=1.0,
                                      n_anchors=5, clones_per_anchor=2,
                                      clone_sigma=0.05, seed=seed)
    else:
        raise ValueError(f"Unknown env_name: {env_name}")


def sample_test_set(env: Any,
                    T_test: int,
                    rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """
    Independent test comparisons from the environment using random pairs/users.
    """
    X = env.X
    M, d = X.shape
    n_users = env.n_users

    user_ids = rng.integers(0, n_users, size=T_test, dtype=np.int32)
    i_idx = np.zeros(T_test, dtype=np.int32)
    k_idx = np.zeros(T_test, dtype=np.int32)
    y = np.zeros(T_test, dtype=np.int8)

    for t in range(T_test):
        i = rng.integers(0, M)
        k = rng.integers(0, M - 1)
        if k >= i:
            k += 1
        i_idx[t] = i
        k_idx[t] = k
        y[t] = env.sample_preference(int(user_ids[t]), int(i_idx[t]), int(k_idx[t]), rng)

    return dict(user_ids=user_ids, i_idx=i_idx, k_idx=k_idx, y=y)


def evaluate_bt(env: Any,
                data: PairwiseData,
                bt: BTModel,
                test: Dict[str, np.ndarray]) -> Dict[str, Any]:
    X = env.X
    # Prediction metrics on test set
    pred = prediction_metrics_bt(bt, X, test["i_idx"], test["k_idx"], test["y"])

    # Regret
    if hasattr(env, "theta_A") and hasattr(env, "theta_B"):
        R = simple_regret_two_modes(
            theta_hat=bt.theta_,
            theta_A=env.theta_A,
            theta_B=env.theta_B,
            X=X,
            w_A=0.5,
            w_B=0.5,
        )
    else:
        R = simple_regret_single(bt.theta_, env.theta, X)

    return {
        "bt_nll_test": pred["nll"],
        "bt_auc_test": pred["auc"],
        "bt_simple_regret": R,
    }


def evaluate_mobt(env: Any,
                  data: PairwiseData,
                  mobt: MoBTModel,
                  test: Dict[str, np.ndarray]) -> Dict[str, Any]:
    X = env.X
    # Prediction metrics
    pred = prediction_metrics_mobt(
        mobt,
        X,
        test["user_ids"],
        test["i_idx"],
        test["k_idx"],
        test["y"],
    )

    # Mixture utility vector
    theta_mix = mobt.alpha_[0] * mobt.theta_[0] + mobt.alpha_[1] * mobt.theta_[1]

    # Regret
    if hasattr(env, "theta_A") and hasattr(env, "theta_B"):
        R = simple_regret_mobt_components(
            theta_mobt=theta_mix,
            theta_A=env.theta_A,
            theta_B=env.theta_B,
            X=X,
            w_A=0.5,
            w_B=0.5,
        )
    else:
        # Single BT-style true env: compare vs single theta
        R = simple_regret_single(theta_mix, env.theta, X)

    # Structure metrics (only meaningful when env has p_users)
    if hasattr(env, "p_users"):
        ari = ari_user_modes(mobt, env.p_users)
    else:
        ari = float("nan")

    mode_cos = mode_separation_cosine(mobt)

    return {
        "mobt_nll_test": pred["nll"],
        "mobt_auc_test": pred["auc"],
        "mobt_simple_regret": R,
        "mobt_alpha_0": float(mobt.alpha_[0]),
        "mobt_alpha_1": float(mobt.alpha_[1]),
        "mobt_mode_cosine": mode_cos,
        "mobt_ari_user_modes": ari,
    }


def run_single_experiment(
    env_name: str,
    policy: str,
    seed: int,
    T_total: int,
    batch_size: int,
    checkpoint_every: int,
    warmup_random: int,
    T_test: int,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    env = build_env(env_name, seed)
    X = env.X
    M, d = X.shape
    n_users = env.n_users

    # Initial empty dataset
    data = make_empty_pairwise(M=M, d=d, n_users=n_users,
                               env_name=env.env_name, X=X)

    # Pre-sampled test set for the whole run
    test = sample_test_set(env, T_test=T_test, rng=rng)

    # Models
    bt = BTModel(d=d, C=1.0, max_iter=500)
    mobt = MoBTModel(d=d, n_users=n_users, C=1.0,
                     max_em_iter=30, random_state=seed)

    results: List[Dict[str, Any]] = []

    T_done = 0
    next_checkpoint = checkpoint_every

    while T_done < T_total:
        this_batch = min(batch_size, T_total - T_done)

        # Choose acquisition
        if T_done < warmup_random or policy == "random":
            user_ids, i_idx, k_idx = sample_random_batch(
                M, n_users, this_batch, rng)
        else:
            # We have some data; ensure BT/MoBT are fitted if needed
            if policy == "max_ent":
                bt.fit(X, data.i_idx, data.k_idx, data.y)
                user_ids, i_idx, k_idx = select_max_entropy_batch(
                    X, bt, n_users,
                    batch_size=this_batch,
                    candidate_pool_size=5000,
                    rng=rng,
                )
            elif policy == "mix_d_opt":
                # fit BT & MoBT first
                bt.fit(X, data.i_idx, data.k_idx, data.y)
                mobt.fit(X, data.user_ids, data.i_idx, data.k_idx, data.y)
                user_ids, i_idx, k_idx = select_mix_d_opt_batch(
                    X=X,
                    mobt=mobt,
                    n_users=n_users,
                    user_ids_hist=data.user_ids,
                    i_idx_hist=data.i_idx,
                    k_idx_hist=data.k_idx,
                    y_hist=data.y,
                    batch_size=this_batch,
                    candidate_pool_size=5000,
                    rng=rng,
                )
            else:
                raise ValueError(f"Unknown policy: {policy}")

        # Query environment for labels
        y = np.zeros(this_batch, dtype=np.int8)
        for t in range(this_batch):
            y[t] = env.sample_preference(
                int(user_ids[t]), int(i_idx[t]), int(k_idx[t]), rng)

        data = append_comparisons(data, user_ids, i_idx, k_idx, y)
        T_done += this_batch

        # Checkpoints
        if T_done >= next_checkpoint or T_done == T_total:
            # Fit models on full current dataset
            bt.fit(X, data.i_idx, data.k_idx, data.y)
            try:
                mobt.fit(X, data.user_ids, data.i_idx, data.k_idx, data.y)
            except Exception:
                # In rare degenerate cases, skip MoBT
                mobt = MoBTModel(d=d, n_users=n_users, C=1.0,
                                 max_em_iter=30, random_state=seed)

            # Diagnostics
            cyc = cycle_rate(data)
            nll_bt_train = bt_training_nll(bt, data)
            mode_cos = mode_separation_cosine(mobt)
            flag_contrad = contradiction_flag(cyc, mode_cos)

            # Evaluations
            bt_eval = evaluate_bt(env, data, bt, test)
            mobt_eval = evaluate_mobt(env, data, mobt, test)

            row: Dict[str, Any] = {
                "env": env_name,
                "policy": policy,
                "seed": seed,
                "T_done": T_done,
                "cycle_rate": cyc,
                "bt_nll_train": nll_bt_train,
                "contradiction_flag": flag_contrad,
            }
            row.update(bt_eval)
            row.update(mobt_eval)
            results.append(row)

            next_checkpoint += checkpoint_every

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="B_two_selves",
                        choices=["A_single_bt", "B_two_selves", "C_cloning"])
    parser.add_argument("--policy", type=str, default="mix_d_opt",
                        choices=["random", "max_ent", "mix_d_opt"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--T_total", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--checkpoint_every", type=int, default=500)
    parser.add_argument("--warmup_random", type=int, default=500)
    parser.add_argument("--T_test", type=int, default=2000)
    parser.add_argument("--output_dir", type=str, default="logs")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    results = run_single_experiment(
        env_name=args.env,
        policy=args.policy,
        seed=args.seed,
        T_total=args.T_total,
        batch_size=args.batch_size,
        checkpoint_every=args.checkpoint_every,
        warmup_random=args.warmup_random,
        T_test=args.T_test,
    )

    df = pd.DataFrame(results)
    out_path = os.path.join(
        args.output_dir,
        f"results_{args.env}_{args.policy}_seed{args.seed}.csv",
    )
    df.to_csv(out_path, index=False)
    print(f"Saved results to {out_path}")
    print(df.tail())
    

if __name__ == "__main__":
    main()
