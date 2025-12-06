import os
import glob
import argparse
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_all_results(logs_dir: str) -> pd.DataFrame:
    pattern = os.path.join(logs_dir, "results_*.csv")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No result files found under {logs_dir} with pattern {pattern}")
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        dfs.append(df)
    all_df = pd.concat(dfs, ignore_index=True)
    return all_df


def aggregate_over_seeds(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate metrics over seeds for each env, policy, T_done.
    Computes mean and std for the main metrics.
    """
    metrics = [
        "bt_simple_regret",
        "mobt_simple_regret",
        "bt_nll_test",
        "mobt_nll_test",
        "bt_auc_test",
        "mobt_auc_test",
        "cycle_rate",
        "bt_nll_train",
        "mobt_mode_cosine",
        "mobt_ari_user_modes",
    ]

    agg_dict: Dict[str, List[Any]] = {}
    for m in metrics:
        agg_dict[f"{m}_mean"] = (m, "mean")
        agg_dict[f"{m}_std"] = (m, "std")

    grouped = df.groupby(["env", "policy", "T_done"])
    summary = grouped.agg(**agg_dict).reset_index()
    return summary


def plot_regret_curves(summary: pd.DataFrame, env: str, output_dir: str) -> None:
    df_env = summary[summary["env"] == env]

    policies = sorted(df_env["policy"].unique())
    fig, ax = plt.subplots(figsize=(6, 4))

    for policy in policies:
        df_p = df_env[df_env["policy"] == policy].sort_values("T_done")
        x = df_p["T_done"].values

        bt_mean = df_p["bt_simple_regret_mean"].values
        mobt_mean = df_p["mobt_simple_regret_mean"].values

        ax.plot(x, bt_mean, linestyle="-", marker="o", label=f"{policy} - BT")
        ax.plot(x, mobt_mean, linestyle="--", marker="x", label=f"{policy} - MoBT")

    ax.set_title(f"Simple regret vs T (env={env})")
    ax.set_xlabel("T_done (number of comparisons)")
    ax.set_ylabel("Simple regret")
    ax.legend()
    ax.grid(True, alpha=0.3)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"regret_{env}.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_nll_curves(summary: pd.DataFrame, env: str, output_dir: str) -> None:
    df_env = summary[summary["env"] == env]
    policies = sorted(df_env["policy"].unique())

    fig, ax = plt.subplots(figsize=(6, 4))

    for policy in policies:
        df_p = df_env[df_env["policy"] == policy].sort_values("T_done")
        x = df_p["T_done"].values

        bt_mean = df_p["bt_nll_test_mean"].values
        mobt_mean = df_p["mobt_nll_test_mean"].values

        ax.plot(x, bt_mean, linestyle="-", marker="o", label=f"{policy} - BT")
        ax.plot(x, mobt_mean, linestyle="--", marker="x", label=f"{policy} - MoBT")

    ax.set_title(f"Test NLL vs T (env={env})")
    ax.set_xlabel("T_done (number of comparisons)")
    ax.set_ylabel("Test NLL")
    ax.legend()
    ax.grid(True, alpha=0.3)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"nll_{env}.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_auc_curves(summary: pd.DataFrame, env: str, output_dir: str) -> None:
    df_env = summary[summary["env"] == env]
    policies = sorted(df_env["policy"].unique())

    fig, ax = plt.subplots(figsize=(6, 4))

    for policy in policies:
        df_p = df_env[df_env["policy"] == policy].sort_values("T_done")
        x = df_p["T_done"].values

        bt_mean = df_p["bt_auc_test_mean"].values
        mobt_mean = df_p["mobt_auc_test_mean"].values

        ax.plot(x, bt_mean, linestyle="-", marker="o", label=f"{policy} - BT")
        ax.plot(x, mobt_mean, linestyle="--", marker="x", label=f"{policy} - MoBT")

    ax.set_title(f"Test AUC vs T (env={env})")
    ax.set_xlabel("T_done (number of comparisons)")
    ax.set_ylabel("Test AUC")
    ax.legend()
    ax.grid(True, alpha=0.3)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"auc_{env}.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def scatter_cycle_vs_gain(df: pd.DataFrame, env: str, output_dir: str) -> None:
    """
    For each (policy, seed), take final T_done row and scatter
    cycle_rate vs (bt_simple_regret - mobt_simple_regret).
    """
    df_env = df[df["env"] == env]

    # final row per policy/seed
    idx = df_env.groupby(["policy", "seed"])["T_done"].idxmax()
    df_last = df_env.loc[idx].copy()

    df_last["regret_gain"] = df_last["bt_simple_regret"] - df_last["mobt_simple_regret"]

    fig, ax = plt.subplots(figsize=(6, 4))
    policies = sorted(df_last["policy"].unique())

    for policy in policies:
        sub = df_last[df_last["policy"] == policy]
        ax.scatter(
            sub["cycle_rate"],
            sub["regret_gain"],
            label=policy,
            alpha=0.7,
        )

    ax.axhline(0.0, linestyle=":", linewidth=1)
    ax.set_title(f"Cycle rate vs MoBT regret gain (env={env})")
    ax.set_xlabel("Cycle rate")
    ax.set_ylabel("Regret gain (BT - MoBT)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"scatter_cycle_vs_gain_{env}.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def scatter_ari_vs_gain(df: pd.DataFrame, env: str, output_dir: str) -> None:
    """
    For two-selves-style envs (B / C), plot MoBT ARI vs regret gain.
    """
    df_env = df[df["env"] == env]
    if "mobt_ari_user_modes" not in df_env.columns:
        return

    idx = df_env.groupby(["policy", "seed"])["T_done"].idxmax()
    df_last = df_env.loc[idx].copy()

    df_last["regret_gain"] = df_last["bt_simple_regret"] - df_last["mobt_simple_regret"]

    fig, ax = plt.subplots(figsize=(6, 4))
    policies = sorted(df_last["policy"].unique())

    for policy in policies:
        sub = df_last[df_last["policy"] == policy]
        ax.scatter(
            sub["mobt_ari_user_modes"],
            sub["regret_gain"],
            label=policy,
            alpha=0.7,
        )

    ax.axhline(0.0, linestyle=":", linewidth=1)
    ax.set_title(f"MoBT ARI vs regret gain (env={env})")
    ax.set_xlabel("MoBT ARI (user modes)")
    ax.set_ylabel("Regret gain (BT - MoBT)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"scatter_ari_vs_gain_{env}.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs_dir", type=str, default="logs")
    parser.add_argument("--output_dir", type=str, default="plots")
    args = parser.parse_args()

    df = load_all_results(args.logs_dir)
    summary = aggregate_over_seeds(df)

    envs = sorted(df["env"].unique())
    print(f"Environments found: {envs}")

    for env in envs:
        print(f"Analyzing env={env}")
        plot_regret_curves(summary, env, args.output_dir)
        plot_nll_curves(summary, env, args.output_dir)
        plot_auc_curves(summary, env, args.output_dir)
        scatter_cycle_vs_gain(df, env, args.output_dir)
        scatter_ari_vs_gain(df, env, args.output_dir)

    print(f"Plots saved under {args.output_dir}")


if __name__ == "__main__":
    main()
