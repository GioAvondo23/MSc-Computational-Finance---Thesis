#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Aug 15 13:34:25 2026

@author: gio_avondo
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_seed_sweep.py

Orchestrates the 10-seed production run using the finalized configuration
from this session's ablation chain:
  learning_rate=1e-5, dsr_eta=0.001, ent_coef=0.0, no_trade_band=0.002
(all other reward/cost/constraint params held at their established values).

For EACH seed, does two separate steps -- these are NOT the same thing:
  1. train_with_early_stopping() -- trains, stopping early if val Sharpe
     plateaus for `early_stop_patience` evaluations (saves compute; does
     NOT itself pick the "best" checkpoint, only decides when to stop).
  2. val_checkpoint_trend() -- AFTER training, independently re-scores
     every saved checkpoint on val and picks that seed's own best step.
     Uses val_checkpoint_trend.py rather than select_best_checkpoint.py,
     since the latter was never confirmed/patched for no_trade_band this
     session (file was never uploaded) -- val_checkpoint_trend.py is
     already verified correct via the earlier smoke test against a
     known-good Sharpe value.

Each seed's own peak may land at a DIFFERENT step -- this is intentional
and correct. Locking a single shared step count (e.g. "always use
step_175000") across all seeds would itself be a form of overfitting to
seed 42's particular training trajectory, which is exactly what this
per-seed independent selection avoids.

Saves a summary CSV (one row per seed: selected step, val Sharpe) AND each
seed's selected checkpoint's daily VAL return series to
runs/seed_sweep_v1/seed_returns/{seed}.csv -- the latter is what
dsr_pbo_cscv.py's PBO/CSCV functions will need downstream, so it's saved
now rather than requiring yet another re-backtest pass later.

FIXED (was flagged, now resolved): train_with_early_stopping.py and
early_stopping_callback.py have both been patched to accept and pass
through no_trade_band to their internal make_env() calls, so training
now genuinely happens under the band=0.002 configuration end to end.
"""

import os

import pandas as pd

from evaluate_strategy import backtest_ppo_agent
from train_with_early_stopping import train_with_early_stopping
from val_checkpoint_trend import val_checkpoint_trend


def run_seed_sweep(
    seeds: list = None,
    h5_path: str = "data collection/data_full_universe.h5",
    base_out_dir: str = "runs/seed_sweep_v1",
    total_timesteps: int = 500_000,
    checkpoint_freq: int = 25_000,
    early_stop_patience: int = 5,
    reward_type: str = "differential_sharpe",
    dsr_eta: float = 0.001,
    dsr_variance_floor: float = 1e-6,
    ent_coef: float = 0.0,
    learning_rate: float = 1e-5,
    max_position_size: float = 1.0,
    transaction_costs_buy: float = 0.00015,
    transaction_costs_sell: float = 0.00165,
    slippage: float = 0.0005,
    no_trade_band: float = 0.002,
    algo: str = "ppo",
) -> pd.DataFrame:
    """
    :param list seeds: defaults to [0..9] (10 seeds, chosen for CSCV
        symmetry per your project notes) if not provided.
    :return: summary DataFrame, one row per seed, also saved to
        {base_out_dir}/seed_sweep_summary.csv
    """
    if seeds is None:
        seeds = list(range(10))

    os.makedirs(base_out_dir, exist_ok=True)
    returns_dir = os.path.join(base_out_dir, "seed_returns")
    os.makedirs(returns_dir, exist_ok=True)

    summary_rows = {}

    for seed in seeds:
        run_dir = os.path.join(base_out_dir, f"seed_{seed}")
        print("\n" + "=" * 70)
        print(f"SEED {seed}  ->  {run_dir}")
        print("=" * 70)

        train_with_early_stopping(
            h5_path=h5_path,
            out_dir=run_dir,
            total_timesteps=total_timesteps,
            checkpoint_freq=checkpoint_freq,
            seed=seed,
            algo=algo,
            reward_type=reward_type,
            dsr_eta=dsr_eta,
            dsr_variance_floor=dsr_variance_floor,
            max_position_size=max_position_size,
            transaction_costs_buy=transaction_costs_buy,
            transaction_costs_sell=transaction_costs_sell,
            no_trade_band=no_trade_band,
            slippage=slippage,
            ent_coef=ent_coef,
            learning_rate=learning_rate,
            early_stop_patience=early_stop_patience,
            early_stop_val_split="val",
            early_stop_metric="sharpe",
        )

        trend = val_checkpoint_trend(
            run_dir=run_dir, h5_path=h5_path, step_interval=checkpoint_freq,
            reward_type=reward_type, dsr_eta=dsr_eta,
            max_position_size=max_position_size,
            transaction_costs_buy=transaction_costs_buy,
            transaction_costs_sell=transaction_costs_sell,
            slippage=slippage, no_trade_band=no_trade_band,
            algo=algo, seed=seed,
        )
        best_label = trend["sharpe"].idxmax()
        best_sharpe = trend.loc[best_label, "sharpe"]
        print(f"\nSeed {seed}: best checkpoint = {best_label}  (val Sharpe = {best_sharpe:.4f})")

        if best_label == "final_model":
            best_path = os.path.join(run_dir, "final_model")
        else:
            step = int(best_label.replace("step_", ""))
            best_path = os.path.join(run_dir, "checkpoints", f"{algo}_pilot4_{step}_steps")

        best_returns = backtest_ppo_agent(
            model_path=best_path, h5_path=h5_path, split="val",
            reward_type=reward_type, dsr_eta=dsr_eta,
            max_position_size=max_position_size,
            transaction_costs_buy=transaction_costs_buy,
            transaction_costs_sell=transaction_costs_sell,
            slippage=slippage, no_trade_band=no_trade_band,
            seed=seed, algo=algo,
        )
        best_returns.to_csv(os.path.join(returns_dir, f"seed_{seed}.csv"))

        summary_rows[f"seed_{seed}"] = {
            "seed": seed,
            "selected_checkpoint": best_label,
            "val_sharpe": best_sharpe,
            "n_periods": trend.loc[best_label, "n_periods"],
        }

    summary_df = pd.DataFrame(summary_rows).T
    summary_path = os.path.join(base_out_dir, "seed_sweep_summary.csv")
    summary_df.to_csv(summary_path)
    print("\n" + "=" * 70)
    print("SEED SWEEP SUMMARY")
    print("=" * 70)
    print(summary_df)
    print(f"\nSaved: {summary_path}")
    print(f"Per-seed return series saved to: {returns_dir}/seed_*.csv")
    print("Next: feed these into dsr_pbo_cscv.py's deflated_sharpe_ratio() "
          "and PBO/CSCV functions for the full cross-seed correction.")

    return summary_df


if __name__ == "__main__":
    run_seed_sweep(
        seeds=list(range(10)),
        h5_path="data collection/data_full_universe.h5",
        base_out_dir="runs/seed_sweep_v1",
        total_timesteps=500_000,
        checkpoint_freq=25_000,
        early_stop_patience=5,
        reward_type="differential_sharpe",
        dsr_eta=0.001,
        dsr_variance_floor=1e-6,
        ent_coef=0.0,
        learning_rate=1e-5,
        max_position_size=1.0,
        transaction_costs_buy=0.00015,
        transaction_costs_sell=0.00165,
        slippage=0.0005,
        no_trade_band=0.002,
        algo="ppo",
    )