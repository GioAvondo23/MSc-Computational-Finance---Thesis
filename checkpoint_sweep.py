#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Aug 12 09:52:30 2026

@author: gio_avondo
"""

"""
checkpoint_sweep.py

Evaluates a subset of PPO checkpoints (every 50k steps, not all ~100 -- full
test-split backtest per checkpoint isn't cheap, and 50k spacing is more than
enough resolution to see whether test-set Sharpe peaks and then degrades as
training progresses, which is the actual question here) against the test
split, to check whether the poor final-model result (Sharpe 0.507 vs 1/N's
1.087) reflects overfitting with more training steps, rather than something
a hyperparameter sweep would fix.

Usage (Spyder-runnable):

    from checkpoint_sweep import run_checkpoint_sweep

    results = run_checkpoint_sweep(
        checkpoint_dir="runs/ppo_full_dsr_v6_clean_data/checkpoints",
        h5_path="data collection/data_full_universe.h5",
        step_interval=50000,
    )
"""

import glob
import os
import re

import numpy as np
import pandas as pd

from evaluate_strategy import backtest_ppo_agent


def _extract_step(path: str) -> int:
    match = re.search(r"(\d+)_steps", os.path.basename(path))
    return int(match.group(1)) if match else -1


def run_checkpoint_sweep(checkpoint_dir: str, h5_path: str, step_interval: int = 50000,
                          split: str = "test", reward_type: str = "differential_sharpe",
                          dsr_eta: float = 0.01, max_position_size: float = 1.0,
                          transaction_costs_buy: float = 0.00015,
                          transaction_costs_sell: float = 0.00165,
                          slippage: float = 0.0005, algo: str = "ppo") -> pd.DataFrame:
    """
    :param str checkpoint_dir: directory of *_steps.zip checkpoint files
    :param int step_interval: only evaluate checkpoints at multiples of this
        (e.g. 50000 evaluates ~20 of the ~100 available checkpoints)
    :return: pd.DataFrame with columns [timesteps, sharpe, ann_return, ann_vol, max_drawdown]
    """
    all_checkpoints = glob.glob(os.path.join(checkpoint_dir, "*_steps.zip"))
    checkpoints_by_step = {_extract_step(p): p for p in all_checkpoints if _extract_step(p) > 0}

    steps_to_eval = sorted(s for s in checkpoints_by_step if s % step_interval == 0)
    print(f"Found {len(all_checkpoints)} total checkpoints; evaluating "
          f"{len(steps_to_eval)} at {step_interval}-step intervals.")

    rows = []
    for step in steps_to_eval:
        model_path = checkpoints_by_step[step].replace(".zip", "")
        print(f"  evaluating checkpoint at {step} steps...")
        returns = backtest_ppo_agent(
            model_path=model_path, h5_path=h5_path, split=split,
            reward_type=reward_type, dsr_eta=dsr_eta,
            max_position_size=max_position_size,
            transaction_costs_buy=transaction_costs_buy,
            transaction_costs_sell=transaction_costs_sell,
            slippage=slippage, algo=algo,
        )
        ann_return = returns.mean() * 252
        ann_vol = returns.std() * np.sqrt(252)
        sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
        cum = (1 + returns).cumprod()
        max_drawdown = (cum / cum.cummax() - 1).min()

        rows.append({"timesteps": step, "sharpe": sharpe, "ann_return": ann_return,
                      "ann_vol": ann_vol, "max_drawdown": max_drawdown})
        print(f"    sharpe={sharpe:.3f}, ann_return={ann_return:.3f}, max_dd={max_drawdown:.3f}")

    results = pd.DataFrame(rows)
    peak_idx = results["sharpe"].idxmax()
    print(f"\nPeak test-set Sharpe: {results.loc[peak_idx, 'sharpe']:.3f} "
          f"at {results.loc[peak_idx, 'timesteps']} steps "
          f"(final model at {results['timesteps'].max()} steps: "
          f"{results.iloc[-1]['sharpe']:.3f})")
    return results