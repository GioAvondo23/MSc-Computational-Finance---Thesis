#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Aug 16 12:07:22 2026

@author: gio_avondo
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
seed_sweep_dsr_pbo.py

The headline reproducibility computation: applies dsr_pbo_cscv.py's
deflated_sharpe_ratio() and cscv_pbo() to the 10 seeds' TEST-split returns
already saved by run_seed_sweep.py (runs/seed_sweep_v1/test_returns/*.csv).

Per the established scoping decision (Option A, confirmed earlier this
project): PBO/CSCV operates on the PPO seed pool ONLY, not the four
classical benchmarks -- PBO is about the risk of picking the luckiest of
several seeds, not about comparing RL against MVO/HRP/1-N/buy-and-hold
(that comparison is what the Sharpe table and cumulative-return plot
already do directly).

This is the FIRST time this session's DSR/PBO/CSCV check uses genuine
independent trials (10 separately-trained seeds) rather than the earlier
checkpoint-selection proxy (21 checkpoints from a single seed's training
run). The earlier check answered "how much of step_175000's Sharpe survives
correcting for having scanned 21 checkpoints of ONE seed" -- this answers
the actual thesis question: "how much of the best seed's Sharpe survives
correcting for having picked the best of 10 independently-trained seeds,
and how likely is the whole selection process to have overfit."

Since checkpoint selection was done entirely on VAL and this is the first
time TEST is used for these 10 seeds' final evaluation, there is no
double-dipping here -- this is the legitimate, single, final read.
"""

import os

import pandas as pd

from dsr_pbo_cscv import deflated_sharpe_ratio, cscv_pbo


def seed_sweep_dsr_pbo(
    returns_dir: str = "runs/seed_sweep_v1/test_returns",
    n_splits: int = 16,
    out_dir: str = "runs/seed_sweep_v1",
) -> dict:
    # --- Load all 10 seeds' test returns ---
    returns_by_trial = {}
    for f in sorted(os.listdir(returns_dir)):
        if not f.endswith(".csv"):
            continue
        label = f.replace(".csv", "")
        s = pd.read_csv(os.path.join(returns_dir, f), index_col=0, parse_dates=True).squeeze()
        returns_by_trial[label] = s

    print(f"Loaded {len(returns_by_trial)} seeds' test returns: {list(returns_by_trial.keys())}\n")

    # --- Deflated Sharpe Ratio (dict-of-Series input) ---
    dsr_result = deflated_sharpe_ratio(returns_by_trial=returns_by_trial, selected_trial=None)
    print("=" * 60)
    print("DEFLATED SHARPE RATIO (across 10 genuine seeds, test split)")
    print("=" * 60)
    for k, v in dsr_result.items():
        print(f"  {k}: {v}")

    # --- PBO via CSCV (DataFrame input: columns=candidates, rows=periods) ---
    returns_matrix = pd.DataFrame(returns_by_trial).dropna()
    print(f"\nreturns_matrix shape: {returns_matrix.shape} "
          f"(periods x seeds -- dropna() applied for any date misalignment)")

    pbo_result = cscv_pbo(returns_matrix=returns_matrix, n_splits=n_splits)
    print("\n" + "=" * 60)
    print(f"PBO via CSCV (n_splits={n_splits})")
    print("=" * 60)
    for k, v in pbo_result.items():
        print(f"  {k}: {v}")

    # --- Save everything ---
    combined = {"dsr": dsr_result, "pbo": pbo_result}
    pd.Series(dsr_result).to_csv(os.path.join(out_dir, "final_dsr_test.csv"))
    pd.Series(pbo_result).to_csv(os.path.join(out_dir, "final_pbo_test.csv"))
    print(f"\nSaved: {out_dir}/final_dsr_test.csv, {out_dir}/final_pbo_test.csv")

    return combined


if __name__ == "__main__":
    seed_sweep_dsr_pbo(
        returns_dir="runs/seed_sweep_v1/test_returns",
        n_splits=16,
        out_dir="runs/seed_sweep_v1",
    )