#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 25 13:06:24 2026

@author: gio_avondo
"""

"""
Sortino (differential downside-deviation ratio) reward + reward-structure sweep.

TWO PIECES — split them out when you integrate:

  PART A: `SortinoReward` class + `reward_type="sortino"` branch
          -> goes into env_factory.py, alongside DifferentialSharpeReward

  PART B: `run_reward_sweep()`
          -> new standalone script, e.g. run_reward_sweep.py
          -> reuses your training entrypoint from training_script1.py

ADAPT-BEFORE-RUNNING markers below flag the two or three places I'm
inferring your actual signatures from memory of earlier sessions rather
than the live file — check these against env_factory.py / training_script1.py
before running.
"""

import os
import sys
import torch

# =====================================================================
# PART A — add to env_factory.py
# =====================================================================

# ADAPT: match whatever DifferentialSharpeReward actually subclasses
# (gymfolio's PortfolioOptimizationEnv, per your earlier sessions).
# from gymfolio.envs import PortfolioOptimizationEnv


class SortinoReward:  # ADAPT: base class, e.g. (PortfolioOptimizationEnv)
    """
    Online differential Sortino ratio reward (differential DDR), following
    the same Moody & Saffell (2001) recursive derivation as your existing
    DifferentialSharpeReward, but substituting downside deviation for
    variance in the denominator.

    Mechanically this is the DSR class with one change: the running second
    moment B is only updated using the *downside* part of the return
    (min(r, 0)^2) rather than the full squared return. Everything else
    (EMA update rule, eta smoothing, zero-reward guard on the first step,
    variance floor) mirrors your calibrated DSR implementation so the two
    are comparable under single-variable isolation.

    MAR (minimum acceptable return) is fixed at 0 -- i.e. downside is
    "any negative daily return" rather than a shortfall vs a risk-free or
    benchmark target. Flag this as a design choice in the ablation writeup
    if you use it, same as you've documented r_f=0 elsewhere.
    """

    def __init__(self, *args, eta: float = 0.01, var_floor: float = 1e-6, **kwargs):
        self.eta = eta
        self.var_floor = var_floor  # ADAPT: reuse your calibrated DSR floor (1e-6) unless you recalibrate for downside variance specifically -- the downside distribution has a different scale/tail than the full-return distribution, so the same floor value is a starting assumption, not a guarantee
        self._A = 0.0   # running first moment (mean return, full distribution)
        self._DD = 0.0  # running second moment, DOWNSIDE ONLY
        super().__init__(*args, **kwargs)

    def reset(self, seed: int = 5106, options: dict = None) -> tuple:
        self._A = 0.0
        self._DD = 0.0
        return super().reset(seed=seed, options=options)

    def compute_reward(self, r) -> torch.Tensor:
        """
        :param r: torch.Tensor of per-period returns (length > 1 only if
            rebalance_every > 1)
        :return: summed differential Sortino increments across all periods in r
        """
        total_reward = 0.0
        for r_t in r.flatten().tolist():
            downside_sq = min(r_t, 0.0) ** 2  # zero contribution on up days

            delta_A = r_t - self._A
            delta_DD = downside_sq - self._DD
            denom = self._DD ** 1.5

            if denom < self.var_floor:
                # Mirrors your DSR floor guard: not enough downside history
                # yet, or a genuinely calm stretch with near-zero downside
                # variance. Contribute zero reward rather than dividing by
                # ~0. NOTE: this floor triggers far more often than the DSR
                # floor does, precisely because most trading days are not
                # down days -- expect a higher clamped-step fraction than
                # the ~62%-at-1e-4 finding you had for DSR before
                # recalibration. Worth logging separately.
                d_t = 0.0
            else:
                d_t = (self._DD * delta_A - 0.5 * self._A * delta_DD) / denom

            self._A += self.eta * delta_A
            self._DD += self.eta * delta_DD
            total_reward += d_t

        return torch.tensor(total_reward, dtype=torch.float32)


# ADAPT: inside make_env(), add the branch:
#
#   elif reward_type == "sortino":
#       env = SortinoReward(..., eta=dsr_eta, var_floor=dsr_var_floor)
#
# reusing the same eta/floor kwargs you already thread through for "dsr"
# keeps the two reward types on equal footing for the sweep.


# =====================================================================
# PART B — new script: run_reward_sweep.py
# =====================================================================

# ---- config (edit before running) ----
H5_PATH = "data collection/data_full_universe_16feat.h5"  # ADAPT path
REWARD_TYPES = ["log_return", "dsr", "sortino"]
SEED = 42                  # single seed for the diagnostic pass, per your convention
TOTAL_TIMESTEPS = 100_000  # short diagnostic range (30k-150k), not production 500k
OUTPUT_DIR = "runs/reward_sweep_sortino"

# production-config values held constant across all three reward types,
# so the only thing varying is reward_type itself
FIXED_CONFIG = dict(
    lr=1e-5,
    dsr_eta=0.001,
    ent_coef=0.0,
    no_trade_band=0.002,
    normalize_reward=False,
    dsr_var_floor=1e-6,
    transaction_costs=(0.00015, 0.00165),  # (buy, sell)
    slippage=0.0005,
)


def main(h5_path: str = H5_PATH, reward_types: list = None, seed: int = SEED,
         total_timesteps: int = TOTAL_TIMESTEPS, output_dir: str = OUTPUT_DIR,
         **fixed_config_overrides):
    """
    Runs one short single-seed diagnostic training pass per reward type,
    holding everything else at your calibrated production config. Intended
    as a quick single-variable-isolation check before deciding whether a
    full multi-seed sweep on sortino is worth the compute.

    ADAPT: replace the call to `train_ppo` below with whatever your actual
    training_script1.py entrypoint is named / expects. I'm inferring the
    signature from earlier sessions (make_env kwargs + SB3 PPO.learn), not
    reading the live file.
    """
    reward_types = reward_types or REWARD_TYPES
    cfg = {**FIXED_CONFIG, **fixed_config_overrides}
    os.makedirs(output_dir, exist_ok=True)

    results = {}
    for reward_type in reward_types:
        run_dir = os.path.join(output_dir, reward_type)
        os.makedirs(run_dir, exist_ok=True)
        print(f"\n=== reward_type={reward_type} | seed={seed} | steps={total_timesteps} ===")

        # ADAPT: swap for your real training entrypoint, e.g.:
        # from training_script1 import train_ppo
        # model, diagnostics_df = train_ppo(
        #     h5_path=h5_path,
        #     seed=seed,
        #     reward_type=reward_type,
        #     total_timesteps=total_timesteps,
        #     monitor_dir=run_dir,
        #     **cfg,
        # )
        raise NotImplementedError(
            "Wire this up to training_script1.py's actual train function "
            "-- see ADAPT comment above."
        )

        # results[reward_type] = diagnostics_df

    # ADAPT: once results are populated, this is a natural place to reuse
    # compare_weight_trajectories.py against the three run_dirs, and to
    # pull effective-N / L1-distance-from-uniform for each reward type the
    # same way you did for Section 5.4.3 -- that's the number that will
    # actually tell you whether sortino escapes the collapse or not.
    return results


if __name__ == "__main__":
    # Spyder: %run run_reward_sweep.py, or edit defaults above and call main()
    main()