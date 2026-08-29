#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Aug 15 13:33:43 2026

@author: gio_avondo
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_with_early_stopping.py

Standalone training loop -- deliberately NOT routed through
training_script1.py's main(), since main() doesn't currently accept an
early-stopping callback as a parameter. This mirrors main()'s actual
internals (env construction, CheckpointCallback, build_model(), the
n_envs=1 DummyVecEnv path) as closely as possible so results stay
comparable to every v8-v12 run so far, with EarlyStoppingCallback added
to the callback list.

Deliberately limited to the n_envs=1 path (DummyVecEnv, single-process,
direct Monitor writes) -- matches every ablation run in this session
(v8-v12 were all single-env). If you need n_envs>1 later, port the
SubprocVecEnv branch from training_script1.py's main() rather than
guessing at it here.

Does NOT include VecNormalize -- none of v8-v12 used normalize_reward=True
either (it was investigated and found to crush advantage variance for DSR,
per earlier findings), so this matches that established practice.

Run from Full_pipeline/ (relative DATA_ROOT paths require it), via Spyder's
%run (NOT the green Run button -- see training_script1.py's own note on
this), or `python3 train_with_early_stopping.py` from a plain terminal.
"""

import os

from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from env_factory import make_env
from collapse_diagnostic_callback import CollapseDiagnosticsCallback
from early_stopping_callback import EarlyStoppingCallback
from training_script1 import build_model, set_global_seed


def train_with_early_stopping(
    h5_path: str = "data collection/data_full_universe.h5",
    out_dir: str = "runs/ppo_dsr_early_stop_test",
    total_timesteps: int = 30_000,
    checkpoint_freq: int = 1_000,
    seed: int = 42,
    algo: str = "ppo",
    # --- reward / env params -- MUST match across train + eval + early-stop ---
    reward_type: str = "differential_sharpe",
    dsr_eta: float = 0.001,
    dsr_variance_floor: float = 1e-6,
    max_position_size: float = 1.0,
    max_turnover: float = None,
    turnover_penalty: float = 0.0,
    no_trade_band: float = 0.0,
    reward_scale: float = 1.0,
    transaction_costs_buy: float = 0.00015,
    transaction_costs_sell: float = 0.00165,
    slippage: float = 0.0005,
    # --- PPO hyperparams -- match v9-v12's values by default ---
    ent_coef: float = 0.0,
    learning_rate: float = 1e-5,
    lr_schedule: bool = False,
    n_epochs: int = 10,
    n_steps: int = 2048,
    batch_size: int = 64,
    device: str = "auto",
    # --- diagnostics / early stopping ---
    enable_collapse_diagnostics: bool = True,
    early_stop_patience: int = 3,
    early_stop_val_split: str = "val",
    early_stop_metric: str = "sharpe",
):
    """
    Mirrors training_script1.py's main() (n_envs=1 path only), with
    EarlyStoppingCallback added alongside CheckpointCallback and
    CollapseDiagnosticsCallback.

    :return: the trained model (also saved to out_dir/final_model, or
        out_dir/checkpoints/ at whatever step early stopping triggered on,
        exactly like main()).
    """
    set_global_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    monitor_path = os.path.join(out_dir, "monitor.csv")

    def _env_fn():
        return make_env(h5_path=h5_path, seed=seed, monitor_dir=monitor_path,
                         reward_type=reward_type, dsr_eta=dsr_eta,
                         dsr_variance_floor=dsr_variance_floor,
                         max_position_size=max_position_size, max_turnover=max_turnover,
                         turnover_penalty=turnover_penalty, no_trade_band=no_trade_band,
                         reward_scale=reward_scale,
                         split="train",
                         transaction_costs_buy=transaction_costs_buy,
                         transaction_costs_sell=transaction_costs_sell,
                         slippage=slippage)

    vec_env = DummyVecEnv([_env_fn])

    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq,  # n_envs=1, so no division needed here
        save_path=os.path.join(out_dir, "checkpoints"),
        name_prefix=f"{algo}_pilot4",
    )

    model = build_model(
        vec_env, seed=seed, tensorboard_log=os.path.join(out_dir, "tb_logs"),
        ent_coef=ent_coef, device=device, lr_schedule=lr_schedule,
        learning_rate=learning_rate, n_epochs=n_epochs, n_steps=n_steps,
        batch_size=batch_size, algo=algo,
    )

    callbacks = [checkpoint_callback]

    if enable_collapse_diagnostics:
        n_assets = vec_env.action_space.shape[-1]
        collapse_callback = CollapseDiagnosticsCallback(
            n_assets=n_assets,
            log_path=os.path.join(out_dir, "collapse_diagnostics.csv"),
            verbose=1,
        )
        callbacks.append(collapse_callback)
        print(f"[train_with_early_stopping] Collapse diagnostics enabled -- "
              f"logging to {os.path.join(out_dir, 'collapse_diagnostics.csv')} "
              f"(n_assets={n_assets})")

    # Verified against a known-good Sharpe (v11 step_1000, 0.454334) before
    # being trusted here -- see early_stopping_callback.py's module docstring
    # for the smoke test. eval_freq matches checkpoint_freq so whatever step
    # triggers the stop is guaranteed to already be saved on disk.
    early_stop_callback = EarlyStoppingCallback(
        h5_path=h5_path,
        eval_freq=checkpoint_freq,
        patience=early_stop_patience,
        reward_type=reward_type,
        dsr_eta=dsr_eta,
        dsr_variance_floor=dsr_variance_floor,
        max_position_size=max_position_size,
        transaction_costs_buy=transaction_costs_buy,
        transaction_costs_sell=transaction_costs_sell,
        no_trade_band=no_trade_band,
        slippage=slippage,
        val_split=early_stop_val_split,
        metric=early_stop_metric,
        seed=seed,
        verbose=1,
    )
    callbacks.append(early_stop_callback)

    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList(callbacks),
        progress_bar=True,
    )

    final_path = os.path.join(out_dir, "final_model")
    model.save(final_path)
    early_stop_callback.save_history(os.path.join(out_dir, "early_stop_history.csv"))
    print(f"[train_with_early_stopping] Training complete (stopped early: "
          f"{model.num_timesteps < total_timesteps}). "
          f"Final/last model saved to {final_path}")
    return model


if __name__ == "__main__":
    train_with_early_stopping()