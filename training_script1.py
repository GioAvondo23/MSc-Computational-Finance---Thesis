"""
train_ppo.py — PPO training script for KOSPI 200 pilot universe (4 tickers)
Thesis pipeline (not ex_SB3.py demo). Designed for local dev + bluestreak batch runs.
"""

import argparse
import os
import random

import numpy as np
import torch

from stable_baselines3 import PPO, DDPG
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

from env_factory import make_env
from collapse_diagnostic_callback import CollapseDiagnosticsCallback


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO on KOSPI 200 pilot universe")
    parser.add_argument("--h5-path", type=str, required=True,
                         help="Path to the gymfolio-format .h5 file (pilot_5 panel)")
    parser.add_argument("--seed", type=int, default=42,
                         help="Master seed for numpy/torch/random/env")
    parser.add_argument("--total-timesteps", type=int, default=200_000)
    parser.add_argument("--out-dir", type=str, default="runs/ppo_pilot4")
    parser.add_argument("--checkpoint-freq", type=int, default=1_000,
                         help="Save a checkpoint every N timesteps")
    parser.add_argument("--reward-type", type=str, default="log_return",
                         choices=["log_return", "differential_sharpe", "sortino"],
                         help="Reward function: gymfolio's default sum-of-log-returns, "
                              "Moody & Saffell's online Differential Sharpe Ratio, or "
                              "an online differential Sortino ratio (downside-only risk "
                              "term -- see SortinoEnv in env_factory.py). DIAGNOSTIC-ONLY "
                              "as of this addition: --dsr-variance-floor was calibrated "
                              "against the full-return distribution for DSR, not the "
                              "downside-only distribution sortino uses -- treat a first "
                              "run's results as exploratory, not a settled comparison.")
    parser.add_argument("--dsr-eta", type=float, default=0.01,
                         help="Adaptation rate for differential_sharpe reward (ignored otherwise)")
    parser.add_argument("--dsr-variance-floor", type=float, default=1e-4,
                         help="Floor on DifferentialSharpeEnv's running variance estimate "
                              "(ignored unless reward_type=differential_sharpe). Calibrate via "
                              "calibrate_dsr_variance_floor.py before trusting the default.")
    parser.add_argument("--max-position-size", type=float, default=1.0,
                         help="Hard cap on any single asset's weight, in (0, 1]. 1.0 disables.")
    parser.add_argument("--max-turnover", type=float, default=None,
                         help="Hard cap on sum(|w_t - w_t-1|) per rebalance. Omit to disable.")
    parser.add_argument("--turnover-penalty", type=float, default=0.0,
                         help="Soft per-unit-turnover reward penalty coefficient. 0.0 disables.")
    parser.add_argument("--no-trade-band", type=float, default=0.0,
                         help="Deadband width, in weight units. Any single asset whose "
                              "proposed weight change is smaller than this is snapped back "
                              "to its previous weight instead of trading. 0.0 disables. See "
                              "PositionConstraintWrapper._apply_no_trade_band()'s docstring "
                              "in env_factory.py.")
    parser.add_argument("--transaction-costs", type=float, default=0.002,
                         help="Symmetric proportional transaction cost, applied to both buy "
                              "and sell legs unless --transaction-costs-buy/--transaction-costs-sell "
                              "are also given (those take priority per-leg). Passed through to "
                              "make_env() -> PositionConstraintWrapper, which applies it "
                              "correctly proportional to actual executed turnover.")
    parser.add_argument("--slippage", type=float, default=0.0005,
                         help="Proportional slippage, applied symmetrically to both buy and "
                              "sell legs (models market impact, not a directional fee/tax).")
    parser.add_argument("--transaction-costs-buy", type=float, default=None,
                         help="Optional override for the BUY-leg cost rate (e.g. Korean "
                              "brokerage commission only, no securities transaction tax on "
                              "purchases). If omitted, falls back to --transaction-costs for "
                              "both legs.")
    parser.add_argument("--transaction-costs-sell", type=float, default=None,
                         help="Optional override for the SELL-leg cost rate. Should be the "
                              "FULLY LOADED rate for the Korean case -- brokerage commission "
                              "PLUS the KRX securities transaction tax (sale proceeds only). "
                              "Verify the applicable historical tax rate before setting this; "
                              "none is hardcoded as a default for exactly that reason. If "
                              "omitted, falls back to --transaction-costs for both legs.")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test", "none"],
                         help="Chronological 70/20/10 split (2000-01-01 onward). 'none' uses full "
                              "available history with no split (e.g. for quick smoke tests).")
    parser.add_argument("--normalize-reward", action="store_true", default=False,
                         help="Wrap the vec env in VecNormalize(norm_obs=False, norm_reward=True). "
                              "Normalizes ONLY the reward PPO trains on (via a running variance "
                              "estimate), not observations -- addresses the differential_sharpe "
                              "reward-scale issue (DSR magnitudes run ~100x larger than log_return's, "
                              "confirmed via diagnostic testing to correlate with value_loss instability). "
                              "Does NOT affect monitor.csv logging (Monitor logs the raw reward, "
                              "one layer inside where VecNormalize sits) or evaluation (backtest_ppo_agent "
                              "reads real trajectory_returns, never the reward signal at all).")
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--n-envs", type=int, default=1,
                         help="Number of parallel environment copies for rollout "
                              "collection. 1 = DummyVecEnv (current/default behavior, "
                              "single process). >1 = SubprocVecEnv, one OS process per "
                              "env -- speeds up rollout collection on multi-core laptops "
                              "before moving to the TSG GPU. Total rollout size per PPO "
                              "update becomes n_envs * n_steps, so consider lowering "
                              "n_steps if you want to keep update batch size comparable "
                              "to a tuned n_envs=1 run.")
    parser.add_argument("--device", type=str, default="auto",
                         help="PPO policy device: 'cpu', 'mps' (Apple GPU), or 'auto' "
                              "(SB3's own auto-detection, defaults to cpu for small MLP "
                              "policies since transfer overhead usually outweighs the "
                              "gain at this network size).")
    parser.add_argument("--lr-schedule", action="store_true", default=False,
                         help="Linearly decay learning_rate to 0 over total_timesteps, "
                              "instead of holding it constant. Candidate fix for the "
                              "steady checkpoint-selection decay seen on both reward "
                              "types -- see build_model()'s docstring.")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-epochs", type=int, default=10,
                         help="PPO epochs per rollout batch. SB3 default is 10; "
                              "worth testing lower (e.g. 4) given how much sample "
                              "reuse 10 epochs implies over a 1M-step budget.")
    parser.add_argument("--n-steps", type=int, default=2048,
                         help="PPO rollout length per env per update (n_envs * n_steps "
                              "= transitions per update). SB3 default is 2048. Was "
                              "previously hardcoded inside build_model(); now sweepable.")
    parser.add_argument("--batch-size", type=int, default=64,
                         help="PPO minibatch size for SGD passes within each update. "
                              "SB3 default is 64. Was previously hardcoded; now "
                              "sweepable. Must not exceed n_envs * n_steps.")
    parser.add_argument("--algo", type=str, default="ppo", choices=["ppo", "ddpg"],
                         help="RL algorithm: 'ppo' (default, on-policy) or 'ddpg' "
                              "(off-policy, deterministic policy gradient -- suits "
                              "the continuous portfolio-weight action space).")
    parser.add_argument("--rebalance-every", type=int, default=1,
                         help="Trading days between rebalances, passed through to "
                              "make_env(). 1 (default) = daily, unchanged from all "
                              "prior behavior. >1 = coarser rebalancing (e.g. 5 ~ "
                              "weekly, 21 ~ monthly).")
    parser.add_argument("--enable-collapse-diagnostics", action="store_true", default=False,
                         help="Attach CollapseDiagnosticsCallback alongside the checkpoint "
                              "callback. Logs policy entropy, advantage variance, and mean "
                              "L1-distance-from-uniform-allocation to "
                              "<out_dir>/collapse_diagnostics.csv once per rollout, to "
                              "diagnose the agent collapsing toward 1/N.")
    return parser.parse_args()


def set_global_seed(seed: int):
    """Seed every RNG stream PPO/gymfolio might touch.

    SB3's PPO(seed=...) only seeds its own torch/numpy generators and the
    vec env's action_space.sample(). It does NOT touch bare `random` calls
    or the global `np.random` state used elsewhere. We confirmed by reading
    gymfolio's source that env.reset(seed=...) silently ignores its own
    seed argument entirely -- ALL of the env's randomness (which date an
    episode starts on, initial random weights) comes from the global
    `random` and `torch` state. So this function is not belt-and-suspenders,
    it's the only thing making training reproducible at all.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(vec_env, seed: int, tensorboard_log: str = None, ent_coef: float = 0.0,
                 device: str = "auto", lr_schedule: bool = False,
                 learning_rate: float = 3e-4, n_epochs: int = 10,
                 n_steps: int = 2048, batch_size: int = 64,
                 algo: str = "ppo") -> "PPO | DDPG":
    """
    Constructs the RL agent. Supports "ppo" (on-policy, default -- everything
    below this line unchanged from before) and "ddpg" (off-policy, deterministic
    policy gradient -- a reasonable fit here since portfolio weights are a
    continuous action space, which is exactly what DDPG was designed for).

    PPO-specific args (n_epochs, ent_coef, n_steps, batch_size, and PPO's own
    gae_lambda/clip_range below) are IGNORED when algo="ddpg" -- see the
    ent_coef/n_epochs warning pattern below; n_steps/batch_size don't apply
    to DDPG's replay-buffer sampling at all, so no warning is printed for
    them specifically (DDPG has its own batch_size=100, set internally).

    :param int n_steps: PPO rollout length per environment before each
        policy update (n_envs * n_steps = total transitions per update).
        SB3 default is 2048. Was previously hardcoded; now a passthrough
        parameter for sweeping. PPO ONLY.
    :param int batch_size: PPO minibatch size for the SGD passes within each
        update. SB3 default is 64. Was previously hardcoded; now a
        passthrough parameter for sweeping. PPO ONLY. Must evenly divide
        (or at least not exceed) n_envs * n_steps -- SB3 raises if
        batch_size > the rollout buffer size.

    :param str algo: "ppo" or "ddpg" (case-insensitive).
    :param float ent_coef: entropy bonus coefficient. 0.0 = SB3's own default
        (no exploration pressure). Nonzero values discourage the policy from
        collapsing onto a fixed allocation early and never escaping it --
        worth testing given every checkpoint-selection run so far has shown
        near-zero variation in val performance from step 25k to 1M, a
        signature consistent with early convergence to a fixed policy.
        PPO ONLY -- ignored for algo="ddpg" (no entropy term in a
        deterministic policy gradient method; DDPG explores via action_noise
        instead, added automatically below).
    :param str device: 'cpu', 'mps' (Apple GPU), or 'auto'. With a plain MLP
        policy this size, CPU is often just as fast or faster than MPS --
        the host<->GPU transfer overhead per rollout batch tends to outweigh
        the compute saved. Worth benchmarking on your own machine rather than
        assuming 'mps' is a win by default.
    :param bool lr_schedule: False (default) = constant learning_rate for the
        entire run, exactly today's behavior. True = linear decay from
        learning_rate down to 0 over total_timesteps, via SB3's own
        callable-schedule support. CANDIDATE FIX for the checkpoint-selection
        curves seen across both log_return and differential_sharpe control
        runs on the 86-ticker universe: val Sharpe decays steadily and almost
        monotonically from an early peak (step ~5k-25k) down to strongly
        negative by step ~1M, on BOTH reward types, with near-identical
        shape -- consistent with a constant, undiminished learning rate
        continuing to push an already-good policy around on noise well past
        the point where further updates help. Test this ONE change in
        isolation (not combined with n_epochs below) to attribute any
        improvement correctly. Applies to both algo="ppo" and algo="ddpg".
    :param float learning_rate: peak (and, if lr_schedule=False, constant)
        learning rate. Unchanged default (3e-4, SB3's own default for both
        PPO and DDPG).
    :param int n_epochs: number of passes over each rollout batch per PPO
        update. PPO ONLY -- ignored for algo="ddpg" (off-policy methods use
        gradient_steps/train_freq instead, set internally below). Unchanged
        default (10, SB3's own default) reused ~488 times over a 1M-step run
        against a training window of ~3,689 days -- high sample reuse
        relative to how noisy and limited that data is. Schulman et al.
        (2017) typically use 3-10 depending on task noise; worth testing a
        lower value (e.g. 4) as a SEPARATE candidate fix from lr_schedule,
        not combined with it, so any improvement is attributable to one
        change at a time.
    """
    algo = algo.lower()
    if algo not in ("ppo", "ddpg"):
        raise ValueError(f"Unknown algo '{algo}' -- expected 'ppo' or 'ddpg'")

    if tensorboard_log is not None:
        try:
            import tensorboard  # noqa: F401
        except ImportError:
            print(f"[build_model] tensorboard is not installed in this environment -- "
                  f"training will proceed WITHOUT tensorboard logging (monitor.csv still "
                  f"records episode rewards/lengths regardless). Run `pip install tensorboard` "
                  f"in this environment to re-enable it.")
            tensorboard_log = None

    if lr_schedule:
        # Linear decay from learning_rate -> 0 over the course of training.
        # SB3 calls this with progress_remaining going from 1.0 (start) to
        # 0.0 (end) at every optimizer step, so this closure IS the schedule,
        # not a one-time computation. Works identically for PPO and DDPG.
        _peak_lr = learning_rate

        def lr_fn(progress_remaining: float) -> float:
            return progress_remaining * _peak_lr

        lr_arg = lr_fn
    else:
        lr_arg = learning_rate  # constant, exactly today's behavior

    if algo == "ppo":
        n_envs_effective = getattr(vec_env, "num_envs", 1)
        rollout_size = n_envs_effective * n_steps
        if batch_size > rollout_size:
            raise ValueError(
                f"batch_size={batch_size} exceeds the PPO rollout buffer size "
                f"(n_envs={n_envs_effective} * n_steps={n_steps} = {rollout_size}). "
                f"Lower batch_size or raise n_steps/n_envs -- SB3 would otherwise "
                f"fail deeper inside training with a much less readable error."
            )
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            seed=seed,
            verbose=1,
            tensorboard_log=tensorboard_log,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=ent_coef,   # was hardcoded 0.0 -- now a passthrough parameter
            learning_rate=lr_arg,
            device=device,
        )
    else:  # algo == "ddpg"
        if ent_coef != 0.0:
            print(f"[build_model] WARNING: ent_coef={ent_coef} was passed but algo='ddpg' "
                  f"-- DDPG has no entropy term (deterministic policy gradient), so this "
                  f"value is being IGNORED. DDPG explores via action_noise instead "
                  f"(NormalActionNoise, sigma=0.1, added automatically below).")
        if n_epochs != 10:
            print(f"[build_model] WARNING: n_epochs={n_epochs} was passed but algo='ddpg' "
                  f"-- DDPG is off-policy and has no n_epochs concept (uses "
                  f"gradient_steps/train_freq instead, set internally here). This value "
                  f"is being IGNORED.")

        n_actions = vec_env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))

        model = DDPG(
            policy="MlpPolicy",
            env=vec_env,
            seed=seed,
            verbose=1,
            tensorboard_log=tensorboard_log,
            learning_rate=lr_arg,
            buffer_size=100_000,
            learning_starts=1_000,
            batch_size=100,       # SB3's own DDPG default, deliberately different
                                  # from PPO's batch_size=64 above -- off-policy
                                  # replay-buffer sampling, not on-policy minibatching,
                                  # so there's no reason to keep them equal.
            tau=0.005,
            gamma=0.99,
            action_noise=action_noise,
            device=device,
        )
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(h5_path: str = None, seed: int = 42,
         total_timesteps: int = 200_000, out_dir: str = "runs/ppo_pilot4",
         checkpoint_freq: int = 10_000, reward_type: str = "log_return",
         dsr_eta: float = 0.01, dsr_variance_floor: float = 1e-4,
         max_position_size: float = 1.0,
         max_turnover: float = None, turnover_penalty: float = 0.0,
         no_trade_band: float = 0.0,
         split: str = "train", normalize_reward: bool = False,
         ent_coef: float = 0.0, transaction_costs: float = 0.002,
         slippage: float = 0.0005,
         transaction_costs_buy: float | None = None,
         transaction_costs_sell: float | None = None,
         n_envs: int = 1, device: str = "auto",
         lr_schedule: bool = False, learning_rate: float = 3e-4, n_epochs: int = 10,
         n_steps: int = 2048, batch_size: int = 64,
         algo: str = "ppo", enable_collapse_diagnostics: bool = False,
         rebalance_every: int = 1):
    """
    Two ways to call this:

    1. Terminal / bluestreak batch jobs -- call with NO arguments, e.g.
       `python train_ppo.py --h5-path data.h5`.
       main() then falls back to parsing sys.argv via parse_args().

    2. Notebook / interactive use -- call with explicit keyword arguments,
       bypassing the CLI parser entirely, e.g.:
           main(h5_path="data.h5", total_timesteps=500)

    :param str h5_path: path to the gymfolio-format .h5 file. Required (no default) --
        deliberately, so a run never silently trains on the wrong file.
    :param str reward_type: "log_return" (gymfolio default), "differential_sharpe"
        (Moody & Saffell online Sharpe reward -- see DifferentialSharpeEnv in
        env_factory.py), or "sortino" (online differential Sortino ratio -- see
        SortinoEnv in env_factory.py). "sortino" is a first-diagnostic addition:
        it reuses dsr_eta/dsr_variance_floor rather than having its own calibrated
        parameters yet.
    :param float dsr_eta: adaptation rate, used when reward_type is
        "differential_sharpe" or "sortino"
    :param float dsr_variance_floor: floor on the running variance estimate inside
        DifferentialSharpeEnv or SortinoEnv, used when reward_type is
        "differential_sharpe" or "sortino". CALIBRATE THIS against your actual data
        via calibrate_dsr_variance_floor.py before trusting the default -- it exists
        to prevent a confirmed failure mode (a single pathologically small variance
        estimate producing a reward/advantage spike large enough to destabilize an
        entire training run), and the right value depends on the typical variance of
        YOUR portfolio's return series. For reward_type="sortino", note this floor
        was calibrated against the FULL-return variance distribution for DSR -- the
        downside-only distribution SortinoEnv uses has a different scale, so treat
        the DSR-calibrated value as a starting assumption for a first exploratory
        run only.
    :param float max_position_size: hard cap on any single asset's weight, in (0, 1]. 1.0 disables.
    :param float max_turnover: hard cap on sum(|w_t - w_t-1|) per rebalance. None disables.
    :param float turnover_penalty: soft per-unit-turnover reward penalty. 0.0 disables.
    :param float no_trade_band: deadband width, in weight units, passed through to
        env_factory.make_env(). 0.0 (default) disables -- identical to pre-existing
        behavior. See PositionConstraintWrapper._apply_no_trade_band()'s docstring
        for the motivating diagnostic finding before setting this nonzero.
    :param str split: "train", "val", "test", or "none" (full history, no split).
        TRAINING RUNS SHOULD ALWAYS USE "train" -- "val"/"test" exist so the same
        make_env() plumbing can build evaluation-time envs later (Part 7), not for
        training itself. Nothing currently stops you from accidentally training on
        "val" or "test" -- there's no assertion blocking it, just this docstring.
    :param bool normalize_reward: wrap the vec env in VecNormalize(norm_obs=False,
        norm_reward=True) -- normalizes only the reward PPO trains on, not
        observations. Off by default so existing log_return runs behave exactly
        as before unless explicitly opted into; recommended True when using
        reward_type="differential_sharpe", given the reward-scale issue found
        via diagnostic testing (DSR magnitudes ~100x log_return's, correlated
        with elevated value_loss).
    :param float ent_coef: PPO's entropy bonus coefficient, passed straight
        through to build_model(). 0.0 = SB3's own default (no exploration
        pressure). Worth testing nonzero: every checkpoint-selection run so
        far (real data AND the synthetic sanity check) has shown near-flat
        val/test performance from step 25k all the way to 1M, and near-flat
        turnover after the first few steps -- a pattern consistent with the
        policy collapsing onto a fixed allocation very early and never
        exploring away from it again. A small entropy bonus (e.g. 0.01) is
        the standard lever for exactly this failure mode.
    :param float transaction_costs: passed straight through to make_env().
        CONFIRMED BUG (via confirm_cost_bug.py): gymfolio's base env charges
        this as a FLAT PER-STEP DRAG regardless of actual turnover, not
        proportional to the change in weight -- a position held at a
        CONSTANT weight (zero real turnover after day 1) still loses
        transaction_costs+slippage EVERY single day. Default 0.002 kept here
        only so existing call sites don't silently change behavior; for any
        run whose result you intend to trust, pass 0.0 here (and slippage=0.0)
        until the cost-application bug itself is fixed at the wrapper level.
    :param float slippage: see transaction_costs -- same bug, same caveat.
        Always applied symmetrically regardless of transaction_costs_buy/_sell.
    :param float transaction_costs_buy: optional override for the buy-leg
        rate (asymmetric Korean cost structure: brokerage commission only).
        None (default) falls back to `transaction_costs` for both legs, so
        existing calls/sweeps are unaffected unless you opt in explicitly.
    :param float transaction_costs_sell: optional override for the sell-leg
        rate. Should already be fully loaded (brokerage + KRX securities
        transaction tax on sale proceeds). None (default) falls back to
        `transaction_costs`. Verify the applicable historical tax rate
        before setting this rather than assuming a constant figure across
        the whole 2000-2026 sample period.
    :param int n_envs: number of parallel environment copies for rollout
        collection. 1 (default) = DummyVecEnv, exactly today's behavior,
        single process. >1 = SubprocVecEnv, one OS process per env. Each
        worker is given its own seed (seed + worker_index) and calls
        set_global_seed() independently inside its own process before
        constructing its env -- necessary because gymfolio's env.reset(seed=...)
        is silently ignored (see set_global_seed()'s docstring), so without
        this, forked/spawned workers could inherit identical RNG state and
        sample the SAME sequence of episode-start dates, defeating the point
        of parallelism. Total rollout size per PPO update becomes
        n_envs * n_steps; consider lowering n_steps in build_model() if you
        want update batch size to stay comparable to a tuned n_envs=1 run.
    :param str device: 'cpu', 'mps', or 'auto', passed straight through to
        build_model().
    :param bool lr_schedule: False (default, unchanged) = constant learning_rate.
        True = linear decay to 0 over total_timesteps. See build_model()'s
        docstring for why this is the leading candidate fix for the
        steady checkpoint-selection decay seen on both reward types.
    :param float learning_rate: peak/constant LR, passed to build_model().
    :param int n_epochs: PPO epochs per rollout, passed to build_model().
        Test independently from lr_schedule, not combined with it.
    :param int n_steps: PPO rollout length per env per update, passed to
        build_model(). Was previously hardcoded to 2048; now sweepable.
    :param int batch_size: PPO minibatch size, passed to build_model(). Was
        previously hardcoded to 64; now sweepable. Must not exceed
        n_envs * n_steps.
    :param str algo: "ppo" (default, unchanged) or "ddpg". Passed straight
        through to build_model() -- see its docstring for which other
        arguments are algo-specific (ent_coef, n_epochs -> PPO only).
    :param bool enable_collapse_diagnostics: False (default, unchanged) =
        train exactly as before. True = attach CollapseDiagnosticsCallback
        alongside the checkpoint callback, logging policy entropy, advantage
        variance, and mean L1-distance-from-uniform-allocation to
        <out_dir>/collapse_diagnostics.csv once per rollout (every n_steps *
        n_envs env steps). Use this when running the ent_coef/lr sweep to
        diagnose WHY a config collapses to 1/N, not just whether it does.
    :param int rebalance_every: trading days between rebalances, passed
        straight through to env_factory.make_env(). 1 (default, unchanged) =
        daily rebalancing, identical to all prior behavior. >1 = coarser
        rebalancing (e.g. 5 ~ weekly, 21 ~ monthly) -- added to test whether
        forcing the policy to commit to a slower-changing allocation reveals
        a clearer signal underneath the small, continuous, near-uniform
        weight perturbations seen at daily frequency with no_trade_band=0.
        NOTE: evaluate_strategy.py's backtest_ppo_agent() does not yet
        accept this parameter -- pass it through there too before trusting
        an evaluation run at non-daily rebalancing.
    """
    if h5_path is None:
        args = parse_args()
        h5_path = args.h5_path
        seed = args.seed
        total_timesteps = args.total_timesteps
        out_dir = args.out_dir
        checkpoint_freq = args.checkpoint_freq
        reward_type = args.reward_type
        dsr_eta = args.dsr_eta
        dsr_variance_floor = args.dsr_variance_floor
        max_position_size = args.max_position_size
        max_turnover = args.max_turnover
        turnover_penalty = args.turnover_penalty
        no_trade_band = args.no_trade_band
        split = args.split
        normalize_reward = args.normalize_reward
        ent_coef = args.ent_coef
        transaction_costs = args.transaction_costs
        slippage = args.slippage
        transaction_costs_buy = args.transaction_costs_buy
        transaction_costs_sell = args.transaction_costs_sell
        n_envs = args.n_envs
        device = args.device
        lr_schedule = args.lr_schedule
        learning_rate = args.learning_rate
        n_epochs = args.n_epochs
        n_steps = args.n_steps
        batch_size = args.batch_size
        algo = args.algo
        enable_collapse_diagnostics = args.enable_collapse_diagnostics
        rebalance_every = args.rebalance_every

    split_arg = None if split == "none" else split

    set_global_seed(seed)

    os.makedirs(out_dir, exist_ok=True)
    monitor_path = os.path.join(out_dir, "monitor.csv")

    if n_envs == 1:
        # Unchanged from before: single process, Monitor writes directly to
        # monitor_path exactly as it always has.
        def _env_fn():
            return make_env(h5_path=h5_path, seed=seed, monitor_dir=monitor_path,
                             reward_type=reward_type, dsr_eta=dsr_eta,
                             dsr_variance_floor=dsr_variance_floor,
                             max_position_size=max_position_size, max_turnover=max_turnover,
                             turnover_penalty=turnover_penalty, no_trade_band=no_trade_band,
                             split=split_arg,
                             transaction_costs=transaction_costs, slippage=slippage,
                             transaction_costs_buy=transaction_costs_buy,
                             transaction_costs_sell=transaction_costs_sell,
                             rebalance_every=rebalance_every)

        vec_env = DummyVecEnv([_env_fn])
    else:
        # Parallel envs, one OS process each. Each worker needs its OWN seed
        # and its OWN call to set_global_seed() -- gymfolio's env.reset(seed=...)
        # is silently ignored (see set_global_seed()'s docstring above), so all
        # of an env's randomness (which date an episode starts on) comes from
        # process-global random/np.random/torch state. Without re-seeding per
        # worker, forked/spawned processes can end up with identical RNG state
        # and sample the SAME episode-start dates across "parallel" envs --
        # silently defeating the entire point of running them in parallel.
        #
        # No individual per-env Monitor file here (monitor_dir=None) -- N
        # processes writing the same CSV path concurrently would corrupt it.
        # Monitor still wraps each env internally (make_env always applies
        # it) for in-memory episode tracking; VecMonitor below aggregates
        # across all workers into a single, safely-written file instead.
        def _make_env_fn(worker_idx):
            def _init():
                worker_seed = seed + worker_idx
                set_global_seed(worker_seed)
                return make_env(h5_path=h5_path, seed=worker_seed, monitor_dir=None,
                                 reward_type=reward_type, dsr_eta=dsr_eta,
                                 dsr_variance_floor=dsr_variance_floor,
                                 max_position_size=max_position_size, max_turnover=max_turnover,
                                 turnover_penalty=turnover_penalty, no_trade_band=no_trade_band,
                                 split=split_arg,
                                 transaction_costs=transaction_costs, slippage=slippage,
                                 transaction_costs_buy=transaction_costs_buy,
                                 transaction_costs_sell=transaction_costs_sell,
                                 rebalance_every=rebalance_every)
            return _init

        vec_env = SubprocVecEnv([_make_env_fn(i) for i in range(n_envs)])
        vec_env = VecMonitor(vec_env, filename=monitor_path)
        print(f"[main] Using {n_envs} parallel environments (SubprocVecEnv). "
              f"Rollout size per PPO update = n_envs * n_steps = "
              f"{n_envs} * {n_steps} = {n_envs * n_steps}")
    if normalize_reward:
        # norm_obs=False deliberately: features are already z-scored upstream
        # in the H5 build, and NOT normalizing observations means the trained
        # policy sees the exact same input distribution at evaluation time
        # with zero changes needed elsewhere -- evaluate_strategy.py and
        # diagnose_training.py never touch this wrapper at all.
        # gamma matches PPO's own gamma below (0.99), since VecNormalize's
        # running reward-variance estimate uses a discounted-return calculation
        # internally that should be consistent with the actual RL discount factor.
        vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True,
                                clip_reward=10.0, gamma=0.99)

    # NOTE on n_envs > 1: SB3's CheckpointCallback counts CALLS to _on_step
    # (once per rollout step across all parallel envs collectively), not raw
    # timesteps -- so with n_envs workers, a checkpoint actually saves every
    # (checkpoint_freq * n_envs) timesteps unless checkpoint_freq is divided
    # by n_envs beforehand. Left as an explicit division here (rather than
    # silently changing the parameter's meaning) so checkpoint spacing stays
    # predictable and comparable to your n_envs=1 sweep runs.
    effective_checkpoint_freq = max(1, checkpoint_freq // n_envs)
    checkpoint_callback = CheckpointCallback(
        save_freq=effective_checkpoint_freq,
        save_path=os.path.join(out_dir, "checkpoints"),
        name_prefix=f"{algo}_pilot4",  # e.g. "ppo_pilot4" or "ddpg_pilot4" --
                                        # _list_checkpoints()'s glob pattern
                                        # ("*_steps.zip") matches any prefix,
                                        # so this is purely for human legibility
                                        # when browsing a checkpoints/ folder.
    )

    model = build_model(
        vec_env,
        seed=seed,
        tensorboard_log=os.path.join(out_dir, "tb_logs"),
        ent_coef=ent_coef,
        device=device,
        lr_schedule=lr_schedule,
        learning_rate=learning_rate,
        n_epochs=n_epochs,
        n_steps=n_steps,
        batch_size=batch_size,
        algo=algo,
    )

    callbacks = [checkpoint_callback]
    if enable_collapse_diagnostics:
        # n_assets inferred from the action space rather than a separate
        # parameter, so this can never silently mismatch the actual universe
        # size (4-ticker pilot vs. 86-ticker full run) for whichever h5_path
        # was actually passed in.
        n_assets = vec_env.action_space.shape[-1]
        collapse_callback = CollapseDiagnosticsCallback(
            n_assets=n_assets,
            log_path=os.path.join(out_dir, "collapse_diagnostics.csv"),
            verbose=1,
        )
        callbacks.append(collapse_callback)
        print(f"[main] Collapse diagnostics enabled -- logging to "
              f"{os.path.join(out_dir, 'collapse_diagnostics.csv')} "
              f"(n_assets={n_assets})")

    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList(callbacks),
        progress_bar=True,
    )

    final_path = os.path.join(out_dir, "final_model")
    model.save(final_path)
    print(f"Training complete. Final model saved to {final_path}")
    return model  # returned (not just saved) so notebook users can inspect it directly


if __name__ == "__main__":
    main()