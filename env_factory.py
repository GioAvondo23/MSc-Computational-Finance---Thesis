"""
env_factory.py — loads the gymfolio-format H5 file and constructs the
PortfolioOptimizationEnv, wrapped for PPO-safe continuous action handling.

Schema-derived, not schema-hardcoded: reads whatever tickers/features are
present in the H5 rather than assuming a fixed count, so this keeps working
when the final feature build (with more tiers) replaces the pilot H5.
"""

import numpy as np
import pandas as pd
import torch
import gymnasium
from gymnasium.spaces import Box
from stable_baselines3.common.monitor import Monitor

from gymfolio.envs.base import PortfolioOptimizationEnv


def get_split_date_range(h5_path: str = None, split: str = None, train_frac: float = 0.70,
                          val_frac: float = 0.20, range_start: str = "2000-01-01",
                          range_end: str = None, date_index: pd.DatetimeIndex = None
                          ) -> tuple[pd.Timestamp, pd.Timestamp]:
    """
    Computes the (start, end) date boundaries for a chronological train/val/test
    split, based on trading-day COUNT (not calendar-day count) within [range_start,
    range_end] -- so the requested 70/20/10 proportions reflect the actual number
    of tradeable rows the env will see, not raw calendar time.

    Each split gets a single, fully contiguous, non-overlapping block of the real
    historical data -- no interior dates are removed or stitched together. An env
    built from only the train block's data literally cannot generate an episode
    touching val/test dates, since gymfolio derives its entire notion of
    "available dates" from whatever data it's constructed with.

    :param str h5_path: path to the H5 file (used only to read the date index).
        Ignored if date_index is provided directly.
    :param str split: "train", "val", or "test"
    :param float train_frac: fraction of in-range trading days allocated to train
    :param float val_frac: fraction allocated to val (remainder goes to test)
    :param str range_start: overall range start (inclusive), e.g. "2000-01-01"
    :param str range_end: overall range end (inclusive); None = use all available data
    :param pd.DatetimeIndex date_index: if the caller already loaded the H5 (e.g.
        make_env() already has df_ohlc in hand), pass its index here to avoid
        reloading and reprocessing the whole file a second time just to compute
        split boundaries.
    :return: (start_date, end_date) as pd.Timestamp, inclusive on both ends
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")

    if date_index is None:
        if h5_path is None:
            raise ValueError("Must provide either h5_path or date_index")
        df_ohlc, _ = load_gymfolio_h5(h5_path)
        date_index = df_ohlc.index

    dates = date_index[(date_index >= pd.Timestamp(range_start)) &
                        (date_index <= (pd.Timestamp(range_end) if range_end else date_index.max()))]
    n = len(dates)
    if n == 0:
        raise ValueError(f"No trading days found in range [{range_start}, {range_end}]")

    train_end_idx = int(n * train_frac)
    val_end_idx = int(n * (train_frac + val_frac))

    if split == "train":
        return dates[0], dates[train_end_idx - 1]
    elif split == "val":
        return dates[train_end_idx], dates[val_end_idx - 1]
    else:  # test
        return dates[val_end_idx], dates[-1]


def load_gymfolio_h5(h5_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Reads the two HDFStore frames written by build_gymfolio_h5.py:
      - /instruments           -> raw OHLC prices, MultiIndex columns (Ticker, Field)
      - /technical_indicators  -> feature matrix, MultiIndex columns (Ticker, Feature)

    Returns (df_ohlc, df_observations) exactly as gymfolio's
    PortfolioOptimizationEnv expects them.
    """
    with pd.HDFStore(h5_path, mode="r") as store:
        keys = store.keys()
        required = {"/instruments", "/technical_indicators"}
        missing = required - set(keys)
        if missing:
            raise ValueError(
                f"H5 file {h5_path} is missing expected key(s) {missing}. "
                f"Found keys: {keys}. If the finalized feature build adds a "
                f"third frame (e.g. /fundamentals), this loader needs a new branch."
            )
        df_ohlc = store["instruments"]
        df_observations = store["technical_indicators"]

    # --- schema sanity checks, fail loudly rather than silently misalign ---
    ohlc_tickers = set(c[0] for c in df_ohlc.columns)
    obs_tickers = set(c[0] for c in df_observations.columns)
    if ohlc_tickers != obs_tickers:
        raise ValueError(
            f"Ticker mismatch between /instruments {sorted(ohlc_tickers)} "
            f"and /technical_indicators {sorted(obs_tickers)}. "
            f"gymfolio derives instrument ordering from df_observations and "
            f"re-indexes df_ohlc against it -- a mismatch here fails inside "
            f"preprocess_returns(), not here, with a much less readable error."
        )

    ohlc_fields = set(c[1] for c in df_ohlc.columns)
    if not {"Open", "Close"}.issubset(ohlc_fields):
        raise ValueError(
            f"/instruments must contain at least 'Open' and 'Close' fields "
            f"(required by gymfolio's create_return_matrices). Found: {ohlc_fields}"
        )

    # Align date ranges: keep only dates present in both frames.
    common_index = df_ohlc.index.intersection(df_observations.index)
    df_ohlc = df_ohlc.loc[common_index].sort_index()
    df_observations = df_observations.loc[common_index].sort_index()

    # --- numpy/gymfolio version workaround ---
    # gymfolio's base.py does `self.df_ohlc.index.values.tolist()` to build
    # `available_dates`, then uses those values as pandas .loc[] slice bounds.
    # At nanosecond precision, `.tolist()` on a datetime64[ns] array returns
    # raw nanosecond-epoch ints, not datetime.datetime objects, because ns
    # precision exceeds what datetime.datetime supports. This silently
    # breaks every date-slicing call inside the env (reset(), step()) with
    # a TypeError. Downcasting to microsecond precision is lossless for
    # daily OHLC data and makes .tolist() return real datetime.datetime
    # objects again.
    df_ohlc.index = df_ohlc.index.as_unit("us")
    df_observations.index = df_observations.index.as_unit("us")

    # --- replicate gymfolio's own df_ohlc.dropna() BEFORE handing data over ---
    # PortfolioOptimizationEnv.__init__ does `self.df_ohlc = df_ohlc.dropna()`
    # internally, and derives `available_dates` (used for all lookback-window
    # position counting) from that POST-dropna index. But it never applies
    # the same filtering to df_observations. If any date has a NaN in the
    # OHLC data (thin trading, data gaps) but is fully populated in the
    # feature frame, that date silently survives in df_observations while
    # vanishing from available_dates -- causing `.loc[]` date-range slices
    # in step()/reset() to occasionally include one extra row, which blows
    # up DummyVecEnv with a shape mismatch (found via testing: (7,24) vs
    # the declared (6,24) observation space). We replicate the dropna here
    # so both frames are aligned to the exact same dates before gymfolio
    # ever sees them.
    df_ohlc_clean = df_ohlc.dropna()
    n_dropped = len(df_ohlc) - len(df_ohlc_clean)
    if n_dropped > 0:
        print(f"[load_gymfolio_h5] Dropping {n_dropped} date(s) with NaN OHLC "
              f"values (mirrors gymfolio's internal df_ohlc.dropna()), and "
              f"aligning df_observations to match.")
        df_ohlc = df_ohlc_clean
        df_observations = df_observations.loc[df_observations.index.intersection(df_ohlc.index)]

    return df_ohlc, df_observations


class SoftmaxActions(gymnasium.ActionWrapper):
    """
    Converts PPO's raw continuous action output into a valid long-only,
    fully-invested weight vector via softmax, BEFORE it reaches gymfolio's
    own (unsafe) normalization in step():

        self.new_weights = torch.Tensor(action) / torch.Tensor(action).sum()

    Without this wrapper, negative raw actions summing near zero can blow up
    or produce negative weights -- the NaN failure mode noted in prior runs.

    Softmax guarantees: all outputs > 0, outputs sum to 1, defined for any
    real-valued input (no division-by-near-zero case).
    """

    def __init__(self, env):
        super().__init__(env)
        # Actions arrive from PPO as an unbounded-in-theory real vector, but
        # SB3 requires a FINITE Box for continuous action spaces (it uses the
        # bounds to construct the policy's output distribution -- PPO()
        # raises "Continuous action space must have a finite lower and upper
        # bound" at construction time if we declare +/-inf). Softmax handles
        # any real-valued input correctly, so a generously wide finite range
        # costs us nothing in practice; raw PPO outputs before its own
        # tanh/clipping essentially never approach +/-20 anyway.
        n = env.action_space.shape[0]
        self.action_space = Box(low=-20.0, high=20.0, shape=(n,), dtype=np.float32)

    def action(self, action):
        action = np.asarray(action, dtype=np.float64)
        # standard numerically-stable softmax
        shifted = action - action.max()
        exp = np.exp(shifted)
        return exp / exp.sum()


class PositionConstraintWrapper(gymnasium.Wrapper):
    """
    Applies training-time trading constraints on top of already-valid
    (post-softmax) long-only weights. Sits ABOVE SoftmaxActions in the
    wrapper stack -- it receives a valid simplex vector as its `action`,
    not raw PPO output.

    Four things, composable independently (each has a value that disables it):

    1. HARD -- max position size: caps any single asset's weight at
       `max_position_size`, redistributing the excess proportionally across
       assets still under the cap (iterative water-filling projection onto
       the simplex intersected with box constraint [0, max_position_size]).
       Redistributing excess can itself push another asset over the cap, so
       this iterates until stable (at most n_assets+1 passes; raises if it
       somehow still hasn't converged, rather than silently returning an
       out-of-spec weight -- see the n_assets+1-pass fix in _cap_position_size).

    2. HARD -- max turnover: if the proposed trade's total absolute weight
       change exceeds `max_turnover`, blends the proposed weights toward the
       previous weights just enough to respect the budget (same direction
       of trade, smaller magnitude), rather than rejecting the action outright.

    3. REAL COST -- transaction_costs_buy/_sell + slippage, applied here
       rather than inside the base env. CONFIRMED VIA DIRECT TESTING (a
       position held at a CONSTANT weight, zero turnover after day 1, still
       lost cost EVERY SINGLE DAY when those params were passed to the base
       env constructor): gymfolio's own PortfolioOptimizationEnv charges
       transaction_costs/slippage as a FLAT PER-STEP DRAG regardless of
       actual turnover, not proportional to the change in weight. make_env()
       now ALWAYS constructs the base env with transaction_costs=0.0,
       slippage=0.0 (see below) and this wrapper applies the real,
       turnover-proportional cost instead.

       ASYMMETRIC BY DESIGN (Korean equities): brokerage commission is
       charged on both legs, but the KRX securities transaction tax is
       charged on SELL proceeds only, not on buys. A single
       sum(|w_new - w_old|) turnover figure can't express that distinction,
       so this wrapper splits each rebalance's weight delta into a buy leg
       (positive changes) and a sell leg (negative changes) and applies
       transaction_costs_buy to the former and transaction_costs_sell
       (which should already be brokerage + tax, fully loaded) to the
       latter. Slippage is treated as symmetric market impact and applied
       to both legs equally. Passing equal buy/sell rates recovers the old
       symmetric behavior exactly.

       Both the total cost and the per-leg turnover are recorded via
       info["cost"]/info["executed_turnover"]/info["buy_turnover"]/
       info["sell_turnover"] so evaluate_strategy.py can reconstruct a
       correctly cost-adjusted return series post-hoc, using the EXACT SAME
       leg-split formula that should also be applied to the classical
       benchmarks in backtest_weights() -- so PPO and the benchmarks stay on
       identical, asymmetry-aware cost accounting. (backtest_weights() isn't
       in this file -- it needs the equivalent buy/sell split applied there
       too, or the comparison silently reverts to symmetric costs for the
       benchmarks while PPO gets the realistic asymmetric ones.)

    4. SOFT -- turnover penalty: an OPTIONAL, ADDITIONAL shaping term on top
       of the real cost above, subtracting `turnover_penalty * executed_turnover`
       from reward. This is separate from (3): (3) is the real, unavoidable
       cost baked into every return calculation; this is an extra training-time
       nudge toward even less trading than the real cost alone would encourage.
       0.0 disables it (the real cost from (3) still applies regardless).

    :param float max_position_size: max weight for a single asset, in (0, 1].
        1.0 disables the position-size cap.
    :param float max_turnover: max sum(|w_t - w_{t-1}|) per rebalance.
        None disables the turnover cap.
    :param float transaction_costs_buy: REAL proportional cost applied per
        unit of BUY-leg turnover (brokerage commission only, for the Korean
        case -- no transaction tax on purchases). This is the actual cost
        that should be used for the H5's realistic-cost design goal -- pass
        the real value here, and 0.0 (the new default) to the base env /
        make_env's own transaction_costs argument, not the other way around.
    :param float transaction_costs_sell: REAL proportional cost applied per
        unit of SELL-leg turnover. For the Korean case this should be the
        FULLY LOADED rate -- brokerage commission PLUS the KRX securities
        transaction tax (levied on sale proceeds only). Verify the current/
        historical tax rate against KRX or a broker fee schedule before
        relying on this figure; it is not something to take on faith from a
        prior training run or a remembered number.
    :param float slippage: REAL proportional slippage, treated as symmetric
        market impact and added to BOTH transaction_costs_buy and
        transaction_costs_sell.
    :param float turnover_penalty: EXTRA coefficient subtracted from reward
        per unit of executed turnover (buy leg + sell leg), on top of the
        real cost. 0.0 disables this extra shaping (the real cost still
        applies).
    :param float reward_scale: post-hoc multiplier applied to the FULLY
        ASSEMBLED reward (raw D_t or log-return, minus real cost, minus
        turnover_penalty) -- i.e. applied last, after every other term, so
        the relative weighting between the reward signal and the real cost
        stays exactly as calibrated; only the overall magnitude PPO sees
        changes. 1.0 (default) is a no-op, byte-identical to every existing
        call site. DIAGNOSTIC ADDITION (2026-08-19): DSR's magnitude is
        small enough that the optimizer may not have enough signal to act
        on even when the signal itself is clean (per the eta/log_return
        sweeps -- both cut advantage_var by 1-2 orders of magnitude with no
        Sharpe improvement). This does NOT affect evaluation/backtesting at
        all -- evaluate_strategy.backtest_ppo_agent() reads
        trajectory_returns/info["cost"] directly, never the `reward` value,
        so Sharpe/return metrics are computed identically regardless of
        this parameter. Scaling raw returns BEFORE they reach DSR's formula
        would NOT be equivalent to this -- DSR's (B-A^2)^1.5 denominator
        means scaling the input return by k scales D_t by roughly 1/k for
        large k, the opposite of the intended effect. This scales the
        OUTPUT instead, which is unambiguous regardless of reward_type.
    """

    def __init__(self, env, max_position_size: float = 1.0,
                 max_turnover: float = None,
                 transaction_costs_buy: float = 0.0,
                 transaction_costs_sell: float = 0.0,
                 slippage: float = 0.0, turnover_penalty: float = 0.0,
                 no_trade_band: float = 0.0, reward_scale: float = 1.0):
        super().__init__(env)
        if not (0.0 < max_position_size <= 1.0):
            raise ValueError(f"max_position_size must be in (0, 1], got {max_position_size}")
        self.max_position_size = max_position_size
        self.max_turnover = max_turnover
        self.transaction_costs_buy = transaction_costs_buy
        self.transaction_costs_sell = transaction_costs_sell
        self.slippage = slippage
        self.turnover_penalty = turnover_penalty
        self.no_trade_band = no_trade_band
        self.reward_scale = reward_scale
        self._prev_weights = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Unknown until the first step's action arrives -- no trade has
        # happened yet this episode, so there's nothing to compute turnover
        # against on step 1.
        self._prev_weights = None
        return obs, info

    def _cap_position_size(self, w: np.ndarray) -> np.ndarray:
        if self.max_position_size >= 1.0:
            return w
        w = w.copy()
        n = len(w)
        # BUGFIX (deeper than the earlier range(n+1) patch): the previous
        # version recomputed `over`/`under` fresh from `w` every pass, which
        # meant an asset already capped in an earlier pass (sitting exactly
        # AT max_position_size, so `w > cap` is False) could be classified
        # "under" again in a LATER pass and receive more redistributed
        # excess -- pushing it back over the cap and undoing its own
        # capping. That's a genuine oscillation, not just a slow
        # convergence -- confirmed via a RuntimeError during real training
        # (range(n+1) wasn't enough, because the issue was never insufficient
        # passes, it was assets being un-capped and re-capped indefinitely).
        #
        # Fix: `locked` permanently marks every asset ever capped. Once
        # locked, an asset is NEVER reconsidered for redistribution again --
        # each pass either finds no new violators among the remaining FREE
        # assets and terminates, or locks strictly one more asset. Since
        # there are only n assets, this is guaranteed to terminate within at
        # most n passes, with no possibility of oscillation.
        locked = np.zeros(n, dtype=bool)

        for _ in range(n):
            newly_over = (~locked) & (w > self.max_position_size)
            if not newly_over.any():
                break
            excess = (w[newly_over] - self.max_position_size).sum()
            w[newly_over] = self.max_position_size
            locked |= newly_over

            free = ~locked
            if not free.any():
                # Degenerate case: every asset locked at cap and caps don't
                # sum to 1 (e.g. 4 assets, cap=0.2 -> max total 0.8).
                # Renormalize what's left rather than silently returning
                # weights that don't sum to 1.
                break
            w[free] += excess * (w[free] / w[free].sum())
        else:
            still_over = (~locked) & (w > self.max_position_size)
            if still_over.any():
                raise RuntimeError(
                    f"_cap_position_size did not converge within {n} passes "
                    f"for max_position_size={self.max_position_size} on {n} "
                    f"assets -- with the locked-set fix this should be "
                    f"mathematically impossible; investigate rather than "
                    f"trust the output."
                )

        return w / w.sum()

    def _cap_turnover(self, w_proposed: np.ndarray) -> np.ndarray:
        if self.max_turnover is None or self._prev_weights is None:
            return w_proposed
        turnover = np.abs(w_proposed - self._prev_weights).sum()
        if turnover <= self.max_turnover:
            return w_proposed
        alpha = self.max_turnover / turnover
        return self._prev_weights + alpha * (w_proposed - self._prev_weights)

    def _apply_no_trade_band(self, w_proposed: np.ndarray) -> tuple[np.ndarray, int]:
        """
        Deadband filter: any single asset whose proposed weight change is
        smaller than `no_trade_band` gets snapped back to its previous
        weight (i.e. that asset simply isn't traded this step), then the
        whole vector is renormalized back to sum-to-1.

        Rationale: diagnostic work (compare_weight_trajectories.py,
        v8-v12 ablations) found the policy staying near-uniform in
        aggregate (effective-N ~ n_assets throughout) while
        mean_daily_turnover climbed steadily across training regardless of
        learning_rate/dsr_eta/ent_coef/n_steps -- i.e. persistent,
        undirected per-asset churn with no coherent allocation bet behind
        it, each unit of which pays real cost via transaction_costs_buy/
        sell/slippage for no offsetting expected return. This is a
        standard deadband/inaction-band response to exactly that failure
        mode (cf. FR-LUX's "induced inaction bands due to proportional
        costs" in the literature review). It does NOT address the
        root cause (advantage_var stayed persistently noisy across every
        hyperparameter tested) -- it filters the resulting costly trades
        at the execution layer, and should be documented as exactly that:
        a symptom-level mitigation, not a fix to the underlying noisy
        advantage signal.

        no_trade_band=0.0 (default) disables this entirely -- every asset
        trades as proposed, identical to pre-existing behavior.

        :return: (filtered weights, n_assets_snapped) -- the count is
            surfaced via info["no_trade_band_n_snapped"] in step() below,
            so you can directly verify the band is actually filtering
            something (rather than silently being a no-op because the
            threshold is set too small relative to real weight changes).
        """
        if self.no_trade_band <= 0.0 or self._prev_weights is None:
            return w_proposed, 0

        delta = w_proposed - self._prev_weights
        below_band = np.abs(delta) < self.no_trade_band
        n_snapped = int(below_band.sum())
        if n_snapped == 0:
            return w_proposed, 0

        w = w_proposed.copy()
        w[below_band] = self._prev_weights[below_band]
        # Renormalize: snapping some assets back to their previous weight
        # while leaving others at their (already position/turnover-capped)
        # proposed weight generally breaks sum-to-1, same reasoning as the
        # defensive renormalization already done in step() after
        # _cap_position_size/_cap_turnover.
        w = w / w.sum()
        return w, n_snapped

    def step(self, action):
        w = np.asarray(action, dtype=np.float64)
        w = self._cap_position_size(w)
        w = self._cap_turnover(w)
        w, n_snapped = self._apply_no_trade_band(w)
        # Defensive renormalization: water-filling and turnover-blending are
        # each individually mass-preserving on paper, but chained floating
        # point error could drift the sum slightly away from 1.0.
        w = w / w.sum()

        if self._prev_weights is None:
            buy_turnover = 0.0
            sell_turnover = 0.0
        else:
            delta = w - self._prev_weights
            # Positive deltas are buys (weight increased), negative deltas
            # are sells (weight decreased). Splitting the legs is what makes
            # an asymmetric cost structure expressible at all -- a single
            # sum(|delta|) turnover figure can't distinguish "bought 5%"
            # from "sold 5%", but the KRX securities transaction tax is
            # charged on sell proceeds only, not on buys.
            buy_turnover = float(np.clip(delta, 0, None).sum())
            sell_turnover = float(np.clip(-delta, 0, None).sum())
        executed_turnover = buy_turnover + sell_turnover
        self._prev_weights = w

        obs, reward, terminated, truncated, info = self.env.step(w)

        # REAL cost, turnover-proportional and buy/sell-asymmetric -- see
        # class docstring point (3). The base env was constructed with
        # transaction_costs=0.0, slippage=0.0 (enforced in make_env()), so
        # `reward`/trajectory_returns coming out of self.env.step() above
        # are genuinely cost-free; this is the ONLY place a cost is applied.
        # Slippage is symmetric market impact, added to both legs; the buy/
        # sell rate split is what carries the Korean tax asymmetry.
        buy_cost = buy_turnover * (self.transaction_costs_buy + self.slippage)
        sell_cost = sell_turnover * (self.transaction_costs_sell + self.slippage)
        cost = buy_cost + sell_cost
        reward = reward - cost - self.turnover_penalty * executed_turnover
        # Applied LAST, after cost and turnover_penalty are already
        # subtracted -- preserves the calibrated relative weighting between
        # the reward signal and the real cost; only overall PPO-visible
        # magnitude changes. 1.0 is a no-op. See __init__ docstring for why
        # this lives here rather than scaling DSR's input returns.
        reward = reward * self.reward_scale

        info["executed_turnover"] = executed_turnover
        info["buy_turnover"] = buy_turnover
        info["sell_turnover"] = sell_turnover
        info["cost"] = cost
        info["no_trade_band_n_snapped"] = n_snapped
        # Deployed weight vector, post all constraints. Primarily for
        # diagnostics: e.g. measuring ||w - uniform||_1 to check whether the
        # policy has collapsed toward the 1/N benchmark rather than genuinely
        # picking non-trivial allocations.
        info["weights"] = w.copy()
        # Reward-shaping diagnostics, meaningful when reward_type is
        # "differential_sharpe" (self.env is a DifferentialSharpeEnv) or
        # "sortino" (self.env is a SortinoEnv) -- both classes expose the same
        # _last_r_t/_last_d_t/_last_variance_est attribute names deliberately,
        # so this block works unmodified for either reward type. getattr
        # defaults to NaN so this is a harmless no-op for reward_type="log_return"
        # runs, where self.env is a plain PortfolioOptimizationEnv without these
        # attributes. NOTE: the dict keys below still say "dsr_*" for backward
        # compatibility with existing collapse_diagnostics.csv columns/analysis
        # scripts -- for a reward_type="sortino" run, these columns hold the
        # SORTINO reward's diagnostics, not DSR's. Keep this in mind when reading
        # collapse_diagnostics.csv for a sortino run; rename if this becomes a
        # permanent (not diagnostic-only) reward option.
        info["dsr_raw_return"] = getattr(self.env, "_last_r_t", float("nan"))
        info["dsr_d_t"] = getattr(self.env, "_last_d_t", float("nan"))
        info["dsr_variance_est"] = getattr(self.env, "_last_variance_est", float("nan"))
        return obs, reward, terminated, truncated, info


class DifferentialSharpeEnv(PortfolioOptimizationEnv):
    """
    PortfolioOptimizationEnv with the Differential Sharpe Ratio (Moody & Saffell,
    "Learning to trade via direct reinforcement", 2001 -- paper #61 in the
    literature tracker) as the per-step reward, instead of the base class's
    sum-of-log-returns.

    Unlike a static/batch Sharpe ratio computed once over a completed episode,
    this maintains running first/second moment estimates (A, B) of returns and
    emits, at every step, the marginal contribution to the Sharpe ratio -- i.e.
    the reward reflects whether THIS step's return improved or worsened the
    running risk-adjusted performance, not just the return itself.

    :param float eta: adaptation rate for the running A/B moment estimates.
        Higher = faster-forgetting (more reactive to recent returns, noisier).
        Lower = slower-forgetting (smoother, more lag). 0.01 is the value used
        in Moody & Saffell's original paper as a reasonable starting point.
    :param float variance_floor: floor applied directly to the running
        variance estimate (B - A^2) before raising to the 1.5 power in the
        denominator. MUST be calibrated against the actual portfolio return
        data via calibrate_dsr_variance_floor.py -- do not trust a default
        picked without checking the real variance distribution first. Too
        low and this doesn't meaningfully protect against reward spikes;
        too high and it distorts the reward signal during genuinely calm
        (not just numerically fragile) market periods, which is its own
        way of destroying signal (the same failure mode normalize_reward=True
        caused, just via a different mechanism).
    """

    def __init__(self, *args, eta: float = 0.01, variance_floor: float = 1e-4, **kwargs):
        self.eta = eta
        self.variance_floor = variance_floor
        self._A = 0.0  # running first moment (mean return)
        self._B = 0.0  # running second moment (mean squared return)
        self._last_r_t = float("nan")            # diagnostic: see compute_reward()
        self._last_d_t = float("nan")             # diagnostic: see compute_reward()
        self._last_variance_est = float("nan")    # diagnostic: see compute_reward()
        super().__init__(*args, **kwargs)

    def reset(self, seed: int = None, options: dict = None) -> tuple:
        # Reset the running moments at the start of every episode. Each
        # episode starts at a random historical date (per gymfolio's own
        # reset() logic); letting A/B persist across episodes would blend
        # unrelated market regimes into one running estimate, which defeats
        # the point of resetting the episode's start date at all.
        self._A = 0.0
        self._B = 0.0
        return super().reset(seed=seed, options=options)

    def compute_reward(self, r) -> torch.Tensor:
        """
        :param r: torch.Tensor of per-period returns (length > 1 only if
            rebalance_every > 1, i.e. multiple days elapsed between decisions)
        :return: summed differential Sharpe increments across all periods in r
        """
        # Floor applied to the VARIANCE ESTIMATE itself (B - A^2), not just as
        # a final-denom cutoff. CONFIRMED VIA DIAGNOSTICS: the previous version
        # only guarded the case where denom was already ~0 (< 1e-8), substituting
        # d_t=0.0 there -- but denom = variance^1.5 is extremely sensitive to
        # small dips in the running variance estimate (a routine drop from e.g.
        # 1e-3 to 1e-4 shrinks denom ~31x), so d_t could spike to large FINITE
        # values well before the 1e-8 cutoff ever triggered. Found via an actual
        # advantage_var outlier of 15826 (vs. a run median of ~15) at one step
        # in a 1M-timestep full-universe training run, traced back to exactly
        # this mechanism. Flooring the variance directly, rather than only
        # gating on the final denom, bounds d_t's magnitude smoothly instead
        # of all-or-nothing. See calibrate_dsr_variance_floor.py for how this
        # value was chosen from the actual return data rather than guessed.
        variance_floor = self.variance_floor

        total_reward = 0.0
        # Track the single largest-magnitude d_t this call produced, and the
        # raw return r_t that produced it -- this is what lets us confirm
        # or rule out whether a given advantage_var spike (seen in
        # collapse_diagnostics.csv) was caused by a genuinely extreme return
        # in the underlying market data, versus a residual reward-shaping
        # artifact. See PositionConstraintWrapper.step() for how these surface
        # into info, and CollapseDiagnosticsCallback for how they get logged.
        max_abs_d_t = 0.0
        r_t_at_max = float("nan")
        variance_est_at_max = float("nan")
        for r_t in r.flatten().tolist():
            delta_A = r_t - self._A
            delta_B = r_t ** 2 - self._B
            variance_est = max(self._B - self._A ** 2, variance_floor)
            denom = variance_est ** 1.5

            d_t = (self._B * delta_A - 0.5 * self._A * delta_B) / denom

            if abs(d_t) > abs(max_abs_d_t):
                max_abs_d_t = d_t
                r_t_at_max = r_t
                variance_est_at_max = variance_est

            self._A += self.eta * delta_A
            self._B += self.eta * delta_B
            total_reward += d_t

        self._last_r_t = r_t_at_max
        self._last_d_t = max_abs_d_t
        self._last_variance_est = variance_est_at_max

        return torch.tensor(total_reward, dtype=torch.float32)


class SortinoEnv(PortfolioOptimizationEnv):
    """
    PortfolioOptimizationEnv with an online Differential Sortino Ratio as the
    per-step reward -- same Moody & Saffell (2001) recursive derivation as
    DifferentialSharpeEnv above, but the running second-moment estimate is
    computed from the DOWNSIDE part of the return only (min(r, 0)^2) rather
    than the full squared return. Mean return (_A) is still tracked over the
    full distribution -- only the risk term changes.

    NOTE ON THE DENOMINATOR -- deliberately NOT a copy of DifferentialSharpeEnv's
    (B - A^2)^1.5: DSR's term is variance ABOUT THE MEAN, correct for a
    standard Sharpe ratio. Sortino's downside deviation is semi-deviation
    about a fixed threshold (MAR, here 0), not about the mean -- so the
    denominator here is B_down^1.5 directly, with no "- A^2" term. Subtracting
    A^2 (the square of the FULL-distribution mean) from a downside-only second
    moment has no clean semi-deviation interpretation and would silently
    understate the reward's risk-aversion whenever A^2 is non-negligible.
    Verified symbolically (d/dA[A/sqrt(B_down)] = 1/sqrt(B_down),
    d/dB_down[A/sqrt(B_down)] = -A/(2*B_down^1.5)) before writing this.

    Everything ELSE (eta smoothing, variance floor guard, diagnostic
    attribute names) mirrors DifferentialSharpeEnv, so a reward_type="sortino"
    run is comparable to a reward_type="differential_sharpe" run under
    single-variable isolation: same eta, same floor value, same diagnostic
    columns downstream in collapse_diagnostics.csv.

    MAR (minimum acceptable return) is fixed at 0 -- i.e. "downside" means
    any negative daily return, not a shortfall against a risk-free or
    benchmark target. Same undocumented-limitation pattern as r_f=0 elsewhere
    in this pipeline; flag it the same way if this reward type gets written up.

    :param float eta: adaptation rate for the running A/downside-B moment
        estimates. Same meaning and same default as DifferentialSharpeEnv's eta.
    :param float variance_floor: floor applied to the running DOWNSIDE
        variance estimate before raising to the 1.5 power. Reuses
        DifferentialSharpeEnv's calibrated value by default when called from
        make_env(), but note the downside-only distribution has a different
        scale than the full-return distribution DSR's floor was calibrated
        against -- treat this as a starting assumption for a first diagnostic
        run, not a settled calibration. If the run below shows the floor
        clamping on most steps (log this explicitly), recalibrate against
        the downside-only distribution the same way calibrate_dsr_variance_floor.py
        did for DSR before drawing conclusions from the run.
    """

    def __init__(self, *args, eta: float = 0.01, variance_floor: float = 1e-4, **kwargs):
        self.eta = eta
        self.variance_floor = variance_floor
        self._A = 0.0   # running first moment (mean return, full distribution)
        self._B = 0.0   # running second moment, DOWNSIDE ONLY (mean of min(r,0)^2)
        self._last_r_t = float("nan")
        self._last_d_t = float("nan")
        self._last_variance_est = float("nan")
        super().__init__(*args, **kwargs)

    def reset(self, seed: int = None, options: dict = None) -> tuple:
        self._A = 0.0
        self._B = 0.0
        return super().reset(seed=seed, options=options)

    def compute_reward(self, r) -> torch.Tensor:
        """
        :param r: torch.Tensor of per-period returns (length > 1 only if
            rebalance_every > 1)
        :return: summed differential Sortino increments across all periods in r
        """
        variance_floor = self.variance_floor

        total_reward = 0.0
        max_abs_d_t = 0.0
        r_t_at_max = float("nan")
        variance_est_at_max = float("nan")
        for r_t in r.flatten().tolist():
            downside_sq = min(r_t, 0.0) ** 2  # zero contribution on up days
            delta_A = r_t - self._A
            delta_B = downside_sq - self._B
            # NOT "self._B - self._A**2" -- see class docstring. self._B is
            # already the downside second moment about the MAR=0 threshold,
            # not about the mean, so it needs no further centering.
            variance_est = max(self._B, variance_floor)
            denom = variance_est ** 1.5

            d_t = (self._B * delta_A - 0.5 * self._A * delta_B) / denom

            if abs(d_t) > abs(max_abs_d_t):
                max_abs_d_t = d_t
                r_t_at_max = r_t
                variance_est_at_max = variance_est

            self._A += self.eta * delta_A
            self._B += self.eta * delta_B
            total_reward += d_t

        self._last_r_t = r_t_at_max
        self._last_d_t = max_abs_d_t
        self._last_variance_est = variance_est_at_max

        return torch.tensor(total_reward, dtype=torch.float32)


def make_env(h5_path: str, seed: int, rebalance_every: int = 1,
             max_trajectory_len: int = 252, observation_frame_lookback: int = 5,
             transaction_costs: float = 0.002, slippage: float = 0.0005,
             transaction_costs_buy: float | None = None,
             transaction_costs_sell: float | None = None,
             monitor_dir: str | None = None, reward_type: str = "log_return",
             dsr_eta: float = 0.01, dsr_variance_floor: float = 1e-4,
             max_position_size: float = 1.0,
             max_turnover: float | None = None, turnover_penalty: float = 0.0,
             no_trade_band: float = 0.0,
             split: str | None = None, train_frac: float = 0.70, val_frac: float = 0.20,
             split_range_start: str = "2000-01-01", split_range_end: str | None = None,
             date_range: tuple[str, str] | None = None,
             reward_scale: float = 1.0):
    """
    Factory function: builds one fully-wrapped env instance.

    :param str h5_path: path to the gymfolio H5 file (pilot_5 or final panel -- same code path)
    :param int seed: seed for this env instance (paired with the global seed set in train_ppo.py)
    :param int rebalance_every: trading days between rebalances (1 = daily)
    :param int max_trajectory_len: episode length in rebalancing periods (252 ~ 1 trading year)
    :param int observation_frame_lookback: how many past periods the policy sees per decision
    :param float transaction_costs: REAL proportional transaction cost,
        applied SYMMETRICALLY to both buy and sell legs unless overridden by
        transaction_costs_buy/transaction_costs_sell below. CONFIRMED BUG:
        this is NOT passed to the base env constructor anymore -- gymfolio's
        own cost application charges this as a flat per-step drag regardless of
        actual turnover (verified: a position held at constant weight, zero
        turnover after day 1, still lost this amount EVERY day). It's applied
        instead at the PositionConstraintWrapper level, proportional to actual
        executed turnover -- see that class's docstring.
    :param float slippage: REAL proportional slippage -- same treatment as
        transaction_costs above. Always applied symmetrically to both legs,
        even when transaction_costs_buy/_sell are set, since slippage models
        market impact rather than a directional fee/tax.
    :param float transaction_costs_buy: optional override for the buy-leg
        rate, for modeling the asymmetric Korean cost structure (brokerage
        commission only -- no securities transaction tax on purchases). If
        None (default), falls back to `transaction_costs` for both legs, so
        existing call sites (run_sweep.py, training_script1.py) are
        unaffected unless you explicitly pass this. VERIFY the actual
        brokerage rate you intend to use rather than trusting a default here
        -- none is hardcoded for exactly that reason.
    :param float transaction_costs_sell: optional override for the sell-leg
        rate. Should be the FULLY LOADED rate: brokerage commission PLUS the
        KRX securities transaction tax (charged on sale proceeds only). If
        None (default), falls back to `transaction_costs` for both legs.
        The tax rate has changed in steps over the 2000-2026 sample period --
        confirm the applicable historical schedule (KRX / broker fee
        disclosures) before setting this rather than assuming a single
        constant rate applies across the whole backtest.
    :param str monitor_dir: directory for Monitor's episode-reward CSV logging; None disables file logging
    :param str reward_type: "log_return" (base gymfolio default), "differential_sharpe"
        (Moody & Saffell online Sharpe reward), or "sortino" (online differential
        Sortino ratio -- same recursive derivation, downside-only risk term; see
        SortinoEnv's docstring for the denominator, which is deliberately NOT the
        same shape as DifferentialSharpeEnv's)
    :param float dsr_eta: adaptation rate, used when reward_type is "differential_sharpe"
        or "sortino" (shared parameter name across both reward types)
    :param float dsr_variance_floor: floor on the running variance estimate inside
        DifferentialSharpeEnv/SortinoEnv, used when reward_type is "differential_sharpe"
        or "sortino". See DifferentialSharpeEnv's docstring and
        calibrate_dsr_variance_floor.py -- this MUST be calibrated against real data,
        not left at the default blindly. For "sortino" specifically, the DSR-calibrated
        value is only a starting assumption -- the downside-only distribution has a
        different scale (see SortinoEnv's docstring) and should be recalibrated before
        trusting results from more than a first diagnostic run.
    :param float max_position_size: hard cap on any single asset's weight, in (0, 1]. 1.0 disables.
    :param float max_turnover: hard cap on sum(|w_t - w_{t-1}|) per rebalance. None disables.
    :param float turnover_penalty: soft per-unit-turnover reward penalty. 0.0 disables.
    :param float no_trade_band: deadband width, in weight units. Any single
        asset whose proposed weight change (post position/turnover capping)
        is smaller than this gets snapped back to its previous weight
        instead of trading, then the vector is renormalized. 0.0 (default)
        disables this entirely -- identical to pre-existing behavior. See
        PositionConstraintWrapper._apply_no_trade_band()'s docstring for the
        motivating diagnostic finding (persistent, noise-driven per-asset
        churn with no coherent allocation signal behind it) before setting
        this to a nonzero value.
    :param str split: "train", "val", "test", or None (use full available history, no split).
        Each split gets its own fully contiguous, non-overlapping date range -- see
        get_split_date_range() for how boundaries are computed and why this doesn't
        require any interior purging/splicing.
    :param float train_frac: fraction of in-range trading days allocated to train (only used if split is set)
    :param float val_frac: fraction allocated to val; remainder goes to test (only used if split is set)
    :param str split_range_start: overall range start for the split computation, e.g. "2000-01-01"
    :param str split_range_end: overall range end for the split computation; None = use all available data
    :param tuple date_range: (start_date, end_date) as strings/Timestamps. HALF-OPEN:
        start is inclusive, end is EXCLUSIVE -- matches walk_forward_folds.Fold's
        convention exactly (e.g. Fold.train_end is literally the first date of val),
        so fold boundaries can be passed straight through with no off-by-one
        conversion at the call site. WALK-FORWARD ADDITION (2026-08-18): bypasses the
        split/train_frac/val_frac machinery entirely and slices df_ohlc/df_observations
        directly to this exact window -- used for expanding-window walk-forward folds,
        where each fold's train/val/test boundaries are precomputed date objects
        rather than fractions of a range. Mutually exclusive with `split`; passing both
        raises ValueError, since silently picking one over the other risks a fold being
        evaluated on the wrong window without any error. Backward-compatible: every
        existing call site that doesn't pass this continues to behave identically.
    :return: wrapped, ready-to-train env
    """
    if split is not None and date_range is not None:
        raise ValueError("Pass either `split` or `date_range`, not both -- "
                          "silently preferring one would risk building an env on "
                          "the wrong date window without any error.")

    df_ohlc, df_observations = load_gymfolio_h5(h5_path)

    if split is not None:
        start, end = get_split_date_range(split=split, train_frac=train_frac, val_frac=val_frac,
                                           range_start=split_range_start, range_end=split_range_end,
                                           date_index=df_ohlc.index)
        df_ohlc = df_ohlc.loc[start:end]
        df_observations = df_observations.loc[start:end]
        print(f"[make_env] split='{split}': using {start.date()} -> {end.date()} "
              f"({len(df_ohlc)} trading days)")
    elif date_range is not None:
        # HALF-OPEN: start inclusive, end exclusive -- deliberately NOT df.loc[start:end]
        # (which is inclusive on both ends in pandas). Using a boolean mask instead of
        # .loc slicing so this matches Fold's convention exactly with no off-by-one.
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        mask = (df_ohlc.index >= start) & (df_ohlc.index < end)
        df_ohlc = df_ohlc.loc[mask]
        df_observations = df_observations.loc[mask]
        if len(df_ohlc) == 0:
            raise ValueError(f"date_range=[{start.date()}, {end.date()}) produced zero "
                              f"trading days -- check fold boundaries against the H5's "
                              f"actual date index.")
        print(f"[make_env] date_range=[{start.date()} -> {end.date()}): "
              f"{len(df_ohlc)} trading days")

    if reward_type == "log_return":
        env_cls = PortfolioOptimizationEnv
        env_kwargs = {}
    elif reward_type == "differential_sharpe":
        env_cls = DifferentialSharpeEnv
        env_kwargs = {"eta": dsr_eta, "variance_floor": dsr_variance_floor}
    elif reward_type == "sortino":
        # Reuses dsr_eta/dsr_variance_floor as the eta/floor for SortinoEnv --
        # same param names, same single-variable-isolation intent as the DSR
        # branch above. See SortinoEnv's docstring in this file for why the
        # floor value calibrated for DSR is only a STARTING assumption here,
        # not a settled calibration for the downside-only distribution.
        env_cls = SortinoEnv
        env_kwargs = {"eta": dsr_eta, "variance_floor": dsr_variance_floor}
    else:
        raise ValueError(f"reward_type must be 'log_return', 'differential_sharpe', "
                          f"or 'sortino', got {reward_type!r}")

    env = env_cls(
        df_ohlc=df_ohlc,
        df_observations=df_observations,
        rebalance_every=rebalance_every,
        # CONFIRMED BUG (see PositionConstraintWrapper's docstring, point 3):
        # gymfolio charges transaction_costs/slippage as a flat per-step drag
        # regardless of actual turnover, not proportional to the change in
        # weight. ALWAYS pass 0.0/0.0 here -- the REAL cost is applied
        # correctly below, at the PositionConstraintWrapper level instead.
        slippage=0.0,
        transaction_costs=0.0,
        continuous_weights=True,      # long-only continuous weights, per thesis design
        allow_short_positions=False,  # long-only, per thesis design
        max_trajectory_len=max_trajectory_len,
        observation_frame_lookback=observation_frame_lookback,
        render_mode="tile",           # 2D (lookback+1, n_features); SB3 MLP policy flattens this internally
        agent_type="continuous",
        # SB3's Monitor/VecEnv machinery expects the modern Gymnasium 5-tuple
        # (obs, reward, terminated, truncated, info), not legacy Gym's 4-tuple
        # (obs, reward, done, info). Leaving this False caused a
        # "not enough values to unpack (expected 5, got 4)" error inside
        # Monitor.step() the first time we actually called env.step().
        convert_to_terminated_truncated=True,
        trajectory_bootstrapping=False,
        episodic_instrument_shifting=False,
        verbose=0,
        **env_kwargs,
    )

    # Wrapper order matters here: gymnasium's outermost-applied wrapper
    # processes the caller's action FIRST. We need PPO's raw action to hit
    # SoftmaxActions (turning it into a valid simplex) BEFORE
    # PositionConstraintWrapper ever sees it and tries to cap/penalize it --
    # capping a raw, unbounded PPO action produces meaningless results
    # (confirmed via testing: turnover values up to 8+ on a 4-asset simplex,
    # where the true max possible is 2.0, because the cap was being applied
    # to pre-softmax values). So PositionConstraintWrapper wraps the BASE
    # env first (innermost), and SoftmaxActions wraps that (outermost).
    # Resolve the buy/sell rates: explicit overrides win; otherwise fall
    # back to the symmetric `transaction_costs` value for both legs, which
    # exactly reproduces the previous (pre-asymmetric) behavior.
    resolved_buy_cost = transaction_costs if transaction_costs_buy is None else transaction_costs_buy
    resolved_sell_cost = transaction_costs if transaction_costs_sell is None else transaction_costs_sell

    env = PositionConstraintWrapper(
        env,
        max_position_size=max_position_size,
        max_turnover=max_turnover,
        transaction_costs_buy=resolved_buy_cost,    # REAL cost, applied correctly here (see above)
        transaction_costs_sell=resolved_sell_cost,  # REAL cost, asymmetric Korean tax lives here
        slippage=slippage,                          # REAL slippage, applied correctly here (see above)
        turnover_penalty=turnover_penalty,
        no_trade_band=no_trade_band,
        reward_scale=reward_scale,
    )
    env = SoftmaxActions(env)
    env = Monitor(env, filename=monitor_dir)  # monitor_dir=None -> logs kept in memory only, no file
    return env