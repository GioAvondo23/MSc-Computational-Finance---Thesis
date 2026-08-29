"""
evaluate_strategy.py — benchmark strategies (1/N, buy-and-hold, MVO, HRP) and
DSR/PBO/CSCV evaluation for the KOSPI 200 PPO pipeline.

Kept separate from train_ppo.py / env_factory.py, matching the existing
pipeline convention (evaluate_strategy.py distinct from build/merge scripts).
This script does NOT touch gymfolio's RL env at all for the classical
benchmarks -- it works directly off raw prices, so it can't accidentally
inherit any RL-specific assumption.
"""

import numpy as np
import pandas as pd

from env_factory import load_gymfolio_h5, get_split_date_range


# ---------------------------------------------------------------------------
# Shared infrastructure
# ---------------------------------------------------------------------------

def load_split_prices(h5_path: str, split: str, train_frac: float = 0.70,
                       val_frac: float = 0.20, split_range_start: str = "2000-01-01",
                       split_range_end: str = None) -> pd.DataFrame:
    """
    Loads raw Close prices for one ticker-level column per instrument, restricted
    to the given split's date range -- using the EXACT SAME split boundaries as
    make_env(), so benchmark and RL backtests are evaluated over identical dates.

    :return: pd.DataFrame, columns = tickers, index = dates, values = Close price
    """
    df_ohlc, _ = load_gymfolio_h5(h5_path)
    start, end = get_split_date_range(split=split, train_frac=train_frac, val_frac=val_frac,
                                       range_start=split_range_start, range_end=split_range_end,
                                       date_index=df_ohlc.index)
    df_ohlc = df_ohlc.loc[start:end]

    tickers = sorted(set(c[0] for c in df_ohlc.columns))
    close = pd.DataFrame({t: df_ohlc[(t, "Close")] for t in tickers})
    return close


def load_risk_free_rate(csv_path: str, target_index: pd.DatetimeIndex) -> pd.Series:
    """
    Loads the BOK base rate series (krocrt_raw.csv: Date, VALUE columns,
    monthly print dates, VALUE = annualized rate in percent, e.g. 4.75 = 4.75%)
    and converts it to a DAILY per-trading-day rate aligned to target_index.

    Two conversions happen here, not one:
      1. Monthly -> daily calendar coverage: forward-fill each monthly print
         until the next one. This is NOT an approximation -- the BOK rate is
         genuinely constant between MPC decisions, so ffill is the correct
         (not merely convenient) way to get a value for every trading day.
      2. Annualized % -> per-trading-day rate: (1 + annual/100)^(1/252) - 1,
         i.e. compounding convention consistent with how ann_return is
         annualized in compute_metrics() (252 trading days/year), so the
         same day-count basis is used on both sides of every Sharpe-style
         comparison in this file.

    :param str csv_path: path to krocrt_raw.csv (Date, VALUE columns)
    :param pd.DatetimeIndex target_index: dates to align the output to
        (typically prices.index from load_split_prices())
    :return: pd.Series of daily rates, indexed by target_index. Values before
        the first available BOK print are back-filled with the earliest
        known rate (flagged via a printed warning, since that means the
        split's start predates krocrt_raw.csv's coverage).
    """
    raw = pd.read_csv(csv_path, parse_dates=["Date"]).sort_values("Date")
    raw = raw.set_index("Date")["VALUE"]

    # Forward-fill across a DAILY calendar spanning both the raw series and
    # target_index, so a rebalance date that falls between two monthly prints
    # (the normal case) still resolves correctly before we reindex down to
    # target_index specifically.
    full_range = pd.date_range(min(raw.index.min(), target_index.min()),
                                max(raw.index.max(), target_index.max()), freq="D")
    annual_pct = raw.reindex(full_range).ffill()

    n_missing_start = annual_pct.loc[:raw.index.min()].isna().sum()
    if n_missing_start > 0:
        print(f"[load_risk_free_rate] {n_missing_start} day(s) before the first BOK print "
              f"({raw.index.min().date()}) back-filled with the earliest known rate "
              f"({raw.iloc[0]}%) -- target range starts before krocrt_raw.csv's coverage.")
    annual_pct = annual_pct.bfill()

    daily_rate = (1 + annual_pct / 100.0) ** (1 / 252) - 1
    return daily_rate.reindex(target_index).ffill()


def backtest_weights(prices: pd.DataFrame, weights: pd.DataFrame,
                      transaction_costs: float = 0.002, slippage: float = 0.0005,
                      transaction_costs_buy: float | None = None,
                      transaction_costs_sell: float | None = None
                      ) -> pd.Series:
    """
    Turns a sequence of target weights into a realized daily return series,
    applying the SAME cost model used by the RL env (PositionConstraintWrapper
    in env_factory.py), so benchmark and PPO backtests are cost-comparable --
    including the asymmetric Korean buy/sell split, not just a flat rate.

    Convention (mirrors gymfolio's own "hold" return, since these benchmarks
    rebalance at Close and hold until the next rebalance -- no separate
    buy/sell timing distinction is needed here since we're not modeling
    intraday execution):
        daily portfolio return_t = sum_i( w_{t-1, i} * (P_{t,i}/P_{t-1,i} - 1) )
        minus cost applied to that day's buy/sell legs on rebalance days

    ASYMMETRIC COST: each day's weight delta is split into a buy leg
    (positive changes) and sell leg (negative changes), exactly as
    PositionConstraintWrapper.step() does for the RL agent -- brokerage
    commission applies to both, but the KRX securities transaction tax
    applies to sells only. transaction_costs_buy/_sell should carry that
    split (sell rate fully loaded with brokerage + tax); if left as None,
    both fall back to the symmetric `transaction_costs` value, which
    reproduces the previous behavior exactly.

    :param pd.DataFrame prices: dates x tickers, Close prices
    :param pd.DataFrame weights: dates x tickers, target weight after each day's
        rebalance decision (same index as prices, forward-filled between
        rebalance dates by the caller if rebalancing isn't daily)
    :param float transaction_costs: symmetric fallback rate for both legs.
    :param float slippage: symmetric market-impact cost, applied to both legs
        regardless of transaction_costs_buy/_sell.
    :param float transaction_costs_buy: optional buy-leg override. None
        falls back to transaction_costs.
    :param float transaction_costs_sell: optional sell-leg override
        (should be fully loaded: brokerage + tax). None falls back to
        transaction_costs.
    :return: pd.Series of daily portfolio returns, indexed by date
    """
    prices = prices.sort_index()
    weights = weights.reindex(prices.index).ffill().fillna(0.0)

    daily_asset_returns = prices.pct_change()
    # Portfolio return each day uses YESTERDAY's weights against TODAY's price move
    # (you can't earn a return on a rebalance decision made using today's own close).
    port_return = (weights.shift(1) * daily_asset_returns).sum(axis=1)

    delta = weights.diff().fillna(0.0)
    buy_turnover = delta.clip(lower=0.0).sum(axis=1)
    sell_turnover = (-delta.clip(upper=0.0)).sum(axis=1)

    buy_rate = transaction_costs if transaction_costs_buy is None else transaction_costs_buy
    sell_rate = transaction_costs if transaction_costs_sell is None else transaction_costs_sell

    cost = buy_turnover * (buy_rate + slippage) + sell_turnover * (sell_rate + slippage)

    net_return = port_return - cost
    return net_return.dropna()


def compute_metrics(returns: pd.Series, periods_per_year: int = 252) -> dict:
    """Standard backtest summary stats, used to sanity-check every strategy below."""
    mean_ret = returns.mean()
    std_ret = returns.std()
    sharpe = (mean_ret / std_ret) * np.sqrt(periods_per_year) if std_ret > 0 else np.nan
    cum_return = (1 + returns).prod() - 1
    ann_return = (1 + cum_return) ** (periods_per_year / len(returns)) - 1 if len(returns) > 0 else np.nan
    running_max = (1 + returns).cumprod().cummax()
    drawdown = (1 + returns).cumprod() / running_max - 1
    max_dd = drawdown.min()
    return {
        "sharpe": sharpe,
        "annualized_return": ann_return,
        "annualized_vol": std_ret * np.sqrt(periods_per_year),
        "max_drawdown": max_dd,
        "n_periods": len(returns),
    }


# ---------------------------------------------------------------------------
# Benchmark 1: 1/N equal-weight, rebalanced every period
# ---------------------------------------------------------------------------

def equal_weight_strategy(prices: pd.DataFrame, rebalance_every: int = 1) -> pd.DataFrame:
    """Equal weight across all tickers.

    :param int rebalance_every: trading days between rebalances back to
        exactly 1/N. 1 (default, UNCHANGED) = rebalanced every single day,
        original behavior for every existing call site. >1 = weights drift
        with relative price performance between rebalances (like
        buy_and_hold, but periodically reset to 1/N rather than never) --
        added so 1/N can be evaluated at the SAME rebalance frequency as
        the RL agent for a fair comparison (previously 1/N had no
        rebalance_every parameter at all, unlike MVO/HRP below, which
        meant an agent evaluated at non-daily rebalancing was implicitly
        being compared against a daily-rebalanced 1/N baseline).
    """
    n = prices.shape[1]
    if rebalance_every <= 1:
        return pd.DataFrame(1.0 / n, index=prices.index, columns=prices.columns)

    dates = prices.index
    current_w = np.full(n, 1.0 / n)
    weight_rows = []
    for i in range(len(dates)):
        if i % rebalance_every == 0:
            current_w = np.full(n, 1.0 / n)  # reset to exact 1/N at each rebalance
        else:
            # let weights drift with relative price performance since the
            # last rebalance, same mechanism as buy_and_hold_strategy()
            if i > 0:
                asset_returns = prices.iloc[i] / prices.iloc[i - 1] - 1
                current_w = current_w * (1 + asset_returns.values)
                current_w = current_w / current_w.sum()
        weight_rows.append(current_w.copy())

    return pd.DataFrame(weight_rows, index=dates, columns=prices.columns)


# ---------------------------------------------------------------------------
# Benchmark 2: Buy-and-hold (equal weight ONCE, then let it drift)
# ---------------------------------------------------------------------------

def buy_and_hold_strategy(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Equal weight at day 1, then held with NO further rebalancing -- weights
    drift with relative price performance. This is deliberately different
    from equal_weight_strategy: it has ~zero turnover after the initial
    allocation, versus 1/N's turnover every single day to maintain equal
    weight against diverging price moves.
    """
    n = prices.shape[1]
    shares = (1.0 / n) / prices.iloc[0]  # notional shares bought on day 1 at day-1 prices
    value = prices.mul(shares, axis=1)
    weights = value.div(value.sum(axis=1), axis=0)
    return weights


# ---------------------------------------------------------------------------
# Benchmark 3: rolling Mean-Variance Optimization (max-Sharpe / tangency)
# ---------------------------------------------------------------------------

def _tangency_weights(mu: np.ndarray, cov: np.ndarray, rf: float = 0.0) -> tuple:
    """
    Solves for the long-only, fully-invested portfolio maximizing
    (w'mu - rf) / sqrt(w'Sigma*w) -- the true tangency portfolio for the
    given risk-free rate. rf must be on the SAME per-period basis as mu
    (both per-trading-day here, since mu comes from daily returns).

    :param float rf: per-trading-day risk-free rate (NOT annualized -- pass
        the mean of load_risk_free_rate()'s output over the estimation
        window, matching how mu itself is a mean over that same window).
        Defaults to 0.0, reproducing the previous zero-rate behavior exactly
        for anyone calling this directly without a risk-free series.
    :return: (weights, converged) -- converged=False means the optimizer
        failed and weights fall back to equal weight; caller can track how
        often this happens as a diagnostic.
    """
    from scipy.optimize import minimize

    n = len(mu)
    x0 = np.ones(n) / n

    def neg_sharpe(w):
        port_ret = w @ mu - rf
        port_vol = np.sqrt(max(w @ cov @ w, 1e-12))
        return -port_ret / port_vol

    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds = [(0.0, 1.0)] * n

    result = minimize(neg_sharpe, x0, method="SLSQP", bounds=bounds,
                       constraints=constraints, options={"maxiter": 200, "ftol": 1e-9})

    if not result.success or np.any(np.isnan(result.x)):
        return x0, False

    w = np.clip(result.x, 0, None)
    w = w / w.sum()
    return w, True


def mvo_strategy(prices: pd.DataFrame, lookback: int = 252, rebalance_every: int = 21,
                  min_history: int = None, risk_free_rates: pd.Series = None) -> pd.DataFrame:
    """
    Rolling/walk-forward mean-variance (max-Sharpe tangency) benchmark.

    At every `rebalance_every`-th date, re-estimates expected returns (mu) and
    covariance (Sigma) from the trailing `lookback` days of returns STRICTLY
    BEFORE that date (no look-ahead: returns.iloc[i-lookback:i] excludes day i
    itself), then re-solves for the long-only max-Sharpe portfolio. Weights
    are held constant between rebalances.

    Before `min_history` days of data exist, uses equal weight as a
    placeholder (there isn't enough history yet to estimate a usable
    covariance matrix).

    :param pd.DataFrame prices: dates x tickers, Close prices
    :param int lookback: trailing window (trading days) used to estimate mu/Sigma
    :param int rebalance_every: trading days between re-optimizations
    :param int min_history: minimum trailing days before the first optimization
        is attempted; defaults to `lookback`
    :param pd.Series risk_free_rates: per-trading-day rate, indexed like
        prices (i.e. the output of load_risk_free_rate()). At each rebalance,
        the MEAN rf over the same trailing `lookback` window mu is estimated
        from is used -- consistent windowing, since mu is also a mean over
        that window. None reproduces the previous rf=0 tangency exactly, so
        this is fully backward-compatible for anyone not passing it.
    :return: pd.DataFrame, dates x tickers, target weights
    """
    if min_history is None:
        min_history = lookback

    returns = prices.pct_change()
    n_assets = prices.shape[1]
    dates = prices.index
    current_w = np.ones(n_assets) / n_assets

    weight_rows = []
    n_fallbacks = 0
    n_optimizations = 0
    for i in range(len(dates)):
        if i >= min_history and (i - min_history) % rebalance_every == 0:
            window = returns.iloc[i - lookback:i]
            mu = window.mean().values
            cov = window.cov().values
            if risk_free_rates is not None:
                rf = risk_free_rates.iloc[i - lookback:i].mean()
            else:
                rf = 0.0
            current_w, converged = _tangency_weights(mu, cov, rf=rf)
            n_optimizations += 1
            if not converged:
                n_fallbacks += 1
        weight_rows.append(current_w)

    if n_optimizations > 0 and n_fallbacks > 0:
        print(f"[mvo_strategy] {n_fallbacks}/{n_optimizations} optimizations failed to "
              f"converge and fell back to equal weight for that period.")

    weights = pd.DataFrame(weight_rows, index=dates, columns=prices.columns)
    return weights


# ---------------------------------------------------------------------------
# Benchmark 4: Hierarchical Risk Parity (Lopez de Prado, 2016)
# ---------------------------------------------------------------------------

def _get_quasi_diag(link: np.ndarray) -> list:
    """
    Recovers the order in which the hierarchical clustering tree's leaves
    (individual assets) should be arranged so that similar assets sit next
    to each other -- i.e. reorders the covariance matrix so its structure
    becomes visible along the diagonal, without changing any values.

    Standard implementation following Lopez de Prado's original algorithm:
    walks the linkage matrix from the root down, replacing each cluster
    index with its two constituent sub-clusters/leaves, until only original
    asset indices remain.
    """
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = link[-1, 3]
    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= num_items]
        i = df0.index
        j = df0.values - num_items
        sort_ix[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df0])
        sort_ix = sort_ix.sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.tolist()


def _get_cluster_var(cov: pd.DataFrame, items: list) -> float:
    """Inverse-variance-weighted variance of a cluster (no matrix inversion needed)."""
    cov_slice = cov.loc[items, items]
    ivp = 1.0 / np.diag(cov_slice)
    ivp /= ivp.sum()
    w = ivp.reshape(-1, 1)
    return (w.T @ cov_slice.values @ w).item()


def _get_rec_bipart(cov: pd.DataFrame, sort_ix: list) -> pd.Series:
    """
    Recursive bisection: starting from the full (quasi-diagonalized) asset
    list, repeatedly splits each cluster in half and allocates weight
    inversely proportional to each half's variance (lower-risk half gets
    more), recursing until every individual asset has a weight. No
    covariance matrix inversion at any point -- only cluster-level variances.
    """
    w = pd.Series(1.0, index=sort_ix)
    c_items = [sort_ix]
    while len(c_items) > 0:
        c_items = [i[j:k] for i in c_items for j, k in ((0, len(i) // 2), (len(i) // 2, len(i)))
                   if len(i) > 1]
        for i in range(0, len(c_items), 2):
            c_items0 = c_items[i]
            c_items1 = c_items[i + 1]
            var0 = _get_cluster_var(cov, c_items0)
            var1 = _get_cluster_var(cov, c_items1)
            alpha = 1 - var0 / (var0 + var1)
            w[c_items0] *= alpha
            w[c_items1] *= 1 - alpha
    return w


def hrp_weights(returns_window: pd.DataFrame) -> np.ndarray:
    """
    Computes HRP weights from a window of historical returns.

    :param pd.DataFrame returns_window: dates x tickers, historical returns
        (already restricted to the trailing lookback -- no look-ahead handling
        happens in this function, that's the caller's job)
    :return: np.ndarray of weights, in the SAME column order as returns_window
    """
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    corr = returns_window.corr()
    cov = returns_window.cov()
    tickers = returns_window.columns.tolist()

    # Distance metric from correlation (Lopez de Prado's formula -- this IS a
    # proper metric distance, satisfying the triangle inequality, unlike using
    # 1-corr directly).
    dist = np.sqrt(0.5 * (1 - corr))
    condensed_dist = squareform(dist.values, checks=False)
    link = linkage(condensed_dist, method="single")

    sort_ix = _get_quasi_diag(link)
    sort_ix = corr.index[sort_ix].tolist()  # map back from positional index to ticker names

    w = _get_rec_bipart(cov, sort_ix)
    w = w.reindex(tickers)  # restore original column order
    return w.values


def hrp_strategy(prices: pd.DataFrame, lookback: int = 252, rebalance_every: int = 21,
                  min_history: int = None) -> pd.DataFrame:
    """
    Rolling/walk-forward HRP benchmark -- same walk-forward structure as
    mvo_strategy() (re-estimate from a trailing, strictly-prior window every
    `rebalance_every` days, equal weight during the initial warm-up period),
    but using HRP's clustering-based allocation instead of mean-variance
    optimization.

    :param pd.DataFrame prices: dates x tickers, Close prices
    :param int lookback: trailing window (trading days) used to build the
        correlation/covariance structure
    :param int rebalance_every: trading days between re-clusterings
    :param int min_history: minimum trailing days before the first HRP
        allocation is attempted; defaults to `lookback`
    :return: pd.DataFrame, dates x tickers, target weights
    """
    if min_history is None:
        min_history = lookback

    returns = prices.pct_change()
    n_assets = prices.shape[1]
    dates = prices.index
    current_w = np.ones(n_assets) / n_assets

    weight_rows = []
    for i in range(len(dates)):
        if i >= min_history and (i - min_history) % rebalance_every == 0:
            window = returns.iloc[i - lookback:i]
            current_w = hrp_weights(window)
        weight_rows.append(current_w)

    weights = pd.DataFrame(weight_rows, index=dates, columns=prices.columns)
    return weights


# ---------------------------------------------------------------------------
# PPO agent backtest
# ---------------------------------------------------------------------------

def backtest_ppo_agent(model_path: str, h5_path: str, split: str = "test",
                        reward_type: str = "log_return", dsr_eta: float = 0.01,
                        dsr_variance_floor: float = 1e-4,
                        max_position_size: float = 1.0, max_turnover: float = None,
                        turnover_penalty: float = 0.0, transaction_costs: float = 0.002,
                        slippage: float = 0.0005,
                        transaction_costs_buy: float | None = None,
                        transaction_costs_sell: float | None = None,
                        no_trade_band: float = 0.0,
                        seed: int = 42,
                        algo: str = "ppo",
                        log_weights_path: str | None = None,
                        date_range: tuple | None = None,
                        rebalance_every: int = 1) -> pd.Series:
    """
    Loads a trained PPO model and runs it DETERMINISTICALLY through the ENTIRE
    given split in one continuous walk from the split's first date to its
    last -- NOT the random 252-day episodes used during training.

    IMPORTANT: reads gymfolio's own `trajectory_returns` (the realized
    portfolio return each period, computed with the base env's cost
    mechanism DISABLED -- see below), NOT env.step()'s `reward` signal.
    These differ whenever reward_type="differential_sharpe": reward there is
    the DSR increment, not a return. Using `reward` directly would silently
    compute the wrong Sharpe ratio for the agent (right process, wrong
    numbers, no error raised).

    COST ACCOUNTING (fixed, and now asymmetric-aware): gymfolio's own
    transaction_costs/slippage application was CONFIRMED BROKEN via direct
    testing -- a position held at a constant weight (zero turnover after
    day 1) still lost transaction_costs+slippage EVERY day, a flat per-step
    drag unrelated to actual trading. make_env() now always builds the base
    env with transaction_costs=0.0/slippage=0.0 regardless of what's passed
    here, so `trajectory_returns` above is genuinely cost-free.

    Real cost is applied post-hoc by reading `info["cost"]` DIRECTLY from
    each step, rather than recomputing turnover * rate here a second time.
    `info["cost"]` is computed inside PositionConstraintWrapper.step() using
    the exact buy/sell-leg-split formula also used by backtest_weights() for
    the benchmarks (see that function's docstring) -- reading it straight
    from the wrapper, instead of re-deriving it from a raw turnover number,
    guarantees this can never silently drift out of sync with whatever
    buy/sell rates were actually passed to make_env() below.

    NOTE: the reward_type/dsr_eta/max_position_size/max_turnover/turnover_penalty/
    transaction_costs_buy/transaction_costs_sell/no_trade_band arguments here must
    match whatever the model was actually TRAINED with -- they affect the env's
    reward/action-shaping/cost, not model loading itself, but an evaluation
    env built with different settings than training would still "work" (no
    error) while silently testing something other than what was trained.
    There's no check enforcing this match; it's on you to keep them
    consistent with your training run's arguments.

    CONFIRMED BUG (fixed here): dsr_variance_floor was missing from this
    function's signature entirely -- same class of gap as no_trade_band and
    rebalance_every before it. Any evaluation of a model trained with
    reward_type="differential_sharpe" or reward_type="sortino" was silently
    rebuilding the env with make_env()'s own default floor (1e-4), NOT
    whatever floor the model was actually trained with (e.g. the calibrated
    1e-6). This doesn't change model.predict()'s output (the floor only
    affects the reward signal, and evaluation here reads trajectory_returns/
    info["cost"] directly, never `reward`), so backtest_ppo_agent()'s RETURN
    VALUE was unaffected by this bug -- but any script reading
    info["dsr_variance_est"] or similar reward-diagnostic fields out of this
    function's env during evaluation would have been silently looking at
    numbers computed under the wrong floor. Always pass the same
    dsr_variance_floor value the model was trained with, same requirement as
    reward_type/dsr_eta/no_trade_band/rebalance_every above.

    :param str algo: "ppo" (default) or "ddpg". MUST match whichever algo the
        saved model at model_path was actually trained with -- PPO.load() and
        DDPG.load() are different classes; loading with the wrong one either
        errors outright or (worse) silently loads garbage weights into the
        wrong architecture. This function does not verify the match for you.

    :param str log_weights_path: if given, saves the DEPLOYED weight vector
        (info["weights"], i.e. post-PositionConstraintWrapper, same quantity
        CollapseDiagnosticsCallback logs during training) at every step of
        this deterministic backtest to a CSV, plus prints a summary of
        mean/min/max L1-distance-from-uniform across the whole backtest.
        Use this to directly check whether deterministic evaluation
        (model.predict(..., deterministic=True), used below) is producing
        near-uniform weights, as distinct from what CollapseDiagnosticsCallback
        sees during training (which logs STOCHASTICALLY SAMPLED actions --
        a policy with high, barely-decaying entropy can look non-uniform
        when sampled but still have a near-uniform MEAN, which is what
        deterministic=True actually deploys here). None (default) skips
        this and behaves exactly as before.

    :param tuple date_range: (start_date, end_date), HALF-OPEN (start
        inclusive, end exclusive) -- matches walk_forward_folds.Fold's
        convention exactly, same as env_factory.make_env()'s date_range
        addition. WALK-FORWARD ADDITION (2026-08-18): mutually exclusive
        with `split`; passing both raises ValueError. When set, bypasses
        get_split_date_range() entirely and evaluates the model over this
        exact window instead of a named split -- used to score a fold's
        test window (or val window, for checkpoint selection) in the
        expanding-window walk-forward harness. Backward-compatible: every
        existing call site that doesn't pass this continues to behave
        identically.

    :param int rebalance_every: trading days between rebalances, passed
        straight through to make_env(). 1 (default, unchanged) = daily,
        identical to all prior behavior. MUST match whatever the model at
        model_path was actually trained with -- same requirement as
        reward_type/dsr_eta/no_trade_band/etc above. CONFIRMED GAP (fixed
        here): this parameter did not exist on this function at all until
        now, meaning any evaluation of a model trained at non-daily
        rebalancing would silently evaluate at daily (make_env()'s
        default) instead -- same class of bug no_trade_band's earlier
        absence caused.

    :return: pd.Series of daily NET (cost-adjusted) returns, indexed by date --
        directly comparable to backtest_weights()'s output for the benchmark
        strategies, on identical cost accounting.
    """
    import random as random_module
    from stable_baselines3 import PPO, DDPG
    from env_factory import make_env

    if split is not None and date_range is not None:
        raise ValueError("Pass either `split` or `date_range`, not both -- "
                          "silently preferring one would risk scoring the "
                          "wrong date window without any error.")

    algo = algo.lower()
    model_cls = {"ppo": PPO, "ddpg": DDPG}.get(algo)
    if model_cls is None:
        raise ValueError(f"Unknown algo '{algo}' -- expected 'ppo' or 'ddpg'")

    df_ohlc, _ = load_gymfolio_h5(h5_path)

    if date_range is not None:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        # half-open: start inclusive, end exclusive -- same boolean-mask
        # approach as env_factory.make_env(), NOT df.loc[start:end] (which
        # is inclusive on both ends in pandas)
        n_days = int(((df_ohlc.index >= start) & (df_ohlc.index < end)).sum())
    else:
        start, end = get_split_date_range(split=split, date_index=df_ohlc.index)
        n_days = len(df_ohlc.loc[start:end])

    # max_trajectory_len set well past the split's length so the episode
    # terminates NATURALLY (gymfolio sets terminated=True when it reaches the
    # last available rebalancing date) rather than being cut off by the
    # truncation limit partway through the split.
    #
    # NOTE: as of the cost-accounting fix, transaction_costs/slippage passed
    # here are NOT applied inside the base env at all (make_env always
    # constructs it with 0.0/0.0 -- see env_factory.py's PositionConstraintWrapper
    # docstring for why: gymfolio's own cost mechanism was confirmed to charge
    # a flat per-step drag regardless of turnover). They're applied correctly
    # below instead, post-hoc, using the SAME turnover * (transaction_costs +
    # slippage) formula backtest_weights() already uses for the benchmarks --
    # so PPO and the benchmarks are cost-comparable on identical accounting.
    if date_range is not None:
        env = make_env(h5_path, seed=seed, reward_type=reward_type, dsr_eta=dsr_eta,
                        dsr_variance_floor=dsr_variance_floor,
                        max_position_size=max_position_size, max_turnover=max_turnover,
                        turnover_penalty=turnover_penalty, transaction_costs=transaction_costs,
                        slippage=slippage, transaction_costs_buy=transaction_costs_buy,
                        transaction_costs_sell=transaction_costs_sell,
                        no_trade_band=no_trade_band,
                        date_range=(start, end), max_trajectory_len=n_days + 10,
                        rebalance_every=rebalance_every)
    else:
        env = make_env(h5_path, seed=seed, reward_type=reward_type, dsr_eta=dsr_eta,
                        dsr_variance_floor=dsr_variance_floor,
                        max_position_size=max_position_size, max_turnover=max_turnover,
                        turnover_penalty=turnover_penalty, transaction_costs=transaction_costs,
                        slippage=slippage, transaction_costs_buy=transaction_costs_buy,
                        transaction_costs_sell=transaction_costs_sell,
                        no_trade_band=no_trade_band,
                        split=split, max_trajectory_len=n_days + 10,
                        rebalance_every=rebalance_every)

    model = model_cls.load(model_path)
    base_env = env.unwrapped
    first_date = base_env.available_dates[0]

    # Force a deterministic start at the split's first date. gymfolio's own
    # reset() always does random.choice(candidate_dates) with no way to pass
    # a fixed start -- confirmed via testing that env.reset(seed=...) doesn't
    # actually use the seed for this either (same issue flagged back in Part 3).
    # Monkeypatching random.choice for the duration of this one reset() call is
    # a surgical way to force the specific start we need without reimplementing
    # reset()'s internals.
    original_choice = random_module.choice
    random_module.choice = lambda seq: first_date
    try:
        obs, info = env.reset(seed=seed)
    finally:
        random_module.choice = original_choice

    cost_per_step = []
    weights_per_step = []
    terminated, truncated = False, False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        cost_per_step.append(info.get("cost", 0.0))
        if log_weights_path is not None:
            weights_per_step.append(info.get("weights", None))

    returns = base_env.trajectory_returns
    if not isinstance(returns, pd.Series):
        returns = pd.concat(returns)  # defensive fallback; normally already concatenated at termination

    # DIAGNOSTIC (added while investigating a length mismatch surfaced by
    # rebalance_every > 1): CONFIRMED via a real run (rebalance_every=5) --
    # len(returns)=655, len(cost_per_step)=131, len(weights_per_step)=131,
    # and 131 * 5 = 655 exactly, with 0/131 None entries. This means
    # env.step() is called ONCE PER REBALANCE PERIOD, not once per calendar
    # day: each call internally advances `rebalance_every` trading days,
    # accumulating all of them into trajectory_returns, but reporting only
    # ONE cost/weights snapshot (the decision made at the start of that
    # block) per call. Expand both to daily granularity accordingly:
    #   - weights: HELD CONSTANT (repeated) across each block -- same
    #     convention equal_weight_strategy()/mvo_strategy()/hrp_strategy()
    #     already use elsewhere in this file.
    #   - cost: applied ONLY on the first day of each block (the actual
    #     trade) with 0.0 for the remaining days -- a transaction cost is a
    #     one-time event at the moment of rebalancing, not a recurring
    #     daily drag; repeating it across the whole block would 5x-overcount it.
    print(f"[backtest_ppo_agent] DIAGNOSTIC: len(returns)={len(returns)}, "
          f"len(cost_per_step)={len(cost_per_step)}, len(weights_per_step)={len(weights_per_step)}, "
          f"rebalance_every={rebalance_every}")

    n_days = len(returns)
    n_rebal = len(cost_per_step)
    if n_rebal < n_days and rebalance_every > 1:
        expected_n_rebal = -(-n_days // rebalance_every)  # ceil division
        if n_rebal != expected_n_rebal:
            print(f"[backtest_ppo_agent] WARNING: expected ~{expected_n_rebal} rebalance-period "
                  f"steps for {n_days} days at rebalance_every={rebalance_every}, got {n_rebal}. "
                  f"Expansion below still proceeds block-by-block, but verify the result before "
                  f"trusting it if this count looks off.")

        expanded_cost = []
        for i in range(n_rebal):
            block_start = i * rebalance_every
            block_len = min(rebalance_every, n_days - block_start)
            if block_len <= 0:
                break
            expanded_cost.append(cost_per_step[i])
            expanded_cost.extend([0.0] * (block_len - 1))
        cost_per_step = expanded_cost
        print(f"[backtest_ppo_agent] Expanded cost_per_step from {n_rebal} rebalance-period "
              f"entries to {len(cost_per_step)} daily entries (cost on trade day only, "
              f"0.0 on held days).")

    # --- apply REAL cost post-hoc, read directly from the wrapper ---
    # `returns` here is genuinely cost-free (base env was built with 0.0/0.0),
    # so this is where PPO's realized returns get charged a cost -- reusing
    # `info["cost"]` (computed by PositionConstraintWrapper.step() using the
    # asymmetric buy/sell-leg split, not recomputed here) keeps this in lock
    # step with whatever rates were actually passed to make_env() above.
    if len(cost_per_step) != len(returns):
        raise ValueError(
            f"cost_per_step length ({len(cost_per_step)}) still doesn't match returns "
            f"({len(returns)}) after block expansion -- the rebalance_every={rebalance_every} "
            f"assumption this expansion relies on doesn't hold for this run. Do not silently "
            f"truncate/pad further; investigate the DIAGNOSTIC line above first."
        )
    cost_series = pd.Series(cost_per_step, index=returns.index)
    net_returns = returns - cost_series

    if log_weights_path is not None:
        n_assets = base_env.action_space.shape[-1]
        tickers = getattr(base_env, "tickers", [f"asset_{i}" for i in range(n_assets)])

        if rebalance_every > 1 and len(weights_per_step) < len(returns):
            expanded_weights = []
            for i in range(len(weights_per_step)):
                block_start = i * rebalance_every
                block_len = min(rebalance_every, n_days - block_start)
                if block_len <= 0:
                    break
                expanded_weights.extend([weights_per_step[i]] * block_len)
            weights_per_step = expanded_weights
            print(f"[backtest_ppo_agent] Expanded weights_per_step to {len(weights_per_step)} "
                  f"daily entries (weight held constant within each rebalance block).")

        if len(weights_per_step) != len(returns):
            print(f"[backtest_ppo_agent] WARNING: weights_per_step ({len(weights_per_step)}) still "
                  f"does NOT match returns ({len(returns)}) after expansion -- skipping weights_df/L1 "
                  f"diagnostic entirely rather than silently constructing something misleading.")
        else:
            weights_arr = np.array(weights_per_step)
            weights_df = pd.DataFrame(weights_arr, index=returns.index, columns=tickers)
            weights_df.to_csv(log_weights_path)

            uniform = 1.0 / n_assets
            l1_dist = weights_df.sub(uniform).abs().sum(axis=1)
            print(f"[backtest_ppo_agent] Deployed weights (deterministic=True) saved to "
                  f"{log_weights_path}")
            print(f"[backtest_ppo_agent] L1-distance-from-uniform over the backtest: "
                  f"mean={l1_dist.mean():.4f}  min={l1_dist.min():.4f}  max={l1_dist.max():.4f}  "
                  f"(max possible for n_assets={n_assets} is {2 * (1 - uniform):.4f})")
            print(f"[backtest_ppo_agent] Fraction of days within 0.05 of exactly uniform: "
                  f"{(l1_dist < 0.05).mean():.2%}")

    return net_returns


# ---------------------------------------------------------------------------
# Comparison runner: all benchmarks + PPO agent, table + plot + saved returns
# ---------------------------------------------------------------------------

def run_comparison(h5_path: str, model_path: str = None, split: str = "test",
                    reward_type: str = "log_return", dsr_eta: float = 0.01,
                    dsr_variance_floor: float = 1e-4,
                    max_position_size: float = 1.0, max_turnover: float = None,
                    turnover_penalty: float = 0.0, transaction_costs: float = 0.002,
                    slippage: float = 0.0005,
                    transaction_costs_buy: float | None = None,
                    transaction_costs_sell: float | None = None,
                    no_trade_band: float = 0.0,
                    mvo_lookback: int = 252,
                    mvo_rebalance_every: int = 21, hrp_lookback: int = 252,
                    hrp_rebalance_every: int = 21, out_dir: str = "runs/evaluation",
                    algo: str = "ppo", agent_label: str = None,
                    risk_free_csv_path: str = None,
                    rebalance_every: int = 1) -> pd.DataFrame:
    """
    Runs all four classical benchmarks (1/N, buy-and-hold, MVO, HRP) and,
    if model_path is given, the trained RL agent, all over the SAME split
    and SAME cost assumptions. Prints a comparison table, saves each
    strategy's raw return series to CSV (needed as-is by the DSR/PBO/CSCV
    stage, not yet built), and saves a cumulative-return plot.

    :param str model_path: path to a saved model (e.g. "runs/.../final_model").
        None skips the RL agent and compares only the four benchmarks.
    :param str algo: "ppo" (default) or "ddpg" -- MUST match whatever
        model_path was actually trained with. Passed straight through to
        backtest_ppo_agent(), which uses it to pick PPO.load() vs DDPG.load().
    :param str agent_label: column/row name used for the RL agent's results
        in the returned table and saved CSVs. Defaults to algo.upper() (so
        "PPO" for algo="ppo", preserving exactly the label every existing
        downstream script -- run_sweep.py, dsr_pbo_cscv.py -- already expects;
        "DDPG" for algo="ddpg"). Override only if you have a specific reason
        to use a different label.
    :param str out_dir: where to save comparison_returns.csv, comparison_metrics.csv,
        and comparison_plot.png
    :param str risk_free_csv_path: path to krocrt_raw.csv (BOK base rate,
        Date/VALUE columns). Feeds the MVO tangency portfolio's rf term ONLY
        -- 1/N, buy-and-hold, and HRP don't optimize on a Sharpe-like
        objective so rf doesn't enter their construction. None reproduces
        the previous rf=0 MVO tangency exactly.
    :param int rebalance_every: trading days between rebalances, applied to
        BOTH the RL agent (passed to backtest_ppo_agent()) AND the 1/N
        benchmark (passed to equal_weight_strategy()) -- so a comparison at
        non-daily rebalancing is apples-to-apples on that axis, not
        agent-at-N-days vs 1/N-still-at-daily. 1 (default, unchanged) =
        daily for both, identical to all prior behavior. Does NOT affect
        buy_and_hold (zero-rebalance by definition) or MVO/HRP (already
        have their own independent mvo_rebalance_every/hrp_rebalance_every
        parameters above).
    :param float no_trade_band: deadband width passed through to the RL
        agent's evaluation env ONLY (via backtest_ppo_agent() -> make_env()).
        Has no effect on the four classical benchmarks -- they're built by
        backtest_weights() on a fixed rebalancing schedule, not through
        PositionConstraintWrapper, so there's no equivalent concept for them.
        MUST match whatever no_trade_band the model at model_path was
        actually trained with (see backtest_ppo_agent()'s docstring for the
        bug this parameter's earlier absence caused).
    :param float dsr_variance_floor: passed through to backtest_ppo_agent() ->
        make_env(), only meaningful when reward_type is "differential_sharpe"
        or "sortino". MUST match whatever floor the model at model_path was
        actually trained with -- same requirement, and same class of
        previously-missing bug, as no_trade_band above.
    :return: pd.DataFrame of metrics, one row per strategy (also what gets printed/saved)
    """
    import os
    import matplotlib
    matplotlib.use("Agg")  # no display available on a remote/bluestreak session
    import matplotlib.pyplot as plt

    if agent_label is None:
        agent_label = algo.upper()

    os.makedirs(out_dir, exist_ok=True)

    prices = load_split_prices(h5_path, split=split)

    if risk_free_csv_path is not None:
        risk_free_rates = load_risk_free_rate(risk_free_csv_path, target_index=prices.index)
    else:
        risk_free_rates = None
        print("[run_comparison] risk_free_csv_path not given -- MVO tangency portfolio "
              "will use rf=0, reproducing the previous (unadjusted) behavior.")

    strategies = {
        "1/N": equal_weight_strategy(prices, rebalance_every=rebalance_every),
        "buy_and_hold": buy_and_hold_strategy(prices),
        "MVO": mvo_strategy(prices, lookback=mvo_lookback, rebalance_every=mvo_rebalance_every,
                             risk_free_rates=risk_free_rates),
        "HRP": hrp_strategy(prices, lookback=hrp_lookback, rebalance_every=hrp_rebalance_every),
    }

    returns_by_strategy = {
        name: backtest_weights(prices, weights, transaction_costs=transaction_costs, slippage=slippage,
                                transaction_costs_buy=transaction_costs_buy,
                                transaction_costs_sell=transaction_costs_sell)
        for name, weights in strategies.items()
    }

    if model_path is not None:
        returns_by_strategy[agent_label] = backtest_ppo_agent(
            model_path=model_path, h5_path=h5_path, split=split,
            reward_type=reward_type, dsr_eta=dsr_eta,
            dsr_variance_floor=dsr_variance_floor,
            max_position_size=max_position_size, max_turnover=max_turnover,
            turnover_penalty=turnover_penalty, transaction_costs=transaction_costs,
            slippage=slippage, transaction_costs_buy=transaction_costs_buy,
            transaction_costs_sell=transaction_costs_sell,
            no_trade_band=no_trade_band, algo=algo,
            log_weights_path=os.path.join(out_dir, f"{agent_label}_deployed_weights.csv"),
            rebalance_every=rebalance_every,
        )

    # --- metrics table ---
    metrics_table = pd.DataFrame({name: compute_metrics(r) for name, r in returns_by_strategy.items()}).T
    print(metrics_table.round(4))
    metrics_table.to_csv(os.path.join(out_dir, "comparison_metrics.csv"))

    # --- save raw returns (needed as-is for DSR/PBO/CSCV later) ---
    returns_df = pd.DataFrame(returns_by_strategy)
    returns_df.to_csv(os.path.join(out_dir, "comparison_returns.csv"))

    # --- cumulative return plot ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, r in returns_by_strategy.items():
        cumulative = (1 + r).cumprod()
        ax.plot(cumulative.index, cumulative.values, label=name, linewidth=1.5)
    ax.set_title(f"Cumulative return by strategy ({split} split)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Growth of 1.0")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plot_path = os.path.join(out_dir, "comparison_plot.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {os.path.join(out_dir, 'comparison_metrics.csv')}")
    print(f"Saved: {os.path.join(out_dir, 'comparison_returns.csv')}")
    print(f"Saved: {plot_path}")

    return metrics_table


def _parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Compare PPO agent against MVO/HRP/1-N/buy-and-hold benchmarks")
    parser.add_argument("--h5-path", type=str, required=True)
    parser.add_argument("--model-path", type=str, default=None,
                         help="Path to a saved PPO model, e.g. runs/ppo_pilot4/final_model. "
                              "Omit to compare only the four classical benchmarks.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"],
                         help="'none' is NOT supported here (unlike make_env()'s split "
                              "argument) -- load_split_prices() always needs a concrete "
                              "train/val/test range to align benchmark and PPO backtests "
                              "over the same dates.")
    parser.add_argument("--reward-type", type=str, default="log_return",
                         choices=["log_return", "differential_sharpe", "sortino"],
                         help="Must match whatever the loaded model was TRAINED with.")
    parser.add_argument("--dsr-eta", type=float, default=0.01)
    parser.add_argument("--dsr-variance-floor", type=float, default=1e-4,
                         help="CONFIRMED GAP (fixed here): this flag did not exist at all "
                              "until now -- any evaluation of a differential_sharpe or "
                              "sortino model was silently using make_env()'s default floor "
                              "(1e-4) regardless of what the model was actually trained "
                              "with. Must match the training run's value (e.g. the "
                              "calibrated 1e-6) or diagnostic reward fields read from the "
                              "evaluation env will reflect the wrong floor.")
    parser.add_argument("--max-position-size", type=float, default=1.0)
    parser.add_argument("--max-turnover", type=float, default=None)
    parser.add_argument("--turnover-penalty", type=float, default=0.0)
    parser.add_argument("--transaction-costs", type=float, default=0.002,
                         help="Symmetric proportional transaction cost, applied to both "
                              "the benchmarks and the RL agent identically, unless "
                              "--transaction-costs-buy/--transaction-costs-sell override "
                              "per-leg. Should MATCH whatever the model was trained with "
                              "if you want evaluation to reflect training-time economics.")
    parser.add_argument("--slippage", type=float, default=0.0005,
                         help="Proportional slippage, applied symmetrically to both legs.")
    parser.add_argument("--transaction-costs-buy", type=float, default=None,
                         help="Optional buy-leg cost override (Korean asymmetric cost "
                              "structure: brokerage commission only). None falls back to "
                              "--transaction-costs for both legs.")
    parser.add_argument("--transaction-costs-sell", type=float, default=None,
                         help="Optional sell-leg cost override -- should be fully loaded "
                              "(brokerage + KRX securities transaction tax, sale proceeds "
                              "only). None falls back to --transaction-costs.")
    parser.add_argument("--out-dir", type=str, default="runs/evaluation")
    parser.add_argument("--algo", type=str, default="ppo", choices=["ppo", "ddpg"],
                         help="Must match whichever algo model_path was trained with.")
    parser.add_argument("--risk-free-csv-path", type=str, default=None,
                         help="Path to krocrt_raw.csv (BOK base rate). Feeds the MVO "
                              "tangency portfolio's risk-free term only. Omit to keep "
                              "the previous rf=0 tangency behavior.")
    parser.add_argument("--rebalance-every", type=int, default=1,
                         help="Trading days between rebalances, applied to both the "
                              "RL agent and the 1/N benchmark. 1 (default) = daily, "
                              "unchanged from all prior behavior. MUST match whatever "
                              "the model at --model-path was actually trained with.")
    return parser.parse_args()


if __name__ == "__main__":
    # CONFIRMED BUG (found while wiring up an evaluation run): this block
    # previously called run_comparison() with hardcoded example values
    # (a different model_path, split="test", reward_type="differential_sharpe",
    # etc.) and NEVER called _parse_args() at all -- so running this script
    # from the terminal with any --flag silently did nothing; the flags were
    # parsed by nothing and the hardcoded example ran regardless, no error.
    # Fixed: actually parse and use argv now.
    args = _parse_args()
    run_comparison(
        h5_path=args.h5_path,
        model_path=args.model_path,
        split=args.split,
        reward_type=args.reward_type,
        dsr_eta=args.dsr_eta,
        dsr_variance_floor=args.dsr_variance_floor,
        max_position_size=args.max_position_size,
        max_turnover=args.max_turnover,
        turnover_penalty=args.turnover_penalty,
        transaction_costs=args.transaction_costs,
        slippage=args.slippage,
        transaction_costs_buy=args.transaction_costs_buy,
        transaction_costs_sell=args.transaction_costs_sell,
        out_dir=args.out_dir,
        algo=args.algo,
        risk_free_csv_path=args.risk_free_csv_path,
        rebalance_every=args.rebalance_every,
    )