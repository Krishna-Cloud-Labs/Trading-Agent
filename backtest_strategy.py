"""Backtest the bot's own trading rules on historical daily prices.

The simulation reuses the bot's rule functions from risk_rules.py (signals,
position sizing, daily loss limit, take-profit / stop-loss brackets), so it
tests what the bot actually does rather than a look-alike.

Strategies compared on one shared paper account:

- bot_with_ml_gate: the bot as it runs today. BUY needs ML probability >= 55%,
  RSI < 70 AND a model that beats "the stock goes up" on the walk-forward
  test. SELL when ML probability <= 45%. Brackets close trades at TP / SL.
- bot_without_ml_gate: the same rules with the "model beats baseline" check
  removed, so buys follow the ML probability even when it has no proven edge.
- brackets_only: no ML at all. Buy whenever a stock is not held and RSI < 70;
  the only exits are the take-profit and stop-loss brackets.
- buy_and_hold_100 / buy_and_hold_20: split the account equally across the
  stocks on day one and hold. The 20% version invests only 20% (the bot's
  cap on total invested money), so it shows what the same exposure earns
  with no trading at all.

Honesty rules:
- ML probabilities are out of sample: each day's probability comes from a
  model trained only on earlier rows (model_evaluation.walk_forward_predictions).
- "Model beats baseline" on a day uses only test periods whose answers were
  already known on that day.
- Decisions use a day's close; orders fill at the next day's open (with a
  small slippage). The live bot runs near 9:37 ET, so this is close to real.
- A bracket checks each day's high and low. If both the take-profit and the
  stop-loss could have filled the same day, the stop-loss is assumed first.
  A gap through a level fills at the open.

Not simulated: Gemini (assumed to always agree with a rule BUY and never ask
for a protective sell, so the bot's buys here are an upper bound), news,
interest on cash, and dividends.

Run: python backtest_strategy.py --period 10y   (needs Yahoo Finance access)
"""

import argparse
import math

import pandas

import risk_rules
from model_evaluation import (
    HORIZON_DAYS,
    MIN_FOLDS,
    add_features_and_target,
    labeled_rows,
    make_model,
    score_predictions,
    walk_forward_predictions,
)

DEFAULT_SYMBOLS = ["AAPL", "MSFT", "NVDA", "GOOGL"]
STARTING_CASH = 100_000.0     # Alpaca paper accounts start with $100,000
SLIPPAGE = 0.0005             # 0.05% worse price on market and stop fills
TRADING_DAYS_PER_YEAR = 252

STRATEGIES = ["bot_with_ml_gate", "bot_without_ml_gate", "brackets_only"]


# ---------- Signals -------------------------------------------------------

def point_in_time_trust(predictions):
    """For each fold, whether the model beat the baseline using only earlier folds.

    At the start of fold k, the last HORIZON_DAYS rows of fold k-1 have no
    known answer yet, so they are left out of the score.
    Returns {fold: bool}.
    """
    trust = {}
    folds = sorted(predictions["Fold"].unique())
    for fold in folds:
        known = predictions[predictions["Fold"] < fold]
        if len(known) > HORIZON_DAYS:
            known = known.iloc[:-HORIZON_DAYS]
        trusted = False
        if known["Fold"].nunique() >= MIN_FOLDS:
            trusted = score_predictions(known)["beats_baseline"]
        trust[int(fold)] = bool(trusted)
    return trust


def prepare_signals(stock_data, model_factory=make_model):
    """Daily rows the backtest trades on, for one stock.

    stock_data comes from get_stock_indicators (Open/High/Low/Close plus
    Fast_Average, Slow_Average, Relative_Strength_Index). Returns only the
    rows that have an out-of-sample ML probability, with columns Open, High,
    Low, Close, RSI, Up_Probability (0-100) and ML_Trusted.
    """
    rows = labeled_rows(add_features_and_target(stock_data))
    predictions = walk_forward_predictions(rows, model_factory)
    trust = point_in_time_trust(predictions)
    signals = stock_data.loc[predictions.index, ["Open", "High", "Low", "Close"]].copy()
    signals["RSI"] = stock_data.loc[predictions.index, "Relative_Strength_Index"]
    signals["Up_Probability"] = predictions["Up_Probability"] * 100
    signals["ML_Trusted"] = predictions["Fold"].map(trust).astype(bool)
    return signals


def strategy_signal(strategy, row):
    """BUY, SELL or HOLD for one stock on one day, using the bot's rules."""
    if strategy == "brackets_only":
        return "BUY" if row["RSI"] < risk_rules.RSI_OVERBOUGHT else "HOLD"
    report = {
        "ml_up_probability": float(row["Up_Probability"]),
        "relative_strength_index": float(row["RSI"]),
        "ml_beats_baseline": bool(row["ML_Trusted"]) if strategy == "bot_with_ml_gate" else True,
    }
    return risk_rules.rule_signal(report)


# ---------- Simulation ----------------------------------------------------

def _common_dates(signals_by_symbol):
    dates = None
    for signals in signals_by_symbol.values():
        dates = signals.index if dates is None else dates.intersection(signals.index)
    return dates.sort_values()


def run_backtest(signals_by_symbol, strategy, take_profit_pct=risk_rules.DEFAULT_TAKE_PROFIT_PCT,
                 stop_loss_pct=risk_rules.DEFAULT_STOP_LOSS_PCT, starting_cash=STARTING_CASH,
                 slippage=SLIPPAGE):
    """Simulate one strategy on one account. Returns (equity Series, trades DataFrame).

    take_profit_pct / stop_loss_pct are either numbers or {symbol: number}.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}")
    dates = _common_dates(signals_by_symbol)
    data = {symbol: signals.loc[dates] for symbol, signals in signals_by_symbol.items()}

    def pct(setting, symbol):
        return setting.get(symbol) if isinstance(setting, dict) else setting

    cash = float(starting_cash)
    positions = {}       # symbol -> dict(shares, entry_date, entry_price, tp, sl)
    pending_buys = {}    # symbol -> dict(shares, tp, sl) to fill at next open
    pending_sells = set()
    trades = []
    equity_curve = []
    invested_curve = []
    previous_equity = None

    def close_trade(symbol, date, price, reason):
        nonlocal cash
        position = positions.pop(symbol)
        cash += position["shares"] * price
        trades.append({
            "symbol": symbol,
            "entry_date": position["entry_date"],
            "entry_price": position["entry_price"],
            "exit_date": date,
            "exit_price": price,
            "shares": position["shares"],
            "exit_reason": reason,
            "profit": position["shares"] * (price - position["entry_price"]),
            "return_pct": (price / position["entry_price"] - 1) * 100,
            "days_held": int((dates.get_loc(date) - dates.get_loc(position["entry_date"]))),
        })

    for i, date in enumerate(dates):
        # 1. Morning: yesterday's orders fill at today's open.
        for symbol in sorted(pending_sells):
            if symbol in positions:
                close_trade(symbol, date, data[symbol].at[date, "Open"] * (1 - slippage), "sell_signal")
        pending_sells.clear()
        for symbol, order in pending_buys.items():
            fill = data[symbol].at[date, "Open"] * (1 + slippage)
            cash -= order["shares"] * fill
            positions[symbol] = {**order, "entry_date": date, "entry_price": fill}
        pending_buys.clear()

        # 2. During the day: take-profit and stop-loss brackets.
        for symbol in list(positions):
            bar = data[symbol].loc[date]
            position = positions[symbol]
            if bar["Low"] <= position["sl"]:
                close_trade(symbol, date, min(bar["Open"], position["sl"]) * (1 - slippage), "stop_loss")
            elif bar["High"] >= position["tp"]:
                close_trade(symbol, date, max(bar["Open"], position["tp"]), "take_profit")

        # 3. Close: value the account, then decide tomorrow's orders.
        held_value = sum(p["shares"] * data[s].at[date, "Close"] for s, p in positions.items())
        equity = cash + held_value
        equity_curve.append(equity)
        invested_curve.append(held_value / equity if equity > 0 else 0.0)
        if i == len(dates) - 1:
            break

        loss_limit_hit = previous_equity is not None and risk_rules.daily_loss_exceeded(equity, previous_equity)
        previous_equity = equity
        pending_buy_value = 0.0
        for symbol in data:
            row = data[symbol].loc[date]
            signal = strategy_signal(strategy, row)
            if signal == "SELL" and symbol in positions:
                pending_sells.add(symbol)
            elif signal == "BUY" and symbol not in positions and not loss_limit_hit:
                price = float(row["Close"])
                shares = risk_rules.calculate_shares_to_buy(price, cash, equity,
                                                            held_value, pending_buy_value)
                if shares > 0:
                    tp, sl = risk_rules.bracket_prices(price, pct(take_profit_pct, symbol), pct(stop_loss_pct, symbol))
                    pending_buys[symbol] = {"shares": shares, "tp": tp, "sl": sl}
                    pending_buy_value += shares * price

    # Positions still open at the end are valued at the last close.
    last = dates[-1]
    for symbol in list(positions):
        close_trade(symbol, last, data[symbol].at[last, "Close"], "still_open")

    equity = pandas.Series(equity_curve, index=dates, name=strategy)
    equity.attrs["invested_fraction"] = pandas.Series(invested_curve, index=dates)
    return equity, pandas.DataFrame(trades)


def buy_and_hold(signals_by_symbol, invested_fraction=1.0, starting_cash=STARTING_CASH, slippage=SLIPPAGE):
    """Equal-weight buy at the first open, hold to the end. Fractional shares."""
    dates = _common_dates(signals_by_symbol)
    budget = starting_cash * invested_fraction / len(signals_by_symbol)
    value = pandas.Series(starting_cash * (1 - invested_fraction), index=dates)
    for signals in signals_by_symbol.values():
        signals = signals.loc[dates]
        shares = budget / (signals["Open"].iloc[0] * (1 + slippage))
        value = value + shares * signals["Close"]
    value.name = f"buy_and_hold_{round(invested_fraction * 100)}"
    value.attrs["invested_fraction"] = pandas.Series(invested_fraction, index=dates)
    return value


# ---------- Report --------------------------------------------------------

def maximum_drawdown(values):
    """Worst drop from a running peak, as a negative fraction."""
    return float((values / values.cummax() - 1).min())


def summarize(equity, trades=None, starting_value=STARTING_CASH):
    days = len(equity)
    total_return = equity.iloc[-1] / starting_value - 1 if days else float("nan")
    years = days / TRADING_DAYS_PER_YEAR
    cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 and total_return > -1 else float("nan")
    summary = {
        "final_value": float(equity.iloc[-1]),
        "total_return_pct": total_return * 100,
        "yearly_return_pct": cagr * 100,
        "max_drawdown_pct": maximum_drawdown(equity) * 100,
        "avg_invested_pct": float(equity.attrs.get("invested_fraction", pandas.Series([1.0])).mean()) * 100,
        "trades": 0,
        "win_rate_pct": float("nan"),
        "avg_trade_return_pct": float("nan"),
        "avg_days_held": float("nan"),
        "exits": {},
    }
    if trades is not None and len(trades):
        summary.update({
            "trades": len(trades),
            "win_rate_pct": float((trades["profit"] > 0).mean() * 100),
            "avg_trade_return_pct": float(trades["return_pct"].mean()),
            "avg_days_held": float(trades["days_held"].mean()),
            "exits": trades["exit_reason"].value_counts().to_dict(),
        })
    return summary


def _fmt(value, spec):
    return "-" if value is None or (isinstance(value, float) and math.isnan(value)) else format(value, spec)


def format_table(summaries):
    header = (f"{'strategy':<22}{'final $':>12}{'total %':>9}{'per yr %':>9}{'worst drop %':>13}"
              f"{'invested %':>11}{'trades':>7}{'win %':>7}{'avg trade %':>12}{'avg days':>9}")
    lines = [header, "-" * len(header)]
    for name, s in summaries.items():
        lines.append(
            f"{name:<22}{_fmt(s['final_value'], ',.0f'):>12}{_fmt(s['total_return_pct'], '+.1f'):>9}"
            f"{_fmt(s['yearly_return_pct'], '+.1f'):>9}{_fmt(s['max_drawdown_pct'], '.1f'):>13}"
            f"{_fmt(s['avg_invested_pct'], '.0f'):>11}{s['trades']:>7}{_fmt(s['win_rate_pct'], '.0f'):>7}"
            f"{_fmt(s['avg_trade_return_pct'], '+.2f'):>12}{_fmt(s['avg_days_held'], '.1f'):>9}"
        )
    return "\n".join(lines)


def per_symbol_table(trades):
    if trades is None or not len(trades):
        return "  (no trades)"
    lines = []
    for symbol, group in trades.groupby("symbol"):
        exits = ", ".join(f"{k} {v}" for k, v in group["exit_reason"].value_counts().items())
        lines.append(f"  {symbol:<6} {len(group):>4} trades, win {(group['profit'] > 0).mean() * 100:>3.0f}%, "
                     f"P/L ${group['profit'].sum():>+10,.0f}  ({exits})")
    return "\n".join(lines)


def run_all(signals_by_symbol, take_profit_pct, stop_loss_pct):
    """Every strategy plus both buy-and-hold benchmarks. Returns (summaries, trades by strategy)."""
    summaries, all_trades = {}, {}
    for strategy in STRATEGIES:
        equity, trades = run_backtest(signals_by_symbol, strategy, take_profit_pct, stop_loss_pct)
        summaries[strategy] = summarize(equity, trades)
        all_trades[strategy] = trades
    for fraction in (1.0, risk_rules.MAX_PORTFOLIO_FRACTION):
        value = buy_and_hold(signals_by_symbol, fraction)
        summaries[value.name] = summarize(value)
    return summaries, all_trades


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--period", default="10y", help="Yahoo history to download (the first ~2 years train the model)")
    parser.add_argument("--take-profit", type=float, default=risk_rules.DEFAULT_TAKE_PROFIT_PCT)
    parser.add_argument("--stop-loss", type=float, default=risk_rules.DEFAULT_STOP_LOSS_PCT)
    parser.add_argument("--grid", action="store_true", help="Also try other take-profit / stop-loss pairs")
    parser.add_argument("--trades-csv", help="Write every simulated trade to this CSV file")
    args = parser.parse_args(argv)

    from get_stock_data import get_stock_indicators  # needs network, so imported here

    signals_by_symbol = {}
    for symbol in args.symbols:
        signals = prepare_signals(get_stock_indicators(symbol, period=args.period))
        signals_by_symbol[symbol] = signals
        print(f"{symbol}: {len(signals)} test days from {signals.index[0].date()} to {signals.index[-1].date()}, "
              f"model trusted on {signals['ML_Trusted'].mean() * 100:.0f}% of them, "
              f"ML prob >= {risk_rules.BUY_MIN_PROBABILITY:g}% on {(signals['Up_Probability'] >= risk_rules.BUY_MIN_PROBABILITY).mean() * 100:.0f}%, "
              f"<= {risk_rules.SELL_MAX_PROBABILITY:g}% on {(signals['Up_Probability'] <= risk_rules.SELL_MAX_PROBABILITY).mean() * 100:.0f}%")

    dates = _common_dates(signals_by_symbol)
    print(f"\nBacktest {dates[0].date()} to {dates[-1].date()} ({len(dates)} trading days), "
          f"${STARTING_CASH:,.0f} start, TP {args.take_profit:g}% / SL {args.stop_loss:g}%, "
          f"sizing and limits from risk_rules.py\n")
    summaries, all_trades = run_all(signals_by_symbol, args.take_profit, args.stop_loss)
    print(format_table(summaries))
    for strategy in STRATEGIES:
        print(f"\n{strategy}:")
        print(per_symbol_table(all_trades[strategy]))

    if args.grid:
        print("\nOther take-profit / stop-loss pairs (yearly return % / worst drop % / win %):")
        pairs = [(tp, sl) for tp in (5.0, 10.0, 20.0) for sl in (3.0, 5.0, 10.0)]
        print(f"{'TP/SL':<10}" + "".join(f"{s:>30}" for s in STRATEGIES[1:]))
        for tp, sl in pairs:
            cells = []
            for strategy in STRATEGIES[1:]:
                equity, trades = run_backtest(signals_by_symbol, strategy, tp, sl)
                s = summarize(equity, trades)
                cells.append(f"{_fmt(s['yearly_return_pct'], '+.1f')} / {_fmt(s['max_drawdown_pct'], '.1f')} / "
                             f"{_fmt(s['win_rate_pct'], '.0f')}")
            print(f"{f'{tp:g}/{sl:g}':<10}" + "".join(f"{c:>30}" for c in cells))

    if args.trades_csv:
        frames = [t.assign(strategy=name) for name, t in all_trades.items() if len(t)]
        (pandas.concat(frames) if frames else pandas.DataFrame()).to_csv(args.trades_csv, index=False)
        print(f"\nTrades written to {args.trades_csv}")


if __name__ == "__main__":
    main()
