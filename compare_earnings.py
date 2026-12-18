"""Does earnings data help the model? Test on real Yahoo data.

    python compare_earnings.py                     # ~60 large US stocks, 10 years, 20-day horizon
    python compare_earnings.py --horizon 5         # the bot's 5-day horizon
    python compare_earnings.py AAPL MSFT NVDA ...  # your own list (needs 10+ stocks to rank)

Read-only: downloads prices and earnings history, prints a report, saves nothing.
See earnings_experiment.py for how it is scored, and earnings_features.py
for how lookahead is avoided.

Caveat: the stock list is today's large companies, so every stock in it
survived and grew. That flatters "always up" and buy-and-hold more than the
ranking test, which compares stocks with each other.
"""

import argparse
import time

import yfinance as yahoo_fin

import earnings_experiment as ex
from earnings_features import add_earnings_features, clean_earnings_table
from get_stock_data import calculate_relative_strength_index

UNIVERSE = [
    # tech and communication
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "ORCL", "ADBE", "CRM", "CSCO",
    "INTC", "AMD", "QCOM", "TXN", "IBM", "NFLX", "DIS", "CMCSA", "VZ", "T",
    # finance
    "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP",
    # health
    "JNJ", "PFE", "MRK", "ABBV", "LLY", "UNH", "TMO", "ABT",
    # energy and utilities
    "XOM", "CVX", "COP", "SLB", "NEE", "DUK", "SO",
    # consumer
    "KO", "PEP", "PG", "WMT", "COST", "HD", "MCD", "NKE", "SBUX", "TGT", "LOW",
    # industrials
    "CAT", "DE", "HON", "GE", "BA", "UPS", "MMM", "LMT",
]


def with_retries(what, fetch, attempts=3):
    for attempt in range(1, attempts + 1):
        try:
            return fetch()
        except Exception as error:  # Yahoo hiccups: retry, then give up on this one
            print(f"  {what}: failed ({error}); attempt {attempt}/{attempts}")
            time.sleep(3 * attempt)
    return None


def download(symbols, period):
    prepared, report_counts = {}, {}
    for symbol in symbols:
        prices = with_retries(f"{symbol} prices", lambda: yahoo_fin.download(
            symbol, period=period, interval="1d", multi_level_index=False, progress=False))
        if prices is None or len(prices) < 300:
            print(f"  {symbol}: skipped (no price history)")
            continue
        prices = prices[["Close"]].dropna()
        prices["Fast_Average"] = prices["Close"].rolling(20).mean()
        prices["Slow_Average"] = prices["Close"].rolling(50).mean()
        prices["Relative_Strength_Index"] = calculate_relative_strength_index(prices["Close"])
        raw = with_retries(f"{symbol} earnings", lambda: yahoo_fin.Ticker(symbol).get_earnings_dates(limit=60))
        earnings = clean_earnings_table(raw)
        report_counts[symbol] = len(earnings)
        prepared[symbol] = add_earnings_features(ex.add_price_features(prices), earnings)
        time.sleep(0.5)
    return prepared, report_counts


def percent(value):
    return f"{value:+.1%}" if value == value else "n/a"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("symbols", nargs="*")
    parser.add_argument("--period", default="10y")
    parser.add_argument("--horizon", type=int, default=20, help="trading days ahead")
    args = parser.parse_args()
    symbols = [s.upper() for s in args.symbols] or UNIVERSE

    prepared, report_counts = download(symbols, args.period)
    with_earnings = [s for s, n in report_counts.items() if n >= 8]
    print(f"\n=== {len(prepared)} stocks, {args.period} of prices, {args.horizon}-day horizon ===")
    print(f"Earnings history found for {len(with_earnings)}/{len(prepared)} stocks "
          f"(median {sorted(report_counts.values())[len(report_counts) // 2] if report_counts else 0} reports each).")
    missing = [s for s in prepared if s not in with_earnings]
    if missing:
        print(f"Little or no earnings history: {' '.join(missing)}")
    if len(with_earnings) < ex.MIN_STOCKS:
        print("Too few stocks with earnings history to test. Yahoo may have blocked the earnings page.")
        return

    panel = ex.build_panel(prepared, args.horizon)
    coverage = panel["Surprise_Pct"].notna().mean()
    print(f"{len(panel):,} stock-days; {coverage:.0%} have a usable earnings report.")
    print(f"Dates: {panel['Date'].min():%Y-%m-%d} to {panel['Date'].max():%Y-%m-%d}; "
          f"first ~2 years only train.\n")

    print(f"1) Up or down in {args.horizon} days, vs always saying \"up\" "
          f"(pass = 3+ pts better and wins half the 3-month periods)")
    print(f"{'Setup':<28}{'Model':>7}{'Always up':>11}{'Edge':>8}{'Periods won':>13}  Pass")
    for name, columns in ex.SETUPS.items():
        score = ex.score_up_down(ex.walk_forward_scores(panel, columns, "Target_Up", args.horizon))
        print(f"{name:<28}{score['model_accuracy']:>7.1%}{score['baseline_accuracy']:>11.1%}"
              f"{score['model_accuracy'] - score['baseline_accuracy']:>+8.1%}"
              f"{score['folds_won']:>7}/{score['folds_tested']:<5}  {'YES' if score['beats_baseline'] else 'no'}")

    print(f"\n2) Ranking: top {ex.TOP_SHARE:.0%} of stocks each day vs the average stock, next {args.horizon} days "
          f"(pass = ahead in half the periods and t-stat >= {ex.MIN_T_STAT:g})")
    print(f"{'Setup':<28}{'Lead/period':>12}{'Per year':>10}{'t-stat':>8}{'Periods won':>13}  Pass")
    rankers = {name: (lambda c=columns: ex.walk_forward_scores(panel, c, "Target_Beat", args.horizon))
               for name, columns in ex.SETUPS.items()}
    rankers.update({name: (lambda c=column: ex.rule_scores(panel, c, args.horizon))
                    for name, column in ex.RULES.items()})
    for name, run in rankers.items():
        score = ex.score_ranking(run(), args.horizon)
        print(f"{name:<28}{percent(score['lead_per_period']):>12}{percent(score['lead_per_year']):>10}"
              f"{score['t_stat']:>8.2f}{score['folds_won']:>7}/{score['folds_tested']:<5}  "
              f"{'YES' if score['passes'] else 'no'}")
    print("\nLead = extra return of the top group over the average stock, before trading costs.")


if __name__ == "__main__":
    main()
