"""Score every model setup in model_evaluation.SETUPS on real prices.

    python compare_models.py                       # bot's default stocks + a wider set
    python compare_models.py AAPL MSFT NVDA GOOGL  # just these
    python compare_models.py --period 10y
    python compare_models.py --horizon 20          # predict 20 trading days ahead

Each setup gets the same walk-forward test the bot uses (train on the past,
score on the next 3 months, 5-day gap). "Pass" means it beats the baseline
by 3+ points and wins at least half of the test periods, the rule the bot
needs before it will BUY. Brier is how far the probabilities are from what
happened (lower is better); "skill" compares it with always saying the
training share of "yes" (above 0 means the probabilities carry information).
"""

import argparse
import time

from get_stock_data import get_stock_indicators
from model_evaluation import MARKET_SYMBOL, SETUPS, add_features_and_target, evaluate_setup

BOT_DEFAULT = ["AAPL", "MSFT", "NVDA", "GOOGL"]
# A wider, mixed set, so a setup is not picked for luck on four tech stocks.
WIDER = ["AMZN", "META", "JPM", "XOM", "JNJ", "KO", "WMT", "TSLA", "CAT", "UNH", "HD", "PG"]


def download(symbols, period, horizon):
    market = get_stock_indicators(MARKET_SYMBOL, period=period)
    prepared = {}
    for symbol in symbols:
        for attempt in range(3):
            try:
                prepared[symbol] = add_features_and_target(get_stock_indicators(symbol, period=period), market, horizon)
                break
            except Exception as error:  # Yahoo hiccups: retry, then skip the stock
                print(f"{symbol}: download failed ({error}); attempt {attempt + 1}/3")
                time.sleep(3)
    return prepared


def summarize(name, scores):
    passed = [s for s, score in scores.items() if score["beats_baseline"]]
    days = sum(score["days_tested"] for score in scores.values())
    model = sum(score["model_accuracy"] * score["days_tested"] for score in scores.values()) / days
    baseline = sum(score["baseline_accuracy"] * score["days_tested"] for score in scores.values()) / days
    brier = sum(score["brier"] * score["days_tested"] for score in scores.values()) / days
    baseline_brier = sum(score["baseline_brier"] * score["days_tested"] for score in scores.values()) / days
    skill = 1 - brier / baseline_brier
    print(f"{name:<27}{model:>7.1%}{baseline:>10.1%}{model - baseline:>+8.1%}{skill:>+8.1%}"
          f"{len(passed):>4}/{len(scores):<3} {' '.join(passed)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("symbols", nargs="*")
    parser.add_argument("--period", default="5y")
    parser.add_argument("--horizon", type=int, default=5, help="trading days ahead to predict")
    args = parser.parse_args()

    groups = {"bot default": BOT_DEFAULT, "wider set": WIDER}
    if args.symbols:
        groups = {"chosen": [s.upper() for s in args.symbols]}
    for group, symbols in groups.items():
        prepared = download(symbols, args.period, args.horizon)
        print(f"\n=== {group} ({', '.join(prepared)}), {args.period} of prices, {args.horizon}-day horizon ===")
        print(f"{'Setup':<27}{'Model':>7}{'Baseline':>10}{'Edge':>8}{'Skill':>8}  Pass")
        per_setup = {}
        for name, setup in SETUPS.items():
            per_setup[name] = evaluate_setup(setup, prepared, gap=args.horizon)
            summarize(name, per_setup[name])
        print("\nPer stock (model accuracy - baseline, folds won):")
        for symbol in prepared:
            cells = []
            for name in SETUPS:
                score = per_setup[name][symbol]
                mark = "*" if score["beats_baseline"] else " "
                cells.append(f"{name}={score['model_accuracy'] - score['baseline_accuracy']:+.1%}"
                             f" {score['folds_won']}/{score['folds_tested']}{mark}")
            print(f"  {symbol:<6}" + "  ".join(cells))


if __name__ == "__main__":
    main()
