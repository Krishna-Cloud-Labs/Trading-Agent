"""Honest walk-forward test of the RandomForest model on one stock.

    python train_model_RFC.py            # AAPL
    python train_model_RFC.py MSFT

Trains on the past, scores on the following 3 months, moves forward and
repeats (see model_evaluation.py). Each test window starts HORIZON_DAYS rows
after training ends, so no training answer uses a test-window price (the old
80/20 split let the last 5 training rows peek into the test period).

The model must beat always guessing "the stock goes up". The money
simulation below uses only the out-of-sample predictions.
"""

import sys

from get_stock_data import get_stock_indicators
from model_evaluation import (
    add_features_and_target,
    labeled_rows,
    score_predictions,
    walk_forward_predictions,
)

BUY_AT = 0.55   # same buffer zone as risk_rules: buy at 55%+, sell at 45% or lower
SELL_AT = 0.45
FEE_PER_TRADE = 0.001
STARTING_CASH = 10000


def calculate_maximum_drawdown(account_values):
    running_peak = account_values.cummax()
    daily_drop = (account_values - running_peak) / running_peak
    return daily_drop.min()


def simulate(test_data):
    """Money simulation on the out-of-sample days (test_data has Close, Up_Probability)."""
    signals, current_position = [], 0
    for probability in test_data["Up_Probability"]:
        if probability >= BUY_AT:
            current_position = 1
        elif probability <= SELL_AT:
            current_position = 0
        signals.append(current_position)
    test_data = test_data.copy()
    test_data["Model_Signal"] = signals

    # Today's signal controls tomorrow's position.
    test_data["Position"] = test_data["Model_Signal"].shift(1).fillna(0)
    test_data["Trade_Occurred"] = test_data["Position"].diff().abs().fillna(0)
    test_data["Market_Daily_Return"] = test_data["Close"].pct_change().fillna(0)
    test_data["Model_Daily_Return"] = (
        test_data["Market_Daily_Return"] * test_data["Position"]
        - test_data["Trade_Occurred"] * FEE_PER_TRADE
    )
    test_data["Buy_And_Hold_Value"] = STARTING_CASH * (1 + test_data["Market_Daily_Return"]).cumprod()
    test_data["Model_Value"] = STARTING_CASH * (1 + test_data["Model_Daily_Return"]).cumprod()
    return test_data


def main(symbol="AAPL"):
    stock_data = add_features_and_target(get_stock_indicators(symbol, period="5y"))
    rows = labeled_rows(stock_data)
    predictions = walk_forward_predictions(rows)
    score = score_predictions(predictions)

    print(f"Walk-forward test for {symbol}: {score['folds_tested']} test periods, {score['days_tested']} days")
    print(f"{'Period':<25}{'Days':>6}{'Model':>9}{'Always up':>11}")
    for fold in score["folds"]:
        period = f"{fold['start']:%Y-%m-%d} to {fold['end']:%Y-%m-%d}"
        mark = "  win" if fold["model_accuracy"] > fold["baseline_accuracy"] else ""
        print(f"{period:<25}{fold['days']:>6}{fold['model_accuracy']:>9.1%}{fold['baseline_accuracy']:>11.1%}{mark}")
    print(
        f"Overall: model {score['model_accuracy']:.1%} vs always up {score['baseline_accuracy']:.1%}, "
        f"won {score['folds_won']}/{score['folds_tested']} periods"
    )
    print("VERDICT: model beats the baseline" if score["beats_baseline"]
          else "VERDICT: model does NOT beat the baseline (the bot will not buy on it)")

    if predictions.empty:
        return score
    test_data = simulate(rows.loc[predictions.index, ["Close"]].join(predictions["Up_Probability"]))
    total_trades = int(test_data["Trade_Occurred"].sum())
    buy_and_hold_drop = calculate_maximum_drawdown(test_data["Buy_And_Hold_Value"])
    model_drop = calculate_maximum_drawdown(test_data["Model_Value"])
    print()
    print(f"Total Trades Made:        {total_trades}")
    print(f"Buy and Hold Final Value: ${test_data['Buy_And_Hold_Value'].iloc[-1]:,.2f} (Worst Drop: {buy_and_hold_drop:.1%})")
    print(f"Model Strategy Value:     ${test_data['Model_Value'].iloc[-1]:,.2f} (Worst Drop: {model_drop:.1%})")
    return score


if __name__ == "__main__":
    main(sys.argv[1].upper() if len(sys.argv) > 1 else "AAPL")
