"""Walk-forward test of earnings inputs across many stocks at once.

Plain Python with no network calls, so it can be tested.

All stocks share one calendar. Each test window is ~3 months of dates; the
model trains on every stock's rows from earlier dates, with a gap of
`horizon` trading days so no training answer uses a test-window price
(same rule as model_evaluation).

Two questions, two scores:
1. Up or down: does the model call "higher in N days" better than always
   saying "up"? Same gate the bot uses (model_evaluation.score_predictions:
   3+ points better overall and wins at least half the test windows).
2. Ranking: on each date, do the stocks the model likes most (top 20%) go
   on to beat the average stock? Scored on non-overlapping N-day periods so
   one move is not counted many times. Passes only if the lead is positive
   in at least half the test windows and clearly not luck (t-stat >= 2).
"""

import numpy
import pandas
from sklearn.ensemble import HistGradientBoostingClassifier

from earnings_features import EARNINGS_COLUMNS
from model_evaluation import FEATURE_COLUMNS as PRICE_COLUMNS
from model_evaluation import MIN_FOLDS, MIN_TRAIN_DAYS, TEST_DAYS, score_predictions, walk_forward_splits

SETUPS = {
    "price only (bot's inputs)": PRICE_COLUMNS,
    "earnings only": EARNINGS_COLUMNS,
    "price + earnings": PRICE_COLUMNS + EARNINGS_COLUMNS,
}
# Simple rules with no ML, as a sanity check: rank by one earnings number.
RULES = {
    "rule: last surprise": "Surprise_Pct",
    "rule: earnings reaction": "Earnings_Reaction",
}
TOP_SHARE = 0.2      # the "top" group is the best-ranked 20% of stocks on a date
MIN_STOCKS = 10      # skip dates with fewer stocks than this
MIN_T_STAT = 2.0


def add_price_features(stock_data):
    """The bot's four price inputs, from a frame with Close, Fast_Average,
    Slow_Average and Relative_Strength_Index (as get_stock_indicators makes)."""
    stock_data = stock_data.copy()
    stock_data["Daily_Return"] = stock_data["Close"].pct_change()
    stock_data["Trend_Ratio"] = stock_data["Fast_Average"] / stock_data["Slow_Average"]
    stock_data["Volatility_10_Day"] = stock_data["Daily_Return"].rolling(window=10).std()
    return stock_data


def build_panel(prepared, horizon):
    """Stack per-stock frames into one table with targets.

    prepared: {symbol: frame with Close, PRICE_COLUMNS and EARNINGS_COLUMNS}.
    Adds Forward_Return (close `horizon` days later / close - 1), Target_Up
    (1 if it went up) and Target_Beat (1 if it beat that date's median stock).
    Rows missing a price input or the future close are dropped.
    """
    pieces = []
    for symbol, frame in prepared.items():
        piece = frame[["Close"] + PRICE_COLUMNS + EARNINGS_COLUMNS].copy()
        piece["Forward_Return"] = piece["Close"].shift(-horizon) / piece["Close"] - 1
        piece["Symbol"] = symbol
        piece["Date"] = pandas.DatetimeIndex(piece.index).normalize()
        pieces.append(piece.reset_index(drop=True))
    panel = pandas.concat(pieces, ignore_index=True)
    panel = panel.dropna(subset=PRICE_COLUMNS + ["Forward_Return"])
    panel["Target_Up"] = (panel["Forward_Return"] > 0).astype("int64")
    median = panel.groupby("Date")["Forward_Return"].transform("median")
    panel["Target_Beat"] = (panel["Forward_Return"] > median).astype("int64")
    return panel.sort_values(["Date", "Symbol"]).reset_index(drop=True)


def make_model():
    # Handles missing earnings values itself; shallow trees and big leaves
    # so it cannot memorize single stocks.
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3,
                                          min_samples_leaf=200, l2_regularization=1.0,
                                          early_stopping=False, random_state=42)


def date_folds(panel, horizon, min_train=MIN_TRAIN_DAYS, test_size=TEST_DAYS):
    """Yield (fold, train_mask, test_mask) over the panel's calendar dates."""
    dates = numpy.sort(panel["Date"].unique())
    position = pandas.Series(numpy.arange(len(dates)), index=dates)
    row_position = position.loc[panel["Date"]].to_numpy()
    for fold, (train_end, test_start, test_end) in enumerate(
            walk_forward_splits(len(dates), min_train=min_train, test_size=test_size, gap=horizon), 1):
        yield fold, row_position < train_end, (row_position >= test_start) & (row_position < test_end)


def walk_forward_scores(panel, columns, target, horizon, model_factory=make_model, **fold_options):
    """Out-of-sample probability of `target` for every tested row.

    Returns the tested rows of panel with Fold and Score columns added.
    """
    pieces = []
    for fold, train, test in date_folds(panel, horizon, **fold_options):
        train_rows, test_rows = panel[train], panel[test].copy()
        if train_rows[target].nunique() < 2:
            test_rows["Score"] = float(train_rows[target].iloc[0])
        else:
            model = model_factory()
            model.fit(train_rows[columns], train_rows[target])
            up_column = list(model.classes_).index(1)
            test_rows["Score"] = model.predict_proba(test_rows[columns])[:, up_column]
        test_rows["Fold"] = fold
        pieces.append(test_rows)
    if not pieces:
        return panel.iloc[0:0].assign(Fold=pandas.Series(dtype=int), Score=pandas.Series(dtype=float))
    return pandas.concat(pieces)


def rule_scores(panel, column, horizon, **fold_options):
    """Tested rows scored by one column, no training (missing counts as neutral)."""
    pieces = []
    for fold, _, test in date_folds(panel, horizon, **fold_options):
        test_rows = panel[test].copy()
        test_rows["Score"] = test_rows[column].fillna(0.0)
        test_rows["Fold"] = fold
        pieces.append(test_rows)
    return pandas.concat(pieces) if pieces else panel.iloc[0:0]


def score_up_down(scored):
    """Up/down accuracy vs always saying "up", with the bot's gate."""
    predictions = pandas.DataFrame({
        "Fold": scored["Fold"].to_numpy(),
        "Target": scored["Target_Up"].to_numpy(),
        "Up_Probability": scored["Score"].to_numpy(),
    })
    return score_predictions(predictions)


def score_ranking(scored, horizon, top_share=TOP_SHARE, min_stocks=MIN_STOCKS):
    """How much the top-ranked stocks beat the average stock over `horizon` days.

    Returns the average lead per period, a yearly figure, folds won, the
    t-stat on non-overlapping periods, and whether it passes.
    """
    per_date = []
    for (fold, date), rows in scored.groupby(["Fold", "Date"], sort=True):
        if len(rows) < min_stocks:
            continue
        top_count = max(1, int(round(len(rows) * top_share)))
        # Ties broken by symbol so the result does not depend on row order.
        top = rows.sort_values(["Score", "Symbol"], ascending=[False, True]).head(top_count)
        per_date.append({"Fold": fold, "Date": date,
                         "Lead": top["Forward_Return"].mean() - rows["Forward_Return"].mean()})
    result = {"periods": 0, "lead_per_period": float("nan"), "lead_per_year": float("nan"),
              "t_stat": float("nan"), "folds_tested": 0, "folds_won": 0, "passes": False}
    if not per_date:
        return result
    leads = pandas.DataFrame(per_date)
    by_fold = leads.groupby("Fold")["Lead"].mean()
    # Every horizon-th date, so each N-day move is counted once.
    independent = leads["Lead"].iloc[::horizon]
    spread = independent.std(ddof=1) if len(independent) > 1 else float("nan")
    t_stat = independent.mean() / spread * numpy.sqrt(len(independent)) if spread and spread > 0 else float("nan")
    result.update({
        "periods": len(independent),
        "lead_per_period": float(independent.mean()),
        "lead_per_year": float((1 + independent.mean()) ** (252 / horizon) - 1),
        "t_stat": float(t_stat),
        "folds_tested": len(by_fold),
        "folds_won": int((by_fold > 0).sum()),
    })
    result["passes"] = bool(result["folds_tested"] >= MIN_FOLDS
                            and result["folds_won"] * 2 >= result["folds_tested"]
                            and result["lead_per_period"] > 0
                            and t_stat >= MIN_T_STAT)
    return result
