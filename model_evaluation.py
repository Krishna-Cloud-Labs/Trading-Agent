"""Honest scoring for the bot's 5-day machine learning model.

Plain Python with no network calls, so it can be tested.

Walk-forward evaluation: train on everything up to a date, score on the
next few months, move forward, repeat. The model never sees a test day while
training, the way it is used live.

Leak guard: a training row's answer uses the close 5 trading days later. If
a training row sits right before the test window, its answer is made of
test-window prices. So HORIZON_DAYS trading days are left out between the
end of training and the start of each test window.

Baseline: always give the answer that was most common in the training data
("the stock goes up" for the up/down question). A model is only trusted if
it is right more often than that, out of sample.

Setups (see SETUPS): which question the model answers, which inputs it
sees, which model type it is, and whether it learns from one stock or from
every stock on the watchlist at once (pooled).
"""

from dataclasses import dataclass

import numpy
import pandas
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MARKET_SYMBOL = "SPY"    # S&P 500 fund, stands in for "the market"

BASIC_FEATURES = ["Daily_Return", "Trend_Ratio", "Relative_Strength_Index", "Volatility_10_Day"]
FEATURE_COLUMNS = BASIC_FEATURES  # kept for older callers
# Market trend and volatility, and how the stock did against the market.
MARKET_FEATURES = BASIC_FEATURES + [
    "Return_20_Day",
    "Market_Return_5_Day",
    "Market_Return_20_Day",
    "Market_Trend_Ratio",
    "Market_Volatility_20_Day",
    "Relative_Return_20_Day",
]

UP_TARGET = "Target"                       # 1 if the close 5 days later is higher
BEATS_MARKET_TARGET = "Target_Beats_Market"  # 1 if the stock's 5-day return beats SPY's

HORIZON_DAYS = 5         # predict the close 5 trading days ahead
MIN_TRAIN_DAYS = 504     # about 2 years before the first test window
TEST_DAYS = 63           # about 3 months per test window
MIN_FOLDS = 4            # fewer test windows than this is too little evidence
PROBABILITY_CUTOFF = 0.5 # a probability at or above this counts as "predicts yes"
# Required lead over the baseline, as a share of days (0.03 = 3 percentage
# points). On random-walk test prices with no real pattern, the model still
# "won" about 1 time in 4 with no margin; with 3 points, about 1 in 15.
MIN_EDGE = 0.03


# ---------------------------------------------------------------- models

def make_model():
    """The original model: a RandomForest."""
    return RandomForestClassifier(n_estimators=100, min_samples_split=50, random_state=42)


def make_logistic_model():
    """A simple straight-line model. Its probabilities are naturally calibrated."""
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=1000))


def make_boosted_model():
    """Gradient boosting, with probabilities calibrated (isotonic) on held-out data.

    cv=3 splits the training data in time order (no shuffling), and only
    the training data, so test windows stay unseen.
    """
    boosted = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=100,
        l2_regularization=1.0, random_state=42,
    )
    return CalibratedClassifierCV(boosted, method="isotonic", cv=3)


MODEL_FACTORIES = {
    "random_forest": make_model,
    "logistic": make_logistic_model,
    "boosted_calibrated": make_boosted_model,
}


@dataclass(frozen=True)
class Setup:
    name: str
    target: str
    features: tuple
    model: str
    pooled: bool
    question: str  # plain-English question the probability answers

    def model_factory(self):
        return MODEL_FACTORIES[self.model]


_UP = "the stock closes higher in 5 trading days"
_BEAT = "the stock beats the S&P 500 (SPY) over the next 5 trading days"

# The candidates the comparison script scores. "current" is what the bot
# used before step 2.
SETUPS = {s.name: s for s in [
    Setup("current", UP_TARGET, tuple(BASIC_FEATURES), "random_forest", False, _UP),
    Setup("up_market_inputs", UP_TARGET, tuple(MARKET_FEATURES), "random_forest", False, _UP),
    Setup("beat_spy", BEATS_MARKET_TARGET, tuple(MARKET_FEATURES), "random_forest", False, _BEAT),
    Setup("beat_spy_pooled", BEATS_MARKET_TARGET, tuple(MARKET_FEATURES), "random_forest", True, _BEAT),
    Setup("beat_spy_pooled_logistic", BEATS_MARKET_TARGET, tuple(MARKET_FEATURES), "logistic", True, _BEAT),
    Setup("beat_spy_pooled_boosted", BEATS_MARKET_TARGET, tuple(MARKET_FEATURES), "boosted_calibrated", True, _BEAT),
    Setup("up_pooled_boosted", UP_TARGET, tuple(MARKET_FEATURES), "boosted_calibrated", True, _UP),
]}

# What the bot uses live, chosen from the real-price comparison
# (compare_models.py, Dec 2026). No setup beat its baseline on the bot's
# stocks, so buys stay blocked either way. This one asks the same question
# as before but its probabilities were closest to what happened (Brier),
# where the old RandomForest's were the furthest off; that matters because
# a probability of 45% or lower triggers a sell, which is not gated.
LIVE_SETUP = SETUPS["up_pooled_boosted"]


# ---------------------------------------------------------------- features

def add_features_and_target(stock_data, market_data=None, horizon=HORIZON_DAYS):
    """Add the model's input columns and the 5-day-ahead answers.

    Target is 1 if the close `horizon` trading days later (default
    HORIZON_DAYS) is higher, 0 if not, and missing (<NA>) for the last
    `horizon` rows, whose future is unknown. Scoring a horizon other than 5
    needs gap=horizon in the walk-forward split options.

    With market_data (SPY prices with Close, Fast_Average, Slow_Average),
    also adds the market inputs and Target_Beats_Market: 1 if the stock's
    5-day return is higher than SPY's over the same days.
    """
    stock_data = stock_data.copy()
    close = stock_data["Close"]
    stock_data["Daily_Return"] = close.pct_change()
    stock_data["Trend_Ratio"] = stock_data["Fast_Average"] / stock_data["Slow_Average"]
    stock_data["Volatility_10_Day"] = stock_data["Daily_Return"].rolling(window=10).std()
    stock_data["Return_20_Day"] = close.pct_change(20)

    future_close = close.shift(-horizon)
    stock_data[UP_TARGET] = _binary(future_close > close, future_close.isna())

    if market_data is not None:
        market = market_data.reindex(stock_data.index)
        market_close = market["Close"]
        market_daily = market_close.pct_change()
        stock_data["Market_Return_5_Day"] = market_close.pct_change(5)
        stock_data["Market_Return_20_Day"] = market_close.pct_change(20)
        stock_data["Market_Trend_Ratio"] = market["Fast_Average"] / market["Slow_Average"]
        stock_data["Market_Volatility_20_Day"] = market_daily.rolling(window=20).std()
        stock_data["Relative_Return_20_Day"] = stock_data["Return_20_Day"] - stock_data["Market_Return_20_Day"]

        stock_future = future_close / close - 1
        market_future = market_close.shift(-horizon) / market_close - 1
        unknown = stock_future.isna() | market_future.isna()
        stock_data[BEATS_MARKET_TARGET] = _binary(stock_future > market_future, unknown)
    return stock_data


def _binary(condition, unknown):
    values = condition.astype("Int64")
    values[unknown] = pandas.NA
    return values


def labeled_rows(stock_data, features=BASIC_FEATURES, target=UP_TARGET):
    """Rows with every feature and a known answer (answer as int)."""
    rows = stock_data.dropna(subset=list(features) + [target]).copy()
    rows[target] = rows[target].astype("int64")
    return rows


def latest_features(stock_data, features=BASIC_FEATURES):
    """Today's inputs (one row), or None if any is missing."""
    latest = stock_data[list(features)].iloc[[-1]]
    return None if latest.isna().any(axis=None) else latest


# ---------------------------------------------------------------- walk-forward

def walk_forward_splits(n_rows, min_train=MIN_TRAIN_DAYS, test_size=TEST_DAYS, gap=HORIZON_DAYS):
    """Yield (train_end, test_start, test_end) row positions.

    Train on rows [0, train_end), test on rows [test_start, test_end).
    train_end = test_start - gap, so no training answer uses a test-window price.
    """
    test_start = min_train + gap
    while test_start < n_rows:
        test_end = min(test_start + test_size, n_rows)
        yield test_start - gap, test_start, test_end
        test_start = test_end


def _fit_and_predict(model_factory, train, test, features, target):
    """Up probabilities for test, plus the training share of "yes"."""
    share = float(train[target].mean())
    if train[target].nunique() < 2:
        return pandas.Series(share, index=test.index), share
    model = model_factory()
    model.fit(train[list(features)], train[target])
    yes_column = list(model.classes_).index(1)
    probability = model.predict_proba(test[list(features)])[:, yes_column]
    return pandas.Series(probability, index=test.index), share


def walk_forward_predictions(rows, model_factory=make_model, features=BASIC_FEATURES,
                             target=UP_TARGET, **split_options):
    """Out-of-sample probabilities for every tested row.

    rows comes from labeled_rows(). It may hold several stocks (pooled):
    then it needs a Symbol column, and the windows are cut by trading date,
    so every stock is trained on the same past and tested on the same months.

    Returns a DataFrame with Fold, Target, Up_Probability (probability of a
    "yes" answer), Baseline_Share (share of "yes" in training) and Symbol
    when rows has one. Indexed like rows (tested rows only).
    """
    dates = pandas.Index(rows.index.unique()).sort_values()
    pieces = []
    for fold, (train_end, test_start, test_end) in enumerate(walk_forward_splits(len(dates), **split_options), 1):
        train = rows[rows.index < dates[train_end]]
        test = rows[rows.index.isin(dates[test_start:test_end])]
        probability, share = _fit_and_predict(model_factory, train, test, features, target)
        piece = pandas.DataFrame({
            "Fold": fold,
            "Target": test[target],
            "Up_Probability": probability,
            "Baseline_Share": share,
        })
        if "Symbol" in rows.columns:
            piece["Symbol"] = test["Symbol"]
        pieces.append(piece)
    if not pieces:
        return pandas.DataFrame(columns=["Fold", "Target", "Up_Probability", "Baseline_Share"])
    return pandas.concat(pieces)


def score_predictions(predictions):
    """Compare the model with always giving the training majority answer.

    For the up/down question that is "the stock goes up". The model beats
    the baseline only if it is at least MIN_EDGE more accurate overall AND
    wins at least half of the test windows (so one lucky stretch is not
    enough), with at least MIN_FOLDS windows tested.

    Also reports the Brier score (mean squared error of the probabilities,
    lower is better) against always saying the training share of "yes",
    since the bot acts on the probability (55% buy, 45% sell).
    """
    target = predictions["Target"]
    # Without Baseline_Share (older callers) the baseline is "always yes".
    share = predictions["Baseline_Share"] if "Baseline_Share" in predictions else pandas.Series(1.0, index=predictions.index)
    guess = (share >= 0.5).astype(int)
    predicted = (predictions["Up_Probability"] >= PROBABILITY_CUTOFF).astype(int)
    correct = (predicted == target).to_numpy()
    baseline_correct = (guess == target).to_numpy()
    fold_numbers = predictions["Fold"].to_numpy()

    folds = []
    for fold in sorted(set(fold_numbers)):
        in_fold = fold_numbers == fold
        fold_index = predictions.index[in_fold]
        folds.append({
            "fold": int(fold),
            "start": fold_index.min(),
            "end": fold_index.max(),
            "days": int(in_fold.sum()),
            "model_accuracy": float(correct[in_fold].mean()),
            "baseline_accuracy": float(baseline_correct[in_fold].mean()),
        })

    folds_won = sum(f["model_accuracy"] > f["baseline_accuracy"] for f in folds)
    tested = len(predictions)
    model_accuracy = float(correct.mean()) if tested else float("nan")
    baseline_accuracy = float(baseline_correct.mean()) if tested else float("nan")
    beats_baseline = (
        len(folds) >= MIN_FOLDS
        and model_accuracy - baseline_accuracy >= MIN_EDGE
        and folds_won * 2 >= len(folds)
    )
    return {
        "folds": folds,
        "folds_tested": len(folds),
        "folds_won": folds_won,
        "days_tested": tested,
        "model_accuracy": model_accuracy,
        "baseline_accuracy": baseline_accuracy,
        "beats_baseline": bool(beats_baseline),
        "brier": _brier(predictions["Up_Probability"], target) if tested else float("nan"),
        "baseline_brier": _brier(share, target) if tested else float("nan"),
    }


def _brier(probability, target):
    return float(numpy.mean((probability.to_numpy(dtype=float) - target.to_numpy(dtype=float)) ** 2))



def score_by_symbol(predictions):
    """score_predictions for each stock of a pooled run: {symbol: score}."""
    return {symbol: score_predictions(rows) for symbol, rows in predictions.groupby("Symbol")}


def evaluate_walk_forward(stock_data, model_factory=make_model, features=BASIC_FEATURES,
                          target=UP_TARGET, **split_options):
    """Walk-forward score for stock_data that already has features and answers."""
    rows = labeled_rows(stock_data, features, target)
    return score_predictions(walk_forward_predictions(rows, model_factory, features, target, **split_options))


# ---------------------------------------------------------------- one setup, many stocks

def pooled_rows(prepared, features, target):
    """Stack labeled rows of several stocks ({symbol: data}) with a Symbol column."""
    pieces = []
    for symbol, data in prepared.items():
        rows = labeled_rows(data, features, target)
        rows["Symbol"] = symbol
        pieces.append(rows)
    return pandas.concat(pieces).sort_index(kind="stable")


def evaluate_setup(setup, prepared, **split_options):
    """Walk-forward scores for one setup over {symbol: data}: {symbol: score}.

    data must already have features and answers (add_features_and_target
    with market_data). A pooled setup trains one model on every stock's
    past and scores each stock on its own test rows.
    """
    features, target, factory = setup.features, setup.target, setup.model_factory()
    if setup.pooled:
        predictions = walk_forward_predictions(pooled_rows(prepared, features, target),
                                               factory, features, target, **split_options)
        return score_by_symbol(predictions)
    return {
        symbol: evaluate_walk_forward(data, factory, features, target, **split_options)
        for symbol, data in prepared.items()
    }


def fit_final_models(setup, prepared):
    """Train on all labeled history: {symbol: model} (one shared model if pooled)."""
    features, target, factory = setup.features, setup.target, setup.model_factory()
    if setup.pooled:
        model = factory()
        rows = pooled_rows(prepared, features, target)
        model.fit(rows[list(features)], rows[target])
        return {symbol: model for symbol in prepared}
    models = {}
    for symbol, data in prepared.items():
        rows = labeled_rows(data, features, target)
        model = factory()
        model.fit(rows[list(features)], rows[target])
        models[symbol] = model
    return models


def yes_probability(model, features_row):
    return float(model.predict_proba(features_row)[0][list(model.classes_).index(1)])
