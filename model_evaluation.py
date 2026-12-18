"""Honest scoring for the 5-day "will the stock be higher?" model.

Plain Python with no network calls, so it can be tested.

Walk-forward evaluation: train on everything up to a date, score on the
next few months, move forward, repeat. The model never sees a test day while
training, the way it is used live.

Leak guard: a training row's answer (Target) uses the close 5 trading days
later. If a training row sits right before the test window, its answer is
made of test-window prices. So HORIZON_DAYS rows are left out between the
end of training and the start of each test window.

Baseline: "the stock goes up" (always predict up). A model is only trusted
if it is right more often than that, out of sample.
"""

import pandas
from sklearn.ensemble import RandomForestClassifier

FEATURE_COLUMNS = ["Daily_Return", "Trend_Ratio", "Relative_Strength_Index", "Volatility_10_Day"]
HORIZON_DAYS = 5         # predict the close 5 trading days ahead
MIN_TRAIN_DAYS = 504     # about 2 years before the first test window
TEST_DAYS = 63           # about 3 months per test window
MIN_FOLDS = 4            # fewer test windows than this is too little evidence
PROBABILITY_CUTOFF = 0.5 # a probability at or above this counts as "predicts up"
# Required lead over the baseline, as a share of days (0.03 = 3 percentage
# points). On random-walk test prices with no real pattern, the model still
# "won" about 1 time in 4 with no margin; with 3 points, about 1 in 15.
MIN_EDGE = 0.03


def add_features_and_target(stock_data):
    """Add the model's input columns and the 5-day-ahead Target.

    Target is 1 if the close HORIZON_DAYS later is higher, 0 if not, and
    missing (<NA>) for the last HORIZON_DAYS rows, whose future is unknown.
    """
    stock_data = stock_data.copy()
    stock_data["Daily_Return"] = stock_data["Close"].pct_change()
    stock_data["Trend_Ratio"] = stock_data["Fast_Average"] / stock_data["Slow_Average"]
    stock_data["Volatility_10_Day"] = stock_data["Daily_Return"].rolling(window=10).std()

    future_close = stock_data["Close"].shift(-HORIZON_DAYS)
    target = (future_close > stock_data["Close"]).astype("Int64")
    target[future_close.isna()] = pandas.NA
    stock_data["Target"] = target
    return stock_data


def labeled_rows(stock_data):
    """Rows with every feature and a known Target (Target as int)."""
    rows = stock_data.dropna(subset=FEATURE_COLUMNS + ["Target"]).copy()
    rows["Target"] = rows["Target"].astype("int64")
    return rows


def make_model():
    return RandomForestClassifier(n_estimators=100, min_samples_split=50, random_state=42)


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


def walk_forward_predictions(rows, model_factory=make_model, **split_options):
    """Out-of-sample up probabilities for every tested row.

    rows comes from labeled_rows(). Returns a DataFrame indexed like rows
    (tested rows only) with Fold, Target and Up_Probability.
    """
    pieces = []
    for fold, (train_end, test_start, test_end) in enumerate(walk_forward_splits(len(rows), **split_options), 1):
        train = rows.iloc[:train_end]
        test = rows.iloc[test_start:test_end]
        if train["Target"].nunique() < 2:
            probability = pandas.Series(float(train["Target"].iloc[0]), index=test.index)
        else:
            model = model_factory()
            model.fit(train[FEATURE_COLUMNS], train["Target"])
            up_column = list(model.classes_).index(1)
            probability = pandas.Series(model.predict_proba(test[FEATURE_COLUMNS])[:, up_column], index=test.index)
        pieces.append(pandas.DataFrame({"Fold": fold, "Target": test["Target"], "Up_Probability": probability}))
    if not pieces:
        return pandas.DataFrame(columns=["Fold", "Target", "Up_Probability"])
    return pandas.concat(pieces)


def score_predictions(predictions):
    """Compare the model with always predicting "up", per fold and overall.

    The model beats the baseline only if it is at least MIN_EDGE more accurate
    overall AND wins at least half of the test windows (so one lucky stretch
    is not enough), with at least MIN_FOLDS windows tested.
    """
    predicted_up = (predictions["Up_Probability"] >= PROBABILITY_CUTOFF).astype(int)
    correct = predicted_up == predictions["Target"]
    folds = []
    for fold, fold_rows in predictions.groupby("Fold"):
        folds.append({
            "fold": int(fold),
            "start": fold_rows.index[0],
            "end": fold_rows.index[-1],
            "days": len(fold_rows),
            "model_accuracy": float(correct[fold_rows.index].mean()),
            "baseline_accuracy": float((fold_rows["Target"] == 1).mean()),
        })

    folds_won = sum(f["model_accuracy"] > f["baseline_accuracy"] for f in folds)
    model_accuracy = float(correct.mean()) if len(predictions) else float("nan")
    baseline_accuracy = float((predictions["Target"] == 1).mean()) if len(predictions) else float("nan")
    beats_baseline = (
        len(folds) >= MIN_FOLDS
        and model_accuracy - baseline_accuracy >= MIN_EDGE
        and folds_won * 2 >= len(folds)
    )
    return {
        "folds": folds,
        "folds_tested": len(folds),
        "folds_won": folds_won,
        "days_tested": len(predictions),
        "model_accuracy": model_accuracy,
        "baseline_accuracy": baseline_accuracy,
        "beats_baseline": bool(beats_baseline),
    }


def evaluate_walk_forward(stock_data, model_factory=make_model, **split_options):
    """Walk-forward score for stock_data that already has features and Target."""
    return score_predictions(walk_forward_predictions(labeled_rows(stock_data), model_factory, **split_options))
