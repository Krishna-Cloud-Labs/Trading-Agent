import numpy
import pandas
import pytest

import model_evaluation as me
import trading_agent


def price_data(n_rows=900, seed=0, drift=0.0005):
    """Synthetic daily prices with the columns get_stock_indicators returns."""
    rng = numpy.random.default_rng(seed)
    close = 100 * numpy.exp(numpy.cumsum(rng.normal(drift, 0.015, n_rows)))
    data = pandas.DataFrame({"Close": close}, index=pandas.bdate_range("2020-01-01", periods=n_rows))
    data["Fast_Average"] = data["Close"].rolling(20).mean()
    data["Slow_Average"] = data["Close"].rolling(50).mean()
    data["Relative_Strength_Index"] = 50.0 + rng.normal(0, 10, n_rows)
    return data.dropna()


class FixedModel:
    """Predicts the same up probability for every row; records what it trained on."""
    trained_on = []

    def __init__(self, probability):
        self.probability = probability
        self.classes_ = [0, 1]

    def fit(self, features, target):
        FixedModel.trained_on.append(features.index)

    def predict_proba(self, features):
        return numpy.column_stack([numpy.full(len(features), 1 - self.probability),
                                   numpy.full(len(features), self.probability)])


def test_target_is_unknown_for_last_five_rows():
    data = me.add_features_and_target(price_data())
    assert data["Target"].iloc[-me.HORIZON_DAYS:].isna().all()
    assert data["Target"].iloc[:-me.HORIZON_DAYS].notna().all()
    assert len(me.labeled_rows(data)) <= len(data) - me.HORIZON_DAYS


def test_splits_leave_a_gap_and_cover_every_later_row_once():
    splits = list(me.walk_forward_splits(1000, min_train=500, test_size=60, gap=5))
    assert splits[0] == (500, 505, 565)
    for train_end, test_start, _ in splits:
        assert test_start - train_end == 5
    tested = [i for _, start, end in splits for i in range(start, end)]
    assert tested == list(range(505, 1000))


def test_no_training_answer_uses_a_test_window_price():
    """The leak fix: every training row's 5-day answer ends before the test window."""
    rows = me.labeled_rows(me.add_features_and_target(price_data()))
    FixedModel.trained_on = []
    me.walk_forward_predictions(rows, lambda: FixedModel(0.6), min_train=300, test_size=60)
    positions = {date: i for i, date in enumerate(rows.index)}
    splits = list(me.walk_forward_splits(len(rows), min_train=300, test_size=60))
    assert len(FixedModel.trained_on) == len(splits)
    for trained, (_, test_start, _) in zip(FixedModel.trained_on, splits):
        last_train = positions[trained[-1]]
        assert last_train + me.HORIZON_DAYS < test_start


def test_always_up_model_does_not_beat_baseline():
    """Guessing "up" every day ties the baseline; a tie is not a pass."""
    score = me.evaluate_walk_forward(me.add_features_and_target(price_data()),
                                     lambda: FixedModel(0.9), min_train=300, test_size=60)
    assert score["model_accuracy"] == pytest.approx(score["baseline_accuracy"])
    assert score["beats_baseline"] is False


def test_random_forest_on_noise_does_not_beat_baseline():
    score = me.evaluate_walk_forward(me.add_features_and_target(price_data(n_rows=1250, seed=3)))
    assert score["folds_tested"] >= me.MIN_FOLDS
    assert score["beats_baseline"] is False


def fake_predictions(model_right, up_share=0.5, days=60):
    """Predictions where the model is right on a share of days in each fold."""
    pieces, start = [], pandas.Timestamp("2024-01-01")
    for fold, right in enumerate(model_right, 1):
        index = pandas.bdate_range(start, periods=days)
        start = index[-1] + pandas.offsets.BDay()
        target = (numpy.arange(days) < up_share * days).astype(int)
        correct = numpy.arange(days) < right * days
        predicted = numpy.where(correct, target, 1 - target)
        pieces.append(pandas.DataFrame({"Fold": fold, "Target": target,
                                        "Up_Probability": predicted * 0.8 + 0.1}, index=index))
    return pandas.concat(pieces)


def test_beats_baseline_needs_overall_edge_and_half_the_folds():
    assert me.score_predictions(fake_predictions([0.6] * 6))["beats_baseline"] is True
    # One lucky period carries the average, but it loses most periods.
    lucky = me.score_predictions(fake_predictions([0.95, 0.45, 0.45, 0.45, 0.45, 0.45]))
    assert lucky["model_accuracy"] > lucky["baseline_accuracy"]
    assert lucky["beats_baseline"] is False
    # A small edge is within what luck gives a model with no real pattern.
    assert me.score_predictions(fake_predictions([0.51] * 6))["beats_baseline"] is False
    # Too few test periods is not enough evidence.
    assert me.score_predictions(fake_predictions([0.7] * 3))["beats_baseline"] is False


def test_analyze_stock_reports_walk_forward_check(monkeypatch):
    monkeypatch.setattr(trading_agent, "get_stock_indicators", lambda symbol, period: price_data(n_rows=1250))
    report = trading_agent.analyze_stock("AAPL")
    assert 0 <= report["ml_up_probability"] <= 100
    assert report["ml_folds_tested"] >= me.MIN_FOLDS
    assert 0 <= report["ml_walk_forward_accuracy"] <= 100
    assert 0 <= report["ml_baseline_accuracy"] <= 100
    assert isinstance(report["ml_beats_baseline"], bool)


def market_and_stock(n_rows=900):
    return me.add_features_and_target(price_data(n_rows, seed=1), price_data(n_rows, seed=2)), price_data(n_rows, seed=2)


def test_beats_market_target_compares_five_day_returns():
    data, market = market_and_stock()
    market = market.reindex(data.index)
    i = 100
    stock_return = data["Close"].iloc[i + me.HORIZON_DAYS] / data["Close"].iloc[i] - 1
    market_return = market["Close"].iloc[i + me.HORIZON_DAYS] / market["Close"].iloc[i] - 1
    assert data[me.BEATS_MARKET_TARGET].iloc[i] == int(stock_return > market_return)
    assert data[me.BEATS_MARKET_TARGET].iloc[-me.HORIZON_DAYS:].isna().all()
    # Market inputs only use the past: changing future market prices leaves them alone.
    changed = market.copy()
    changed.loc[changed.index[i + 1]:, "Close"] *= 2
    again = me.add_features_and_target(price_data(900, seed=1), changed)
    for column in me.MARKET_FEATURES:
        assert again[column].iloc[i] == pytest.approx(data[column].iloc[i], nan_ok=True)


def test_pooled_walk_forward_cuts_every_stock_at_the_same_dates():
    """Pooled training never uses a test-window price of any stock."""
    _, market = market_and_stock()
    prepared = {s: me.add_features_and_target(price_data(900, seed=k), market) for k, s in enumerate("ABC")}
    rows = me.pooled_rows(prepared, me.MARKET_FEATURES, me.BEATS_MARKET_TARGET)
    FixedModel.trained_on = []
    predictions = me.walk_forward_predictions(rows, lambda: FixedModel(0.6), me.MARKET_FEATURES,
                                              me.BEATS_MARKET_TARGET, min_train=300, test_size=60)
    dates = rows.index.unique().sort_values()
    for fold, trained in zip(sorted(predictions["Fold"].unique()), FixedModel.trained_on):
        first_test = predictions[predictions["Fold"] == fold].index.min()
        gap = dates.get_loc(first_test) - dates.get_loc(trained.max())
        assert gap > me.HORIZON_DAYS
    assert set(predictions["Symbol"]) == set("ABC")
    # Every stock is tested on the same dates.
    tested = predictions.groupby("Symbol").apply(lambda r: tuple(r.index))
    assert len(set(tested)) == 1


@pytest.mark.parametrize("name", list(me.SETUPS))
def test_every_setup_runs_and_scores_each_stock(name):
    _, market = market_and_stock(1000)
    prepared = {s: me.add_features_and_target(price_data(1000, seed=k), market) for k, s in enumerate("AB")}
    scores = me.evaluate_setup(me.SETUPS[name], prepared, min_train=400, test_size=120)
    assert set(scores) == {"A", "B"}
    for score in scores.values():
        assert score["folds_tested"] >= me.MIN_FOLDS
        assert 0 <= score["brier"] <= 1 and 0 <= score["baseline_brier"] <= 1
    models = me.fit_final_models(me.SETUPS[name], prepared)
    latest = me.latest_features(prepared["A"], me.SETUPS[name].features)
    assert 0 <= me.yes_probability(models["A"], latest) <= 1


def test_analyze_stocks_with_pooled_setup_keeps_bad_downloads_separate(monkeypatch):
    def fake_download(symbol, period):
        if symbol == "BAD":
            raise RuntimeError("no data")
        return price_data(n_rows=1250, seed=len(symbol))
    monkeypatch.setattr(trading_agent, "get_stock_indicators", fake_download)
    reports = trading_agent.analyze_stocks(["AAPL", "BAD"], me.SETUPS["beat_spy_pooled_logistic"])
    assert isinstance(reports["BAD"], RuntimeError)
    assert reports["AAPL"]["ml_setup"] == "beat_spy_pooled_logistic"
    assert "S&P 500" in reports["AAPL"]["ml_question"]
    assert reports["AAPL"]["ml_folds_tested"] >= me.MIN_FOLDS


def test_longer_horizon_target_and_gap():
    data = me.add_features_and_target(price_data(), price_data(seed=2), horizon=20)
    assert data["Target"].iloc[-20:].isna().all()
    assert data["Target"].iloc[100] == int(data["Close"].iloc[120] > data["Close"].iloc[100])
    splits = list(me.walk_forward_splits(1000, min_train=500, test_size=60, gap=20))
    assert all(start - end == 20 for end, start, _ in splits)
