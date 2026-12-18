import numpy
import pandas

import earnings_experiment as ex
from earnings_features import EARNINGS_COLUMNS, STALE_AFTER_DAYS, add_earnings_features, clean_earnings_table


def prices(n_rows=300, seed=0, start="2020-01-01"):
    rng = numpy.random.default_rng(seed)
    close = 100 * numpy.exp(numpy.cumsum(rng.normal(0.0003, 0.015, n_rows)))
    return pandas.DataFrame({"Close": close}, index=pandas.bdate_range(start, periods=n_rows))


def reports(dates, reported, estimate):
    return pandas.DataFrame({"Announced": pandas.to_datetime(dates), "EPS_Estimate": estimate,
                             "EPS_Reported": reported, "Surprise_Pct": numpy.nan}).pipe(
        lambda t: t.assign(Surprise_Pct=(t.EPS_Reported - t.EPS_Estimate) / t.EPS_Estimate.abs() * 100))


def test_clean_table_drops_future_rows_fills_surprise_and_sorts():
    index = pandas.DatetimeIndex(["2025-01-30 16:00", "2024-10-30 16:00", "2025-04-30 16:00"]).tz_localize("America/New_York")
    raw = pandas.DataFrame({"EPS Estimate": [2.0, 1.0, 3.0], "Reported EPS": [2.2, 1.1, numpy.nan],
                            "Surprise(%)": [numpy.nan, 10.0, numpy.nan]}, index=index)
    table = clean_earnings_table(raw)
    assert list(table["Announced"]) == list(pandas.to_datetime(["2024-10-30", "2025-01-30"]))
    assert table["Surprise_Pct"].round(6).tolist() == [10.0, 10.0]
    assert len(clean_earnings_table(None)) == 0


def test_report_is_first_used_the_trading_day_after_it_is_announced():
    data = prices()
    announced = data.index[100]
    table = reports([announced], [1.2], [1.0])
    out = add_earnings_features(data, table)
    assert out["Surprise_Pct"].iloc[:101].isna().all()          # not on the announcement day itself
    assert numpy.isclose(out["Surprise_Pct"].iloc[101], 20.0)
    assert out["Days_Since_Earnings"].iloc[101] == 0
    expected = data["Close"].iloc[101] / data["Close"].iloc[99] - 1
    assert numpy.isclose(out["Earnings_Reaction"].iloc[101], expected)


def test_weekend_announcement_is_used_on_monday():
    data = prices()
    saturday = pandas.Timestamp("2020-03-07")
    out = add_earnings_features(data, reports([saturday], [1.0], [1.0]))
    first = out["Surprise_Pct"].first_valid_index()
    assert first == pandas.Timestamp("2020-03-09")


def test_no_lookahead_features_ignore_later_reports_and_prices():
    """Every row's features must equal what you get from data known on that day."""
    data = prices(400, seed=3)
    dates = [data.index[i] for i in (60, 123, 185, 250, 312, 375)]
    table = reports(dates, [1.0, 1.1, 0.9, 1.3, 1.4, 1.2], [1.0, 1.0, 1.0, 1.2, 1.3, 1.5])
    full = add_earnings_features(data, table)
    for cut in (61, 124, 200, 251, 313, 399):
        known_reports = table[table["Announced"] < data.index[cut]]
        partial = add_earnings_features(data.iloc[:cut + 1], known_reports)
        pandas.testing.assert_frame_equal(full.iloc[:cut + 1][EARNINGS_COLUMNS], partial[EARNINGS_COLUMNS])


def test_old_report_goes_stale():
    data = prices(400)
    out = add_earnings_features(data, reports([data.index[10]], [1.0], [1.0]))
    assert out["Surprise_Pct"].iloc[11 + STALE_AFTER_DAYS] == 0.0
    assert numpy.isnan(out["Surprise_Pct"].iloc[12 + STALE_AFTER_DAYS])


def make_panel_input(n_stocks=12, n_rows=900, signal=0.0, seed=0):
    """Fake stocks with quarterly reports. With signal > 0, a positive surprise
    is followed by a rise over the next ~40 days (a planted earnings drift)."""
    rng = numpy.random.default_rng(seed)
    index = pandas.bdate_range("2015-01-01", periods=n_rows)
    prepared = {}
    for stock in range(n_stocks):
        report_rows = numpy.arange(30, n_rows, 63) + rng.integers(0, 5)
        surprises = rng.normal(0, 10, len(report_rows))
        returns = rng.normal(0.0003, 0.015, n_rows)
        for row, surprise in zip(report_rows, surprises):
            returns[row + 1:row + 41] += signal * surprise / 40
        close = 100 * numpy.exp(numpy.cumsum(returns))
        frame = pandas.DataFrame({"Close": close}, index=index)
        frame["Fast_Average"] = frame["Close"].rolling(20).mean()
        frame["Slow_Average"] = frame["Close"].rolling(50).mean()
        frame["Relative_Strength_Index"] = 50 + rng.normal(0, 10, n_rows)
        table = pandas.DataFrame({"Announced": index[report_rows], "EPS_Estimate": 1.0,
                                  "EPS_Reported": 1 + surprises / 100, "Surprise_Pct": surprises})
        prepared[f"S{stock}"] = add_earnings_features(ex.add_price_features(frame), table)
    return prepared


def test_panel_targets_and_fold_gap():
    horizon = 20
    panel = ex.build_panel(make_panel_input(n_stocks=3, n_rows=700), horizon)
    first = panel[panel["Symbol"] == "S0"]
    assert ((first["Forward_Return"] > 0).astype(int) == first["Target_Up"]).all()
    dates = numpy.sort(panel["Date"].unique())
    folds = list(ex.date_folds(panel, horizon, min_train=300, test_size=63))
    assert len(folds) >= 4
    for _, train, test in folds:
        last_train = numpy.searchsorted(dates, panel.loc[train, "Date"].max())
        first_test = numpy.searchsorted(dates, panel.loc[test, "Date"].min())
        # The last training row's answer uses the close `horizon` days later, before the test window.
        assert last_train + horizon < first_test
        assert not (train & test).any()


def test_ranking_score_passes_with_perfect_foresight_and_not_when_reversed():
    panel = ex.build_panel(make_panel_input(n_rows=700), 20)
    scored = ex.rule_scores(panel, "Forward_Return", 20, min_train=300)
    assert ex.score_ranking(scored, 20)["passes"]
    scored["Score"] = -scored["Score"]
    assert not ex.score_ranking(scored, 20)["passes"]


def test_experiment_finds_planted_earnings_drift_but_not_noise():
    horizon = 20
    planted = ex.build_panel(make_panel_input(n_stocks=20, n_rows=1200, signal=0.008, seed=1), horizon)
    noise = ex.build_panel(make_panel_input(n_stocks=20, n_rows=1200, signal=0.0, seed=1), horizon)
    options = dict(min_train=300)

    rule = ex.score_ranking(ex.rule_scores(planted, "Surprise_Pct", horizon, **options), horizon)
    model = ex.score_ranking(ex.walk_forward_scores(planted, ex.EARNINGS_COLUMNS, "Target_Beat", horizon, **options), horizon)
    assert rule["passes"] and model["passes"]

    noise_model = ex.score_ranking(ex.walk_forward_scores(noise, ex.EARNINGS_COLUMNS, "Target_Beat", horizon, **options), horizon)
    assert not noise_model["passes"]
    up_down = ex.score_up_down(ex.walk_forward_scores(noise, ex.EARNINGS_COLUMNS, "Target_Up", horizon, **options))
    assert not up_down["beats_baseline"]
