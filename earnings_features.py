"""Earnings and fundamentals inputs for the model, with no lookahead.

Plain Python with no network calls, so it can be tested.

Source: Yahoo's earnings calendar (yfinance get_earnings_dates), which has
the analysts' EPS estimate, the reported EPS and the surprise for each
quarterly report, going back many years.

No-lookahead rule: a report announced on calendar date D is only used from
the first trading day AFTER D. Reports come out before the open or after the
close, and Yahoo's time of day is not always reliable, so waiting one day is
the safe choice. Every feature on a row uses only reports available on that
row's date and prices up to that row's close.
"""

import numpy
import pandas

EARNINGS_COLUMNS = [
    "Surprise_Pct",           # last report: (reported - estimate) / |estimate|, in %
    "Surprise_Average_4",     # average surprise of the last 4 reports
    "EPS_Growth_YoY",         # last reported EPS vs the same quarter a year earlier
    "Earnings_Yield",         # last 4 quarters of EPS / today's price (inverse P/E)
    "Earnings_Reaction",      # price move from the day before the report to the first day it is used
    "Days_Since_Earnings",    # trading days since the report became usable
    "Return_Since_Earnings",  # price move since that day (post-earnings drift so far)
]
STALE_AFTER_DAYS = 130  # about 6 months: a report older than this means data is missing


def clean_earnings_table(raw):
    """yfinance get_earnings_dates() output -> one row per past report.

    Returns columns Announced (date, no time zone), EPS_Estimate,
    EPS_Reported, Surprise_Pct, oldest first. Future rows (no reported EPS)
    are dropped.
    """
    columns = ["Announced", "EPS_Estimate", "EPS_Reported", "Surprise_Pct"]
    if raw is None or len(raw) == 0:
        return pandas.DataFrame(columns=columns)
    table = raw.copy()
    announced = pandas.DatetimeIndex(table.index)
    if announced.tz is not None:
        announced = announced.tz_convert("America/New_York").tz_localize(None)
    table = pandas.DataFrame({
        "Announced": announced.normalize(),
        "EPS_Estimate": pandas.to_numeric(table.get("EPS Estimate"), errors="coerce").to_numpy(),
        "EPS_Reported": pandas.to_numeric(table.get("Reported EPS"), errors="coerce").to_numpy(),
        "Surprise_Pct": pandas.to_numeric(table.get("Surprise(%)"), errors="coerce").to_numpy(),
    })
    table = table.dropna(subset=["EPS_Reported"])
    missing = table["Surprise_Pct"].isna() & table["EPS_Estimate"].abs().gt(0)
    table.loc[missing, "Surprise_Pct"] = (
        (table["EPS_Reported"] - table["EPS_Estimate"]) / table["EPS_Estimate"].abs() * 100)[missing]
    table = table.sort_values("Announced").drop_duplicates("Announced", keep="last")
    return table[columns].reset_index(drop=True)


def add_earnings_features(stock_data, earnings):
    """Add EARNINGS_COLUMNS to daily stock_data (needs a Close column).

    earnings comes from clean_earnings_table(). Rows before the first usable
    report, or more than STALE_AFTER_DAYS after the last one, get NaN.
    """
    stock_data = stock_data.copy()
    for column in EARNINGS_COLUMNS:
        stock_data[column] = numpy.nan
    if len(earnings) == 0 or len(stock_data) == 0:
        return stock_data

    dates = pandas.DatetimeIndex(stock_data.index).normalize()
    close = stock_data["Close"].to_numpy(dtype=float)
    reports = earnings.sort_values("Announced").reset_index(drop=True).copy()

    # Per-report numbers, each using only that report and earlier ones.
    reports["Surprise_Pct"] = reports["Surprise_Pct"].clip(-100, 100)
    reports["Surprise_Average_4"] = reports["Surprise_Pct"].rolling(4, min_periods=2).mean()
    year_ago = reports["EPS_Reported"].shift(4)
    growth = (reports["EPS_Reported"] - year_ago) / year_ago.abs()
    reports["EPS_Growth_YoY"] = growth.where(year_ago.abs() >= 0.05).clip(-2, 2)
    reports["EPS_TTM"] = reports["EPS_Reported"].rolling(4).sum()

    # First trading day strictly after the announcement date: the first day it is used.
    first_use = dates.searchsorted(reports["Announced"].to_numpy(), side="right")
    # Last trading day strictly before the announcement date: the price before the news.
    before = dates.searchsorted(reports["Announced"].to_numpy(), side="left") - 1
    keep = (first_use < len(dates)) & (before >= 0)
    reports, first_use, before = reports[keep].reset_index(drop=True), first_use[keep], before[keep]
    if len(reports) == 0:
        return stock_data
    reports["Earnings_Reaction"] = close[first_use] / close[before] - 1
    reports["First_Use_Row"] = first_use
    # Two reports that become usable on the same day: keep the later one.
    reports = reports.drop_duplicates("First_Use_Row", keep="last")

    # For each row, the latest report whose first-use day is on or before it.
    row = numpy.arange(len(dates))
    latest = numpy.searchsorted(reports["First_Use_Row"].to_numpy(), row, side="right") - 1
    has_report = latest >= 0
    picked = reports.iloc[numpy.where(has_report, latest, 0)].reset_index(drop=True)
    days_since = row - picked["First_Use_Row"].to_numpy()
    usable = has_report & (days_since <= STALE_AFTER_DAYS)

    values = {
        "Surprise_Pct": picked["Surprise_Pct"].to_numpy(),
        "Surprise_Average_4": picked["Surprise_Average_4"].to_numpy(),
        "EPS_Growth_YoY": picked["EPS_Growth_YoY"].to_numpy(),
        "Earnings_Yield": picked["EPS_TTM"].to_numpy() / close,
        "Earnings_Reaction": picked["Earnings_Reaction"].to_numpy(),
        "Days_Since_Earnings": days_since.astype(float),
        "Return_Since_Earnings": close / close[picked["First_Use_Row"].to_numpy()] - 1,
    }
    for column, value in values.items():
        stock_data[column] = numpy.where(usable, value, numpy.nan)
    return stock_data
