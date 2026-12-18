import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from risk_rules import (  # noqa: E402
    bracket_prices,
    calculate_shares_to_buy,
    daily_loss_exceeded,
    final_action,
    parse_stock_settings,
    rule_signal,
    validate_stock_setting,
)


def report(probability, rsi=50.0, beats_baseline=True):
    return {"ml_up_probability": probability, "relative_strength_index": rsi,
            "ml_beats_baseline": beats_baseline}


# --- rule_signal -----------------------------------------------------------

@pytest.mark.parametrize("probability, rsi, expected", [
    (55.0, 69.9, "BUY"),     # at buy threshold
    (80.0, 70.0, "HOLD"),    # RSI overbought blocks buy
    (54.9, 50.0, "HOLD"),
    (45.0, 50.0, "SELL"),    # at sell threshold
    (10.0, 90.0, "SELL"),
    (50.0, 50.0, "HOLD"),
    (float("nan"), 50.0, "HOLD"),
    (None, 50.0, "HOLD"),
    (60.0, float("nan"), "HOLD"),
])
def test_rule_signal(probability, rsi, expected):
    assert rule_signal(report(probability, rsi)) == expected


# --- final_action: Gemini can veto buys and add sells, never force a buy ---

def test_gemini_buy_ignored_when_rules_say_hold():
    action, note = final_action("BUY", "LOW", report(50.0))
    assert action == "HOLD" and note.startswith("BLOCKED")


def test_gemini_buy_ignored_when_probability_low():
    action, _ = final_action("BUY", "LOW", report(30.0))
    assert action == "SELL"


def test_gemini_buy_blocked_when_rsi_overbought():
    action, _ = final_action("BUY", "LOW", report(70.0, rsi=75.0))
    assert action == "HOLD"


def test_buy_needs_both_rules_and_gemini():
    assert final_action("BUY", "MEDIUM", report(60.0)) == ("BUY", None)
    action, note = final_action("HOLD", "LOW", report(60.0))
    assert action == "HOLD" and "did not confirm" in note


def test_high_risk_buy_blocked():
    action, note = final_action("BUY", "HIGH", report(70.0))
    assert action == "HOLD" and note.startswith("BLOCKED")


def test_rules_force_sell_even_if_gemini_holds():
    action, note = final_action("HOLD", "LOW", report(40.0))
    assert action == "SELL" and note


def test_gemini_protective_sell_allowed():
    action, note = final_action("SELL", "HIGH", report(50.0))
    assert action == "SELL" and "Protective" in note


def test_lowercase_and_missing_llm_values():
    assert final_action("buy", "low", report(60.0)) == ("BUY", None)
    assert final_action(None, None, report(50.0)) == ("HOLD", None)


# --- position sizing ---------------------------------------------------------

def test_shares_capped_at_5_percent():
    # equity 100k, cash 100k -> max spend 5k -> 50 shares at $100
    assert calculate_shares_to_buy(100.0, 100_000, 100_000, 0.0) == 50


def test_cash_cap_applies_when_cash_is_low():
    # 5% of 20k cash = 1k -> 10 shares
    assert calculate_shares_to_buy(100.0, 20_000, 100_000, 0.0) == 10


def test_portfolio_cap_20_percent():
    # 20k room - 18k held - 1k pending = 1k -> 10 shares
    assert calculate_shares_to_buy(100.0, 100_000, 100_000, 18_000, 1_000) == 10
    assert calculate_shares_to_buy(100.0, 100_000, 100_000, 20_000) == 0
    assert calculate_shares_to_buy(100.0, 100_000, 100_000, 25_000) == 0


def test_unpriced_pending_buy_blocks():
    assert calculate_shares_to_buy(100.0, 100_000, 100_000, 0.0, 0.0, True) == 0


@pytest.mark.parametrize("price, cash, equity", [
    (0.0, 1000, 1000), (-5.0, 1000, 1000), (float("nan"), 1000, 1000),
    (10.0, 0, 1000), (10.0, -100, 1000), (10.0, 1000, 0), (None, 1000, 1000),
])
def test_bad_inputs_buy_nothing(price, cash, equity):
    assert calculate_shares_to_buy(price, cash, equity, 0.0) == 0


def test_price_above_budget_buys_nothing():
    assert calculate_shares_to_buy(10_000.0, 100_000, 100_000, 0.0) == 0


# --- bracket prices and settings ----------------------------------------------

def test_bracket_prices():
    assert bracket_prices(100.0, 10.0, 5.0) == (110.0, 95.0)


def test_bracket_prices_rejects_bad_settings():
    with pytest.raises(ValueError):
        bracket_prices(100.0, 0.0, 5.0)
    with pytest.raises(ValueError):
        bracket_prices(100.0, 10.0, -5.0)
    with pytest.raises(ValueError):
        bracket_prices(0.0, 10.0, 5.0)


def test_bracket_rejects_penny_price_where_rounding_collapses():
    # 1% of $0.10 rounds to the same cent, so the bracket would be invalid.
    with pytest.raises(ValueError):
        bracket_prices(0.10, 1.0, 1.0)


@pytest.mark.parametrize("tp, sl", [
    (0.5, 5), (101, 5), (10, 0.5), (10, 51), ("abc", 5), (None, 5), (math.inf, 5), (10, math.nan),
])
def test_validate_stock_setting_rejects(tp, sl):
    with pytest.raises(ValueError):
        validate_stock_setting(tp, sl)


def test_validate_stock_setting_accepts_strings_from_db():
    assert validate_stock_setting("12.5", "4") == (12.5, 4.0)


def test_parse_stock_settings_skips_bad_rows():
    rows = [
        {"symbol": "aapl", "take_profit_pct": 10, "stop_loss_pct": 5},
        {"symbol": "MSFT", "take_profit_pct": 0, "stop_loss_pct": 5},
        {"symbol": "DROP TABLE", "take_profit_pct": 10, "stop_loss_pct": 5},
        {"take_profit_pct": 10, "stop_loss_pct": 5},
        {"symbol": "BRK.B", "take_profit_pct": 8, "stop_loss_pct": 3},
    ]
    settings, problems = parse_stock_settings(rows)
    assert settings == {"AAPL": (10.0, 5.0), "BRK.B": (8.0, 3.0)}
    assert len(problems) == 3


def test_parse_stock_settings_empty():
    assert parse_stock_settings(None) == ({}, [])


# --- daily loss stop -----------------------------------------------------------

@pytest.mark.parametrize("equity, last_equity, expected", [
    (100_000, 100_000, False),
    (98_000, 100_000, False),   # -2%
    (97_000, 100_000, True),    # -3% hits the limit
    (90_000, 100_000, True),
    (105_000, 100_000, False),  # up day
    (100_000, 0, True),         # bad data fails safe
    (float("nan"), 100_000, True),
])
def test_daily_loss_exceeded(equity, last_equity, expected):
    assert daily_loss_exceeded(equity, last_equity) is expected


# --- ML model must beat the "stock goes up" baseline before any BUY ---------

@pytest.mark.parametrize("beats_baseline", [False, None, "yes", 1])
def test_buy_needs_model_that_beats_baseline(beats_baseline):
    untrusted = report(70.0, beats_baseline=beats_baseline)
    assert rule_signal(untrusted) == "HOLD"
    action, note = final_action("BUY", "LOW", untrusted)
    assert action == "HOLD" and note.startswith("BLOCKED") and "baseline" in note


def test_missing_baseline_result_blocks_buy():
    action, _ = final_action("BUY", "LOW", {"ml_up_probability": 70.0, "relative_strength_index": 50.0})
    assert action == "HOLD"


def test_untrusted_model_still_allows_sells():
    assert rule_signal(report(30.0, beats_baseline=False)) == "SELL"
    # Gemini's protective sell is kept even when the buy is blocked.
    assert final_action("SELL", "HIGH", report(70.0, beats_baseline=False))[0] == "SELL"
    assert final_action("HOLD", "LOW", report(50.0, beats_baseline=False)) == ("HOLD", None)
