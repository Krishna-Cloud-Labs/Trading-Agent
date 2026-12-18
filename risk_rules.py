"""Deterministic trading and risk rules for the paper-trading bot.

Everything here is plain Python with no network calls, so it can be tested.
Gemini's answer is treated as advice: it can veto a BUY or ask for a
protective SELL, but it can never make the bot buy when these rules say no.
"""

import math
import re

BUY_MIN_PROBABILITY = 55.0   # ML 5-day up probability (%) needed to buy
SELL_MAX_PROBABILITY = 45.0  # at or below this the rules say sell
RSI_OVERBOUGHT = 70.0        # no new buys at or above this RSI

DEFAULT_TAKE_PROFIT_PCT = 10.0
DEFAULT_STOP_LOSS_PCT = 5.0
# Same bounds as the Streamlit settings page.
TAKE_PROFIT_RANGE = (1.0, 100.0)
STOP_LOSS_RANGE = (1.0, 50.0)

MAX_SYMBOL_FRACTION = 0.05     # max share of equity in one new symbol
MAX_CASH_FRACTION = 0.05       # max share of cash spent on one buy
MAX_PORTFOLIO_FRACTION = 0.20  # max total invested + pending buys
MAX_DAILY_LOSS_PCT = 3.0       # no new buys once equity is down this much today

SYMBOL_PATTERN = re.compile(r"[A-Z][A-Z0-9.-]{0,9}")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def ml_model_trusted(market_report):
    """True only if the walk-forward check says the model beats "stock goes up".

    Fails safe: a missing or unreadable result counts as not trusted.
    """
    return market_report.get("ml_beats_baseline") is True


def _indicator_signal(market_report):
    probability = market_report.get("ml_up_probability")
    rsi = market_report.get("relative_strength_index")
    if not _is_number(probability):
        return "HOLD"
    if probability <= SELL_MAX_PROBABILITY:
        return "SELL"
    if probability >= BUY_MIN_PROBABILITY and _is_number(rsi) and rsi < RSI_OVERBOUGHT:
        return "BUY"
    return "HOLD"


def rule_signal(market_report):
    """Return BUY, SELL or HOLD from the indicators alone.

    A BUY also needs a model that beats the "stock goes up" baseline out of
    sample. Sells stay allowed, since they only reduce risk.
    """
    signal = _indicator_signal(market_report)
    if signal == "BUY" and not ml_model_trusted(market_report):
        return "HOLD"
    return signal


def final_action(llm_action, llm_risk_level, market_report):
    """Combine the rules with Gemini's advice.

    Returns (action, note). note explains any override, or is None.
    """
    llm_action = (llm_action or "").upper()
    llm_risk_level = (llm_risk_level or "").upper()
    rule = rule_signal(market_report)
    if rule == "HOLD" and llm_action != "SELL" and _indicator_signal(market_report) == "BUY":
        return "HOLD", "BLOCKED: ML model does not beat the 'stock goes up' baseline"

    if rule == "SELL":
        return "SELL", None if llm_action == "SELL" else "Rules require SELL (ML probability at or below threshold)"
    if rule == "BUY":
        if llm_action != "BUY":
            return "HOLD", f"Gemini did not confirm BUY (said {llm_action or 'nothing'})"
        if llm_risk_level == "HIGH":
            return "HOLD", "BLOCKED: Risk Manager stopped HIGH risk trade"
        return "BUY", None
    # Rules say HOLD: Gemini may only de-risk, never open a position.
    if llm_action == "SELL":
        return "SELL", "Protective SELL requested by Gemini"
    if llm_action == "BUY":
        return "HOLD", "BLOCKED: Gemini BUY does not meet the rules"
    return "HOLD", None


def calculate_shares_to_buy(price, cash, equity, held_value, pending_buy_value=0.0,
                            has_unpriced_pending_buy=False):
    """Whole shares to buy within the per-symbol, cash and portfolio caps."""
    if has_unpriced_pending_buy:
        return 0
    if not all(_is_number(v) for v in (price, cash, equity, held_value, pending_buy_value)):
        return 0
    if price <= 0 or cash <= 0 or equity <= 0:
        return 0
    portfolio_room = equity * MAX_PORTFOLIO_FRACTION - held_value - pending_buy_value
    max_spend = min(cash * MAX_CASH_FRACTION, portfolio_room, equity * MAX_SYMBOL_FRACTION)
    if max_spend <= 0:
        return 0
    return int(max_spend // price)


def daily_loss_exceeded(equity, last_equity, max_loss_pct=MAX_DAILY_LOSS_PCT):
    """True if today's equity drop is at or beyond the limit (or data is bad).

    Fails safe: unreadable account numbers count as exceeded, so no buys.
    """
    if not (_is_number(equity) and _is_number(last_equity)) or last_equity <= 0:
        return True
    return (last_equity - equity) / last_equity * 100 >= max_loss_pct


def bracket_prices(price, take_profit_pct, stop_loss_pct):
    """Return (take_profit_price, stop_loss_price), rounded to cents."""
    take_profit_pct, stop_loss_pct = validate_stock_setting(take_profit_pct, stop_loss_pct)
    if not _is_number(price) or price <= 0:
        raise ValueError(f"Invalid price: {price!r}")
    take_profit = round(price * (1 + take_profit_pct / 100), 2)
    stop_loss = round(price * (1 - stop_loss_pct / 100), 2)
    if not (take_profit > price > stop_loss > 0):
        raise ValueError(f"Bracket prices invalid for price {price}: TP {take_profit}, SL {stop_loss}")
    return take_profit, stop_loss


def validate_stock_setting(take_profit_pct, stop_loss_pct):
    """Return floats if both percentages are in range, else raise ValueError."""
    try:
        tp = float(take_profit_pct)
        sl = float(stop_loss_pct)
    except (TypeError, ValueError):
        raise ValueError(f"TP/SL must be numbers, got {take_profit_pct!r}, {stop_loss_pct!r}")
    if not (math.isfinite(tp) and TAKE_PROFIT_RANGE[0] <= tp <= TAKE_PROFIT_RANGE[1]):
        raise ValueError(f"Take-profit {tp}% outside {TAKE_PROFIT_RANGE}")
    if not (math.isfinite(sl) and STOP_LOSS_RANGE[0] <= sl <= STOP_LOSS_RANGE[1]):
        raise ValueError(f"Stop-loss {sl}% outside {STOP_LOSS_RANGE}")
    return tp, sl


def is_valid_symbol(symbol):
    return isinstance(symbol, str) and bool(SYMBOL_PATTERN.fullmatch(symbol))


def parse_stock_settings(rows):
    """Turn Supabase rows into {SYMBOL: (tp, sl)}.

    Returns (settings, problems). Rows with a bad symbol or out-of-range
    values are left out, so the bot does not trade them.
    """
    settings, problems = {}, []
    for row in rows or []:
        symbol = str(row.get("symbol") or "").upper().strip()
        if not is_valid_symbol(symbol):
            problems.append(f"invalid symbol {row.get('symbol')!r}")
            continue
        try:
            settings[symbol] = validate_stock_setting(row.get("take_profit_pct"), row.get("stop_loss_pct"))
        except ValueError as exc:
            problems.append(f"{symbol}: {exc}")
    return settings, problems
