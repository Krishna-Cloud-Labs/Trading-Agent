"""Run run_agent_for_stock against fake Alpaca/Gemini clients (no network)."""

import json
from types import SimpleNamespace

import pytest

import paper_trader
from alpaca.trading.enums import OrderSide


class FakeTradingClient:
    def __init__(self, cash=100_000.0, equity=100_000.0, positions=None, open_orders=None):
        self.account = SimpleNamespace(cash=str(cash), equity=str(equity), last_equity=str(equity))
        self.positions = positions or []
        self.open_orders = open_orders or []
        self.submitted = []
        self.closed = []
        self.cancelled = []

    def get_account(self):
        return self.account

    def get_all_positions(self):
        return self.positions

    stuck_orders = False      # cancels never take effect
    close_error = None        # exception raised by close_position

    def get_orders(self, filter=None):
        if self.stuck_orders:
            return self.open_orders
        return [o for o in self.open_orders if o.id not in self.cancelled]

    def submit_order(self, order_data):
        self.submitted.append(order_data)

    def close_position(self, symbol):
        if self.close_error:
            raise self.close_error
        self.closed.append(symbol)

    def cancel_order_by_id(self, order_id):
        self.cancelled.append(order_id)


def gemini_says(action, risk="LOW"):
    text = json.dumps({"action": action, "risk_level": risk, "reason": "test"})
    return lambda *args, **kwargs: SimpleNamespace(text=text)


@pytest.fixture
def setup(monkeypatch, tmp_path):
    def _setup(probability, rsi, gemini_action, risk="LOW", client=None, beats_baseline=True):
        client = client or FakeTradingClient()
        report = {
            "symbol": "AAPL", "latest_close": 100.0, "fast_average": 99.0,
            "slow_average": 95.0, "relative_strength_index": rsi, "ml_up_probability": probability,
            "ml_walk_forward_accuracy": 60.0, "ml_baseline_accuracy": 55.0,
            "ml_folds_won": 6, "ml_folds_tested": 10, "ml_beats_baseline": beats_baseline,
        }
        monkeypatch.setattr(paper_trader, "trading_client", client)
        monkeypatch.setattr(paper_trader, "analyze_stock", lambda symbol: report)
        monkeypatch.setattr(paper_trader, "get_recent_headlines", lambda symbol: ["headline"])
        monkeypatch.setattr(paper_trader, "generate_with_retry", gemini_says(gemini_action, risk))
        monkeypatch.setattr(paper_trader, "send_telegram_alert", lambda message: True)
        monkeypatch.chdir(tmp_path)  # trade_log.csv goes to a temp folder
        return client
    return _setup


def test_gemini_buy_below_threshold_places_no_order(setup):
    client = setup(probability=40.0, rsi=50.0, gemini_action="BUY")
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted == []


def test_gemini_buy_when_rsi_overbought_places_no_order(setup):
    client = setup(probability=70.0, rsi=80.0, gemini_action="BUY")
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted == []


def test_valid_buy_submits_bracket_with_caps(setup):
    client = setup(probability=70.0, rsi=50.0, gemini_action="BUY")
    paper_trader.run_agent_for_stock("AAPL", {"AAPL": (10.0, 5.0)})
    assert len(client.submitted) == 1
    order = client.submitted[0]
    assert order.qty == 50  # 5% of 100k at $100
    assert order.take_profit.limit_price == 110.0
    assert order.stop_loss.stop_price == 95.0


def test_buy_blocked_when_model_does_not_beat_baseline(setup):
    client = setup(probability=70.0, rsi=50.0, gemini_action="BUY", beats_baseline=False)
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted == []
    with open("trade_log.csv") as log:
        text = log.read()
    assert "ML_Beats_Baseline" in text and "does not beat" in text


def test_high_risk_buy_blocked(setup):
    client = setup(probability=70.0, rsi=50.0, gemini_action="BUY", risk="HIGH")
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted == []


def test_pending_buy_skips_symbol(setup):
    pending = SimpleNamespace(id="o1", side=OrderSide.BUY, qty="1", limit_price=None)
    client = setup(probability=70.0, rsi=50.0, gemini_action="BUY",
                   client=FakeTradingClient(open_orders=[pending]))
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted == []


def test_trade_log_records_final_action(setup, tmp_path):
    setup(probability=40.0, rsi=50.0, gemini_action="BUY")
    paper_trader.run_agent_for_stock("AAPL", {})
    log = (tmp_path / "trade_log.csv").read_text()
    assert ",SELL," in log and "Gemini said BUY" in log


# --- market clock ------------------------------------------------------------

class ClockClient:
    def __init__(self, is_open=None, error=None):
        self.is_open, self.error = is_open, error

    def get_clock(self):
        if self.error:
            raise self.error
        return SimpleNamespace(is_open=self.is_open, next_open="2026-12-17T09:30:00-05:00")


def test_market_open():
    assert paper_trader.check_market_open(ClockClient(is_open=True))[0] is True


def test_market_closed_skips():
    is_open, message = paper_trader.check_market_open(ClockClient(is_open=False))
    assert is_open is False and "closed" in message


def test_clock_error_fails_safe():
    is_open, message = paper_trader.check_market_open(ClockClient(error=ConnectionError("down")))
    assert is_open is False and "ConnectionError" in message


# --- safe SELL -----------------------------------------------------------------

def exit_orders():
    return [
        SimpleNamespace(id="tp1", side=OrderSide.SELL, qty="10", limit_price="110"),
        SimpleNamespace(id="sl1", side=OrderSide.SELL, qty="10", limit_price=None),
    ]


def holding(client):
    client.positions = [SimpleNamespace(symbol="AAPL", qty="10", market_value="1000")]
    return client


def test_sell_cancels_then_closes(monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    monkeypatch.setattr(paper_trader, "trading_client", client)
    sold, status = paper_trader.sell_position("AAPL", client.open_orders, 10.0, sleep=lambda s: None)
    assert sold and client.cancelled == ["tp1", "sl1"] and client.closed == ["AAPL"]


def test_sell_does_not_close_while_orders_still_open(monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    client.stuck_orders = True
    monkeypatch.setattr(paper_trader, "trading_client", client)
    sold, status = paper_trader.sell_position("AAPL", client.open_orders, 10.0, sleep=lambda s: None)
    assert not sold and client.closed == [] and "still open" in status


def test_sell_close_failure_reports_unprotected(monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    client.close_error = RuntimeError("insufficient qty")
    monkeypatch.setattr(paper_trader, "trading_client", client)
    sold, status = paper_trader.sell_position("AAPL", client.open_orders, 10.0, sleep=lambda s: None)
    assert not sold and "UNPROTECTED" in status


def test_cancel_error_is_tolerated_when_order_gone(monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    real_cancel = client.cancel_order_by_id

    def flaky_cancel(order_id):
        real_cancel(order_id)
        if order_id == "tp1":
            raise RuntimeError("order already filled")

    client.cancel_order_by_id = flaky_cancel
    monkeypatch.setattr(paper_trader, "trading_client", client)
    sold, _ = paper_trader.sell_position("AAPL", client.open_orders, 10.0, sleep=lambda s: None)
    assert sold and client.closed == ["AAPL"]


def test_failed_sell_sends_action_needed_alert(setup, monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    client.stuck_orders = True
    setup(probability=30.0, rsi=50.0, gemini_action="SELL", client=client)
    alerts = []
    monkeypatch.setattr(paper_trader, "send_telegram_alert", alerts.append)
    monkeypatch.setattr(paper_trader.time, "sleep", lambda s: None)
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.closed == [] and any("ACTION NEEDED" in a for a in alerts)


def test_daily_loss_limit_blocks_buy_but_not_sell(setup):
    client = FakeTradingClient(equity=96_000)
    client.account.last_equity = "100000"  # down 4% today
    setup(probability=70.0, rsi=50.0, gemini_action="BUY", client=client)
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted == []

    client = holding(FakeTradingClient(equity=96_000))
    client.account.last_equity = "100000"
    setup(probability=30.0, rsi=50.0, gemini_action="SELL", client=client)
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.closed == ["AAPL"]


# --- free-tier fallback: all Gemini models busy -> rules-only ----------------

from google.genai import errors as genai_errors  # noqa: E402


def gemini_fails(code):
    def _raise(*args, **kwargs):
        raise genai_errors.APIError(code, {"error": {"code": code, "message": "busy"}})
    return _raise


def test_gemini_busy_still_sells_by_rules(setup, monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    setup(probability=30.0, rsi=50.0, gemini_action="HOLD", client=client)
    monkeypatch.setattr(paper_trader, "generate_with_retry", gemini_fails(429))
    monkeypatch.setattr(paper_trader.time, "sleep", lambda s: None)
    assert paper_trader.run_agent_for_stock("AAPL", {}) == "rules_only"
    assert client.closed == ["AAPL"]


def test_gemini_busy_never_buys(setup, monkeypatch, tmp_path):
    client = setup(probability=80.0, rsi=40.0, gemini_action="BUY")
    monkeypatch.setattr(paper_trader, "generate_with_retry", gemini_fails(503))
    assert paper_trader.run_agent_for_stock("AAPL", {}) == "rules_only"
    assert client.submitted == []
    assert "Gemini unavailable" in (tmp_path / "trade_log.csv").read_text()


def test_gemini_auth_error_is_not_hidden(setup, monkeypatch):
    client = setup(probability=30.0, rsi=50.0, gemini_action="HOLD")
    monkeypatch.setattr(paper_trader, "generate_with_retry", gemini_fails(400))
    with pytest.raises(genai_errors.APIError):
        paper_trader.run_agent_for_stock("AAPL", {})
    assert client.closed == [] and client.submitted == []


def test_gemini_ok_returns_ok(setup):
    setup(probability=50.0, rsi=50.0, gemini_action="HOLD")
    assert paper_trader.run_agent_for_stock("AAPL", {}) == "ok"


def test_backup_list_has_several_free_models():
    from trading_agent import GEMINI_MODELS
    assert len(GEMINI_MODELS) >= 3 and len(set(GEMINI_MODELS)) == len(GEMINI_MODELS)


def test_retry_moves_to_next_free_model(monkeypatch):
    import trading_agent
    monkeypatch.setattr(trading_agent.time, "sleep", lambda s: None)
    calls = []

    class Models:
        def generate_content(self, model, contents, config=None):
            calls.append(model)
            if model == "busy-model":
                raise genai_errors.APIError(429, {"error": {"code": 429, "message": "busy"}})
            return SimpleNamespace(text="ok")

    client = SimpleNamespace(models=Models())
    result = trading_agent.generate_with_retry(client, "p", models=["busy-model", "free-model"])
    assert result.text == "ok"
    assert calls == ["busy-model"] * 3 + ["free-model"]


def test_failed_analysis_from_the_shared_download_is_raised(setup):
    client = setup(probability=70.0, rsi=50.0, gemini_action="BUY")
    with pytest.raises(RuntimeError):
        paper_trader.run_agent_for_stock("AAPL", {}, market_report=RuntimeError("download failed"))
    assert client.submitted == []
