import os
import csv
import json
from datetime import datetime
from dotenv import load_dotenv
from google import genai
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from trading_agent import analyze_stock, get_recent_headlines, TradeDecision

# 1. Load your secret keys and connect to Alpaca (Paper Mode) and Gemini
load_dotenv()
trading_client = TradingClient(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY"),
    paper=True
)
ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 2. Check how many shares you currently own
def get_owned_shares(symbol):
    try:
        position = trading_client.get_open_position(symbol)
        return float(position.qty)
    except Exception:
        return 0.0

# 3. Check if an order for this stock is already queued or waiting to fill
def has_pending_order(symbol):
    request = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
    open_orders = trading_client.get_orders(filter=request)
    return len(open_orders) > 0

# 4. Save every run to a Comma-Separated Values log file (opens in Excel)
def log_trade_decision(market_report, decision, execution_status, filename="trade_log.csv"):
    file_exists = os.path.isfile(filename)

    with open(filename, mode="a", newline="") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow([
                "Timestamp", "Symbol", "Price", "ML_Up_Probability",
                "Action", "Risk_Level", "Execution_Status", "Reason"
            ])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            market_report["symbol"],
            market_report["latest_close"],
            market_report["ml_up_probability"],
            decision["action"],
            decision["risk_level"],
            execution_status,
            decision["reason"]
        ])

# 5. Gather live data, news, and account status
symbol = "AAPL"
account = trading_client.get_account()
available_cash = float(account.cash)
owned_shares = get_owned_shares(symbol)
pending_order = has_pending_order(symbol)

market_report = analyze_stock(symbol)
news_headlines = get_recent_headlines(symbol)

print(f"Cash Available: ${available_cash:,.2f} | Owned ({symbol}): {owned_shares} | Pending Order: {pending_order}")

# 6. Ask the Artificial Intelligence agent for a structured decision
prompt = f"""
You are a disciplined stock trading agent. Review this live market report and recent news headlines, then decide whether to BUY, SELL, or HOLD.

Market Report:
- Stock: {market_report['symbol']}
- Latest Closing Price: ${market_report['latest_close']}
- 20-Day Fast Average: ${market_report['fast_average']}
- 50-Day Slow Average: ${market_report['slow_average']}
- Relative Strength Index (0 to 100): {market_report['relative_strength_index']}
- Machine Learning 5-Day Up Probability: {market_report['ml_up_probability']}%

Recent News Headlines:
{news_headlines}

Rules:
- Recommend BUY only if the Machine Learning probability is 55% or higher, the Relative Strength Index is below 70, AND the news headlines do not show a major crisis.
- Recommend SELL if the Machine Learning probability is 45% or lower.
- Otherwise, recommend HOLD.
- Set risk_level to LOW, MEDIUM, or HIGH.
"""

response = ai_client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
    config={
        "response_mime_type": "application/json",
        "response_schema": TradeDecision,
    },
)

decision = json.loads(response.text)
action = decision["action"].upper()
risk_level = decision["risk_level"].upper()

print(f"\nAgent Decision: {action} (Risk: {risk_level})")
print(f"Reason: {decision['reason']}")

# 7. Risk Manager Guardrail & Order Execution
if pending_order:
    execution_status = "SKIPPED: Pending order already exists"
    print(f"\n{execution_status}")

elif action == "BUY" and risk_level == "HIGH":
    execution_status = "BLOCKED: Risk Manager stopped HIGH risk trade"
    print(f"\n{execution_status}")

elif action == "BUY" and owned_shares == 0:
    max_spend = available_cash * 0.05
    shares_to_buy = int(max_spend // market_report["latest_close"])

    if shares_to_buy > 0:
        order_request = MarketOrderRequest(
            symbol=symbol,
            qty=shares_to_buy,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY
        )
        order = trading_client.submit_order(order_data=order_request)
        execution_status = f"SUBMITTED BUY {shares_to_buy} shares ({order.status})"
        print(f"\nORDER SUBMITTED: BUY {shares_to_buy} shares of {symbol}")
    else:
        execution_status = "SKIPPED: Insufficient cash within 5% limit"
        print(f"\n{execution_status}")

elif action == "SELL" and owned_shares > 0:
    order_request = MarketOrderRequest(
        symbol=symbol,
        qty=owned_shares,
        side=OrderSide.SELL,
        time_in_force=TimeInForce.DAY
    )
    order = trading_client.submit_order(order_data=order_request)
    execution_status = f"SUBMITTED SELL {owned_shares} shares ({order.status})"
    print(f"\nORDER SUBMITTED: SELL {owned_shares} shares of {symbol}")

else:
    execution_status = f"NO ORDER: Action={action}, Owned={owned_shares}"
    print(f"\n{execution_status}")

# 8. Record everything to trade_log.csv
log_trade_decision(market_report, decision, execution_status)
print("Logged run to trade_log.csv")