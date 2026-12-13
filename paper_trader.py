import os
import csv
import json
import time
import requests
from datetime import datetime
from dotenv import load_dotenv
from google import genai
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest, TakeProfitRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus, OrderClass
from trading_agent import analyze_stock, get_recent_headlines, TradeDecision

# 1. Load your secret keys and connect to Alpaca (Paper Mode) and Gemini
load_dotenv()
trading_client = TradingClient(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY"),
    paper=True
)
ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 2. Helper functions
def get_owned_shares(symbol):
    try:
        position = trading_client.get_open_position(symbol)
        return float(position.qty)
    except Exception:
        return 0.0

def has_pending_order(symbol):
    request = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
    open_orders = trading_client.get_orders(filter=request)
    return len(open_orders) > 0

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

# 3. Main function that analyzes and trades a single stock
def run_agent_for_stock(symbol):
    print(f"\n--- Scanning {symbol} ---")
    account = trading_client.get_account()
    available_cash = float(account.cash)
    owned_shares = get_owned_shares(symbol)
    pending_order = has_pending_order(symbol)

    market_report = analyze_stock(symbol)
    news_headlines = get_recent_headlines(symbol)

    print(f"Cash Available: ${available_cash:,.2f} | Owned ({symbol}): {owned_shares} | Pending Order: {pending_order}")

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

    print(f"Agent Decision: {action} (Risk: {risk_level})")
    print(f"Reason: {decision['reason']}")

    # Risk Manager Guardrail & Order Execution
    if pending_order:
        execution_status = "SKIPPED: Pending order already exists"
    elif action == "BUY" and risk_level == "HIGH":
        execution_status = "BLOCKED: Risk Manager stopped HIGH risk trade"
    elif action == "BUY" and owned_shares == 0:
        max_spend = available_cash * 0.05
        current_price = market_report["latest_close"]
        shares_to_buy = int(max_spend // current_price)

        if shares_to_buy > 0:
            take_profit_price = round(current_price * 1.10, 2)
            stop_loss_price = round(current_price * 0.95, 2)

            order_request = MarketOrderRequest(
                symbol=symbol,
                qty=shares_to_buy,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfitRequest(limit_price=take_profit_price),
                stop_loss=StopLossRequest(stop_price=stop_loss_price)
            )
            trading_client.submit_order(order_data=order_request)
            execution_status = f"SUBMITTED BRACKET BUY {shares_to_buy} shares (Take-Profit: ${take_profit_price}, Stop-Loss: ${stop_loss_price})"
            send_telegram_alert(
                f"BUY {symbol}: {shares_to_buy} shares @ ${current_price:.2f}\n"
                f"Take-Profit: ${take_profit_price} | Stop-Loss: ${stop_loss_price}\n"
                f"Reason: {decision['reason']}"
)
        else:
            execution_status = "SKIPPED: Insufficient cash within 5% limit"
    elif action == "SELL" and owned_shares > 0:
        order_request = MarketOrderRequest(
            symbol=symbol,
            qty=owned_shares,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY
        )
        trading_client.submit_order(order_data=order_request)
        execution_status = f"SUBMITTED SELL {owned_shares} shares"
        send_telegram_alert(
            f"SELL {symbol}: {owned_shares} shares @ ${market_report['latest_close']:.2f}\n"
            f"Reason: {decision['reason']}"
)
    else:
        execution_status = f"NO ORDER: Action={action}, Owned={owned_shares}"

    print(f"Result: {execution_status}")
    log_trade_decision(market_report, decision, execution_status)

# Send Telegram alert for significant actions
def send_telegram_alert(message):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        print("Telegram not configured—skipping alert.")
        return

    address = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": message}
    requests.post(address, json=payload, timeout=10)

# Send daily portfolio summary to Telegram
def send_daily_portfolio_summary():
    account = trading_client.get_account()
    equity = float(account.equity)
    last_equity = float(account.last_equity)
    cash = float(account.cash)

    # Calculate today's dollar and percentage change since last market close
    daily_change = equity - last_equity
    daily_percent = (daily_change / last_equity) * 100 if last_equity > 0 else 0.0

    # List all currently open stock positions
    positions = trading_client.get_all_positions()
    if positions:
        position_lines = []
        for position in positions:
            profit_loss = float(position.unrealized_pl)
            profit_percent = float(position.unrealized_plpc) * 100
            position_lines.append(
                f" - {position.symbol}: {position.qty} shares (${profit_loss:+.2f}, {profit_percent:+.1f}%)"
            )
        holdings_text = "\n".join(position_lines)
    else:
        holdings_text = " - No open positions yet"

    summary_message = (
        f"Daily Portfolio Summary ({datetime.now().strftime('%Y-%m-%d')})\n"
        f"Total Value: ${equity:,.2f}\n"
        f"Cash Available: ${cash:,.2f}\n"
        f"Today's Change: ${daily_change:+,.2f} ({daily_percent:+.2f}%)\n\n"
        f"Open Positions:\n{holdings_text}"
    )

    send_telegram_alert(summary_message)
    print("Daily portfolio summary sent to Telegram.")

# 4. Run the agent across your entire watchlist
if __name__ == "__main__":
    watchlist = ["AAPL", "MSFT", "NVDA", "GOOGL"]

    for stock_symbol in watchlist:
        try:
            run_agent_for_stock(stock_symbol)
        except Exception as error:
            print(f"Error scanning {stock_symbol}: {error}")

        # Pause 5 seconds between stocks to respect free-tier rate limits
        time.sleep(5)

    # Function call to Send daily portfolio summary to Telegram 
    send_daily_portfolio_summary()
    
    print("\nWatchlist scan complete! All decisions logged to trade_log.csv.")