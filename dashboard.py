import os
import streamlit as st
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from trading_agent import analyze_stock, get_recent_headlines, TradeDecision
from paper_trader import ai_client, generate_with_retry
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus

# Load local .env file (Streamlit Cloud automatically loads Secrets as environment variables)
load_dotenv()

st.set_page_config(page_title="AI Paper Trading Dashboard", layout="wide")
st.title("AI Paper Trading Dashboard (V1)")
st.caption("Live Alpaca Paper Account • Automated Watchlist: AAPL, MSFT, NVDA, GOOGL")

# Initialize Alpaca client
api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")

if not api_key or not secret_key:
    st.error("Missing ALPACA_API_KEY or ALPACA_SECRET_KEY. Add them to .env locally or Streamlit Secrets in the cloud.")
    st.stop()

trading_client = TradingClient(api_key, secret_key, paper=True)

# --- Section 1: Account KPIs ---
account = trading_client.get_account()
equity = float(account.equity)
last_equity = float(account.last_equity)
cash = float(account.cash)
daily_change = equity - last_equity
daily_pct = (daily_change / last_equity * 100) if last_equity > 0 else 0.0

col1, col2, col3 = st.columns(3)
col1.metric("Total Portfolio Value", f"${equity:,.2f}", f"${daily_change:+,.2f} ({daily_pct:+.2f}%)")
col2.metric("Cash Available", f"${cash:,.2f}")
col3.metric("Buying Power", f"${float(account.buying_power):,.2f}")

st.divider()

# --- Section 2: Open Positions & Pending Orders ---
left, right = st.columns(2)

with left:
    st.subheader("Open Positions")
    positions = trading_client.get_all_positions()
    if positions:
        pos_data = [
            {
                "Symbol": p.symbol,
                "Shares": float(p.qty),
                "Avg Entry": f"${float(p.avg_entry_price):.2f}",
                "Current Price": f"${float(p.current_price):.2f}",
                "Unrealized P/L": f"${float(p.unrealized_pl):+.2f} ({float(p.unrealized_plpc)*100:+.1f}%)",
            }
            for p in positions
        ]
        st.dataframe(pd.DataFrame(pos_data), use_container_width=True, hide_index=True)
    else:
        st.info("No open positions right now.")

with right:
    st.subheader("Pending Orders")
    orders = trading_client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
    if orders:
        order_data = [
            {
                "Symbol": o.symbol,
                "Side": str(o.side).split(".")[-1],
                "Qty": o.qty,
                "Type": str(o.order_type).split(".")[-1],
                "Status": str(o.status).split(".")[-1],
            }
            for o in orders
        ]
        st.dataframe(pd.DataFrame(order_data), use_container_width=True, hide_index=True)
    else:
        st.info("No pending orders right now.")

st.divider()

# --- Section 3: Quick Stock Price Chart ---
st.subheader("Watchlist & Quick Price Check")
ticker = st.text_input("Enter a stock ticker to inspect (e.g., AAPL, MSFT, NVDA, GOOGL):", value="AAPL").upper().strip()

if ticker:
    data = yf.download(ticker, period="3mo", progress=False)
    if not data.empty:
        # Handle multi-index columns if returned by yfinance
        close_prices = data["Close"][ticker] if isinstance(data.columns, pd.MultiIndex) else data["Close"]
        st.line_chart(close_prices)

    if st.button(f"Run AI + ML Analyzer on {ticker}", type="primary"):
        with st.spinner(f"Running ML model and Gemini news analysis for {ticker}..."):
            report = analyze_stock(ticker)
            news_headlines = get_recent_headlines(ticker)

            prompt = f"""
            You are a disciplined stock trading agent. Review this live market report and recent news headlines, then decide whether to BUY, SELL, or HOLD.

            Market Report:
            - Stock: {report['symbol']}
            - Latest Closing Price: ${report['latest_close']}
            - 20-Day Fast Average: ${report['fast_average']}
            - 50-Day Slow Average: ${report['slow_average']}
            - Relative Strength Index (0 to 100): {report['relative_strength_index']}
            - Machine Learning 5-Day Up Probability: {report['ml_up_probability']}%

            Recent News Headlines:
            {news_headlines}

            Rules:
            - Recommend BUY only if the Machine Learning probability is 55% or higher, the Relative Strength Index is below 70, AND the news headlines do not show a major crisis.
            - Recommend SELL if the Machine Learning probability is 45% or lower.
            - Otherwise, recommend HOLD.
            - Set risk_level to LOW, MEDIUM, or HIGH.
            """

            response = generate_with_retry(
                ai_client,
                prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": TradeDecision,
                },
            )
            decision = TradeDecision.model_validate_json(response.text).model_dump()

        c1, c2, c3 = st.columns(3)
        c1.metric("Agent Decision", decision["action"])
        c2.metric("Risk Level", decision["risk_level"])
        c3.metric("ML 5-Day Up Probability", f"{report['ml_up_probability']:.1f}%")

        st.info(f"**Gemini Reasoning:** {decision['reason']}")
    else:
        st.warning(f"No data found for {ticker}.")
