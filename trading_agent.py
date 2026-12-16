import os
from dotenv import load_dotenv

load_dotenv()

import yfinance as yahoo_finance
from get_stock_data import get_stock_indicators
from sklearn.ensemble import RandomForestClassifier
from google import genai
from pydantic import BaseModel
from typing import Literal

# 1. Blueprint for the agent's structured reply
class TradeDecision(BaseModel):
    action: Literal["BUY", "SELL", "HOLD"]
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    reason: str       # Short plain-English explanation

# 2. Tool 1: Gather today's indicators and Machine Learning probability
def analyze_stock(stock_symbol):
    stock_data = get_stock_indicators(stock_symbol, period="5y")
    stock_data["Daily_Return"] = stock_data["Close"].pct_change()
    stock_data["Trend_Ratio"] = stock_data["Fast_Average"] / stock_data["Slow_Average"]
    stock_data["Volatility_10_Day"] = stock_data["Daily_Return"].rolling(window=10).std()

    stock_data["Next_Week_Close"] = stock_data["Close"].shift(-5)
    stock_data["Target"] = (stock_data["Next_Week_Close"] > stock_data["Close"]).astype("Int64")

    feature_columns = ["Daily_Return", "Trend_Ratio", "Relative_Strength_Index", "Volatility_10_Day"]
    # The final five rows have no known forward return; never turn those
    # missing labels into false/down labels or train on the latest row.
    training_data = stock_data.iloc[:-5].dropna(subset=feature_columns + ["Target"]).copy()
    training_data["Target"] = training_data["Target"].astype("int64")
    if training_data.empty or stock_data[feature_columns].iloc[[-1]].isna().any(axis=None):
        raise ValueError(f"Not enough valid price history to analyze {stock_symbol}")

    model = RandomForestClassifier(n_estimators=100, min_samples_split=50, random_state=42)
    model.fit(training_data[feature_columns], training_data["Target"])

    latest_row = stock_data[feature_columns].iloc[[-1]]
    up_probability = model.predict_proba(latest_row)[0][1]

    return {
        "symbol": stock_symbol,
        "latest_close": round(float(stock_data["Close"].iloc[-1]), 2),
        "fast_average": round(float(stock_data["Fast_Average"].iloc[-1]), 2),
        "slow_average": round(float(stock_data["Slow_Average"].iloc[-1]), 2),
        "relative_strength_index": round(float(stock_data["Relative_Strength_Index"].iloc[-1]), 2),
        "ml_up_probability": round(float(up_probability) * 100, 1)
    }

# 3. Tool 2: Fetch the 5 most recent news headlines for the stock
def get_recent_headlines(stock_symbol, limit=5):
    ticker = yahoo_finance.Ticker(stock_symbol)
    raw_news = ticker.news[:limit]
    headlines = []

    for article in raw_news:
        # Handle both newer nested format and older flat format from Yahoo Finance
        title = article.get("content", {}).get("title") or article.get("title")
        if title:
            headlines.append(title)

    return headlines

# 4. Guardrail: Plain Python Risk Manager (overrides the agent if needed)
def risk_manager_check(decision, stock_price, account_balance=10000, max_risk_fraction=0.10):
    action = decision["action"].upper()
    risk_level = decision["risk_level"].upper()

    if action == "BUY" and risk_level == "HIGH":
        return "BLOCKED by Risk Manager: Agent flagged HIGH risk."

    if action == "BUY":
        max_dollars_to_spend = account_balance * max_risk_fraction
        shares_to_buy = int(max_dollars_to_spend // stock_price)
        total_cost = shares_to_buy * stock_price
        return f"APPROVED: Buy {shares_to_buy} shares at ${stock_price:.2f} (Total: ${total_cost:.2f})"

    return f"APPROVED: {action} (No cash spent)"

# 5. Run both Python tools
if __name__ == "__main__":
    symbol = "AAPL"
    market_report = analyze_stock(symbol)
    news_headlines = get_recent_headlines(symbol)

    print("Recent Headlines:")
    for headline in news_headlines:
        print(f" - {headline}")

    # 6. Send both the numbers and the news to the Artificial Intelligence agent
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    prompt = f"""
    You are a disciplined stock trading agent. Review this live market report AND recent news headlines, then decide whether to BUY, SELL, or HOLD.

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
    - Set risk_level to LOW, MEDIUM, or HIGH based on the news and indicators.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": TradeDecision,
        },
    )

    # 7. Convert the agent's text reply into a Python dictionary and run the Risk Manager
    agent_decision = TradeDecision.model_validate_json(response.text).model_dump()
    final_order = risk_manager_check(agent_decision, market_report["latest_close"])

    print("\nAgent Decision:", agent_decision)
    print("Risk Manager Verdict:", final_order)
