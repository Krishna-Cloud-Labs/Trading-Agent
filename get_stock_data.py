import yfinance as yahoo_fin
import pandas


# 1. choosing a stock and downloading 6 month of daily data

stock_symbol = "AAPL"
stock_data = yahoo_fin.download(
    stock_symbol,
    period = "1y",
    interval = '1d',
    multi_level_index = False 
)

# 2. Calculate the Fast (20-day) and Slow (50-day) Simple Moving Averages
stock_data["Fast_Average"] = stock_data["Close"].rolling(window=20).mean()
stock_data["Slow_Average"] = stock_data["Close"].rolling(window=50).mean()

# 3. Create a Signal column: 1 means "Own the stock", 0 means "Stay in cash(Don't buy the stock)"
stock_data["Signal"] = 0
stock_data.loc[stock_data["Fast_Average"] > stock_data["Slow_Average"], "Signal"] = 1


# 4. Detect the exact days when the signal changes (the actual trade moments)
# * Yesterday was 0, today is 1 → 1 - 0 = 1.0 (Buy).
# Yesterday was 1, today is 0 → 0 - 1 = -1.0 (Sell).
# * Yesterday and today are the same → 0.0 (Do nothing).

stock_data["Trade_Action"] = stock_data["Signal"].diff()

# 5. Show only the days where a Buy (1.0) or Sell (-1.0) happened
trade_days = stock_data[stock_data["Trade_Action"].isin([1.0, -1.0])]
print(trade_days[["Close", "Fast_Average", "Slow_Average", "Trade_Action"]])