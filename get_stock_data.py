import yfinance as yahoo_fin
import pandas



def calculate_relative_strength_index(closing_prices, window=14):
    # 1. Find the daily price change (today minus yesterday)
    price_change = closing_prices.diff()

    # 2. Separate gains (positive days) from losses (negative days)
    gains = price_change.clip(lower=0)
    losses = -price_change.clip(upper=0)

    # 3. Calculate the average gain and average loss over 14 days
    average_gain = gains.rolling(window=window).mean()
    average_loss = losses.rolling(window=window).mean()

    # 4. Compute the Relative Strength ratio and convert it to a 0-100 score
    relative_strength = average_gain / average_loss
    relative_strength_index = 100 - (100 / (1 + relative_strength))
    return relative_strength_index

def get_stock_indicators(stock_symbol, period="1y"):
    # Download the historical daily data
    stock_data = yahoo_fin.download(
        stock_symbol,
        period=period,
        interval="1d",
        multi_level_index=False
    )

    # Add trend indicators (Simple Moving Averages)
    stock_data["Fast_Average"] = stock_data["Close"].rolling(window=20).mean()
    stock_data["Slow_Average"] = stock_data["Close"].rolling(window=50).mean()

    # Add momentum indicator (Relative Strength Index)
    stock_data["Relative_Strength_Index"] = calculate_relative_strength_index(stock_data["Close"])

    # Remove early rows that do not have enough history yet
    stock_data = stock_data.dropna()
    return stock_data

# Test your completed Week 1 pipeline
if __name__ == "__main__":
    apple_data = get_stock_indicators("AAPL")
    print(apple_data[["Close", "Fast_Average", "Slow_Average", "Relative_Strength_Index"]].tail(5))
# apple_data = get_stock_indicators("AAPL")
# print(apple_data[["Close", "Fast_Average", "Slow_Average", "Relative_Strength_Index"]].tail(5))








# # 1. choosing a stock and downloading 6 month of daily data

# stock_symbol = "AAPL"
# stock_data = yahoo_fin.download(
#     stock_symbol,
#     period = "1y",
#     interval = '1d',
#     multi_level_index = False 
# )

# # 2. Calculate the Fast (20-day) and Slow (50-day) Simple Moving Averages
# stock_data["Fast_Average"] = stock_data["Close"].rolling(window=20).mean()
# stock_data["Slow_Average"] = stock_data["Close"].rolling(window=50).mean()

# # 3. Create a Signal column: 1 means "Own the stock", 0 means "Stay in cash(Don't buy the stock)"
# stock_data["Signal"] = 0
# stock_data.loc[stock_data["Fast_Average"] > stock_data["Slow_Average"], "Signal"] = 1


# # 4. Detect the exact days when the signal changes (the actual trade moments)
# # * Yesterday was 0, today is 1 → 1 - 0 = 1.0 (Buy).
# # Yesterday was 1, today is 0 → 0 - 1 = -1.0 (Sell).
# # * Yesterday and today are the same → 0.0 (Do nothing).

# stock_data["Trade_Action"] = stock_data["Signal"].diff()

# # 5. Show only the days where a Buy (1.0) or Sell (-1.0) happened
# trade_days = stock_data[stock_data["Trade_Action"].isin([1.0, -1.0])]
# print(trade_days[["Close", "Fast_Average", "Slow_Average", "Trade_Action"]])