from get_stock_data import get_stock_indicators

def calculate_maximum_drawdown(account_values):
    # 1. Track the highest account value reached up to each day
    running_peak = account_values.cummax()

    # 2. Measure how far below that peak the account is on each day
    daily_drop = (account_values - running_peak) / running_peak

    # 3. Return the single worst drop (a negative percentage)
    return daily_drop.min()

# Load 2 years of Apple data
stock_data = get_stock_indicators("AAPL", period="2y")

# Create the Moving Average Crossover signal and shift by 1 day
stock_data["Signal"] = 0
stock_data.loc[stock_data["Fast_Average"] > stock_data["Slow_Average"], "Signal"] = 1
stock_data["Position"] = stock_data["Signal"].shift(1).fillna(0)

# Detect every day a trade occurs (buying or selling)
stock_data["Trade_Occurred"] = stock_data["Position"].diff().abs().fillna(0)

# Calculate daily returns and subtract a 0.10% fee whenever a trade happens
fee_per_trade = 0.001
stock_data["Market_Daily_Return"] = stock_data["Close"].pct_change().fillna(0)
stock_data["Strategy_Daily_Return"] = (
    stock_data["Market_Daily_Return"] * stock_data["Position"]
    - stock_data["Trade_Occurred"] * fee_per_trade
)

# Simulate growing $10,000
starting_cash = 10000
stock_data["Buy_And_Hold_Value"] = starting_cash * (1 + stock_data["Market_Daily_Return"]).cumprod()
stock_data["Strategy_Value"] = starting_cash * (1 + stock_data["Strategy_Daily_Return"]).cumprod()

# Calculate final metrics
total_trades = int(stock_data["Trade_Occurred"].sum())
buy_and_hold_drop = calculate_maximum_drawdown(stock_data["Buy_And_Hold_Value"])
strategy_drop = calculate_maximum_drawdown(stock_data["Strategy_Value"])

print(f"Total Trades Made:        {total_trades}")
print(f"Buy and Hold Final Value: ${stock_data['Buy_And_Hold_Value'].iloc[-1]:,.2f} (Worst Drop: {buy_and_hold_drop:.1%})")
print(f"Our Strategy Final Value: ${stock_data['Strategy_Value'].iloc[-1]:,.2f} (Worst Drop: {strategy_drop:.1%})")