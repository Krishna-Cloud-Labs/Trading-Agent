from get_stock_data import get_stock_indicators
from sklearn.ensemble import RandomForestClassifier

def calculate_maximum_drawdown(account_values):
    running_peak = account_values.cummax()
    daily_drop = (account_values - running_peak) / running_peak
    return daily_drop.min()

# 1. Load 5 years of Apple data and engineer features
stock_data = get_stock_indicators("AAPL", period="5y")
stock_data["Daily_Return"] = stock_data["Close"].pct_change()
stock_data["Trend_Ratio"] = stock_data["Fast_Average"] / stock_data["Slow_Average"]
stock_data["Volatility_10_Day"] = stock_data["Daily_Return"].rolling(window=10).std()

# 2. UPGRADE 1: Predict 5 trading days ahead (1 full week) instead of 1 day
stock_data["Next_Week_Close"] = stock_data["Close"].shift(-5)
stock_data["Target"] = (stock_data["Next_Week_Close"] > stock_data["Close"]).astype("Int64")
# Drop the final five observations because their five-day outcomes are unknown.
stock_data = stock_data.iloc[:-5].dropna().copy()
stock_data["Target"] = stock_data["Target"].astype("int64")

# 3. Split strictly by time (80% training, 20% testing)
feature_columns = ["Daily_Return", "Trend_Ratio", "Relative_Strength_Index", "Volatility_10_Day"]
split_index = int(len(stock_data) * 0.8)

train_data = stock_data.iloc[:split_index]
test_data = stock_data.iloc[split_index:].copy()

# 4. Train the Random Forest model
model = RandomForestClassifier(n_estimators=100, min_samples_split=50, random_state=42)
model.fit(train_data[feature_columns], train_data["Target"])

# 5. Get the model's confidence score that the stock will be higher in 5 days
up_probabilities = model.predict_proba(test_data[feature_columns])[:, 1]

# 6. UPGRADE 2: Apply a buffer zone (Buy at 55%+, Sell at 45% or lower, otherwise hold)
signals = []
current_position = 0

for probability in up_probabilities:
    if probability >= 0.55:
        current_position = 1
    elif probability <= 0.45:
        current_position = 0
    signals.append(current_position)

test_data["Model_Signal"] = signals

# 7. Shift by 1 day so today's signal controls tomorrow's position
test_data["Position"] = test_data["Model_Signal"].shift(1).fillna(0)
test_data["Trade_Occurred"] = test_data["Position"].diff().abs().fillna(0)

# 8. Simulate $10,000 with a 0.10% fee per trade
fee_per_trade = 0.001
starting_cash = 10000

test_data["Market_Daily_Return"] = test_data["Close"].pct_change().fillna(0)
test_data["Model_Daily_Return"] = (
    test_data["Market_Daily_Return"] * test_data["Position"]
    - test_data["Trade_Occurred"] * fee_per_trade
)

test_data["Buy_And_Hold_Value"] = starting_cash * (1 + test_data["Market_Daily_Return"]).cumprod()
test_data["Model_Value"] = starting_cash * (1 + test_data["Model_Daily_Return"]).cumprod()

# 9. Print the results
total_trades = int(test_data["Trade_Occurred"].sum())
buy_and_hold_drop = calculate_maximum_drawdown(test_data["Buy_And_Hold_Value"])
model_drop = calculate_maximum_drawdown(test_data["Model_Value"])

print(f"Total Trades Made:        {total_trades}")
print(f"Buy and Hold Final Value: ${test_data['Buy_And_Hold_Value'].iloc[-1]:,.2f} (Worst Drop: {buy_and_hold_drop:.1%})")
print(f"Model Strategy Value:     ${test_data['Model_Value'].iloc[-1]:,.2f} (Worst Drop: {model_drop:.1%})")
