import os
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient

# 1. Load your secret keys from the .env file
load_dotenv()
alpaca_key = os.getenv("ALPACA_API_KEY")
alpaca_secret = os.getenv("ALPACA_SECRET_KEY")

# 2. Connect to Alpaca strictly in Paper Trading mode (paper=True)
trading_client = TradingClient(alpaca_key, alpaca_secret, paper=True)

# 3. Fetch your simulated account details
account = trading_client.get_account()
print(f"Account Status: {account.status}")
print(f"Simulated Cash Available: ${float(account.cash):,.2f}")
print(f"Total Account Value:      ${float(account.equity):,.2f}")

# 4. Check what stocks you currently own
open_positions = trading_client.get_all_positions()
print(f"Current Open Positions:   {len(open_positions)}")