# AI Paper Trading Agent

An automated **paper-trading** bot (Alpaca paper account, no real money) that combines
technical indicators, a RandomForest model and Gemini news analysis, plus a Streamlit dashboard.

## How it works

1. **GitHub Actions** (`.github/workflows/daily_trade.yml`) runs on weekdays at 14:37 UTC.
   It installs dependencies, runs the safety tests, then runs `paper_trader.py`.
2. `paper_trader.py` loads the watchlist and per-stock take-profit / stop-loss % from the
   Supabase `stock_settings` table (defaults: AAPL, MSFT, NVDA, GOOGL at 10% / 5%).
3. If Alpaca's market clock says the market is closed, no orders are placed.
4. For each stock, `trading_agent.analyze_stock` downloads 5 years of prices (yfinance),
   computes 20/50-day averages and RSI, and trains a RandomForest for a 5-day up probability.
   Before trusting it, `model_evaluation.py` runs a walk-forward test: train on the past,
   score on the next 3 months, step forward, repeat (with a 5-day gap so no training answer
   uses a test-period price). The model must beat always guessing "the stock goes up" by at
   least 3 percentage points overall and in at least half of the test periods.
5. Gemini reviews the numbers and recent headlines and returns BUY / SELL / HOLD with a risk level.
6. **`risk_rules.py` has the final say** (Gemini can only veto a buy or ask for a protective sell):
   - BUY only if the ML model beats the "stock goes up" baseline, ML probability ≥ 55%,
     RSI < 70, Gemini agrees and risk is not HIGH
   - SELL if ML probability ≤ 45%
   - Max 5% of equity per new stock, 5% of cash per buy, 20% of equity invested in total
   - No new buys once the account is down 3% or more today
7. Buys are bracket orders (take-profit + stop-loss). Sells cancel the bracket, confirm the
   cancel, then close the position; a failed sell sends an "ACTION NEEDED" Telegram alert.
8. Decisions are written to `trade_log.csv`, saved as a run artifact in GitHub Actions.

The Streamlit app (`dashboard.py`) shows the paper account and runs the analysis on demand;
`pages/1_stock_settings.py` edits the Supabase settings the bot uses.

## Setup

```bash
python3.12 -m venv trading_environment
source trading_environment/bin/activate
pip install -r requirements-dev.txt
```

Create a `.env` file (never commit it) with:

```
GEMINI_API_KEY=
ALPACA_API_KEY=
ALPACA_SECRET_KEY=
SUPABASE_URL=
SUPABASE_KEY=
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
SETTINGS_PASSWORD=   # optional, protects the Stock Settings page
```

The same names go in GitHub Actions secrets and Streamlit Secrets.

## Run

```bash
python -m pytest -q tests      # safety tests, no network or real keys needed
streamlit run dashboard.py     # dashboard
python paper_trader.py         # one bot run against the paper account
python train_model_RFC.py MSFT # walk-forward report for one stock, by test period
python backtest_strategy.py    # replay the bot's rules on 10 years of prices (needs Yahoo)
python compare_earnings.py     # does earnings data help? ~60 stocks, walk-forward (needs Yahoo)
```

### Backtest

`backtest_strategy.py` replays the bot's own rules from `risk_rules.py` (signals, sizing caps,
daily loss limit, take-profit / stop-loss brackets) on one $100,000 paper account and compares:
the bot as it runs (with the ML gate), the same rules without the gate, brackets only (no ML,
buy when RSI < 70), and buy-and-hold with 100% and with 20% of the account (the bot's cap on
invested money). ML probabilities are out of sample. Gemini is not simulated: it is assumed
to agree with every rule BUY, so real buys can only be fewer. Yahoo is blocked in cloud sessions,
so run it from the Actions tab ("Backtest trading strategy"); the report is in the run summary
and every trade is in the `backtest-trades` artifact.

### Earnings experiment

`compare_earnings.py` tests whether earnings data (last EPS surprise, average surprise,
EPS growth, earnings yield, the price reaction to the report and the drift since) helps,
on ~60 large US stocks over 10 years. A report is only used from the trading day after it
is announced (`earnings_features.py`). Two scores: calling up/down in N days against always
saying "up" (the bot's gate), and ranking stocks against each other (top 20% vs the average
stock, t-stat on non-overlapping periods). It does not change the live bot. Run it from the
Actions tab ("Test earnings data as model input").

## Safety notes

- `TradingClient(..., paper=True)` is used everywhere; this project never trades real money.
- Protect the Streamlit app (set `SETTINGS_PASSWORD` or make the app private), since the
  settings page controls what the bot trades.
- Use the Supabase anon key with row-level security on `stock_settings`.
