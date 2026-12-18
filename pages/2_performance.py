import os
import sys

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trade_history import (  # noqa: E402
    DECISIONS_TABLE,
    EQUITY_TABLE,
    FILLS_TABLE,
    equity_from_portfolio_history,
    fetch_filled_orders,
    match_round_trips,
    merge_equity,
    performance_summary,
)

load_dotenv()

st.set_page_config(page_title="Bot Performance", layout="wide")
st.title("Bot Performance")
st.caption("Every filled trade on the Alpaca paper account: the bot's own buys and sells, "
           "plus take-profit and stop-loss orders that filled between runs.")

api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")
if not api_key or not secret_key:
    st.error("Missing ALPACA_API_KEY or ALPACA_SECRET_KEY. Add them to .env locally or Streamlit Secrets in the cloud.")
    st.stop()

from alpaca.trading.client import TradingClient  # noqa: E402
from alpaca.trading.requests import GetPortfolioHistoryRequest  # noqa: E402

trading_client = TradingClient(api_key, secret_key, paper=True)

supabase = None
if os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_KEY"):
    from supabase import create_client
    supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))


def _money(value):
    return "n/a" if value is None else f"${value:+,.2f}"


@st.cache_data(ttl=300, show_spinner="Loading trade history...")
def load_fills():
    """Supabase's saved history plus anything Alpaca has that is not saved yet."""
    rows, notes = {}, []
    if supabase:
        try:
            saved = supabase.table(FILLS_TABLE).select("*").order("filled_at").execute().data or []
            rows.update({r["order_id"]: r for r in saved})
        except Exception as exc:
            notes.append(f"Saved history could not be read from Supabase ({type(exc).__name__}); "
                         "has the trade history migration been run?")
    try:
        rows.update({r["order_id"]: r for r in fetch_filled_orders(trading_client)})
    except Exception as exc:
        notes.append(f"Could not read orders from Alpaca ({type(exc).__name__}).")
    return list(rows.values()), notes


@st.cache_data(ttl=300, show_spinner=False)
def load_equity():
    alpaca_points, snapshot_points, notes = [], [], []
    try:
        history = trading_client.get_portfolio_history(
            GetPortfolioHistoryRequest(period="1A", timeframe="1D")
        )
        alpaca_points = equity_from_portfolio_history(history)
    except Exception as exc:
        notes.append(f"Could not read Alpaca portfolio history ({type(exc).__name__}).")
    if supabase:
        try:
            data = supabase.table(EQUITY_TABLE).select("snapshot_date,equity").order("snapshot_date").execute().data or []
            snapshot_points = [(pd.Timestamp(r["snapshot_date"]).date(), float(r["equity"])) for r in data]
        except Exception as exc:
            notes.append(f"Could not read equity snapshots from Supabase ({type(exc).__name__}).")
    return merge_equity(alpaca_points, snapshot_points), notes


@st.cache_data(ttl=300, show_spinner=False)
def load_decisions(limit=200):
    if not supabase:
        return []
    try:
        return (supabase.table(DECISIONS_TABLE).select("*")
                .order("decided_at", desc=True).limit(limit).execute().data or [])
    except Exception:
        return []


if st.button("Refresh"):
    st.cache_data.clear()

fills, fill_notes = load_fills()
equity_points, equity_notes = load_equity()
for note in fill_notes + equity_notes:
    st.warning(note)
if not supabase:
    st.info("Supabase is not set up here, so only what Alpaca still has is shown. "
            "Add SUPABASE_URL and SUPABASE_KEY to keep the full history.")

trades, unmatched_qty = match_round_trips(fills)
summary = performance_summary(trades, [v for _, v in equity_points])

try:
    account = trading_client.get_account()
    equity_now = float(account.equity)
    unrealized = sum(float(p.unrealized_pl) for p in trading_client.get_all_positions())
except Exception as exc:
    st.error(f"Could not read the Alpaca account ({type(exc).__name__}).")
    st.stop()

# --- Headline numbers ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Account Value", f"${equity_now:,.2f}",
          None if summary["total_return_pct"] is None else f"{summary['total_return_pct']:+.2f}% over the curve below")
c2.metric("Realized P/L (closed trades)", _money(summary["realized_pnl"]))
c3.metric("Unrealized P/L (open positions)", _money(unrealized))
c4.metric("Win Rate", "n/a" if summary["win_rate_pct"] is None else f"{summary['win_rate_pct']:.1f}%",
          f"{summary['wins']} won / {summary['losses']} lost", delta_color="off")

c5, c6, c7, c8 = st.columns(4)
c5.metric("Closed Trades", summary["trades"])
c6.metric("Average Win / Loss", f"{_money(summary['avg_win'])} / {_money(summary['avg_loss'])}")
c7.metric("Profit Factor", "n/a" if summary["profit_factor"] is None else f"{summary['profit_factor']:.2f}",
          help="Money won on winning trades divided by money lost on losing trades. Above 1 means the trades make money.")
c8.metric("Worst Drop From a Peak", "n/a" if summary["max_drawdown_pct"] is None else f"{summary['max_drawdown_pct']:.2f}%")

if unmatched_qty:
    st.caption(f"{unmatched_qty:g} sold share(s) have no earlier buy in the history (bought before it starts), "
               "so they are not counted as trades.")

st.divider()

# --- Equity curve ---
st.subheader("Account Value Over Time")
if len(equity_points) >= 2:
    curve = pd.DataFrame(equity_points, columns=["Date", "Account Value ($)"]).set_index("Date")
    st.line_chart(curve, y="Account Value ($)")
else:
    st.info("Not enough history for a curve yet. The bot saves the account value every run.")

if trades:
    st.subheader("Realized P/L Over Time")
    pnl_curve = pd.DataFrame(
        {"Exit Date": [t["exit_time"].date() for t in trades], "P/L": [t["pnl"] for t in trades]}
    ).groupby("Exit Date").sum().cumsum().rename(columns={"P/L": "Total Realized P/L ($)"})
    st.line_chart(pnl_curve, y="Total Realized P/L ($)")

st.divider()

# --- Breakdowns ---
left, right = st.columns(2)
trades_df = pd.DataFrame(trades)
with left:
    st.subheader("By Stock")
    if trades:
        by_stock = trades_df.groupby("symbol").agg(
            Trades=("pnl", "size"), Win_Rate=("pnl", lambda s: round((s > 0).mean() * 100, 1)),
            Realized_PL=("pnl", "sum"),
        ).rename(columns={"Win_Rate": "Win Rate (%)", "Realized_PL": "Realized P/L ($)"})
        st.dataframe(by_stock.round(2), use_container_width=True)
    else:
        st.info("No closed trades yet.")
with right:
    st.subheader("How Trades Ended")
    if trades:
        by_exit = trades_df.groupby("exit_reason").agg(
            Trades=("pnl", "size"), Realized_PL=("pnl", "sum"), Avg_Days=("holding_days", "mean"),
        ).rename(columns={"Realized_PL": "Realized P/L ($)", "Avg_Days": "Avg Days Held"})
        st.dataframe(by_exit.round(2), use_container_width=True)
    else:
        st.info("No closed trades yet.")

st.subheader("Closed Trades")
if trades:
    table = trades_df.sort_values("exit_time", ascending=False).rename(columns={
        "symbol": "Symbol", "entry_time": "Bought", "exit_time": "Sold", "qty": "Shares",
        "entry_price": "Buy Price", "exit_price": "Sell Price", "pnl": "P/L ($)",
        "pnl_pct": "P/L (%)", "holding_days": "Days Held", "exit_reason": "Exit",
    })
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("Download closed trades (CSV)", table.to_csv(index=False), "closed_trades.csv", "text/csv")
else:
    st.info("No closed trades yet. A trade counts once its shares are sold.")

with st.expander(f"All filled orders ({len(fills)})"):
    if fills:
        st.dataframe(pd.DataFrame(fills).sort_values("filled_at", ascending=False),
                     use_container_width=True, hide_index=True)
    else:
        st.write("No filled orders yet.")

decisions = load_decisions()
with st.expander(f"Recent bot decisions ({len(decisions)})"):
    if decisions:
        st.dataframe(pd.DataFrame(decisions).drop(columns=["id"], errors="ignore"),
                     use_container_width=True, hide_index=True)
    else:
        st.write("No saved decisions yet (they are saved from the next bot run once the migration is applied).")
