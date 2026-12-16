import os
import re
import requests
import streamlit as st
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")

st.set_page_config(page_title="Stock Risk Settings", layout="wide")
st.title("Per-Stock Take-Profit & Stop-Loss Settings")
st.caption("Changes saved here sync directly to your automated GitHub Actions trading bot.")

if not supabase_url or not supabase_key:
    st.error("Missing SUPABASE_URL or SUPABASE_KEY. Add them to your environment or Streamlit Secrets.")
    st.stop()

supabase = create_client(supabase_url, supabase_key)

# Load current settings from Supabase
response = supabase.table("stock_settings").select("*").order("symbol").execute()
rows = response.data or []

updated_rows = []
for row in rows:
    symbol = row["symbol"]
    st.subheader(symbol)
    col1, col2 = st.columns(2)
    tp = col1.number_input(
        f"{symbol} Take-Profit (%)",
        min_value=1.0, max_value=100.0,
        value=float(row["take_profit_pct"]), step=0.5, key=f"tp_{symbol}"
    )
    sl = col2.number_input(
        f"{symbol} Stop-Loss (%)",
        min_value=1.0, max_value=50.0,
        value=float(row["stop_loss_pct"]), step=0.5, key=f"sl_{symbol}"
    )
    updated_rows.append({"symbol": symbol, "take_profit_pct": tp, "stop_loss_pct": sl})

st.divider()

# Optional: Add a new stock to the watchlist
new_symbol = st.text_input("Add a new stock ticker (optional):").upper().strip()
if new_symbol and not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,9}", new_symbol):
    st.error("Ticker must be 1–10 characters and contain only letters, digits, periods, or hyphens.")
elif new_symbol and new_symbol not in [r["symbol"].upper() for r in updated_rows]:
    updated_rows.append({"symbol": new_symbol, "take_profit_pct": 10.0, "stop_loss_pct": 5.0})

if st.button("Save Settings to Cloud", type="primary"):
    if new_symbol and not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,9}", new_symbol):
        st.error("Fix the ticker format before saving.")
        st.stop()
    supabase.table("stock_settings").upsert(updated_rows).execute()

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if token and chat_id:
        lines = "\n".join(
            f"- {r['symbol']}: TP {r['take_profit_pct']}% | SL {r['stop_loss_pct']}%"
            for r in updated_rows
        )
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": f"Updated Stock Settings:\n{lines}"},
            timeout=10,
        )

    st.success("Saved to Supabase! Your bot will use these Take-Profit and Stop-Loss limits.")
    st.rerun()
