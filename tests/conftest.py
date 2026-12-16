import os
import sys

# Dummy credentials so importing the bot never picks up real keys from .env
# (python-dotenv does not override variables that are already set).
for name in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "GEMINI_API_KEY"):
    os.environ[name] = "test-dummy"
for name in ("SUPABASE_URL", "SUPABASE_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
    os.environ[name] = ""

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
