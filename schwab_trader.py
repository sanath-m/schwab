"""
╔══════════════════════════════════════════════════════════════════╗
║     Charles Schwab + Claude AI Options Scalping Bot              ║
║     SPY / SPX 5-min scalping with real market data               ║
║     Backtest + Shadow + Live modes                               ║
╚══════════════════════════════════════════════════════════════════╝

SETUP (do steps 1-3 TODAY — approval takes 1-3 days):

STEP 1 — Create Schwab Developer App:
  • Go to developer.schwab.com
  • Create a NEW developer account (separate from brokerage login)
  • Click "Create App"
  • Select BOTH: "Market Data Production" + "Accounts and Trading Production"
  • Callback URL: https://127.0.0.1
  • Wait for "Ready for Use" status (1-3 days)

STEP 2 — Get your API credentials:
  • App Key    (shown in developer portal — like a username)
  • App Secret (shown in developer portal — like a password)

STEP 3 — Install dependencies:
  pip3.11 install schwab-py anthropic pandas numpy

STEP 4 — First-time authentication (once per week):
  python3.11 schwab_trader.py --setup
  (Opens browser → log in with BROKERAGE credentials → paste URL back)

STEP 5 — Run:
  python3.11 schwab_trader.py --mode backtest --days 5 --symbol SPY
  python3.11 schwab_trader.py --mode shadow  --symbol SPY   (live, no orders)
  python3.11 schwab_trader.py --mode live    --symbol SPY   (real orders)

KEY DIFFERENCES vs IBKR:
  • REST API (not socket) — slightly more latency but simpler
  • OAuth tokens refresh every 30 min automatically
  • Real market data included FREE with Schwab account
  • No paper trading API — use shadow mode to simulate safely
  • Account number uses a hash value (handled automatically)
  • Options symbol format: SPY   250601C00560000
                           ^sym  ^date ^C/P ^strike×1000
"""

import argparse
import json
import logging
import os
import sys
import time
import threading
import webbrowser
from datetime import datetime, timedelta, date
from pathlib import Path

import anthropic
import pandas as pd
import numpy as np
import requests
import base64

# ══════════════════════════════════════════════════════════════════
#  CONFIG — Fill in your credentials
# ══════════════════════════════════════════════════════════════════
CONFIG = {
    # --- Schwab API Credentials ---
    # Get these from developer.schwab.com after app approval
    "app_key":    os.getenv("SCHWAB_APP_KEY",    "YOUR-APP-KEY-HERE"),
    "app_secret": os.getenv("SCHWAB_APP_SECRET", "YOUR-APP-SECRET-HERE"),
    "callback_url": "https://127.0.0.1",

    # Token storage (auto-managed — don't edit)
    "token_file": str(Path.home() / "Trading" / "schwab_tokens.json"),

    # --- Instrument ---
    "underlying":  "SPY",      # "SPY" or "SPX"
    "contracts":   1,          # number of option contracts
    "strike_offset": 0,        # 0=ATM, 1=1 strike OTM

    # --- Risk ---
    "stop_loss_pct":     0.10, # exit if underlying moves 10% against us
    "trailing_stop_pct": 0.03, # trailing stop
    "close_before_min":  15,   # exit 15 min before market close
    "max_premium":       20.0, # max $ per contract (SPY~$3, SPX~$25)

    # --- Signal Filters ---
    "min_volume":          800,
    "rsi_min":             45,
    "rsi_max":             60,
    "ema_min_gap":         0.15,
    "signal_cooldown_min": 30,

    # --- Backtest ---
    "backtest_days":   5,
    "bar_period_min":  5,      # 5-minute bars

    # --- Claude ---
    "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY", ""),
    "claude_model":      "claude-sonnet-4-6",
    "require_claude":    True,
    "claude_min_conf":   60,
    "claude_max_tokens": 300,
    "claude_bars":       10,

    # --- Session ---
    "market_open_hour":   9,
    "market_open_min":   30,
    "market_close_hour": 16,
    "market_close_min":   0,

    # --- Schwab API endpoints ---
    "base_url":      "https://api.schwabapi.com",
    "auth_url":      "https://api.schwabapi.com/v1/oauth/authorize",
    "token_url":     "https://api.schwabapi.com/v1/oauth/token",
    "market_url":    "https://api.schwabapi.com/marketdata/v1",
    "trader_url":    "https://api.schwabapi.com/trader/v1",

    # --- Logging ---
    "log_file":    "schwab_trader.log",
    "trades_file": "schwab_trades.json",
}

# ══════════════════════════════════════════════════════════════════
#  Logging
# ══════════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(CONFIG["log_file"]),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
#  Schwab Auth Manager
#  Handles OAuth2 tokens — auto-refreshes every 29 min
# ══════════════════════════════════════════════════════════════════
class SchwabAuth:
    """
    Manages Schwab OAuth2 tokens.

    TOKEN LIFECYCLE:
    ─────────────────────────────────────────────────────────────
    Access token  → valid 30 minutes → auto-refreshed by this class
    Refresh token → valid 7 days    → requires manual re-auth weekly
                                      (run: python3.11 schwab_trader.py --setup)
    ─────────────────────────────────────────────────────────────
    """

    def __init__(self):
        self.app_key    = CONFIG["app_key"]
        self.app_secret = CONFIG["app_secret"]
        self.token_file = Path(CONFIG["token_file"])
        self.token_file.parent.mkdir(parents=True, exist_ok=True)

        self.access_token  = None
        self.refresh_token = None
        self.token_expiry  = None

        self._load_tokens()
        self._start_refresh_thread()

    # ── Initial setup (run once per week) ────────────────────

    def initial_auth(self):
        """
        Opens browser for login. Run once a week manually.
        User logs in with BROKERAGE credentials (not developer portal).
        """
        auth_url = (f"{CONFIG['auth_url']}"
                    f"?client_id={self.app_key}"
                    f"&redirect_uri={CONFIG['callback_url']}")

        print("\n" + "=" * 60)
        print("  Schwab Authentication")
        print("=" * 60)
        print("\n1. Your browser will open the Schwab login page.")
        print("2. Log in with your BROKERAGE account credentials")
        print("   (NOT your developer portal credentials)")
        print("3. Select your account and click Allow/Authorize")
        print("4. You'll be redirected to a blank page")
        print("5. Copy the ENTIRE URL from your browser address bar")
        print("6. Paste it here and press Enter\n")

        webbrowser.open(auth_url)
        returned_url = input("Paste the full redirect URL here: ").strip()

        try:
            # Extract auth code from URL
            code_start = returned_url.index("code=") + 5
            if "%40" in returned_url:
                code_end = returned_url.index("%40")
                code = returned_url[code_start:code_end] + "@"
            else:
                code = returned_url[code_start:].split("&")[0]

            credentials = f"{self.app_key}:{self.app_secret}"
            b64 = base64.b64encode(credentials.encode()).decode()

            headers = {
                "Authorization": f"Basic {b64}",
                "Content-Type":  "application/x-www-form-urlencoded",
            }
            payload = {
                "grant_type":   "authorization_code",
                "code":         code,
                "redirect_uri": CONFIG["callback_url"],
            }

            resp = requests.post(CONFIG["token_url"],
                                 headers=headers, data=payload)
            resp.raise_for_status()
            tokens = resp.json()

            self._save_tokens(tokens)
            log.info("✅ Authentication successful! Tokens saved.")
            print("\n✅ Authentication successful!")
            print(f"   Tokens saved to: {self.token_file}")
            print("   Access token valid for 30 minutes (auto-refreshed)")
            print("   Refresh token valid for 7 days")
            print("   Run --setup again next week to re-authenticate\n")

        except Exception as e:
            log.error(f"Authentication failed: {e}")
            print(f"\n❌ Authentication failed: {e}")
            sys.exit(1)

    # ── Token refresh (auto every 29 min) ────────────────────

    def refresh(self):
        """Exchange refresh token for new access token."""
        if not self.refresh_token:
            log.error("No refresh token — run: python3.11 schwab_trader.py --setup")
            return False

        credentials = f"{self.app_key}:{self.app_secret}"
        b64 = base64.b64encode(credentials.encode()).decode()

        headers = {
            "Authorization": f"Basic {b64}",
            "Content-Type":  "application/x-www-form-urlencoded",
        }
        payload = {
            "grant_type":    "refresh_token",
            "refresh_token": self.refresh_token,
        }

        try:
            resp = requests.post(CONFIG["token_url"],
                                 headers=headers, data=payload)
            resp.raise_for_status()
            tokens = resp.json()
            self._save_tokens(tokens)
            log.info("🔄 Access token refreshed successfully.")
            return True
        except Exception as e:
            log.error(f"Token refresh failed: {e}")
            return False

    def get_headers(self) -> dict:
        """Returns auth headers for API requests."""
        if not self.access_token:
            raise RuntimeError(
                "Not authenticated. Run: python3.11 schwab_trader.py --setup")
        # Refresh if expiring in < 2 minutes
        if self.token_expiry and datetime.now() >= self.token_expiry - timedelta(minutes=2):
            self.refresh()
        return {
            "Authorization": f"Bearer {self.access_token}",
            "Accept":        "application/json",
        }

    def _start_refresh_thread(self):
        """Background thread that refreshes token every 29 minutes."""
        def _refresh_loop():
            while True:
                time.sleep(29 * 60)
                self.refresh()
        t = threading.Thread(target=_refresh_loop, daemon=True)
        t.start()

    def _save_tokens(self, tokens: dict):
        self.access_token  = tokens.get("access_token")
        self.refresh_token = tokens.get("refresh_token", self.refresh_token)
        expires_in = tokens.get("expires_in", 1800)
        self.token_expiry  = datetime.now() + timedelta(seconds=expires_in)

        saved = {
            "access_token":  self.access_token,
            "refresh_token": self.refresh_token,
            "token_expiry":  self.token_expiry.isoformat(),
        }
        self.token_file.write_text(json.dumps(saved, indent=2))

    def _load_tokens(self):
        if not self.token_file.exists():
            log.warning("No token file found. Run --setup to authenticate.")
            return
        try:
            data = json.loads(self.token_file.read_text())
            self.access_token  = data.get("access_token")
            self.refresh_token = data.get("refresh_token")
            expiry_str = data.get("token_expiry")
            if expiry_str:
                self.token_expiry = datetime.fromisoformat(expiry_str)
            # Immediately refresh if expired
            if self.token_expiry and datetime.now() >= self.token_expiry:
                log.info("Stored access token expired — refreshing...")
                self.refresh()
            else:
                log.info("Loaded stored tokens successfully.")
        except Exception as e:
            log.error(f"Failed to load tokens: {e}")


# ══════════════════════════════════════════════════════════════════
#  Schwab Market Data Client
# ══════════════════════════════════════════════════════════════════
class SchwabMarketData:
    """
    Fetches price history, quotes, and option chains from Schwab API.
    All data is real — no subscriptions needed, included with account.
    """

    def __init__(self, auth: SchwabAuth):
        self.auth = auth
        self.base = CONFIG["market_url"]

    def get_price_history(self, symbol: str, days: int = 5,
                           period_min: int = 5) -> pd.DataFrame:
        """
        Fetches historical OHLCV bars.
        Returns DataFrame with columns: time, open, high, low, close, volume
        """
        # Schwab frequency type mapping
        # 5-min bars → frequencyType=minute, frequency=5
        end_dt   = datetime.now()
        start_dt = end_dt - timedelta(days=days + 2)  # extra for weekends

        params = {
            "periodType":    "day",
            "period":        days,
            "frequencyType": "minute",
            "frequency":     period_min,
            "startDate":     int(start_dt.timestamp() * 1000),
            "endDate":       int(end_dt.timestamp() * 1000),
            "needExtendedHoursData": False,
        }

        url  = f"{self.base}/pricehistory"
        # For SPX (index), symbol is $SPX
        sym  = "$SPX" if symbol == "SPX" else symbol

        log.info(f"Fetching {days}D of {period_min}-min bars for {sym}...")
        try:
            resp = requests.get(
                url,
                params={**params, "symbol": sym},
                headers=self.auth.get_headers()
            )
            resp.raise_for_status()
            data = resp.json()

            candles = data.get("candles", [])
            if not candles:
                log.error(f"No candles returned for {sym}")
                return pd.DataFrame()

            df = pd.DataFrame(candles)
            df["time"] = pd.to_datetime(df["datetime"], unit="ms")
            df = df.rename(columns={
                "open":   "open",
                "high":   "high",
                "low":    "low",
                "close":  "close",
                "volume": "volume",
            })[["time", "open", "high", "low", "close", "volume"]]

            df = df.astype({
                "open": float, "high": float,
                "low":  float, "close": float, "volume": float
            })

            log.info(f"Received {len(df)} bars: "
                     f"{df.iloc[0]['time']} → {df.iloc[-1]['time']}")
            return df

        except requests.HTTPError as e:
            log.error(f"HTTP error fetching price history: {e}")
            log.error(f"Response: {e.response.text[:300]}")
            return pd.DataFrame()
        except Exception as e:
            log.error(f"Error fetching price history: {e}")
            return pd.DataFrame()

    def get_quote(self, symbol: str) -> dict:
        """Get real-time quote for underlying or option."""
        try:
            resp = requests.get(
                f"{self.base}/quotes",
                params={"symbols": symbol, "fields": "quote"},
                headers=self.auth.get_headers()
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get(symbol, {}).get("quote", {})
        except Exception as e:
            log.error(f"Quote error for {symbol}: {e}")
            return {}

    def get_option_chain(self, symbol: str, expiry_date: str,
                          strike: float, right: str) -> dict:
        """
        Fetch option chain to get real bid/ask for a specific contract.

        Args:
            symbol:      "SPY" or "SPX"
            expiry_date: "YYYY-MM-DD"
            strike:      strike price
            right:       "CALL" or "PUT"

        Returns:
            {"bid": x, "ask": x, "mid": x, "last": x, "symbol": "..."}
        """
        try:
            params = {
                "symbol":          "$SPX" if symbol == "SPX" else symbol,
                "contractType":    right,
                "strikeCount":     3,           # ATM ± 1 strike
                "includeUnderlyingQuote": False,
                "strategy":        "SINGLE",
                "fromDate":        expiry_date,
                "toDate":          expiry_date,
            }
            resp = requests.get(
                f"{self.base}/chains",
                params=params,
                headers=self.auth.get_headers()
            )
            resp.raise_for_status()
            chain = resp.json()

            # Navigate chain structure
            # chain → callExpDateMap or putExpDateMap → date → strike → [option]
            map_key = "callExpDateMap" if right == "CALL" else "putExpDateMap"
            exp_map = chain.get(map_key, {})

            # Find the expiry date key (format: "2026-06-02:1")
            target_key = None
            for key in exp_map:
                if expiry_date in key:
                    target_key = key
                    break

            if not target_key:
                log.warning(f"No options found for {expiry_date}")
                return {}

            strikes_map = exp_map[target_key]

            # Find closest strike
            target_str  = str(float(strike))
            best_strike = None
            best_diff   = float("inf")
            for sk in strikes_map:
                try:
                    diff = abs(float(sk) - strike)
                    if diff < best_diff:
                        best_diff   = diff
                        best_strike = sk
                except ValueError:
                    pass

            if not best_strike:
                log.warning(f"No strike found near {strike}")
                return {}

            option = strikes_map[best_strike][0]
            bid    = float(option.get("bid",  0))
            ask    = float(option.get("ask",  0))
            last   = float(option.get("last", 0))
            mid    = round((bid + ask) / 2, 2) if bid and ask else last

            opt_symbol = option.get("symbol", "")
            log.info(f"Option quote: {opt_symbol} "
                     f"Bid=${bid:.2f} Ask=${ask:.2f} Mid=${mid:.2f}")

            return {
                "symbol": opt_symbol,
                "bid":    bid,
                "ask":    ask,
                "mid":    mid,
                "last":   last,
                "strike": float(best_strike),
            }

        except requests.HTTPError as e:
            log.error(f"Option chain HTTP error: {e.response.text[:300]}")
            return {}
        except Exception as e:
            log.error(f"Option chain error: {e}")
            return {}


# ══════════════════════════════════════════════════════════════════
#  Schwab Trading Client
# ══════════════════════════════════════════════════════════════════
class SchwabTrader:
    """Places and manages orders via Schwab Accounts & Trading API."""

    def __init__(self, auth: SchwabAuth):
        self.auth         = auth
        self.base         = CONFIG["trader_url"]
        self.account_hash = None
        self._get_account_hash()

    def _get_account_hash(self):
        """Schwab requires account hash (not account number) for all order calls."""
        try:
            resp = requests.get(
                f"{self.base}/accounts/accountNumbers",
                headers=self.auth.get_headers()
            )
            resp.raise_for_status()
            accounts = resp.json()
            if accounts:
                self.account_hash = accounts[0]["hashValue"]
                acct_num = accounts[0]["accountNumber"]
                log.info(f"Account: ...{acct_num[-4:]} "
                         f"(hash: {self.account_hash[:8]}...)")
            else:
                log.error("No accounts found")
        except Exception as e:
            log.error(f"Failed to get account hash: {e}")

    def place_option_order(self, option_symbol: str, instruction: str,
                            quantity: int, order_type: str = "MARKET",
                            price: float = None) -> str:
        """
        Places an option order.

        Args:
            option_symbol: Schwab OCC format e.g. "SPY   260602C00560000"
            instruction:   "BUY_TO_OPEN" or "SELL_TO_CLOSE"
            quantity:      number of contracts
            order_type:    "MARKET" or "LIMIT"
            price:         limit price (required for LIMIT orders)

        Returns:
            order_id string or None on failure
        """
        if not self.account_hash:
            log.error("No account hash — cannot place order")
            return None

        payload = {
            "orderType":    order_type,
            "session":      "NORMAL",
            "duration":     "DAY",
            "orderStrategyType": "SINGLE",
            "orderLegCollection": [{
                "orderLegType": "OPTION",
                "legId":        1,
                "instrument": {
                    "symbol":    option_symbol,
                    "assetType": "OPTION",
                },
                "instruction": instruction,
                "quantity":    quantity,
                "positionEffect": (
                    "OPENING" if "OPEN" in instruction else "CLOSING"),
            }],
        }

        if order_type == "LIMIT" and price:
            payload["price"] = str(round(price, 2))

        try:
            resp = requests.post(
                f"{self.base}/accounts/{self.account_hash}/orders",
                json=payload,
                headers={
                    **self.auth.get_headers(),
                    "Content-Type": "application/json",
                }
            )
            resp.raise_for_status()

            # Order ID is in the Location header
            location = resp.headers.get("Location", "")
            order_id = location.split("/")[-1] if location else "unknown"
            log.info(f"✅ Order placed: {instruction} {quantity}x "
                     f"{option_symbol} | Order ID: {order_id}")
            return order_id

        except requests.HTTPError as e:
            log.error(f"Order failed: {e.response.text[:300]}")
            return None
        except Exception as e:
            log.error(f"Order error: {e}")
            return None

    def get_order_status(self, order_id: str) -> dict:
        """Check status of a placed order."""
        try:
            resp = requests.get(
                f"{self.base}/accounts/{self.account_hash}/orders/{order_id}",
                headers=self.auth.get_headers()
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            log.error(f"Order status error: {e}")
            return {}


# ══════════════════════════════════════════════════════════════════
#  Options Symbol Builder
# ══════════════════════════════════════════════════════════════════
class OptionsHelper:

    @staticmethod
    def get_expiry_date() -> str:
        """Returns today's date if weekday, else next Monday. Format: YYYY-MM-DD"""
        today = date.today()
        if today.weekday() < 5:
            return today.strftime("%Y-%m-%d")
        days  = 1
        nxt   = today + timedelta(days=days)
        while nxt.weekday() >= 5:
            days += 1
            nxt = today + timedelta(days=days)
        return nxt.strftime("%Y-%m-%d")

    @staticmethod
    def round_strike(price: float, symbol: str) -> float:
        """SPX strikes in $5 increments, SPY in $1."""
        return round(price / 5) * 5 if symbol == "SPX" else round(price)

    @staticmethod
    def build_occ_symbol(symbol: str, expiry: str,
                          strike: float, right: str) -> str:
        """
        Builds Schwab/OCC option symbol format.
        Example: SPY   260602C00560000
          SPY   = underlying (6 chars, space-padded)
          260602 = expiry YYMMDD
          C      = Call (or P for Put)
          00560000 = strike × 1000, zero-padded to 8 digits

        Args:
            expiry: "YYYY-MM-DD"
            right:  "CALL" or "PUT"
        """
        # Parse expiry
        exp_dt    = datetime.strptime(expiry, "%Y-%m-%d")
        exp_str   = exp_dt.strftime("%y%m%d")

        # Pad symbol to 6 chars
        sym_pad   = symbol.ljust(6)

        # Right character
        right_chr = "C" if right == "CALL" else "P"

        # Strike: multiply by 1000, zero-pad to 8 digits
        strike_int = int(round(strike * 1000))
        strike_str = str(strike_int).zfill(8)

        occ = f"{sym_pad}{exp_str}{right_chr}{strike_str}"
        return occ


# ══════════════════════════════════════════════════════════════════
#  Technical Indicators
# ══════════════════════════════════════════════════════════════════
class Indicators:

    @staticmethod
    def ema(s, n): return s.ewm(span=n, adjust=False).mean()

    @staticmethod
    def rsi(s, n=14):
        d = s.diff()
        g = d.clip(lower=0).ewm(span=n, adjust=False).mean()
        l = (-d.clip(upper=0)).ewm(span=n, adjust=False).mean()
        return 100 - 100 / (1 + g / l.replace(0, np.nan))

    @staticmethod
    def atr(df, n=14):
        hl = df["high"] - df["low"]
        hc = (df["high"] - df["close"].shift()).abs()
        lc = (df["low"]  - df["close"].shift()).abs()
        return pd.concat([hl, hc, lc], axis=1).max(axis=1).ewm(span=n, adjust=False).mean()

    @staticmethod
    def vwap(df):
        tp = (df["high"] + df["low"] + df["close"]) / 3
        return (tp * df["volume"]).cumsum() / df["volume"].cumsum().replace(0, np.nan)

    @classmethod
    def compute(cls, df):
        df = df.copy()
        df["ema9"]       = cls.ema(df["close"], 9)
        df["ema21"]      = cls.ema(df["close"], 21)
        df["rsi"]        = cls.rsi(df["close"])
        df["atr"]        = cls.atr(df)
        df["vwap"]       = cls.vwap(df)
        df["ema_gap"]    = (df["ema9"] - df["ema21"]).abs()
        df["bull_cross"] = ((df["ema9"] > df["ema21"]) &
                            (df["ema9"].shift() <= df["ema21"].shift()))
        df["bear_cross"] = ((df["ema9"] < df["ema21"]) &
                            (df["ema9"].shift() >= df["ema21"].shift()))
        df["above_vwap"] = df["close"] > df["vwap"]
        return df


# ══════════════════════════════════════════════════════════════════
#  Signal Engine
# ══════════════════════════════════════════════════════════════════
class SignalEngine:

    @staticmethod
    def check(df) -> tuple:
        if len(df) < 25:
            return None, None
        last = df.iloc[-1]
        prev = df.iloc[-2]

        if last["ema_gap"] < CONFIG["ema_min_gap"]:
            return None, None

        vol_ok   = last["volume"] >= CONFIG["min_volume"]
        rsi_ok   = CONFIG["rsi_min"] < last["rsi"] < CONFIG["rsi_max"]
        bull_env = last["above_vwap"] and last["ema9"] > last["ema21"]
        bear_env = (not last["above_vwap"]) and last["ema9"] < last["ema21"]

        if last["bull_cross"] and rsi_ok and vol_ok:
            return "EMA_BULL_CROSS", "CALL"
        if bull_env and not last["bull_cross"] and last["rsi"] < 48 \
                and last["close"] > prev["close"] and vol_ok:
            return "RSI_PULLBACK_BULL", "CALL"
        if last["bear_cross"] and rsi_ok and vol_ok:
            return "EMA_BEAR_CROSS", "PUT"
        if bear_env and not last["bear_cross"] and last["rsi"] > 52 \
                and last["close"] < prev["close"] and vol_ok:
            return "RSI_PULLBACK_BEAR", "PUT"

        return None, None


# ══════════════════════════════════════════════════════════════════
#  Claude Advisor
# ══════════════════════════════════════════════════════════════════
class ClaudeAdvisor:

    def __init__(self, api_key, model):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model  = model
        log.info("Claude advisor ready.")

    def analyze(self, df, signal, symbol) -> dict:
        n    = CONFIG["claude_bars"]
        last = df.tail(n).iloc[-1]
        bars = []
        for _, r in df.tail(n).iterrows():
            bars.append({
                "t":    str(r.get("time", "")),
                "c":    round(float(r["close"]), 2),
                "v":    int(r.get("volume", 0)),
                "e9":   round(float(r["ema9"]),  2) if not pd.isna(r["ema9"])  else None,
                "e21":  round(float(r["ema21"]), 2) if not pd.isna(r["ema21"]) else None,
                "rsi":  round(float(r["rsi"]),   1) if not pd.isna(r["rsi"])   else None,
                "atr":  round(float(r["atr"]),   3) if not pd.isna(r["atr"])   else None,
                "vwap": round(float(r["vwap"]),  2) if not pd.isna(r["vwap"])  else None,
            })

        prompt = f"""5-min options scalp on {symbol}. Signal: {signal}
Price=${float(last['close']):.2f} EMA9={float(last['ema9']):.2f} EMA21={float(last['ema21']):.2f} RSI={float(last['rsi']):.1f} ATR={float(last['atr']):.3f} VWAP={float(last['vwap']):.2f}
vs VWAP: {"ABOVE" if float(last['close']) > float(last['vwap']) else "BELOW"}
Last {n} bars: {json.dumps(bars)}
Rules: CALL=bull, PUT=bear. Stop 10% underlying move. Trail 3%. Exit 15min before close.
JSON only: {{"decision":"BUY"or"SKIP","direction":"CALL"or"PUT"or null,"confidence":0-100,"reasoning":"2 sentences","entry":{float(last['close']):.2f},"stop":float,"target":float,"risk_reward":float}}"""

        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=CONFIG["claude_max_tokens"],
                messages=[{"role": "user", "content": prompt}]
            )
            raw = resp.content[0].text.strip()
            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"): raw = raw[4:]
            result = json.loads(raw.strip())
            log.info(f"Claude → {result.get('decision')} "
                     f"{result.get('direction')} "
                     f"({result.get('confidence')}%): "
                     f"{result.get('reasoning')}")
            return result
        except Exception as e:
            log.error(f"Claude error: {e}")
            return {"decision": "SKIP", "confidence": 0,
                    "direction": None, "reasoning": str(e)}


# ══════════════════════════════════════════════════════════════════
#  Trade Journal
# ══════════════════════════════════════════════════════════════════
class TradeJournal:

    def __init__(self, filepath, mode):
        self.filepath  = filepath
        self.mode      = mode        # "backtest", "shadow", "live"
        self.trades    = []
        self.open_trade= None

    def open(self, symbol, direction, underlying, strike, expiry,
             opt_symbol, bid, ask, mid, contracts, claude_data):
        cost = round(mid * contracts * 100, 2)
        self.open_trade = {
            "id":               len(self.trades) + 1,
            "mode":             self.mode.upper(),
            "timestamp_open":   datetime.now().isoformat(),
            "symbol":           symbol,
            "direction":        direction,
            "strike":           strike,
            "expiry":           expiry,
            "option_symbol":    opt_symbol,
            "underlying_entry": underlying,
            "bid_entry":        bid,
            "ask_entry":        ask,
            "fill_price":       mid,
            "contracts":        contracts,
            "total_cost":       cost,
            "claude_conf":      claude_data.get("confidence"),
            "claude_target":    claude_data.get("target"),
            "claude_reason":    claude_data.get("reasoning"),
            "status":           "OPEN",
            "pnl":              None,
        }
        tag = {"backtest": "📊", "shadow": "🔵", "live": "📤"}[self.mode]
        log.info(f"{tag} [{self.mode.upper()}] Trade opened:")
        log.info(f"   {direction} {symbol} ${strike} exp:{expiry}")
        log.info(f"   Bid:${bid:.2f} Ask:${ask:.2f} Fill:${mid:.2f} "
                 f"Cost:${cost:.2f}")

    def close(self, underlying_exit, bid, ask, mid, reason):
        if not self.open_trade:
            return 0
        t   = self.open_trade
        pnl = round((mid - t["fill_price"]) * t["contracts"] * 100, 2)
        t.update({
            "timestamp_close": datetime.now().isoformat(),
            "underlying_exit": underlying_exit,
            "bid_exit":        bid,
            "ask_exit":        ask,
            "exit_price":      mid,
            "pnl":             pnl,
            "exit_reason":     reason,
            "status":          "CLOSED",
        })
        self.trades.append(t)
        self.open_trade = None
        self._save()
        emoji = "✅" if pnl > 0 else "❌"
        log.info(f"{emoji} Trade closed: P&L ${pnl:+.2f} | {reason}")
        return pnl

    def summary(self):
        if not self.trades:
            log.info("No completed trades.")
            return
        df   = pd.DataFrame(self.trades)
        wins = df[df["pnl"] > 0]
        log.info("=" * 55)
        log.info(f"  SUMMARY [{self.mode.upper()}] — {len(df)} trades")
        log.info(f"  Win rate  : {len(wins)/len(df)*100:.0f}% ({len(wins)}/{len(df)})")
        log.info(f"  Total P&L : ${df['pnl'].sum():+.2f}")
        log.info(f"  Avg/trade : ${df['pnl'].mean():+.2f}")
        log.info(f"  Best      : ${df['pnl'].max():+.2f}")
        log.info(f"  Worst     : ${df['pnl'].min():+.2f}")
        log.info("=" * 55)

    def _save(self):
        with open(self.filepath, "w") as f:
            json.dump(self.trades, f, indent=2)


# ══════════════════════════════════════════════════════════════════
#  Main Trading Engine
# ══════════════════════════════════════════════════════════════════
class SchwabTradingEngine:
    """
    Core engine used by all three modes:
      backtest — replay historical bars, get real option quotes per signal
      shadow   — live bars, real quotes, log trades but no orders sent
      live     — live bars, real quotes, real orders placed
    """

    def __init__(self, auth: SchwabAuth, mode: str, symbol: str):
        self.auth    = auth
        self.mode    = mode
        self.symbol  = symbol
        self.mkt     = SchwabMarketData(auth)
        self.trader  = SchwabTrader(auth) if mode == "live" else None
        self.journal = TradeJournal(CONFIG["trades_file"], mode)
        self.claude  = None

        api_key = CONFIG["anthropic_api_key"]
        if api_key and CONFIG["require_claude"]:
            self.claude = ClaudeAdvisor(api_key, CONFIG["claude_model"])
        else:
            if not api_key:
                log.warning("No ANTHROPIC_API_KEY — Claude disabled.")
            CONFIG["require_claude"] = False

        # Position state
        self.in_trade         = False
        self.open_opt_symbol  = None
        self.open_entry_price = None
        self.open_direction   = None
        self.underlying_entry = None
        self.open_order_id    = None
        self.last_signal_time = None

    # ── Backtest ──────────────────────────────────────────────

    def run_backtest(self, days: int):
        """
        Fetches historical bars from Schwab, replays bar by bar.
        On each signal: fetches REAL option chain quote (current prices).
        Note: option quotes are current market prices, not historical —
        this is the best available without an expensive data provider.
        """
        df_full = self.mkt.get_price_history(self.symbol, days)
        if df_full.empty:
            log.error("No historical data received. Check authentication.")
            return

        log.info(f"Replaying {len(df_full)} bars...")
        log.info(f"NOTE: Option quotes are TODAY'S prices (real bid/ask)")
        log.info(f"      Underlying bars are from the past {days} days")
        log.info("-" * 60)

        for i in range(25, len(df_full)):
            window = Indicators.compute(df_full.iloc[:i+1].copy())
            bar    = window.iloc[-1]

            # Check exit
            if self.in_trade:
                self._check_exit_backtest(bar)

            if not self.in_trade:
                # Cooldown check
                if self.last_signal_time:
                    bar_time = bar["time"]
                    if isinstance(bar_time, str):
                        bar_time = pd.to_datetime(bar_time)
                    elapsed = (bar_time - self.last_signal_time).total_seconds()
                    if elapsed < CONFIG["signal_cooldown_min"] * 60:
                        continue

                signal, direction = SignalEngine.check(window)
                if signal:
                    log.info(f"⚡ [{bar['time']}] {signal} → {direction} "
                             f"| ${bar['close']:.2f} "
                             f"RSI:{bar['rsi']:.1f}")
                    self.last_signal_time = (
                        bar["time"] if not isinstance(bar["time"], str)
                        else pd.to_datetime(bar["time"]))
                    self._handle_signal(window, signal, direction, bar)

        # Close any open trade
        if self.in_trade and self.journal.open_trade:
            last = df_full.iloc[-1]
            # Get current exit quote
            quote = self._get_option_quote(direction=self.open_direction,
                                            underlying_price=float(last["close"]))
            if quote:
                self.journal.close(float(last["close"]),
                                   quote["bid"], quote["ask"],
                                   quote["mid"], "END_OF_BACKTEST")
            self.in_trade = False

        self.journal.summary()

    def _check_exit_backtest(self, bar):
        if not self.journal.open_trade:
            return
        t       = self.journal.open_trade
        current = float(bar["close"])
        move    = (current - t["underlying_entry"]) / t["underlying_entry"]
        if t["direction"] == "PUT":
            move = -move

        if move <= -CONFIG["stop_loss_pct"] or move >= CONFIG["trailing_stop_pct"] * 2:
            reason = "STOP_LOSS" if move <= -CONFIG["stop_loss_pct"] else "TARGET_HIT"
            quote  = self._get_option_quote(
                direction=t["direction"],
                underlying_price=current)
            if quote:
                self.journal.close(current, quote["bid"],
                                   quote["ask"], quote["mid"], reason)
            self.in_trade = False

    # ── Live / Shadow ─────────────────────────────────────────

    def run_live(self, poll_seconds: int = 60):
        """
        Polls Schwab for latest bars every poll_seconds.
        Schwab REST API doesn't have WebSocket streaming for bars,
        so we poll — 60 seconds is fine for 5-min bar strategy.
        """
        log.info(f"Live mode started. Polling every {poll_seconds}s...")
        log.info(f"Mode: {'🔵 SHADOW (no orders)' if self.mode == 'shadow' else '📤 LIVE (real orders)'}")

        while True:
            try:
                if not self._is_market_hours():
                    log.debug("Outside market hours — waiting...")
                    time.sleep(60)
                    continue

                if self._near_close() and self.in_trade:
                    log.info("Approaching close — exiting position.")
                    self._exit_position("NEAR_CLOSE")

                # Fetch latest bars
                df = self.mkt.get_price_history(self.symbol, days=2)
                if df.empty:
                    time.sleep(poll_seconds)
                    continue

                df = Indicators.compute(df)
                if len(df) < 25:
                    time.sleep(poll_seconds)
                    continue

                bar = df.iloc[-1]

                # Monitor open position
                if self.in_trade:
                    current = float(bar["close"])
                    move    = ((current - self.underlying_entry)
                               / self.underlying_entry)
                    if self.open_direction == "PUT":
                        move = -move
                    if move <= -CONFIG["stop_loss_pct"]:
                        self._exit_position("STOP_LOSS")
                    elif move >= CONFIG["trailing_stop_pct"] * 2:
                        self._exit_position("TARGET_HIT")

                # Check for new signal
                if not self.in_trade:
                    if self.last_signal_time:
                        elapsed = (datetime.now()
                                   - self.last_signal_time).total_seconds()
                        if elapsed < CONFIG["signal_cooldown_min"] * 60:
                            time.sleep(poll_seconds)
                            continue

                    signal, direction = SignalEngine.check(df)
                    if signal:
                        log.info(f"⚡ Signal: {signal} → {direction} "
                                 f"| ${bar['close']:.2f} "
                                 f"RSI:{bar['rsi']:.1f}")
                        self.last_signal_time = datetime.now()
                        self._handle_signal(df, signal, direction, bar)

                time.sleep(poll_seconds)

            except KeyboardInterrupt:
                log.info("Shutting down...")
                if self.in_trade:
                    self._exit_position("MANUAL_EXIT")
                self.journal.summary()
                break
            except Exception as e:
                log.error(f"Live loop error: {e}")
                time.sleep(30)

    # ── Signal handler (shared by all modes) ──────────────────

    def _handle_signal(self, df, signal, direction, bar):
        # Claude confirmation
        claude_data = {"decision": "BUY", "confidence": 100,
                       "direction": direction, "reasoning": "Rules only",
                       "target": None}

        if CONFIG["require_claude"] and self.claude:
            claude_data = self.claude.analyze(df, signal, self.symbol)
            if claude_data.get("decision") != "BUY":
                return
            if claude_data.get("confidence", 0) < CONFIG["claude_min_conf"]:
                return
            if claude_data.get("direction"):
                direction = claude_data["direction"]

        # Get real option quote
        underlying_price = float(bar["close"])
        quote = self._get_option_quote(direction, underlying_price)
        if not quote:
            log.warning("No option quote — skipping trade.")
            return

        if quote["mid"] > CONFIG["max_premium"]:
            log.warning(f"Premium ${quote['mid']:.2f} > max "
                        f"${CONFIG['max_premium']} — skipping.")
            return

        # Record and optionally place order
        self.journal.open(
            symbol=self.symbol, direction=direction,
            underlying=underlying_price,
            strike=quote["strike"],
            expiry=OptionsHelper.get_expiry_date(),
            opt_symbol=quote["symbol"],
            bid=quote["bid"], ask=quote["ask"], mid=quote["mid"],
            contracts=CONFIG["contracts"],
            claude_data=claude_data)

        self.open_opt_symbol  = quote["symbol"]
        self.open_entry_price = quote["mid"]
        self.open_direction   = direction
        self.underlying_entry = underlying_price
        self.in_trade         = True

        if self.mode == "live" and self.trader:
            order_id = self.trader.place_option_order(
                option_symbol=quote["symbol"],
                instruction="BUY_TO_OPEN",
                quantity=CONFIG["contracts"],
                order_type="LIMIT",
                price=quote["ask"],  # use ask for better fill probability
            )
            self.open_order_id = order_id

    def _exit_position(self, reason: str):
        if not self.in_trade:
            return

        # Get exit quote
        underlying_now = 0
        quote = None
        if self.open_direction:
            df = self.mkt.get_price_history(self.symbol, days=1)
            if not df.empty:
                underlying_now = float(df.iloc[-1]["close"])
            quote = self._get_option_quote(
                self.open_direction, underlying_now)

        if quote:
            self.journal.close(underlying_now, quote["bid"],
                               quote["ask"], quote["mid"], reason)
        else:
            self.journal.close(underlying_now, 0, 0, 0, reason)

        if self.mode == "live" and self.trader and self.open_opt_symbol:
            self.trader.place_option_order(
                option_symbol=self.open_opt_symbol,
                instruction="SELL_TO_CLOSE",
                quantity=CONFIG["contracts"],
                order_type="LIMIT",
                price=quote["bid"] if quote else None,
            )

        self.in_trade         = False
        self.open_opt_symbol  = None
        self.open_entry_price = None
        self.open_direction   = None
        self.underlying_entry = None

    def _get_option_quote(self, direction: str,
                           underlying_price: float) -> dict:
        """Get real bid/ask from Schwab option chain."""
        strike = OptionsHelper.round_strike(
            underlying_price + CONFIG["strike_offset"], self.symbol)
        expiry = OptionsHelper.get_expiry_date()
        right  = "CALL" if direction == "CALL" else "PUT"

        quote = self.mkt.get_option_chain(
            self.symbol, expiry, strike, right)

        if not quote:
            # Build OCC symbol as fallback identifier
            occ = OptionsHelper.build_occ_symbol(
                self.symbol, expiry, strike, right)
            log.warning(f"Chain lookup failed for {occ}")

        return quote if quote else None

    # ── Helpers ───────────────────────────────────────────────

    def _is_market_hours(self):
        now = datetime.now()
        o = now.replace(hour=CONFIG["market_open_hour"],
                        minute=CONFIG["market_open_min"], second=0)
        c = now.replace(hour=CONFIG["market_close_hour"],
                        minute=CONFIG["market_close_min"], second=0)
        return o <= now <= c and now.weekday() < 5

    def _near_close(self):
        now   = datetime.now()
        close = now.replace(hour=CONFIG["market_close_hour"],
                            minute=CONFIG["market_close_min"], second=0)
        return (close - now).total_seconds() < CONFIG["close_before_min"] * 60


# ══════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Schwab + Claude AI Options Scalping Bot")
    parser.add_argument("--setup",  action="store_true",
                        help="Authenticate with Schwab (run once per week)")
    parser.add_argument("--mode",   choices=["backtest", "shadow", "live"],
                        default="backtest")
    parser.add_argument("--symbol", default=CONFIG["underlying"],
                        help="SPY or SPX")
    parser.add_argument("--days",   type=int,
                        default=CONFIG["backtest_days"],
                        help="Days of history for backtest")
    args = parser.parse_args()

    CONFIG["underlying"] = args.symbol

    # Always initialize auth first
    auth = SchwabAuth()

    # Setup mode — just authenticate and exit
    if args.setup:
        auth.initial_auth()
        return

    # Verify we have credentials configured
    if CONFIG["app_key"] == "YOUR-APP-KEY-HERE":
        print("\n❌ ERROR: App credentials not configured.")
        print("   Set environment variables:")
        print("   export SCHWAB_APP_KEY='your-key'")
        print("   export SCHWAB_APP_SECRET='your-secret'")
        print("   Then run: python3.11 schwab_trader.py --setup")
        sys.exit(1)

    if not auth.access_token:
        print("\n❌ ERROR: Not authenticated.")
        print("   Run: python3.11 schwab_trader.py --setup")
        sys.exit(1)

    log.info("=" * 60)
    log.info(f"  Schwab + Claude Options Bot")
    log.info(f"  Symbol : {CONFIG['underlying']} | Mode: {args.mode.upper()}")
    log.info(f"  Claude : {CONFIG['require_claude']}")
    log.info(f"  Stop   : {CONFIG['stop_loss_pct']*100:.0f}% | "
             f"Trail: {CONFIG['trailing_stop_pct']*100:.0f}%")
    log.info("=" * 60)

    engine = SchwabTradingEngine(auth, args.mode, args.symbol)

    if args.mode == "backtest":
        log.info(f"Running backtest on last {args.days} days...")
        engine.run_backtest(args.days)

    elif args.mode in ("shadow", "live"):
        if not engine._is_market_hours():
            log.warning("⚠️  Market is currently closed.")
            log.warning("   Run during 9:30 AM - 4:00 PM ET on weekdays.")
            log.warning("   Starting anyway — will wait for market open...")
        engine.run_live()


if __name__ == "__main__":
    main()
