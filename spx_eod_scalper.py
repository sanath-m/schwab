"""
╔══════════════════════════════════════════════════════════════════╗
║   SPX End-of-Day Scalper — Last 15 Minutes                       ║
║   3:45 PM - 4:00 PM ET only                                      ║
║   Max $40/trade, strict stop loss, profit-based continuation     ║
╚══════════════════════════════════════════════════════════════════╝

STRATEGY:
  • Only trades SPX in the last 15 minutes (3:45-4:00 PM ET)
  • Uses 1-min bars for fast signal detection
  • Direction: SPY/QQQ momentum + SPX EMA crossover
  • Max $40 per trade (controls position size via strike selection)
  • Hard stop loss: exit immediately when stop hit
  • Profit continuation: if trade profits, reset budget and allow another
  • Max loss for session: $40 (first trade budget only, no adding to losers)

ENTRY SIGNALS (must have 2+ of):
  1. Price above/below EMA8 on 1-min bars
  2. RSI momentum (>55 CALL, <45 PUT)
  3. Volume surge (>1.5x average)
  4. Last candle body ≥ 60% of range (conviction)

STOP LOSS:
  • Hard stop: underlying moves against entry by ATR × 0.5
  • Option premium drops below 50% of entry (e.g. paid $0.30 → stop at $0.15)
  • No exceptions — exits immediately via market order

BUDGET:
  • Start with $40
  • If trade loses: session over (no more trades)
  • If trade wins: add profit to budget, allow next trade
  • Example: Start $40, win $60 → new budget $100, can trade again
"""

import os
import sys
import json
import math
import time
import logging
import requests
import base64
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, date
from pathlib import Path

# ══════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════
CONFIG = {
    # Schwab API
    "app_key":    os.getenv("SCHWAB_APP_KEY",    ""),
    "app_secret": os.getenv("SCHWAB_APP_SECRET", ""),
    "token_file": str(Path.home() / "Trading" / "schwab_tokens.json"),
    "market_url": "https://api.schwabapi.com/marketdata/v1",
    "trader_url": "https://api.schwabapi.com/trader/v1",
    "token_url":  "https://api.schwabapi.com/v1/oauth/token",

    # Trading window
    "window_start_hour": 15,   # 3:45 PM ET
    "window_start_min":  45,
    "window_end_hour":   15,   # 3:59 PM ET (no new entries after this)
    "window_end_min":    59,   # new entries stop at 3:58 to allow last candle to play

    # Risk
    "starting_budget":   40.0,  # $40 max loss for the session
    "max_premium":       0.40,  # $0.40/contract × 100 = $40 max cost
    "stop_pct_premium":  0.50,  # exit if option loses 50% of value
    "stop_atr_mult":     0.5,   # exit if underlying moves 0.5 × ATR against us

    # Signal
    "bar_freq_min":      1,     # 1-minute bars
    "bar_days":          1,     # only today's bars needed
    "min_rsi_call":      52,
    "min_rsi_put":       48,    # RSI < 48 for PUT
    "min_vol_ratio":     1.3,   # volume vs 20-bar avg
    "min_body_pct":      0.55,  # candle body must be 55%+ of range

    # Monitor
    "scan_interval_sec": 15,    # poll every 15 seconds — 1-min bars move fast
    "log_file":          "spx_eod_scalper.log",
    "trades_file":       "spx_eod_trades.json",
    "commission_per_contract": 0.65,  # Schwab charges $0.65/contract/side
    "min_net_profit":    3.00,   # skip trades where max realistic gain < $3 after commission
    "min_premium":       0.20,   # never buy options below $0.20 (no delta, wide spread)
    "max_otm_points":    5,      # max points OTM from ATM strike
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
#  Auth
# ══════════════════════════════════════════════════════════════════
class SchwabAuth:
    def __init__(self):
        self.app_key    = CONFIG["app_key"]
        self.app_secret = CONFIG["app_secret"]
        self.token_file = Path(CONFIG["token_file"])
        self.access_token  = None
        self.refresh_token = None
        self.token_expiry  = None
        self._load()

    def _load(self):
        if not self.token_file.exists():
            log.error("No token file. Run schwab_auth.py first.")
            sys.exit(1)
        data = json.loads(self.token_file.read_text())
        self.access_token  = data.get("access_token")
        self.refresh_token = data.get("refresh_token")
        exp = data.get("token_expiry")
        if exp:
            self.token_expiry = datetime.fromisoformat(exp)
        if self.token_expiry and datetime.now() >= self.token_expiry:
            self._refresh()
        else:
            log.info("Tokens loaded.")

    def _refresh(self):
        b64  = base64.b64encode(
            f"{self.app_key}:{self.app_secret}".encode()).decode()
        resp = requests.post(
            CONFIG["token_url"],
            headers={"Authorization": f"Basic {b64}",
                     "Content-Type":  "application/x-www-form-urlencoded"},
            data={"grant_type":    "refresh_token",
                  "refresh_token": self.refresh_token},
        )
        if resp.status_code == 200:
            d = resp.json()
            self.access_token = d["access_token"]
            self.token_expiry = datetime.now() + timedelta(seconds=d.get("expires_in", 1800))
            saved = {"access_token": self.access_token,
                     "refresh_token": self.refresh_token,
                     "token_expiry":  self.token_expiry.isoformat()}
            self.token_file.write_text(json.dumps(saved, indent=2))
            log.info("🔄 Token refreshed.")
        else:
            log.error(f"Token refresh failed: {resp.text[:200]}")

    def get_headers(self):
        if self.token_expiry and datetime.now() >= self.token_expiry - timedelta(minutes=2):
            self._refresh()
        return {"Authorization": f"Bearer {self.access_token}",
                "Accept": "application/json"}


# ══════════════════════════════════════════════════════════════════
#  Market Data
# ══════════════════════════════════════════════════════════════════
def fetch_spx_bars(auth: SchwabAuth, minutes: int = 30) -> pd.DataFrame:
    """Fetch last N minutes of 1-min SPX bars."""
    now_utc = datetime.utcnow()
    end_ms  = int(now_utc.timestamp() * 1000)
    try:
        resp = requests.get(
            f"{CONFIG['market_url']}/pricehistory",
            params={
                "symbol":        "$SPX",
                "periodType":    "day",
                "period":        1,
                "frequencyType": "minute",
                "frequency":     1,
                "endDate":       end_ms,
                "needExtendedHoursData": False,
            },
            headers=auth.get_headers(),
            timeout=10,
        )
        if resp.status_code != 200:
            log.error(f"Bar fetch error: {resp.status_code}")
            return pd.DataFrame()

        candles = resp.json().get("candles", [])
        if not candles:
            return pd.DataFrame()

        df = pd.DataFrame(candles)
        df["time"] = (pd.to_datetime(df["datetime"], unit="ms", utc=True)
                      .dt.tz_convert("America/New_York")
                      .dt.tz_localize(None))
        df = df.astype({"open": float, "high": float,
                        "low": float, "close": float, "volume": float})

        # Drop incomplete current bar (< 1 min old)
        now_et  = datetime.utcnow() - timedelta(hours=4)
        last_ts = df.iloc[-1]["time"]
        if (now_et - last_ts).total_seconds() < 60:
            df = df.iloc[:-1]

        return df.tail(minutes).reset_index(drop=True)

    except Exception as e:
        log.error(f"fetch_spx_bars error: {e}")
        return pd.DataFrame()


def get_spx_quote(auth: SchwabAuth) -> dict:
    """Get current SPX price."""
    try:
        resp = requests.get(
            f"{CONFIG['market_url']}/quotes",
            params={"symbols": "$SPX", "fields": "quote"},
            headers=auth.get_headers(),
            timeout=5,
        )
        q = resp.json().get("$SPX", {}).get("quote", {})
        return {
            "last": float(q.get("lastPrice", q.get("last", 0))),
            "bid":  float(q.get("bidPrice",  q.get("bid",  0))),
            "ask":  float(q.get("askPrice",  q.get("ask",  0))),
            "low":  float(q.get("lowPrice",  q.get("low",  0))),
            "high": float(q.get("highPrice", q.get("high", 0))),
        }
    except Exception as e:
        log.error(f"SPX quote error: {e}")
        return {}


def get_option_quote(auth: SchwabAuth, direction: str,
                     spx_price: float, budget: float) -> dict:
    """
    Find the best SPX option within budget.
    SPX strikes in $5 increments, 0DTE only.
    Selects strike that gives max contracts within budget.
    """
    expiry    = date.today().strftime("%Y-%m-%d")
    right     = "CALL" if direction == "CALL" else "PUT"
    atm       = round(spx_price / 5) * 5
    max_prem  = budget / 100   # e.g. $40 budget → $0.40 max premium

    try:
        resp = requests.get(
            f"{CONFIG['market_url']}/chains",
            params={
                "symbol":        "$SPX",
                "contractType":  right,
                "strikeCount":   10,
                "strategy":      "SINGLE",
                "fromDate":      expiry,
                "toDate":        expiry,
            },
            headers=auth.get_headers(),
            timeout=10,
        )
        if resp.status_code != 200:
            log.error(f"Option chain error: {resp.status_code}")
            return {}

        chain   = resp.json()
        map_key = "callExpDateMap" if right == "CALL" else "putExpDateMap"
        exp_map = chain.get(map_key, {})
        if not exp_map:
            log.warning("Empty option chain for SPX")
            return {}

        target_key = next((k for k in exp_map if expiry in k), None)
        if not target_key:
            log.warning(f"No expiry key for {expiry}")
            return {}

        strikes = exp_map[target_key]
        candidates = []

        for s_str, opts in strikes.items():
            if not opts: continue
            opt  = opts[0]
            bid  = float(opt.get("bid",  0) or 0)
            ask  = float(opt.get("ask",  0) or 0)
            mark = float(opt.get("mark", 0) or 0)

            if bid > 0 and ask > 0:
                mid = round((bid + ask) / 2, 2)
            elif mark > 0:
                mid = mark
            else:
                continue

            if mid < CONFIG["min_premium"] or mid > max_prem:
                continue

            s_price = float(s_str)
            # Distance from ATM
            otm_dist = abs(s_price - atm)
            contracts = int(budget / (mid * 100))
            if contracts < 1:
                continue

            candidates.append({
                "symbol":    opt.get("symbol", ""),
                "strike":    s_price,
                "bid":       bid,
                "ask":       ask,
                "mid":       mid,
                "otm_dist":  otm_dist,
                "contracts": contracts,
                "total_cost":round(contracts * mid * 100, 2),
                "delta":     float(opt.get("delta", 0) or 0),
            })

        if not candidates:
            log.warning(f"No SPX options within ${max_prem:.2f} budget")
            return {}

        # Sort by closest to ATM — max 5pts OTM, max 3 contracts
        candidates.sort(key=lambda x: x["otm_dist"])
        close = [c for c in candidates if c["otm_dist"] <= 5]
        if close:
            candidates = close

        # Prefer strikes within 5 points OTM (no deep OTM lottery tickets)
        close_candidates = [c for c in candidates if c["otm_dist"] <= 5]
        if close_candidates:
            candidates = close_candidates

        # Cap at 3 contracts max — avoid over-leveraging with cheap OTM
        for c in candidates:
            c["contracts"] = min(c["contracts"], 3)
            c["total_cost"] = round(c["contracts"] * c["mid"] * 100, 2)
        candidates = [c for c in candidates if c["contracts"] >= 1]

        if not candidates:
            log.warning(f"No suitable SPX options (all too far OTM or too expensive)")
            return {}

        best = candidates[0]
        comm_est = round(CONFIG["commission_per_contract"] * best["contracts"] * 2, 2)
        log.info(f"  SPX {right} ${best['strike']:.0f} | "
                 f"Bid:${best['bid']:.2f} Ask:${best['ask']:.2f} "
                 f"Mid:${best['mid']:.2f} | "
                 f"{best['contracts']} contract(s) = ${best['total_cost']:.2f} "
                 f"(+${comm_est:.2f} commission = "
                 f"${round(best['total_cost']+comm_est, 2):.2f} all-in)")
        return best

    except Exception as e:
        log.error(f"get_option_quote error: {e}")
        return {}


# ══════════════════════════════════════════════════════════════════
#  Signal Detection — 1-min bars
# ══════════════════════════════════════════════════════════════════
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema8"]  = df["close"].ewm(span=8,  adjust=False).mean()
    df["ema13"] = df["close"].ewm(span=13, adjust=False).mean()

    d  = df["close"].diff()
    g  = d.clip(lower=0).ewm(span=14, adjust=False, min_periods=5).mean()
    l  = (-d.clip(upper=0)).ewm(span=14, adjust=False, min_periods=5).mean()
    df["rsi"] = 100 - 100 / (1 + g / l.replace(0, np.nan))
    df["rsi"] = df["rsi"].fillna(50)

    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift()).abs()
    lc = (df["low"]  - df["close"].shift()).abs()
    df["atr"]      = pd.concat([hl, hc, lc], axis=1).max(axis=1).ewm(
                         span=10, adjust=False).mean()
    df["vol_avg"]  = df["volume"].rolling(20, min_periods=5).mean()
    df["vol_ratio"]= df["volume"] / df["vol_avg"].replace(0, np.nan)
    df["body"]     = (df["close"] - df["open"]).abs()
    df["range"]    = (df["high"]  - df["low"]).replace(0, np.nan)
    df["body_pct"] = df["body"] / df["range"]
    return df


def detect_signal(df: pd.DataFrame) -> str | None:
    """
    Returns 'CALL', 'PUT', or None.

    Requires at least 2 of 4 conditions:
    1. Price above/below EMA8
    2. RSI momentum
    3. Volume surge
    4. Strong candle body
    Plus: last candle must close in direction (green for CALL, red for PUT)
    """
    if len(df) < 10:
        return None

    last = df.iloc[-1]
    prev = df.iloc[-2]

    price    = float(last["close"])
    ema8     = float(last["ema8"])
    ema13    = float(last["ema13"])
    rsi      = float(last["rsi"])
    vol_r    = float(last.get("vol_ratio", 1.0))
    body_pct = float(last.get("body_pct", 0.5))
    atr      = float(last["atr"])

    if pd.isna(rsi) or rsi < 1: rsi = 50
    if pd.isna(vol_r): vol_r = 1.0

    bull_candle = float(last["close"]) > float(last["open"])
    bear_candle = float(last["close"]) < float(last["open"])

    # CALL conditions
    c1_bull = price > ema8 and ema8 > ema13          # above both EMAs
    c2_bull = rsi > CONFIG["min_rsi_call"]           # RSI bullish
    c3_bull = vol_r >= CONFIG["min_vol_ratio"]       # volume surge
    c4_bull = body_pct >= CONFIG["min_body_pct"] and bull_candle  # strong green candle

    # PUT conditions
    c1_bear = price < ema8 and ema8 < ema13          # below both EMAs
    c2_bear = rsi < CONFIG["min_rsi_put"]            # RSI bearish
    c3_bear = vol_r >= CONFIG["min_vol_ratio"]       # volume surge
    c4_bear = body_pct >= CONFIG["min_body_pct"] and bear_candle  # strong red candle

    bull_score = sum([c1_bull, c2_bull, c3_bull, c4_bull])
    bear_score = sum([c1_bear, c2_bear, c3_bear, c4_bear])

    log.info(f"  Signal check: price=${price:.2f} EMA8={ema8:.2f} EMA13={ema13:.2f} "
             f"RSI={rsi:.0f} Vol={vol_r:.1f}x body={body_pct:.0%} ATR={atr:.2f}")
    log.info(f"  CALL score: {bull_score}/4 "
             f"[EMA:{c1_bull} RSI:{c2_bull} Vol:{c3_bull} Body:{c4_bull}]")
    log.info(f"  PUT  score: {bear_score}/4 "
             f"[EMA:{c1_bear} RSI:{c2_bear} Vol:{c3_bear} Body:{c4_bear}]")

    # Need at least 2 conditions AND must close in the right direction
    if bull_score >= 2 and bull_candle and bull_score > bear_score:
        return "CALL"
    if bear_score >= 2 and bear_candle and bear_score > bull_score:
        return "PUT"

    return None


# ══════════════════════════════════════════════════════════════════
#  Position Monitor
# ══════════════════════════════════════════════════════════════════
def check_exit(auth: SchwabAuth, pos: dict, df: pd.DataFrame) -> str | None:
    """
    Returns exit reason or None.
    Checks:
      1. Stop on underlying (ATR-based from entry)
      2. Stop on option premium (50% loss)
      3. Near market close (3:59 PM)
      4. Reversal signal on 1-min bars
    """
    now     = datetime.now()
    # Hard close at 3:59 PM
    if now.hour == 15 and now.minute >= 59 and now.second >= 45:
        return "HARD_CLOSE_3:59:45"
    if now.hour >= 16:
        return "MARKET_CLOSE"

    # Get current SPX quote
    q = get_spx_quote(auth)
    if not q or not q.get("last"):
        return None

    current  = q["last"]
    low      = q["low"]    # intraday low for CALL stop check
    high     = q["high"]   # intraday high for PUT stop check
    entry_px = pos["entry_underlying"]
    stop_px  = pos["stop_price"]
    direction= pos["direction"]
    entry_opt= pos["entry_premium"]

    # 1. Underlying stop — use CURRENT price only (intraday high from Schwab
    #    is unreliable — returns prior-day high for indices like SPX)
    if direction == "CALL" and current <= stop_px:
        return f"STOP_LOSS (last=${current:.2f} ≤ stop=${stop_px:.2f})"
    if direction == "PUT"  and current >= stop_px:
        return f"STOP_LOSS (last=${current:.2f} ≥ stop=${stop_px:.2f})"

    # 2. Get option current price
    try:
        opt_resp = requests.get(
            f"{CONFIG['market_url']}/quotes",
            params={"symbols": pos["opt_symbol"], "fields": "quote"},
            headers=auth.get_headers(), timeout=5,
        )
        oq = opt_resp.json().get(pos["opt_symbol"], {}).get("quote", {})
        bid = float(oq.get("bidPrice", oq.get("bid", 0)) or 0)
        ask = float(oq.get("askPrice", oq.get("ask", 0)) or 0)
        if bid > 0 and ask > 0:
            opt_mid = round((bid + ask) / 2, 2)
        else:
            opt_mid = None
    except Exception:
        opt_mid = None

    # Option premium stop: exit if lost 50% of entry value
    if opt_mid is not None and opt_mid < entry_opt * CONFIG["stop_pct_premium"]:
        return f"OPTION_STOP (premium ${opt_mid:.2f} < 50% of ${entry_opt:.2f})"

    # 3. Weak candle reversal — exit if last candle is against us with momentum
    if len(df) >= 3:
        last2 = df.iloc[-1]
        last3 = df.iloc[-2]
        if direction == "CALL":
            # Two consecutive red candles after entry = exit
            red1 = float(last2["close"]) < float(last2["open"])
            red2 = float(last3["close"]) < float(last3["open"])
            if red1 and red2 and float(last2["close"]) < float(last2["ema8"]):
                return "REVERSAL_SIGNAL (2 red candles below EMA8)"
        else:
            # Two consecutive green candles after entry = exit
            grn1 = float(last2["close"]) > float(last2["open"])
            grn2 = float(last3["close"]) > float(last3["open"])
            if grn1 and grn2 and float(last2["close"]) > float(last2["ema8"]):
                return "REVERSAL_SIGNAL (2 green candles above EMA8)"

    return None


# ══════════════════════════════════════════════════════════════════
#  Place / Close Orders
# ══════════════════════════════════════════════════════════════════
def get_account_hash(auth: SchwabAuth) -> str:
    try:
        resp = requests.get(
            f"{CONFIG['trader_url']}/accounts/accountNumbers",
            headers=auth.get_headers(), timeout=10
        )
        accts = resp.json()
        return accts[0]["hashValue"] if accts else ""
    except Exception as e:
        log.error(f"Account hash error: {e}")
        return ""


def round_to_nickel(price: float, direction: str = "down") -> float:
    """
    Round option price to nearest $0.05 increment.
    Schwab rejects orders not in $0.05 multiples for SPX options.
    direction='down' → floor to nickel (use for sells — gets bid or better)
    direction='up'   → ceil  to nickel (use for buys  — ensures fill)
    """
    if direction == "down":
        return round(math.floor(price * 20) / 20, 2)
    else:
        return round(math.ceil(price * 20) / 20, 2)


def place_order(auth: SchwabAuth, acct_hash: str,
                opt_symbol: str, instruction: str,
                quantity: int, price: float = None) -> str:
    is_close = "CLOSE" in instruction

    # Round price to $0.05 increment — Schwab requirement for SPX options
    if price:
        rounded = round_to_nickel(price, direction="down" if is_close else "up")
        if rounded != price:
            log.info(f"  Price rounded ${price:.2f} → ${rounded:.2f} "
                     f"($0.05 increment)")
        price = rounded

    payload = {
        "orderType":  "LIMIT" if price else "MARKET",
        "session":    "NORMAL", "duration": "DAY",
        "orderStrategyType": "SINGLE",
        "orderLegCollection": [{
            "orderLegType": "OPTION",
            "legId": 1,
            "instrument": {"symbol": opt_symbol, "assetType": "OPTION"},
            "instruction": instruction,
            "quantity": quantity,
            "positionEffect": "CLOSING" if is_close else "OPENING",
        }],
    }
    if price:
        payload["price"] = str(price)

    url     = f"{CONFIG['trader_url']}/accounts/{acct_hash}/orders"
    headers = {**auth.get_headers(), "Content-Type": "application/json"}
    log.info(f"  Placing {instruction} {quantity}x {opt_symbol} "
             f"@ ${price:.2f} ({'LIMIT' if price else 'MARKET'})")

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=10)

        if resp.status_code in (200, 201):
            order_id = resp.headers.get("Location", "").split("/")[-1]
            log.info(f"✅ Order: {instruction} {quantity}x {opt_symbol} "
                     f"@ ${price:.2f} | ID:{order_id}")
            return order_id

        log.error(f"❌ Order FAILED: {instruction} {quantity}x {opt_symbol} "
                  f"@ ${price:.2f}")
        log.error(f"   HTTP {resp.status_code}: {resp.text[:400]}")

        # For close orders: retry as MARKET order if limit failed
        if is_close and price:
            log.warning("   Retrying close as MARKET order...")
            payload["orderType"] = "MARKET"
            del payload["price"]
            resp2 = requests.post(url, json=payload, headers=headers, timeout=10)
            if resp2.status_code in (200, 201):
                order_id = resp2.headers.get("Location", "").split("/")[-1]
                log.info(f"✅ MARKET close order placed | ID:{order_id}")
                return order_id
            log.error(f"❌ MARKET close also failed: "
                      f"{resp2.status_code} {resp2.text[:200]}")
            log.error("   ⚠️  MANUAL CLOSE REQUIRED in Schwab app!")
        return ""

    except Exception as e:
        log.error(f"❌ Order exception: {e}")
        if is_close:
            log.error("   ⚠️  MANUAL CLOSE REQUIRED in Schwab app!")
        return ""


# ══════════════════════════════════════════════════════════════════
#  Main Scalper
# ══════════════════════════════════════════════════════════════════
class SPXEODScalper:

    def __init__(self, mode: str):
        self.mode       = mode
        self.auth       = SchwabAuth()
        self.acct_hash  = get_account_hash(self.auth) if mode == "live" else "SHADOW"
        self.budget     = CONFIG["starting_budget"]
        self.session_pnl= 0.0
        self.trades     = []
        self.position      = None   # active position dict or None
        self.entry_bar_time = None
        self.last_exit_time = None  # cooldown between trades
        self.last_direction = None

        log.info("=" * 60)
        log.info("  SPX End-of-Day Scalper")
        log.info(f"  Mode        : {'🔵 SHADOW' if mode=='shadow' else '🔴 LIVE'}")
        log.info(f"  Window      : 3:45 PM - 4:00 PM ET")
        log.info(f"  Starting $  : ${self.budget:.2f}")
        log.info(f"  Stop        : 50% option premium loss OR ATR stop")
        log.info(f"  Max loss    : ${CONFIG['starting_budget']:.2f} (first trade)")
        log.info("=" * 60)

    def run(self):
        """Main loop — waits for 3:45 PM then starts scalping."""
        while True:
            now = datetime.now()

            # Wait for window
            window_start = now.replace(
                hour=CONFIG["window_start_hour"],
                minute=CONFIG["window_start_min"],
                second=0)
            window_end = now.replace(
                hour=CONFIG["window_end_hour"],
                minute=CONFIG["window_end_min"],
                second=0)

            if now < window_start:
                wait = (window_start - now).total_seconds()
                log.info(f"⏳ Waiting for 3:45 PM... ({wait/60:.1f} min)")
                time.sleep(min(wait, 60))
                continue

            if now > window_end:
                if self.position:
                    log.info("🕐 3:59 PM — force closing position")
                    self._close_position("HARD_CLOSE_3:59:45", 0)
                log.info("📊 Session complete")
                self._print_summary()
                break

            # Budget exhausted
            if self.budget <= 0 and not self.position:
                log.info(f"💸 Budget exhausted (${self.budget:.2f}) — session over")
                self._print_summary()
                break

            # Monitor open position
            if self.position:
                self._monitor()
                time.sleep(CONFIG["scan_interval_sec"])
                continue

            # Look for entry
            self._scan_for_entry()
            time.sleep(CONFIG["scan_interval_sec"])

    def _scan_for_entry(self):
        now = datetime.now()
        log.info(f"🔍 Scanning SPX... "
                 f"[{now.strftime('%H:%M:%S')}] "
                 f"Budget: ${self.budget:.2f}")

        # No new entries after 3:58:30 — not enough time for trade to develop
        if now.hour == 15 and now.minute >= 59:
            log.info("⏰ 3:59 PM — no new entries (monitoring only)")
            return
        if now.hour == 15 and now.minute == 58 and now.second >= 30:
            log.info("⏰ 3:58:30 — too late for new entry")
            return

        # Cooldown — wait 20s after any exit before re-entering
        if self.last_exit_time:
            secs = (datetime.now() - self.last_exit_time).total_seconds()
            if secs < 20:
                log.info(f"  ⏳ Cooldown {secs:.0f}s / 20s")
                return

        # Fetch 1-min bars
        df = fetch_spx_bars(self.auth, minutes=30)
        if df.empty or len(df) < 10:
            log.info("  Not enough bars")
            return

        df = compute_indicators(df)

        # Detect signal
        signal = detect_signal(df)
        if not signal:
            log.info("  No signal")
            return

        last = df.iloc[-1]
        atr  = float(last["atr"])
        price= float(last["close"])

        log.info(f"⚡ SIGNAL: SPX {signal} @ ${price:.2f}")

        # Get option quote within budget
        quote = get_option_quote(self.auth, signal, price, self.budget)
        if not quote:
            log.warning("  No option within budget — skip")
            return

        # Calculate stop price on underlying
        if signal == "CALL":
            stop_price = round(price - atr * CONFIG["stop_atr_mult"], 2)
            t1         = round(price + atr * 1.0, 2)
            t2         = round(price + atr * 2.0, 2)
        else:
            stop_price = round(price + atr * CONFIG["stop_atr_mult"], 2)
            t1         = round(price - atr * 1.0, 2)
            t2         = round(price - atr * 2.0, 2)

        total_cost = quote["total_cost"]
        contracts  = quote["contracts"]

        log.info(
            f"\n"
            f"  ┌─ 🟢 {'[SHADOW] ' if self.mode=='shadow' else ''}SPX {signal} ENTRY\n"
            f"  │  SPX price   : ${price:.2f}\n"
            f"  │  Strike      : ${quote['strike']:.0f}\n"
            f"  │  Premium     : ${quote['mid']:.2f} × {contracts} = ${total_cost:.2f}\n"
            f"  │  Stop price  : ${stop_price:.2f} (ATR=${atr:.2f})\n"
            f"  │  T1          : ${t1:.2f}\n"
            f"  │  T2          : ${t2:.2f}\n"
            f"  │  Budget left : ${self.budget:.2f} → ${self.budget - total_cost:.2f}\n"
            f"  └─────────────────────────────────────────"
        )

        # Buy at ask rounded up to nearest $0.05 — guarantees fill
        buy_price = round_to_nickel(quote["ask"], direction="up")
        if self.mode == "live":
            order_id = place_order(
                self.auth, self.acct_hash,
                quote["symbol"], "BUY_TO_OPEN",
                contracts, price=buy_price
            )
            entry_fill = buy_price
        else:
            order_id   = "SHADOW"
            entry_fill = buy_price

        self.position = {
            "direction":        signal,
            "opt_symbol":       quote["symbol"],
            "strike":           quote["strike"],
            "contracts":        contracts,
            "entry_premium":    quote["mid"],   # mid for reference
            "entry_fill":       entry_fill,     # actual fill at ask
            "entry_underlying": price,
            "stop_price":       stop_price,
            "target_1":         t1,
            "target_2":         t2,
            "total_cost":       round(entry_fill * contracts * 100, 2),
            "entry_time":       datetime.now(),
            "order_id":         order_id,
            "t1_hit":           False,
        }
        self.budget -= self.position["total_cost"]
        self.entry_bar_time = datetime.now()

    def _monitor(self):
        if not self.position:
            return

        pos     = self.position
        now     = datetime.now()
        elapsed = (now - pos["entry_time"]).total_seconds()

        # Only fetch fresh 1-min bars every 60s (expensive API call)
        # Quote polling happens every 15s (fast)
        last_bar_fetch = getattr(self, "_last_bar_fetch", None)
        if last_bar_fetch is None or (now - last_bar_fetch).total_seconds() >= 60:
            df = fetch_spx_bars(self.auth, minutes=15)
            if not df.empty:
                df = compute_indicators(df)
                self._last_bars = df
            self._last_bar_fetch = now
        else:
            df = getattr(self, "_last_bars", pd.DataFrame())

        # Check exit conditions (uses live quote internally)
        exit_reason = check_exit(self.auth, pos, df if not df.empty else pd.DataFrame())
        if exit_reason:
            opt_price = self._get_current_opt_price(pos["opt_symbol"])
            self._close_position(exit_reason, opt_price)
            return

        # Log current P&L
        q = get_spx_quote(self.auth)
        if q and q.get("last"):
            current = q["last"]
            entry   = pos["entry_underlying"]
            move    = (current - entry) if pos["direction"] == "CALL" else (entry - current)
            move_pct= move / entry * 100

            opt_price = self._get_current_opt_price(pos["opt_symbol"])
            if opt_price:
                opt_pnl  = round((opt_price - pos["entry_premium"]) * pos["contracts"] * 100, 2)
                pnl_sign = "+" if opt_pnl >= 0 else ""
            else:
                opt_pnl  = 0
                pnl_sign = ""

            # Target progress
            t1    = pos["target_1"]
            t2    = pos["target_2"]
            stop  = pos["stop_price"]
            dist_t1 = (t1 - current) if pos["direction"] == "CALL" else (current - t1)
            dist_stop = (current - stop) if pos["direction"] == "CALL" else (stop - current)

            direction_arrow = "↑" if pos["direction"] == "CALL" else "↓"

            log.info(
                f"\n"
                f"  ┌─ 📊 SPX {pos['direction']} ${pos['strike']:.0f} "
                f"({elapsed:.0f}s held)\n"
                f"  │  SPX: entry=${entry:.2f} → now=${current:.2f} "
                f"{direction_arrow} ({move_pct:+.2f}%)\n"
                f"  │  Option P&L : {pnl_sign}${abs(opt_pnl):.2f} "
                f"(entry:${pos['entry_premium']:.2f} "
                f"now:${opt_price:.2f})\n" if opt_price else
                f"  │  Option P&L : calculating...\n"
                f"  │  T1: ${t1:.2f} ({'+' if dist_t1>=0 else ''}"
                f"${dist_t1:.2f} {'to go' if dist_t1>0 else 'REACHED ✅'})\n"
                f"  │  T2: ${t2:.2f}\n"
                f"  │  Stop: ${stop:.2f} (${dist_stop:.2f} cushion | "
                f"{'🟢' if dist_stop > 0 else '🔴 HIT!'})\n"
                f"  └─────────────────────────────────────────"
            )

            # T1 reached — hold for T2
            if not pos["t1_hit"] and dist_t1 <= 0:
                pos["t1_hit"] = True
                log.info(f"  🎯 T1 HIT at ${current:.2f}! Holding for T2=${t2:.2f}")

            # T2 reached — take profit
            if pos["t1_hit"] and (
                (pos["direction"] == "CALL" and current >= t2) or
                (pos["direction"] == "PUT"  and current <= t2)
            ):
                opt_price = self._get_current_opt_price(pos["opt_symbol"])
                self._close_position("TARGET_2_HIT", opt_price or 0)

    def _get_current_opt_price(self, opt_symbol: str) -> float | None:
        """Returns current BID — what we'd actually receive when selling."""
        try:
            resp = requests.get(
                f"{CONFIG['market_url']}/quotes",
                params={"symbols": opt_symbol, "fields": "quote"},
                headers=self.auth.get_headers(), timeout=5,
            )
            oq  = resp.json().get(opt_symbol, {}).get("quote", {})
            bid = float(oq.get("bidPrice", oq.get("bid", 0)) or 0)
            ask = float(oq.get("askPrice", oq.get("ask", 0)) or 0)
            if bid > 0:
                return bid   # sell at bid — realistic fill
            elif ask > 0:
                return round(ask * 0.9, 2)  # fallback: 90% of ask
            return None
        except Exception:
            return None

    def _close_position(self, reason: str, exit_opt_price: float):
        if not self.position:
            return
        pos = self.position

        # Use BID for exit (what we actually get when selling)
        # Fetch fresh bid right now for accurate fill price
        exit_bid = exit_ask = None
        if pos.get("opt_symbol"):
            try:
                resp = requests.get(
                    f"{CONFIG['market_url']}/quotes",
                    params={"symbols": pos["opt_symbol"], "fields": "quote"},
                    headers=self.auth.get_headers(), timeout=5,
                )
                oq = resp.json().get(pos["opt_symbol"], {}).get("quote", {})
                exit_bid = float(oq.get("bidPrice", oq.get("bid", 0)) or 0)
                exit_ask = float(oq.get("askPrice", oq.get("ask", 0)) or 0)
            except Exception:
                pass

        # Use bid as exit price (realistic fill) — fallback to passed price
        if exit_bid and exit_bid > 0:
            exit_fill = exit_bid
        elif exit_opt_price and exit_opt_price > 0:
            exit_fill = exit_opt_price
        else:
            exit_fill = 0

        # Entry was filled at ASK (stored at order time)
        entry_fill = pos.get("entry_fill", pos["entry_premium"])
        entry_cost = round(entry_fill * pos["contracts"] * 100, 2)
        comm       = round(CONFIG["commission_per_contract"] * pos["contracts"] * 2, 2)

        if exit_fill > 0:
            exit_value = round(exit_fill * pos["contracts"] * 100, 2)
            pnl        = round(exit_value - entry_cost - comm, 2)
        else:
            exit_value = 0
            pnl        = -(entry_cost + comm)

        self.session_pnl += pnl
        emoji = "✅" if pnl > 0 else "❌"

        log.info(
            f"\n"
            f"  ┌─ {emoji} CLOSED: SPX {pos['direction']} ${pos['strike']:.0f}\n"
            f"  │  Reason  : {reason}\n"
            f"  │  Entry   : ${entry_fill:.2f} (filled ask) × "
            f"{pos['contracts']} = ${entry_cost:.2f}\n"
            f"  │  Exit    : ${exit_fill:.2f} (bid) × "
            f"{pos['contracts']} = ${exit_value:.2f}\n"
            f"  │  Commission: ${comm:.2f}\n"
            f"  │  P&L     : {'+' if pnl>=0 else ''}${pnl:.2f}\n"
            f"  │  Session : {'+' if self.session_pnl>=0 else ''}${self.session_pnl:.2f}\n"
            f"  └─────────────────────────────────────────"
        )

        # Sell at bid rounded DOWN to nearest $0.05 — guaranteed fill
        # Never use mid (may not be a valid $0.05 price)
        if exit_bid and exit_bid > 0:
            close_price = round_to_nickel(exit_bid, direction="down")
        else:
            close_price = None

        if self.mode == "live":
            order_id = place_order(
                self.auth, self.acct_hash,
                pos["opt_symbol"], "SELL_TO_CLOSE",
                pos["contracts"],
                price=close_price
            )
            # Verify order was placed
            if not order_id:
                log.error(f"  ❌ CLOSE ORDER FAILED for {pos['opt_symbol']}! "
                          f"Please close manually!")
            else:
                log.info(f"  📤 Close order placed: ID {order_id} "
                         f"@ ${close_price:.2f} bid")
                # Wait 3 seconds then verify fill
                time.sleep(3)
                self._verify_close(order_id, pos)

        # Record trade
        self.trades.append({
            "time":         pos["entry_time"].isoformat(),
            "direction":    pos["direction"],
            "strike":       pos["strike"],
            "contracts":    pos["contracts"],
            "entry_prem":   entry_fill,
            "exit_prem":    exit_fill,
            "entry_cost":   entry_cost,
            "exit_value":   exit_value,
            "commission":   comm,
            "pnl":          pnl,
            "reason":       reason,
        })
        self._save_trades()

        # Update budget
        if pnl > 0:
            self.budget += entry_cost + pnl
            log.info(f"  💰 Profit! Budget: ${self.budget:.2f}")
        else:
            log.info(f"  💸 Loss. Budget: ${self.budget:.2f}")

        self.position       = None
        self.last_exit_time = datetime.now()
        self.last_direction = pos["direction"]

    def _verify_close(self, order_id: str, pos: dict):
        """Check order status after placing close — alert if not filled."""
        try:
            resp = requests.get(
                f"{CONFIG['trader_url']}/accounts/{self.acct_hash}"
                f"/orders/{order_id}",
                headers=self.auth.get_headers(), timeout=5,
            )
            if resp.status_code == 200:
                status = resp.json().get("status", "UNKNOWN")
                log.info(f"  Close order status: {status}")
                if status not in ("FILLED", "PENDING_ACTIVATION"):
                    log.error(f"  ⚠️  Order {order_id} status={status}. "
                              f"Check Schwab app — may need manual close!")
            else:
                log.warning(f"  Could not verify order {order_id}: "
                            f"HTTP {resp.status_code}")
        except Exception as e:
            log.warning(f"  Order verify error: {e}")

    def _save_trades(self):
        try:
            with open(CONFIG["trades_file"], "w") as f:
                json.dump(self.trades, f, indent=2)
        except Exception as e:
            log.error(f"Save error: {e}")

    def _print_summary(self):
        log.info("\n" + "=" * 55)
        log.info("  SPX EOD SCALPER — SESSION SUMMARY")
        log.info("=" * 55)
        log.info(f"  Total trades : {len(self.trades)}")
        log.info(f"  Session P&L  : {'+' if self.session_pnl>=0 else ''}${self.session_pnl:.2f}")
        log.info(f"  Budget left  : ${self.budget:.2f}")
        if self.trades:
            wins = [t for t in self.trades if t["pnl"] > 0]
            log.info(f"  Win rate     : {len(wins)}/{len(self.trades)} "
                     f"({len(wins)/len(self.trades)*100:.0f}%)")
            for t in self.trades:
                emoji = "✅" if t["pnl"] > 0 else "❌"
                log.info(f"  {emoji} {t['direction']:4} ${t['strike']:.0f} "
                         f"× {t['contracts']} | "
                         f"P&L: {'+' if t['pnl']>=0 else ''}${t['pnl']:.2f} "
                         f"({t['reason']})")
        log.info("=" * 55)


# ══════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="SPX End-of-Day Scalper")
    parser.add_argument("--mode", choices=["shadow", "live"], default="shadow",
                        help="shadow=simulate | live=real orders")
    args = parser.parse_args()

    scalper = SPXEODScalper(mode=args.mode)
    scalper.run()


if __name__ == "__main__":
    main()
