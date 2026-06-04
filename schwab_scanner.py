"""
╔══════════════════════════════════════════════════════════════════╗
║   Schwab Multi-Stock Options Scanner + Claude AI                 ║
║   Scans a watchlist every 60s, ranks signals by strength         ║
║   Trades the BEST signal only — not every signal                 ║
╚══════════════════════════════════════════════════════════════════╝

HOW IT WORKS:
─────────────────────────────────────────────────────────────────
Every 60 seconds:
  1. Fetches live bars for ALL stocks in your watchlist
  2. Computes indicators for each stock
  3. Detects signals on each stock
  4. RANKS signals by strength score (RSI quality, EMA gap,
     volume surge, VWAP alignment, ATR momentum)
  5. Sends TOP signal only to Claude for confirmation
  6. If Claude confirms → shadow/live trade that stock's options

This means you're always trading the strongest setup of the day
rather than the first signal that happens to appear.

WATCHLIST CATEGORIES (edit CONFIG below):
  • Large cap momentum: AAPL, MSFT, NVDA, TSLA, AMZN, META
  • Index ETFs:        SPY, QQQ, IWM, DIA
  • Sector ETFs:       XLF, XLE, XLK, XLRE
  • High beta:         COIN, MSTR, PLTR, HOOD
  Mix and match based on your trading style.

USAGE:
  python3.11 schwab_scanner.py --mode shadow
  python3.11 schwab_scanner.py --mode live
  python3.11 schwab_scanner.py --mode shadow --max-trades 3
"""

import argparse
import json
import logging
import os
import time
import requests
import base64
from datetime import datetime, timedelta, date
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import anthropic
from risk_manager import RiskManager, RiskConfig
from vomy_detector import VomyDetector, VomySignal, vomy_to_scanner_score, SignalDetector, Signal
import pandas as pd
import numpy as np

# ══════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════
CONFIG = {
    # --- Schwab credentials ---
    "app_key":      os.getenv("SCHWAB_APP_KEY",    ""),
    "app_secret":   os.getenv("SCHWAB_APP_SECRET", ""),
    "token_file":   str(Path.home() / "Trading" / "schwab_tokens.json"),
    "market_url":   "https://api.schwabapi.com/marketdata/v1",
    "trader_url":   "https://api.schwabapi.com/trader/v1",
    "token_url":    "https://api.schwabapi.com/v1/oauth/token",

    # --- Watchlist ---
    # Stocks must have options available on Schwab
    # Remove any you don't want to trade
    "watchlist": [
        # Index ETFs (most liquid options, tight spreads)
        "SPY", "QQQ", "IWM",
        # Mega cap tech (high volume options)
        "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "GOOGL",
        # High momentum / high beta
        "COIN", "PLTR",
        # Sector ETFs
        "XLF", "XLE", "XLK",
    ],

    # --- Scanner settings ---
    "poll_seconds":       60,
    "max_concurrent":      1,
    "max_trades_per_day":  3,
    "min_signal_score":   60,    # minimum Vomy scanner score (0-100)
    "min_vomy_conf":      75,    # minimum Vomy confidence % — matches VomyDetector.MIN_CONF
    "bar_freq_min":       5,    # 5-min bars — faster signals, more bars per day
    "bar_days":            3,    # 3 days history — enough warmup for EMA48

    # --- Options settings ---
    "contracts":          1,
    "strike_offset":      0,
    "prefer_0dte":        True,
    "max_premium":        1.00,   # $1.00 × 100 = $100 max per trade — hard limit
    # Per-symbol overrides — all capped at $1.00
    # OTM strikes will be selected automatically when ATM > $1.00
    "max_premium_by_symbol": {
        "SPY":  1.00,
        "QQQ":  1.00,
        "AAPL": 1.00,
        "NVDA": 1.00,
        "TSLA": 1.00,
        "META": 1.00,
        "MSFT": 1.00,
        "SPX":  1.00,
    },

    # --- Risk ---
    "stop_loss_pct":      0.10,
    "trailing_stop_pct":  0.03,
    "close_before_min":   15,

    # --- Signal filters (per stock) ---
    "min_volume":         500,   # lower than single-stock since varies by ticker
    "rsi_min":            38,
    "rsi_max":            62,
    "ema_min_gap":        0.05,  # lower % since varies by stock price
    "signal_cooldown_min":30,

    # --- Claude ---
    "anthropic_api_key":  os.getenv("ANTHROPIC_API_KEY", ""),
    "claude_model":       "claude-sonnet-4-6",
    "require_claude":     True,
    "claude_min_conf":    60,
    "claude_max_tokens":  350,
    "claude_bars":        10,

    # --- Session ---
    "market_open_hour":   9,
    "market_open_min":    30,
    "market_close_hour":  16,
    "market_close_min":   0,

    # --- Logging ---
    "log_file":    "scanner.log",
    "trades_file": "scanner_trades.json",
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
#  Signal Score Dataclass
# ══════════════════════════════════════════════════════════════════
@dataclass
class SignalScore:
    """Ranked signal from scanner — higher score = better setup."""
    symbol:        str
    signal_type:   str
    direction:     str
    score:         float
    price:         float
    rsi:           float
    ema_gap:       float
    volume:        float
    volume_ratio:  float
    atr:           float
    vwap:          float
    above_vwap:    bool
    df:            object = field(repr=False)

    # Score breakdown
    score_rsi:     float = 0.0
    score_ema:     float = 0.0
    score_volume:  float = 0.0
    score_vwap:    float = 0.0
    score_atr:     float = 0.0

    # Targets and stop from detector (for position monitoring)
    target_1:      float = 0.0
    target_2:      float = 0.0
    stop:          float = 0.0

    def summary(self) -> str:
        return (f"{self.symbol:6} {self.direction:4} | "
                f"Score:{self.score:.0f} | "
                f"${self.price:.2f} | "
                f"RSI:{self.rsi:.0f} | "
                f"EMAg:{self.ema_gap:.3f} | "
                f"VolR:{self.volume_ratio:.1f}x | "
                f"VWAP:{'✅' if self.above_vwap else '❌'}")


# ══════════════════════════════════════════════════════════════════
#  Auth Manager (same as schwab_trader.py)
# ══════════════════════════════════════════════════════════════════
class SchwabAuth:

    def __init__(self):
        self.app_key      = CONFIG["app_key"]
        self.app_secret   = CONFIG["app_secret"]
        self.token_file   = Path(CONFIG["token_file"])
        self.access_token = None
        self.refresh_token= None
        self.token_expiry = None
        self._load()

    def get_headers(self):
        if (self.token_expiry and
                datetime.now() >= self.token_expiry - timedelta(minutes=5)):
            self._refresh()
        if not self.access_token:
            raise RuntimeError("Not authenticated. Run schwab_auth.py first.")
        return {"Authorization": f"Bearer {self.access_token}",
                "Accept": "application/json"}

    def get_headers_with_retry(self, resp_status: int = None):
        """Call after a 401 to force-refresh and return new headers."""
        if resp_status == 401:
            log.warning("401 received — forcing token refresh...")
            self._refresh()
        return self.get_headers()

    def _refresh(self):
        b64 = base64.b64encode(
            f"{self.app_key}:{self.app_secret}".encode()).decode()
        resp = requests.post(CONFIG["token_url"], headers={
            "Authorization": f"Basic {b64}",
            "Content-Type": "application/x-www-form-urlencoded"
        }, data={"grant_type": "refresh_token",
                 "refresh_token": self.refresh_token})
        if resp.status_code == 200:
            self._save(resp.json())
            log.info("🔄 Token refreshed successfully.")
        elif resp.status_code == 401:
            log.error("❌ Refresh token expired (>7 days). "
                      "Run: python3.11 schwab_auth.py to re-authenticate.")
        else:
            log.error(f"Token refresh failed ({resp.status_code}): {resp.text[:200]}")

    def _save(self, tokens):
        self.access_token  = tokens.get("access_token")
        self.refresh_token = tokens.get("refresh_token", self.refresh_token)
        self.token_expiry  = datetime.now() + timedelta(
            seconds=tokens.get("expires_in", 1800))
        self.token_file.write_text(json.dumps({
            "access_token":  self.access_token,
            "refresh_token": self.refresh_token,
            "token_expiry":  self.token_expiry.isoformat(),
        }, indent=2))

    def _load(self):
        if not self.token_file.exists():
            log.warning("No token file. Run schwab_auth.py first.")
            return
        try:
            d = json.loads(self.token_file.read_text())
            self.access_token  = d.get("access_token")
            self.refresh_token = d.get("refresh_token")
            expiry = d.get("token_expiry")
            if expiry:
                self.token_expiry = datetime.fromisoformat(expiry)
            if self.token_expiry and datetime.now() >= self.token_expiry:
                self._refresh()
            else:
                log.info("Tokens loaded.")
        except Exception as e:
            log.error(f"Token load error: {e}")


# ══════════════════════════════════════════════════════════════════
#  Indicators — now a thin wrapper around VomyDetector.compute_ribbon
#  VomyDetector already computes: EMA8/13/21/48, ATR, RSI, vol_ratio,
#  displacement, FVG, squeeze, bull/bear crosses — everything we need.
# ══════════════════════════════════════════════════════════════════
class Indicators:

    @staticmethod
    def compute(df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all technical indicators using VomyDetector.compute_ribbon.
        Also adds VWAP and legacy columns for backward compatibility.
        """
        # Full ribbon: EMA8/13/21/48, ATR, RSI, vol_ratio,
        # displacement, FVG, squeeze, crosses
        df = VomyDetector.compute_ribbon(df.copy())

        # VWAP (not in compute_ribbon, needed for scanner scoring)
        tp         = (df["high"] + df["low"] + df["close"]) / 3
        df["vwap"] = (tp * df["volume"]).cumsum() / df["volume"].cumsum()
        df["above_vwap"] = df["close"] > df["vwap"]

        # Legacy aliases for any old code still referencing ema9
        df["ema9"]    = df["ema8"]    # EMA8 ≈ EMA9 for our purposes
        df["ema_gap"] = (df["ema8"] - df["ema13"]).abs()
        df["atr_pct"] = df["atr"] / df["close"]

        return df


# ══════════════════════════════════════════════════════════════════
#  Signal Scorer
#  Produces a 0-100 score for each detected signal
# ══════════════════════════════════════════════════════════════════
class SignalScorer:
    """
    Scores signals across different stocks so they can be compared.

    WHY THIS IS NEEDED:
    ───────────────────────────────────────────────────────────────
    SPY at $756 and NVDA at $130 have very different EMA gaps,
    volumes, and ATR values — you can't compare raw numbers.
    The scorer normalizes everything to 0-100 so a "strong"
    signal on NVDA can be compared to a "moderate" signal on SPY.

    SCORING FACTORS (each 0-20 points):
      RSI quality    — how cleanly RSI is in the ideal zone
      EMA momentum   — strength and freshness of EMA separation
      Volume surge   — how much above average is current volume
      VWAP alignment — is price on the right side of VWAP
      ATR momentum   — is volatility expanding (good for options)
    ───────────────────────────────────────────────────────────────
    """

    @staticmethod
    def score(df: pd.DataFrame, signal_type: str,
              direction: str) -> float:
        last = df.iloc[-1]
        scores = {}

        # ── RSI quality (0-20) ───────────────────────────────
        rsi = last["rsi"]
        if direction == "CALL":
            # Best RSI for bull: 45-55 (momentum without overbought)
            if 45 <= rsi <= 55:   scores["rsi"] = 20
            elif 40 <= rsi < 45:  scores["rsi"] = 15
            elif 55 < rsi <= 60:  scores["rsi"] = 12
            elif 35 <= rsi < 40:  scores["rsi"] = 8
            else:                  scores["rsi"] = 0
        else:
            # Best RSI for bear: 45-55 (falling without oversold)
            if 45 <= rsi <= 55:   scores["rsi"] = 20
            elif 55 < rsi <= 60:  scores["rsi"] = 15
            elif 40 <= rsi < 45:  scores["rsi"] = 12
            elif 60 < rsi <= 65:  scores["rsi"] = 8
            else:                  scores["rsi"] = 0

        # ── EMA momentum (0-20) ──────────────────────────────
        # Score by EMA gap as % of price (normalized)
        ema_pct = last["ema_gap"] / last["close"] * 100
        if ema_pct >= 0.10:    scores["ema"] = 20
        elif ema_pct >= 0.05:  scores["ema"] = 15
        elif ema_pct >= 0.02:  scores["ema"] = 10
        else:                   scores["ema"] = 5

        # Bonus for fresh cross (highest conviction)
        if last.get("bull_cross") and direction == "CALL":
            scores["ema"] = min(scores["ema"] + 5, 20)
        if last.get("bear_cross") and direction == "PUT":
            scores["ema"] = min(scores["ema"] + 5, 20)

        # ── Volume surge (0-20) ──────────────────────────────
        vol_ratio = last.get("vol_ratio", 1.0)
        if pd.isna(vol_ratio):
            vol_ratio = 1.0
        if vol_ratio >= 3.0:    scores["volume"] = 20
        elif vol_ratio >= 2.0:  scores["volume"] = 16
        elif vol_ratio >= 1.5:  scores["volume"] = 12
        elif vol_ratio >= 1.0:  scores["volume"] = 8
        else:                    scores["volume"] = 4

        # ── VWAP alignment (0-20) ────────────────────────────
        above = last["above_vwap"]
        dist_pct = abs(last["close"] - last["vwap"]) / last["vwap"] * 100
        if direction == "CALL" and above:
            scores["vwap"] = 20 if dist_pct > 0.1 else 14
        elif direction == "PUT" and not above:
            scores["vwap"] = 20 if dist_pct > 0.1 else 14
        else:
            # Trading against VWAP — big penalty
            scores["vwap"] = 2

        # ── ATR momentum (0-20) ──────────────────────────────
        # Higher ATR % = more volatility = better for options
        atr_pct = last.get("atr_pct", 0)
        if pd.isna(atr_pct):
            atr_pct = 0
        atr_pct *= 100  # convert to percentage
        if atr_pct >= 0.5:    scores["atr"] = 20
        elif atr_pct >= 0.3:  scores["atr"] = 15
        elif atr_pct >= 0.15: scores["atr"] = 10
        elif atr_pct >= 0.05: scores["atr"] = 5
        else:                  scores["atr"] = 2

        total = sum(scores.values())
        return total, scores


# ══════════════════════════════════════════════════════════════════
#  Multi-Stock Scanner
# ══════════════════════════════════════════════════════════════════
class StockScanner:
    """
    Fetches bars and detects signals for all watchlist stocks.
    Returns ranked list of SignalScore objects.
    """

    def __init__(self, auth: SchwabAuth):
        self.auth    = auth
        self.base    = CONFIG["market_url"]
        self.scorer  = SignalScorer()
        self.last_signal: dict  = {}   # symbol → datetime (cooldown)
        self._expiry_cache: dict = {}  # symbol → (expiry_str, cached_date)
        self._pm_cache: dict    = {}   # symbol → (pm_levels, cached_date)

    def get_premarket_levels(self, symbol: str) -> dict:
        """
        Fetch today's premarket high/low (extended hours, before 9:30 AM).
        Cached per trading day — only fetched once per symbol per day.
        Returns {"pm_high": float, "pm_low": float, "pm_open": float, "pm_close": float}
        """
        today = date.today()
        if symbol in self._pm_cache:
            cached_pm, cached_date = self._pm_cache[symbol]
            if cached_date == today:
                return cached_pm

        sym     = "$SPX" if symbol == "SPX" else symbol
        now_utc = datetime.utcnow()
        end_ms  = int(now_utc.timestamp() * 1000)

        try:
            resp = requests.get(
                f"{self.base}/pricehistory",
                params={
                    "symbol":               sym,
                    "periodType":           "day",
                    "period":               1,
                    "frequencyType":        "minute",
                    "frequency":            5,
                    "needExtendedHoursData": True,
                    "endDate":              end_ms,
                },
                headers=self.auth.get_headers(),
                timeout=10,
            )
            if resp.status_code != 200:
                return {}

            candles = resp.json().get("candles", [])
            if not candles:
                return {}

            df = pd.DataFrame(candles)
            df["time"] = (pd.to_datetime(df["datetime"], unit="ms", utc=True)
                          .dt.tz_convert("America/New_York")
                          .dt.tz_localize(None))
            df["high"]  = df["high"].astype(float)
            df["low"]   = df["low"].astype(float)
            df["open"]  = df["open"].astype(float)
            df["close"] = df["close"].astype(float)

            # Premarket = today's bars strictly before 9:30 AM
            today_str = today.strftime("%Y-%m-%d")
            pm = df[
                (df["time"].dt.strftime("%Y-%m-%d") == today_str) &
                ((df["time"].dt.hour < 9) |
                 ((df["time"].dt.hour == 9) & (df["time"].dt.minute < 30)))
            ]

            if pm.empty:
                log.debug(f"  {symbol}: no premarket bars yet")
                return {}

            pm_levels = {
                "pm_high":  round(float(pm["high"].max()),  2),
                "pm_low":   round(float(pm["low"].min()),   2),
                "pm_open":  round(float(pm.iloc[0]["open"]), 2),
                "pm_close": round(float(pm.iloc[-1]["close"]), 2),
            }
            self._pm_cache[symbol] = (pm_levels, today)
            log.info(f"  {symbol}: PM H=${pm_levels['pm_high']:.2f} "
                     f"L=${pm_levels['pm_low']:.2f} "
                     f"O=${pm_levels['pm_open']:.2f} "
                     f"C=${pm_levels['pm_close']:.2f}")
            return pm_levels

        except Exception as e:
            log.warning(f"  {symbol}: premarket fetch error: {e}")
            return {}

    def _get_expiry(self, symbol: str, direction: str) -> str:
        """
        Returns the nearest available expiry for this symbol.
        Cached per trading day to avoid an extra API call every scan.
        SPY/QQQ/SPX = daily 0DTE. TSLA/stocks = weekly (Fridays).
        """
        today = date.today()
        cache_key = f"{symbol}_{direction}"

        # Use cache if from today
        if cache_key in self._expiry_cache:
            cached_expiry, cached_date = self._expiry_cache[cache_key]
            if cached_date == today:
                return cached_expiry

        # Fetch from Schwab
        expiry = OptionsHelper.get_nearest_expiry(self.auth, symbol, direction)
        self._expiry_cache[cache_key] = (expiry, today)

        exp_dt    = datetime.strptime(expiry, "%Y-%m-%d").date()
        days_away = (exp_dt - today).days
        if days_away == 0:
            log.info(f"  {symbol}: 0DTE options available ({expiry})")
        elif days_away <= 5:
            log.info(f"  {symbol}: nearest expiry {expiry} "
                     f"({days_away}d — weekly options only)")
        else:
            log.warning(f"  {symbol}: nearest expiry {expiry} "
                        f"({days_away}d away — theta risk high, "
                        f"consider removing from watchlist)")

        return expiry

    def mark_traded(self, symbol: str):
        """Mark symbol as recently traded to enforce cooldown."""
        self.last_signal[symbol] = datetime.now()

    def scan_all(self) -> list:
        """
        Scans all watchlist stocks.
        Returns list of SignalScore sorted by score descending.
        """
        signals = []
        now = datetime.now()

        for symbol in CONFIG["watchlist"]:
            try:
                # Check per-stock cooldown
                if symbol in self.last_signal:
                    elapsed = (now - self.last_signal[symbol]).total_seconds()
                    if elapsed < CONFIG["signal_cooldown_min"] * 60:
                        log.info(f"  {symbol}: cooldown ({elapsed/60:.0f}min / "
                                 f"{CONFIG['signal_cooldown_min']}min) — skip")
                        continue

                df = self._fetch_bars(symbol)
                if df is None:
                    log.info(f"  {symbol}: no bars returned")
                    continue
                if len(df) < 30:
                    log.info(f"  {symbol}: only {len(df)} bars (need 30) — skip")
                    continue

                today_count = int(df["is_today"].sum()) if "is_today" in df.columns else 0
                log.info(f"  {symbol}: {len(df)} total bars, {today_count} today")

                df = Indicators.compute(df)
                signal = self._detect_signal(df, symbol)
                if signal:
                    signals.append(signal)
                else:
                    log.info(f"  {symbol}: no signal")

            except Exception as e:
                log.info(f"  {symbol}: scan error — {e}")
                import traceback
                log.debug(traceback.format_exc())
                continue

        # Sort by score descending
        signals.sort(key=lambda s: s.score, reverse=True)
        return signals

    def _detect_signal(self, df: pd.DataFrame,
                        symbol: str) -> Optional[SignalScore]:
        """
        Signal detection — ORB early session + multi-strategy normal session.
        Today's price action is the primary signal source.
        Prior bars provide EMA context only.
        """
        if len(df) < 30:
            return None

        if "is_today" not in df.columns or int(df["is_today"].sum()) == 0:
            log.info(f"  {symbol}: no today bars — stale data")
            return None

        today_bars  = df[df["is_today"]].copy()
        today_count = len(today_bars)
        last_full   = df.iloc[-1]

        current    = float(today_bars.iloc[-1]["close"])
        ema8       = float(last_full.get("ema8",  current))
        ema13      = float(last_full.get("ema13", current))
        ema21      = float(last_full.get("ema21", current))
        ema48      = float(last_full.get("ema48", current))
        rsi        = float(last_full.get("rsi",   50))
        atr        = float(last_full.get("atr",   current * 0.005))
        vol_r      = float(last_full.get("vol_ratio", 1.0))

        if pd.isna(rsi):  rsi  = 50
        if pd.isna(atr):  atr  = current * 0.005
        if pd.isna(vol_r):vol_r = 1.0

        # Today's move vs prior close
        prior_close = float(df[~df["is_today"]].iloc[-1]["close"]) \
                      if len(df[~df["is_today"]]) > 0 else current
        today_move  = (current - prior_close) / prior_close * 100
        gap_pct     = abs(today_move)

        # Direction filter — don't buy CALL if today is already down, and vice versa
        if today_move < -0.3 and today_count >= 6:
            log.info(f"  {symbol}: CALL blocked — today down {today_move:.2f}%")
        if today_move > 0.3 and today_count >= 6:
            log.info(f"  {symbol}: PUT blocked — today up {today_move:.2f}%")

        sig = None

        # ── PREMARKET BREAK — checked in ALL sessions (first 2 hours) ──
        pm_levels = self.get_premarket_levels(symbol)
        if pm_levels:
            pm_high = pm_levels.get("pm_high", 0)
            pm_low  = pm_levels.get("pm_low",  0)
            if pm_high and pm_low:
                prev_close = float(today_bars.iloc[-2]["close"]) \
                             if len(today_bars) >= 2 else prior_close
                first_open = float(today_bars.iloc[0]["open"])
                bar_time   = pd.to_datetime(today_bars.iloc[-1]["time"])
                mins_open  = (bar_time.hour - 9) * 60 + bar_time.minute - 30

                if 0 <= mins_open <= 120:
                    # Case 1: Fresh cross — price just closed above/below PM level
                    fresh_bull = current > pm_high and prev_close <= pm_high
                    fresh_bear = current < pm_low  and prev_close >= pm_low

                    # Case 2: Gap continuation — opened ABOVE pm_high or BELOW pm_low
                    # STRICT: only valid on bar 1 or 2 (first 10 minutes)
                    # and gap fired flag resets each day
                    gap_bull = (first_open > pm_high and current > pm_high
                                and today_count <= 2 and today_move > 0.5
                                and not getattr(self, f"_pm_gap_fired_{symbol}_CALL", False))
                    gap_bear = (first_open < pm_low  and current < pm_low
                                and today_count <= 2 and today_move < -0.5
                                and not getattr(self, f"_pm_gap_fired_{symbol}_PUT", False))

                    if fresh_bull or gap_bull:
                        gap_label = "GAP_CONT" if gap_bull else "BREAK"
                        t1   = round(pm_high + atr * 1.5, 2)
                        t2   = round(pm_high + atr * 3.0, 2)
                        stop = round(pm_low if fresh_bull else
                                     max(pm_high, current - atr * 1.5), 2)
                        conf = min(75 + (10 if vol_r >= 1.5 else 0) +
                                   (5 if rsi > 55 else 0) +
                                   (5 if gap_bull else 0), 95)
                        if gap_bull:
                            setattr(self, f"_pm_gap_fired_{symbol}_CALL", True)
                        from vomy_detector import Signal as VSignal
                        sig = VSignal(
                            symbol=symbol, direction="CALL",
                            strategy=f"PREMARKET_{gap_label}", stage=3,
                            confidence=conf, score=float(conf),
                            price=current, ema8=ema8, ema13=ema13,
                            ema21=ema21, ema48=ema48, atr=atr,
                            target_1=t1, target_2=t2, stop=stop,
                            has_disp=True, has_fvg=False,
                            above_48=current > ema48,
                            rsi=rsi, vol_ratio=vol_r,
                            reason=(f"PREMARKET_{gap_label} CALL | "
                                    f"PM high=${pm_high:.2f} open=${first_open:.2f} "
                                    f"now=${current:.2f} | "
                                    f"RSI:{rsi:.0f} Vol:{vol_r:.1f}x | "
                                    f"stop=${stop:.2f}"),
                        )
                        log.info(f"  {symbol}: 🔼 PREMARKET_{gap_label} CALL "
                                 f"| PM high=${pm_high:.2f} "
                                 f"open=${first_open:.2f} now=${current:.2f} "
                                 f"today={today_move:+.2f}%")

                    elif fresh_bear or gap_bear:
                        gap_label = "GAP_CONT" if gap_bear else "BREAK"
                        t1   = round(pm_low - atr * 1.5, 2)
                        t2   = round(pm_low - atr * 3.0, 2)
                        stop = round(pm_high if fresh_bear else
                                     min(pm_low, current + atr * 1.5), 2)
                        conf = min(75 + (10 if vol_r >= 1.5 else 0) +
                                   (5 if rsi < 45 else 0) +
                                   (5 if gap_bear else 0), 95)
                        if gap_bear:
                            setattr(self, f"_pm_gap_fired_{symbol}_PUT", True)
                        from vomy_detector import Signal as VSignal
                        sig = VSignal(
                            symbol=symbol, direction="PUT",
                            strategy=f"PREMARKET_{gap_label}", stage=3,
                            confidence=conf, score=float(conf),
                            price=current, ema8=ema8, ema13=ema13,
                            ema21=ema21, ema48=ema48, atr=atr,
                            target_1=t1, target_2=t2, stop=stop,
                            has_disp=True, has_fvg=False,
                            above_48=current > ema48,
                            rsi=rsi, vol_ratio=vol_r,
                            reason=(f"PREMARKET_{gap_label} PUT | "
                                    f"PM low=${pm_low:.2f} open=${first_open:.2f} "
                                    f"now=${current:.2f} | "
                                    f"RSI:{rsi:.0f} Vol:{vol_r:.1f}x | "
                                    f"stop=${stop:.2f}"),
                        )
                        log.info(f"  {symbol}: 🔽 PREMARKET_{gap_label} PUT "
                                 f"| PM low=${pm_low:.2f} "
                                 f"open=${first_open:.2f} now=${current:.2f} "
                                 f"today={today_move:+.2f}%")
                    else:
                        log.info(f"  {symbol}: PM H=${pm_high:.2f} "
                                 f"L=${pm_low:.2f} | "
                                 f"price=${current:.2f} open=${first_open:.2f} "
                                 f"(no break/gap)")

        # ── EARLY SESSION: Opening Range Breakout (first 30 min) ─────
        if sig is None and today_count < 6:
            if today_count < 2:
                return None
            or_bars  = today_bars.iloc[:2]
            or_high  = float(or_bars["high"].max())
            or_low   = float(or_bars["low"].min())
            or_size  = or_high - or_low
            min_break = max(or_size * 0.3, 0.05)

            broke_high = current > or_high + min_break and today_move > 0.3
            broke_low  = current < or_low  - min_break and today_move < -0.3

            if not broke_high and not broke_low:
                log.info(f"  {symbol}: ORB — no breakout yet "
                         f"(OR {or_low:.2f}-{or_high:.2f}, "
                         f"price={current:.2f})")
                return None

            orb_dir = "CALL" if broke_high else "PUT"
            break_size = abs(current - (or_high if broke_high else or_low))
            log.info(f"  {symbol}: ORB {'🔼' if orb_dir=='CALL' else '🔽'} {orb_dir} "
                     f"break ${break_size:.2f} beyond OR | "
                     f"price=${current:.2f} ({today_move:+.2f}%)")

            # Try to get Vomy targets; fall back to OR-based targets
            vomy_sig = SignalDetector.detect(df, symbol, pm_levels=pm_levels)
            if vomy_sig and vomy_sig.direction == orb_dir:
                sig = vomy_sig
                log.info(f"  {symbol}: ORB + {sig.strategy} confirmed {orb_dir}")
            else:
                if orb_dir == "CALL":
                    t1 = round(current + atr * 1.5, 2)
                    t2 = round(current + atr * 3.0, 2)
                    stop = round(or_low - atr * 0.2, 2)
                else:
                    t1 = round(current - atr * 1.5, 2)
                    t2 = round(current - atr * 3.0, 2)
                    stop = round(or_high + atr * 0.2, 2)

                conf = min(70 + int(gap_pct * 5) + (10 if vol_r >= 1.5 else 0), 92)
                from vomy_detector import Signal as VSignal
                sig = VSignal(
                    symbol=symbol, direction=orb_dir, strategy="ORB",
                    stage=3, confidence=conf, score=float(conf),
                    price=current, ema8=ema8, ema13=ema13, ema21=ema21,
                    ema48=ema48, atr=atr, target_1=t1, target_2=t2, stop=stop,
                    has_disp=vol_r>=1.5, has_fvg=False, above_48=current>ema48,
                    rsi=rsi, vol_ratio=vol_r,
                    reason=f"ORB {orb_dir}: ${break_size:.2f} beyond OR "
                           f"{'high' if orb_dir=='CALL' else 'low'} | "
                           f"RSI:{rsi:.0f} Vol:{vol_r:.1f}x",
                )

        else:
            # ── NORMAL SESSION: multi-strategy + TREND_CONT ───────
            sig = SignalDetector.detect(df, symbol, pm_levels=pm_levels)

            # TREND_CONT fallback
            if sig is None:
                bearish = (current < ema48 and gap_pct > 0.3 and
                           rsi < 45 and ema8 < ema48 and today_move < -0.2)
                bullish = (current > ema48 and gap_pct > 0.3 and
                           rsi > 55 and ema8 > ema48 and today_move > 0.2)

                if bearish or bullish:
                    direction = "PUT" if bearish else "CALL"
                    conf = 65
                    if gap_pct > 1.0: conf += 10
                    if vol_r >= 1.5:  conf += 10
                    if rsi < 25 or rsi > 75: conf += 10
                    conf = min(conf, 92)

                    t1   = round(current + atr*1.5 if bullish else current - atr*1.5, 2)
                    t2   = round(current + atr*3.0 if bullish else current - atr*3.0, 2)
                    stop = round(ema48 - atr*0.5  if bullish else ema48 + atr*0.5,   2)

                    stage_label = "STAGE3" if gap_pct > 0.5 else "STAGE4"
                    from vomy_detector import Signal as VSignal
                    sig = VSignal(
                        symbol=symbol, direction=direction,
                        strategy=f"TREND_CONT_{stage_label}",
                        stage=3, confidence=conf, score=float(conf),
                        price=current, ema8=ema8, ema13=ema13, ema21=ema21,
                        ema48=ema48, atr=atr, target_1=t1, target_2=t2, stop=stop,
                        has_disp=vol_r>=1.5, has_fvg=False, above_48=current>ema48,
                        rsi=rsi, vol_ratio=vol_r,
                        reason=(f"TREND_CONT {direction} | today={today_move:+.2f}% "
                                f"gap={gap_pct:.2f}% RSI={rsi:.0f}"),
                    )
                    log.info(f"  {symbol}: TREND_CONT {direction} conf:{conf}% | "
                             f"today={today_move:+.2f}% gap={gap_pct:.2f}% RSI={rsi:.0f}")

        if sig is None:
            log.info(f"  {symbol}: no strategy fired | "
                     f"price=${current:.2f} EMA8={ema8:.2f} EMA48={ema48:.2f} "
                     f"RSI={rsi:.0f} Vol={vol_r:.1f}x ATR={atr:.3f}% "
                     f"today={today_move:+.2f}% gap={gap_pct:.2f}%")
            return None

        # Direction agreement — skip if signal disagrees with today's move
        if today_count >= 6:
            if sig.direction == "CALL" and today_move < -0.3:
                log.info(f"  {symbol}: {sig.direction} signal blocked "
                         f"— today down {today_move:.2f}%")
                return None
            if sig.direction == "PUT" and today_move > 0.3:
                log.info(f"  {symbol}: {sig.direction} signal blocked "
                         f"— today up {today_move:.2f}%")
                return None

        # Build SignalScore
        strategy_label = getattr(sig, "strategy", "VOMY")
        stage_num      = getattr(sig, "stage", 3)
        conf           = getattr(sig, "confidence", 70)
        above_48       = current > ema48

        vwap_ok = above_48 if sig.direction == "CALL" else not above_48
        log.info(f"  {symbol}: ✅ {strategy_label}_STAGE{stage_num}_{sig.direction} "
                 f"conf:{conf}% score:{sig.score:.0f} | "
                 f"RSI:{rsi:.0f} Vol:{vol_r:.1f}x ATR:{atr:.3f}% | "
                 f"Disp:{'✅' if getattr(sig,'has_disp',False) else '❌'} "
                 f"FVG:{'✅' if getattr(sig,'has_fvg',False) else '❌'} "
                 f"EMA48:{'above' if above_48 else 'below'}")

        return SignalScore(
            symbol=symbol,
            direction=sig.direction,
            signal_type=f"{strategy_label}_STAGE{stage_num}_{sig.direction}",
            score=sig.score,
            price=current,
            rsi=rsi,
            volume=float(df.iloc[-1].get("volume", 0)),
            volume_ratio=vol_r,
            ema_gap=(ema8 - ema48) / ema48 * 100 if ema48 else 0,
            above_vwap=vwap_ok,
            vwap=ema48,   # use EMA48 as VWAP proxy
            atr=atr,
            target_1=sig.target_1,
            target_2=sig.target_2,
            stop=sig.stop,
            df=df,
        )

    def _fetch_bars(self, symbol: str) -> Optional[pd.DataFrame]:
        """
        KEY FIX: Schwab period=2 returns 2 COMPLETE days — today's in-progress
        bars are excluded unless endDate=now (ms UTC) is passed explicitly.
        """
        try:
            now_utc = datetime.utcnow()
            end_ms  = int(now_utc.timestamp() * 1000)

            def _do_request(headers):
                return requests.get(
                    f"{self.base}/pricehistory",
                    params={
                        "symbol":               symbol,
                        "periodType":           "day",
                        "period":               CONFIG["bar_days"],
                        "frequencyType":        "minute",
                        "frequency":            CONFIG["bar_freq_min"],
                        "needExtendedHoursData":False,
                        "endDate":              end_ms,
                    },
                    headers=headers,
                    timeout=10,
                )

            resp = _do_request(self.auth.get_headers())

            if resp.status_code == 429:
                log.debug(f"Rate limit on {symbol}")
                return None
            if resp.status_code == 401:
                log.warning(f"401 on {symbol} — refreshing token...")
                resp = _do_request(self.auth.get_headers_with_retry(401))
            resp.raise_for_status()

            candles = resp.json().get("candles", [])
            if not candles:
                return None

            df = pd.DataFrame(candles)

            # UTC ms → ET (handles DST automatically)
            df["time"] = (
                pd.to_datetime(df["datetime"], unit="ms", utc=True)
                .dt.tz_convert("America/New_York")
                .dt.tz_localize(None)
            )
            df["open"]   = df["open"].astype(float)
            df["high"]   = df["high"].astype(float)
            df["low"]    = df["low"].astype(float)
            df["close"]  = df["close"].astype(float)
            df["volume"] = df["volume"].astype(float)

            # ── Drop the current incomplete bar ──────────────────────
            # At 14:21, the 14:20 bar has only 1 min of data.
            # Volume = ~1/10 of a complete bar → vol_ratio = 0.1x for
            # ALL stocks simultaneously (explains the bug).
            # Drop last bar if it started less than bar_freq_min ago.
            now_et      = datetime.utcnow() - timedelta(hours=4)
            last_ts     = df.iloc[-1]["time"]
            age_min     = (now_et - last_ts).total_seconds() / 60
            if 0 < age_min < CONFIG["bar_freq_min"]:
                df = df.iloc[:-1].copy()
                log.debug(f"  {symbol}: dropped incomplete bar "
                          f"(only {age_min:.1f}min old)")
            if df.empty:
                return None

            # Tag today's bars (ET date)
            today_et       = (datetime.utcnow() -
                              timedelta(hours=4)).strftime("%Y-%m-%d")
            df["is_today"] = df["time"].dt.strftime("%Y-%m-%d") == today_et

            today_count = int(df["is_today"].sum())
            last_bar_et = df.iloc[-1]["time"].strftime("%Y-%m-%d %H:%M")
            log.info(f"  {symbol}: {today_count} today + "
                     f"{len(df)-today_count} prior | last bar ET: {last_bar_et}")
            return df

        except Exception as e:
            log.error(f"Bar fetch error {symbol}: {e}")
            return None


# ══════════════════════════════════════════════════════════════════
#  Claude Advisor — Token-Optimized
# ══════════════════════════════════════════════════════════════════
class ClaudeAdvisor:
    AUTO_APPROVE_SCORE = 90
    AUTO_APPROVE_STAGE = 3

    def __init__(self, api_key, model):
        self.client        = anthropic.Anthropic(api_key=api_key)
        self.model         = model
        self._cache: dict  = {}
        self._calls_today  = 0
        self._cost_today   = 0.0
        log.info("Claude advisor ready (token-optimized mode).")

    def analyze(self, sig: SignalScore) -> dict:
        cache_key = f"{sig.symbol}_{sig.direction}"
        if cache_key in self._cache:
            cached, cached_at = self._cache[cache_key]
            age_min = (datetime.now() - cached_at).total_seconds() / 60
            if age_min < 30:
                log.info(f"Claude cache hit {sig.symbol} ({age_min:.0f}min) → "
                         f"{cached.get('decision')} {cached.get('confidence')}%")
                return cached

        # Parse stage from signal_type
        parts     = sig.signal_type.split("_")
        stage_num = 3
        for p in parts:
            if p.startswith("STAGE") and p[5:].isdigit():
                stage_num = int(p[5:])
                break

        df_last  = sig.df.iloc[-1] if len(sig.df) > 0 else {}
        has_disp = bool(df_last.get(
            "recent_bull_disp" if sig.direction == "CALL"
            else "recent_bear_disp", False))
        above_48 = bool(df_last.get("above_48", sig.above_vwap))
        dir_ok   = (sig.direction == "CALL" and above_48) or \
                   (sig.direction == "PUT"  and not above_48)

        if (sig.score >= self.AUTO_APPROVE_SCORE and
                stage_num >= self.AUTO_APPROVE_STAGE and dir_ok):
            result = {
                "decision":  "BUY",
                "direction": sig.direction,
                "confidence": 95,
                "reasoning": (f"Auto-approved: Stage{stage_num} {sig.direction} "
                              f"score:{sig.score:.0f} — no API call."),
                "entry":  sig.price,
                "stop":   round(sig.price * (0.99 if sig.direction=="CALL" else 1.01), 2),
                "target": round(sig.price * (1.015 if sig.direction=="CALL" else 0.985), 2),
            }
            log.info(f"✅ Auto-approved {sig.symbol} {sig.direction} "
                     f"score:{sig.score:.0f} — no API call")
            self._cache[cache_key] = (result, datetime.now())
            return result

        # Compact prompt
        has_fvg = bool(df_last.get(
            "bull_fvg" if sig.direction=="CALL" else "bear_fvg", False))
        bars = []
        for _, r in sig.df.tail(5).iterrows():
            bars.append({
                "c":  round(float(r["close"]), 2),
                "vr": round(float(r.get("vol_ratio", 1)), 1),
                "e48":round(float(r["ema48"]), 2) if "ema48" in r.index
                      and not pd.isna(r.get("ema48", float("nan"))) else None,
                "rsi":round(float(r["rsi"]),  0) if "rsi" in r.index
                      and not pd.isna(r.get("rsi", float("nan"))) else None,
            })

        prompt = (
            f"{sig.symbol} {sig.direction} | {sig.signal_type} "
            f"score:{sig.score:.0f} RSI:{sig.rsi:.0f} "
            f"Vol:{sig.volume_ratio:.1f}x "
            f"EMA48:{'above' if above_48 else 'below'} "
            f"Disp:{'yes' if has_disp else 'no'} "
            f"FVG:{'yes' if has_fvg else 'no'}\n"
            f"Price:${sig.price:.2f} ATR:{sig.atr:.3f}\n"
            f"Last 5 bars:{json.dumps(bars)}\n"
            f"Reply JSON only: {{\"decision\":\"BUY\"or\"SKIP\","
            f"\"confidence\":0-100,\"reasoning\":\"one sentence\","
            f"\"entry\":{sig.price:.2f},\"stop\":float,\"target\":float}}"
        )

        try:
            resp = self.client.messages.create(
                model=self.model, max_tokens=120,
                messages=[{"role": "user", "content": prompt}]
            )
            raw = resp.content[0].text.strip()
            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"): raw = raw[4:]
            result = json.loads(raw.strip())
            result.setdefault("direction", sig.direction)

            inp  = resp.usage.input_tokens
            out  = resp.usage.output_tokens
            cost = inp / 1_000_000 * 3.0 + out / 1_000_000 * 15.0
            self._calls_today += 1
            self._cost_today  += cost
            log.info(f"Claude → {result.get('decision')} "
                     f"({result.get('confidence')}%) | "
                     f"tokens:{inp}+{out} cost:${cost:.4f} "
                     f"today:${self._cost_today:.4f} ({self._calls_today} calls)")
            log.info(f"  {result.get('reasoning')}")
            self._cache[cache_key] = (result, datetime.now())
            return result
        except Exception as e:
            log.error(f"Claude error: {e}")
            return {"decision": "SKIP", "confidence": 0,
                    "direction": None, "reasoning": str(e)}


# ══════════════════════════════════════════════════════════════════
#  Options Helper
# ══════════════════════════════════════════════════════════════════
class OptionsHelper:

    @staticmethod
    def get_expiry() -> str:
        today = date.today()
        if today.weekday() < 5:
            return today.strftime("%Y-%m-%d")
        days = 1
        nxt  = today + timedelta(days=days)
        while nxt.weekday() >= 5:
            days += 1
            nxt = today + timedelta(days=days)
        return nxt.strftime("%Y-%m-%d")

    @staticmethod
    def get_nearest_expiry(auth, symbol: str, right: str) -> str:
        base      = "https://api.schwabapi.com/marketdata/v1"
        sym       = "$SPX" if symbol == "SPX" else symbol
        today     = date.today()
        from_date = today.strftime("%Y-%m-%d")
        to_date   = (today + timedelta(days=14)).strftime("%Y-%m-%d")
        try:
            resp = requests.get(
                f"{base}/chains",
                params={"symbol": sym, "contractType": right,
                        "strikeCount": 1, "strategy": "SINGLE",
                        "fromDate": from_date, "toDate": to_date},
                headers=auth.get_headers(), timeout=10,
            )
            if resp.status_code != 200:
                return OptionsHelper.get_expiry()
            chain   = resp.json()
            map_key = "callExpDateMap" if right == "CALL" else "putExpDateMap"
            exp_map = chain.get(map_key, {})
            if not exp_map:
                return OptionsHelper.get_expiry()
            nearest = sorted(exp_map.keys())[0]
            return nearest.split(":")[0]
        except Exception:
            return OptionsHelper.get_expiry()

    @staticmethod
    def round_strike(price: float, symbol: str) -> float:
        if symbol in ("SPX", "NDX"): return round(price / 5) * 5
        elif price > 500:            return round(price / 5) * 5
        elif price > 200:            return round(price / 2.5) * 2.5
        else:                        return round(price)

    @staticmethod
    def strike_increment(symbol: str, price: float) -> float:
        if symbol in ("SPX", "NDX"): return 5.0
        elif price > 500:            return 5.0
        elif price > 200:            return 2.5
        else:                        return 1.0

    @staticmethod
    def get_option_quote(auth, symbol: str, expiry: str,
                          strike: float, right: str) -> dict:
        base     = CONFIG["market_url"]
        sym      = "$SPX" if symbol == "SPX" else symbol
        max_prem = CONFIG.get("max_premium_by_symbol", {}).get(
                   symbol, CONFIG.get("max_premium", 1.00))
        max_otm  = 3

        def _fetch_chain(exp_date):
            try:
                resp = requests.get(
                    f"{base}/chains",
                    params={"symbol": sym, "contractType": right,
                            "strikeCount": 15, "strategy": "SINGLE",
                            "fromDate": exp_date, "toDate": exp_date,
                            "includeUnderlyingQuote": False},
                    headers=auth.get_headers(), timeout=10,
                )
                if resp.status_code == 429:
                    log.warning(f"Rate limited {symbol}")
                    return {}
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                log.error(f"Option chain error {symbol}: {e}")
                return {}

        def _best_strike(chain, exp_date):
            map_key = "callExpDateMap" if right == "CALL" else "putExpDateMap"
            exp_map = chain.get(map_key, {})
            if not exp_map: return {}
            target_key = next((k for k in exp_map if exp_date in k), None)
            if not target_key: return {}
            strikes_map = exp_map[target_key]
            if not strikes_map: return {}

            all_strikes = sorted(
                [(float(k), v[0]) for k, v in strikes_map.items() if v],
                key=lambda x: abs(x[0] - strike)
            )
            atm_strike = min(all_strikes, key=lambda x: abs(x[0] - strike))[0]
            candidates = []
            for s_price, opt in all_strikes:
                bid  = float(opt.get("bid",  0) or 0)
                ask  = float(opt.get("ask",  0) or 0)
                mark = float(opt.get("mark", 0) or 0)
                last = float(opt.get("last", 0) or 0)
                if bid > 0 and ask > 0:
                    mid = round((bid + ask) / 2, 2)
                    cost_check = ask
                elif mark > 0:
                    mid = mark; cost_check = mark
                elif last > 0:
                    mid = last; cost_check = last
                else:
                    continue
                if mid < 0.05: continue
                inc = OptionsHelper.strike_increment(symbol, strike)
                otm = max(0, abs(s_price - atm_strike) / max(inc, 1))
                if otm > max_otm: continue
                if cost_check <= max_prem:
                    candidates.append({
                        "symbol": opt.get("symbol", ""), "strike": s_price,
                        "bid": bid, "ask": ask, "mid": mid,
                        "otm_count": int(otm), "expiry": exp_date,
                        "delta": float(opt.get("delta", 0) or 0),
                    })
            if not candidates: return {}
            best = candidates[0]
            otm_label = f"{best['otm_count']} strike OTM" if best["otm_count"] > 0 else "ATM"
            delta_str  = f" delta:{best['delta']:.2f}" if best["delta"] else ""
            budget_lbl = "ATM" if best["otm_count"] == 0 else f"{best['otm_count']} OTM"
            log.info(f"  {symbol} {right} ${best['strike']} "
                     f"({otm_label}{delta_str}) exp:{exp_date} | "
                     f"Bid:${best['bid']:.2f} Ask:${best['ask']:.2f} "
                     f"Mid:${best['mid']:.2f} [budget:${max_prem:.2f} — {budget_lbl}]")
            if best["otm_count"] > 0:
                otm_n = best["otm_count"]
                log.info(f"  ⚠️  {symbol}: ATM too expensive for ${max_prem:.2f} "
                         f"budget — using {otm_n} strike OTM")
            return best

        chain = _fetch_chain(expiry)
        if chain:
            result = _best_strike(chain, expiry)
            if result: return result

        today = date.today()
        days  = 1
        nxt   = today + timedelta(days=days)
        while nxt.weekday() >= 5:
            days += 1; nxt = today + timedelta(days=days)
        next_expiry = nxt.strftime("%Y-%m-%d")
        if next_expiry != expiry:
            log.info(f"  {symbol}: no quote for {expiry} → trying {next_expiry}")
            chain = _fetch_chain(next_expiry)
            if chain:
                result = _best_strike(chain, next_expiry)
                if result: return result

        log.warning(f"No option found for {symbol} {right} within "
                    f"${max_prem:.2f} budget (≤{max_otm} strikes OTM)")
        return {}

    @staticmethod
    def place_order(auth, opt_symbol: str, instruction: str,
                    quantity: int, price: float = None):
        try:
            resp = requests.get(
                f"{CONFIG['trader_url']}/accounts/accountNumbers",
                headers=auth.get_headers(), timeout=10
            )
            resp.raise_for_status()
            accts = resp.json()
            if not accts:
                log.error("No accounts found")
                return
            acct_hash = accts[0]["hashValue"]

            payload = {
                "orderType": "LIMIT" if price else "MARKET",
                "session":   "NORMAL", "duration": "DAY",
                "orderStrategyType": "SINGLE",
                "orderLegCollection": [{
                    "orderLegType": "OPTION",
                    "legId": 1,
                    "instrument": {"symbol": opt_symbol, "assetType": "OPTION"},
                    "instruction": instruction,
                    "quantity": quantity,
                    "positionEffect": "OPENING" if "OPEN" in instruction else "CLOSING",
                }],
            }
            if price:
                payload["price"] = str(round(price, 2))

            resp2 = requests.post(
                f"{CONFIG['trader_url']}/accounts/{acct_hash}/orders",
                json=payload,
                headers={**auth.get_headers(), "Content-Type": "application/json"},
                timeout=10,
            )
            resp2.raise_for_status()
            location = resp2.headers.get("Location", "")
            order_id = location.split("/")[-1]
            log.info(f"✅ Order placed: {instruction} {quantity}x {opt_symbol} "
                     f"@ ${price:.2f} | ID: {order_id}")
        except Exception as e:
            log.error(f"Order failed: {e}")


# ══════════════════════════════════════════════════════════════════
#  Risk Manager
# ══════════════════════════════════════════════════════════════════
from dataclasses import dataclass as _dc, field as _field

@_dc
class RiskConfig:
    max_cost_per_trade:  float = 100.0
    max_premium:         float = 1.00
    stop_loss_pct:       float = 0.10
    trailing_stop_pct:   float = 0.03
    max_trades_per_day:  int   = 3
    max_daily_loss:      float = 300.0
    max_daily_gain:      float = 500.0
    require_0dte:        bool  = True
    max_spread_pct:      float = 0.30
    contracts:           int   = 1


class RiskManager:
    def __init__(self, cfg: RiskConfig):
        self.cfg          = cfg
        self.trades_today = 0
        self.daily_pnl    = 0.0
        log.info("=" * 50)
        log.info("  Risk Manager initialized:")
        log.info(f"  Max cost/trade : ${cfg.max_cost_per_trade:.0f}")
        log.info(f"  Max premium    : ${cfg.max_premium:.2f}/contract")
        log.info(f"  Stop loss      : {cfg.stop_loss_pct*100:.0f}%")
        log.info(f"  Trailing stop  : {cfg.trailing_stop_pct*100:.0f}%")
        log.info(f"  Max trades/day : {cfg.max_trades_per_day}")
        log.info(f"  Circuit breaker: -${cfg.max_daily_loss:.0f}")
        log.info(f"  0DTE only      : {cfg.require_0dte}")
        log.info("=" * 50)

    def check_entry(self, quote: dict, open_positions: int) -> tuple:
        if self.daily_pnl <= -self.cfg.max_daily_loss:
            return False, f"Circuit breaker: daily loss ${self.daily_pnl:.2f}"
        if self.trades_today >= self.cfg.max_trades_per_day:
            return False, f"Max trades/day ({self.cfg.max_trades_per_day}) reached"
        if open_positions >= 1:
            return False, f"Max concurrent positions reached ({open_positions}/1)"
        mid = quote.get("mid", 0)
        if mid > self.cfg.max_premium:
            return False, f"Premium ${mid:.2f} > max ${self.cfg.max_premium:.2f}"
        cost = mid * self.cfg.contracts * 100
        if cost > self.cfg.max_cost_per_trade:
            return False, f"Cost ${cost:.2f} > max ${self.cfg.max_cost_per_trade:.2f}"
        bid = quote.get("bid", 0)
        ask = quote.get("ask", 0)
        if bid > 0 and ask > 0:
            spread_pct = (ask - bid) / ask
            if spread_pct > self.cfg.max_spread_pct:
                return False, f"Spread too wide ({spread_pct:.0%})"
        return True, "OK"

    def record_trade(self, pnl: float):
        self.trades_today += 1
        self.daily_pnl    += pnl

    def reset_daily(self):
        self.trades_today = 0
        self.daily_pnl    = 0.0


# ══════════════════════════════════════════════════════════════════
#  Trading Journal
# ══════════════════════════════════════════════════════════════════
class TradingJournal:
    def __init__(self, filepath: str, mode: str = "LIVE"):
        self.filepath   = filepath
        self.mode       = mode
        self.trades     = []
        self.open_trade = None
        # Always save xlsx next to the script itself, not the cwd
        self.xlsx_dir   = str(Path(__file__).resolve().parent)

    def open(self, sig: SignalScore, quote: dict, claude_data: dict):
        self.open_trade = {
            "id":             len(self.trades) + 1,
            "timestamp":      datetime.now().isoformat(),
            "symbol":         sig.symbol,
            "direction":      sig.direction,
            "signal_type":    sig.signal_type,
            "score":          sig.score,
            "underlying":     sig.price,
            "strike":         quote.get("strike"),
            "opt_symbol":     quote.get("symbol"),
            "entry_price":    quote.get("mid"),
            "bid":            quote.get("bid"),
            "ask":            quote.get("ask"),
            "expiry":         quote.get("expiry"),
            "target_1":       sig.target_1,
            "target_2":       sig.target_2,
            "stop":           sig.stop,
            "claude_conf":    claude_data.get("confidence"),
            "claude_reason":  claude_data.get("reasoning"),
            "status":         "OPEN",
            "pnl":            None,
        }
        log.info(f"📂 Journal: trade #{self.open_trade['id']} opened")

    def close(self, exit_price: float, exit_underlying: float, reason: str):
        if not self.open_trade: return 0
        entry = self.open_trade.get("entry_price", 0)
        pnl   = round((exit_price - entry) * 100, 2)
        self.open_trade.update({
            "exit_price":      exit_price,
            "exit_underlying": exit_underlying,
            "exit_reason":     reason,
            "pnl":             pnl,
            "status":          "CLOSED",
            "closed_at":       datetime.now().isoformat(),
        })
        self.trades.append(self.open_trade)
        closed = self.open_trade
        self.open_trade = None
        self._save()
        self._log_to_xlsx(closed)
        emoji = "✅" if pnl > 0 else "❌"
        log.info(f"{emoji} Journal: closed P&L ${pnl:+.2f} | {reason}")
        return pnl

    def _save(self):
        try:
            with open(self.filepath, "w") as f:
                json.dump(self.trades, f, indent=2)
        except Exception as e:
            log.error(f"Journal save error: {e}")

    def _log_to_xlsx(self, trade: dict):
        try:
            from trade_logger import log_trade_from_journal
            xlsx_mode = "LIVE" if self.mode.upper() == "LIVE" else "SHADOW"
            fpath = log_trade_from_journal(trade, mode=xlsx_mode,
                                           xlsx_dir=self.xlsx_dir)
            log.info(f"📊 Spreadsheet updated: {fpath}")
        except Exception as e:
            log.error(f"Excel log error: {e}")

    def summary(self):
        if not self.trades: return
        df   = pd.DataFrame(self.trades)
        wins = df[df["pnl"] > 0]
        log.info("=" * 55)
        log.info(f"  SESSION SUMMARY — {len(df)} trades")
        log.info(f"  Win rate  : {len(wins)/len(df)*100:.0f}% ({len(wins)}/{len(df)})")
        log.info(f"  Total P&L : ${df['pnl'].sum():+.2f}")
        log.info(f"  Avg/trade : ${df['pnl'].mean():+.2f}")
        log.info("=" * 55)


# ══════════════════════════════════════════════════════════════════
#  Scanner Bot — main orchestrator
# ══════════════════════════════════════════════════════════════════
class ScannerBot:

    def __init__(self, mode: str, max_trades: int = 3):
        self.mode      = mode
        self.auth      = SchwabAuth()
        self.scanner   = StockScanner(self.auth)
        self.journal   = TradingJournal(CONFIG.get("trades_file", "trades.json"),
                                        mode=mode)
        self.positions: dict = {}   # symbol → position dict
        self.risk      = RiskManager(RiskConfig(
            max_cost_per_trade   = 100.0,
            max_premium          = 1.00,
            stop_loss_pct        = 0.10,
            trailing_stop_pct    = 0.03,
            max_trades_per_day   = max_trades,
            max_daily_loss       = 300.0,
            max_daily_gain       = 500.0,
            require_0dte         = True,
            max_spread_pct       = 0.30,
            contracts            = 1,
        ))

        # Claude (optional)
        api_key = CONFIG.get("anthropic_api_key") or os.getenv("ANTHROPIC_API_KEY", "")
        model   = CONFIG.get("claude_model", "claude-sonnet-4-20250514")
        self.claude = ClaudeAdvisor(api_key, model) if (
            api_key and CONFIG.get("require_claude", True)) else None

        log.info("=" * 60)
        log.info("  Schwab Multi-Stock Scanner")
        log.info(f"  Mode       : {mode.upper()}")
        log.info(f"  Watchlist  : {len(CONFIG['watchlist'])} stocks")
        log.info(f"  Max trades : {max_trades}/day")
        log.info(f"  Min score  : {CONFIG['min_signal_score']}/100")
        log.info(f"  Claude     : {self.claude is not None}")
        log.info("=" * 60)

    def run(self):
        log.info(f"Scanner running — watching {len(CONFIG['watchlist'])} stocks")
        log.info(f"Mode: {'🔵 SHADOW' if self.mode == 'shadow' else '🔴 LIVE'}")
        log.info(f"Max trades/day: {self.risk.cfg.max_trades_per_day}")

        # Reset daily stats at start
        today = date.today()
        last_reset = today

        while True:
            try:
                # Daily reset
                now_date = date.today()
                if now_date != last_reset:
                    self.risk.reset_daily()
                    self.positions.clear()
                    self.scanner._expiry_cache.clear()
                    self.scanner._pm_cache.clear()
                    # Clear gap-fired flags
                    for attr in list(vars(self.scanner).keys()):
                        if attr.startswith("_pm_gap_fired_"):
                            delattr(self.scanner, attr)
                    last_reset = now_date
                    log.info("🌅 New trading day — counters reset")

                # Check market hours
                now = datetime.now()
                market_open  = now.replace(hour=9,  minute=30, second=0)
                market_close = now.replace(hour=16, minute=0,  second=0)
                if not (market_open <= now <= market_close and now.weekday() < 5):
                    log.debug("Outside market hours — waiting...")
                    time.sleep(60)
                    continue

                # Close positions 15min before market close
                mins_to_close = (market_close - now).total_seconds() / 60
                if mins_to_close <= 15:
                    for sym in list(self.positions.keys()):
                        self._exit(sym, "EOD_CLOSE")
                    time.sleep(60)
                    continue

                # Monitor open positions
                if self.positions:
                    self._monitor_positions()

                # Scan for new trades
                if len(self.positions) < 1:
                    self._scan_and_trade()

                time.sleep(CONFIG.get("scan_interval_sec", 60))

            except KeyboardInterrupt:
                log.info("Shutting down...")
                self.journal.summary()
                break
            except Exception as e:
                log.error(f"Main loop error: {e}")
                import traceback
                log.debug(traceback.format_exc())
                time.sleep(30)

    def _scan_and_trade(self):
        # No new trades within 20min of close
        now          = datetime.now()
        market_close = now.replace(hour=16, minute=0, second=0)
        if (market_close - now).total_seconds() < 20 * 60:
            log.info("⏰ Too close to market close — no new trades")
            return

        log.info(f"Scanning {len(CONFIG['watchlist'])} stocks...")
        signals = self.scanner.scan_all()

        # Filter out already-in-position symbols
        signals = [s for s in signals if s.symbol not in self.positions]
        if not signals:
            log.info("No signals found this scan.")
            return

        log.info(f"Found {len(signals)} signal(s) — top ranked:")
        for i, s in enumerate(signals[:3]):
            log.info(f"  #{i+1} {s.summary()}")

        top = signals[0]
        log.info(f"\n⚡ Best signal: {top.symbol} {top.direction} "
                 f"(score: {top.score:.0f}/100)")

        # Step 1: Claude confirmation
        claude_data = {"decision": "BUY", "confidence": 100,
                       "direction": top.direction, "reasoning": "Rules only"}
        if CONFIG.get("require_claude", True) and self.claude:
            claude_data = self.claude.analyze(top)
            if claude_data.get("decision") != "BUY":
                log.info(f"Claude SKIP: {claude_data.get('reasoning')}")
                self.scanner.mark_traded(top.symbol)
                return
            if claude_data.get("confidence", 0) < CONFIG.get("claude_min_conf", 60):
                log.info(f"Low confidence ({claude_data.get('confidence')}%) — skip")
                self.scanner.mark_traded(top.symbol)
                return
            if claude_data.get("direction"):
                top.direction = claude_data["direction"]

        # Step 2: Get option quote
        expiry    = self.scanner._get_expiry(top.symbol, top.direction)
        strike    = OptionsHelper.round_strike(top.price, top.symbol)
        days_away = (datetime.strptime(expiry, "%Y-%m-%d").date() - date.today()).days
        symbol_max = CONFIG.get("max_premium_by_symbol", {}).get(
            top.symbol, CONFIG.get("max_premium", 1.00))

        # Hard skip: stock options more than 1 day away are almost always
        # too expensive for a $1.00 budget. Indices (SPX/SPY/QQQ) have 0DTE daily.
        INDEX_SYMBOLS = {"SPX", "SPY", "QQQ", "NDX", "IWM"}
        if days_away > 0 and top.symbol not in INDEX_SYMBOLS:
            log.warning(f"  {top.symbol}: skipping — nearest expiry is "
                        f"{days_away}d away ({expiry}). "
                        f"Stock options at {days_away}d expiry cost $3-10+, "
                        f"exceeds ${symbol_max:.2f} budget. "
                        f"Wait for a day with 0DTE options.")
            self.scanner.mark_traded(top.symbol)
            return

        if days_away > 1:
            log.info(f"  {top.symbol}: expiry {days_away}d away — higher theta")

        quote = OptionsHelper.get_option_quote(
            self.auth, top.symbol, expiry, strike, top.direction)

        if not quote:
            log.warning(f"No option quote for {top.symbol} — skipping")
            self.scanner.mark_traded(top.symbol)
            return
        if quote.get("mid", 0) <= 0:
            log.warning(f"Zero premium — skip")
            self.scanner.mark_traded(top.symbol)
            return

        # Step 3: Budget check
        symbol_max = CONFIG.get("max_premium_by_symbol", {}).get(
            top.symbol, CONFIG.get("max_premium", 1.00))
        total_cost = round(quote["mid"] * 100, 2)

        if quote["mid"] > symbol_max:
            log.warning(f"  {top.symbol}: premium ${quote['mid']:.2f} > "
                        f"budget ${symbol_max:.2f} — skip")
            self.scanner.mark_traded(top.symbol)
            return

        # Step 4: Risk manager
        self.risk.cfg.max_premium        = symbol_max
        self.risk.cfg.max_cost_per_trade = symbol_max * 100
        ok, reason = self.risk.check_entry(quote, len(self.positions))
        if not ok:
            log.info(f"  🛑 Risk block: {reason}")
            self.scanner.mark_traded(top.symbol)
            return

        # Step 5: Open position
        self.positions[top.symbol] = {
            "direction":   top.direction,
            "opt_symbol":  quote["symbol"],
            "entry_price": quote["mid"],
            "underlying":  top.price,
            "strike":      quote["strike"],
            "target_1":    top.target_1,
            "target_2":    top.target_2,
            "stop":        top.stop,
            "atr":         top.atr,
            "entry_time":  datetime.now(),
            "t1_hit":      False,
        }
        self.journal.open(top, quote, claude_data)
        self.scanner.mark_traded(top.symbol)

        log.info(
            f"\n"
            f"  ┌─ 🟢 {'[SHADOW] ' if self.mode=='shadow' else ''}TRADE OPENED: "
            f"{top.symbol} {top.direction}\n"
            f"  │  Entry underlying : ${top.price:.2f}\n"
            f"  │  Option premium   : ${quote['mid']:.2f}/contract "
            f"= ${total_cost:.0f} total (budget: ${symbol_max*100:.0f})\n"
            f"  │  Strike: ${quote['strike']:.2f}  Expiry: {quote.get('expiry','?')}\n"
            f"  │  T1: ${top.target_1:.2f}  "
            f"T2: ${top.target_2:.2f}  "
            f"Stop: ${top.stop:.2f}\n"
            f"  │  Signal: {top.signal_type} | Score: {top.score:.0f}/100\n"
            f"  └─────────────────────────────────────────"
        )

        # Step 6: Live order
        if self.mode == "live":
            OptionsHelper.place_order(
                self.auth, quote["symbol"],
                "BUY_TO_OPEN", CONFIG["contracts"],
                price=quote["ask"])

    def _monitor_positions(self):
        for symbol in list(self.positions.keys()):
            pos = self.positions[symbol]
            try:
                # Fetch full quote including bid/ask/low for accurate stop check
                resp = requests.get(
                    f"{CONFIG['market_url']}/quotes",
                    params={"symbols": symbol, "fields": "quote"},
                    headers=self.auth.get_headers(), timeout=5,
                )
                if resp.status_code != 200:
                    continue
                q = resp.json().get(symbol, {}).get("quote", {})

                # Use bid for CALLs (more conservative — what we'd sell at)
                # Use ask for PUTs (more conservative — what we'd sell at)
                # Also check the low of the current bar for stop triggering
                last_price = float(q.get("lastPrice", q.get("last", 0)))
                bid_price  = float(q.get("bidPrice",  q.get("bid", last_price)))
                ask_price  = float(q.get("askPrice",  q.get("ask", last_price)))
                low_price  = float(q.get("lowPrice",  q.get("low", last_price)))
                high_price = float(q.get("highPrice", q.get("high", last_price)))

                if not last_price:
                    continue

                current = last_price
                atr     = pos.get("atr", current * 0.005)  # stored at entry

                # For stop loss check, use the worst price seen this bar
                stop_check_price = low_price  if pos["direction"] == "CALL" else high_price

                direction = pos["direction"]
                entry_px  = pos["underlying"]
                entry_opt = pos["entry_price"]
                strike    = pos["strike"]
                t1        = pos.get("target_1", 0)
                t2        = pos.get("target_2", 0)
                stop_px   = pos.get("stop", 0)
                opt_sym   = pos.get("opt_symbol", "")

                # ── Fetch real option price for accurate P&L ──────
                opt_bid = opt_ask = opt_mid = None
                if opt_sym:
                    try:
                        oresp = requests.get(
                            f"{CONFIG['market_url']}/quotes",
                            params={"symbols": opt_sym, "fields": "quote"},
                            headers=self.auth.get_headers(), timeout=5,
                        )
                        if oresp.status_code == 200:
                            oq = oresp.json().get(opt_sym, {}).get("quote", {})
                            opt_bid = float(oq.get("bidPrice", oq.get("bid", 0)) or 0)
                            opt_ask = float(oq.get("askPrice", oq.get("ask", 0)) or 0)
                            if opt_bid > 0 and opt_ask > 0:
                                opt_mid = round((opt_bid + opt_ask) / 2, 2)
                    except Exception:
                        pass

                # Real P&L from option price; fallback to underlying estimate
                if opt_mid and opt_mid > 0:
                    pnl_real = round((opt_mid - entry_opt) * 100, 2)
                    pnl_pct  = round((opt_mid - entry_opt) / entry_opt * 100, 1)
                    pnl_str  = (f"Option: ${opt_bid:.2f}×${opt_ask:.2f} "
                                f"mid=${opt_mid:.2f} | "
                                f"P&L: {'+' if pnl_real>=0 else ''}${pnl_real:.2f} "
                                f"({'+' if pnl_pct>=0 else ''}{pnl_pct:.1f}%)")
                    pnl_sign = "+" if pnl_real >= 0 else ""
                    # Option premium stop: if lost 50% exit immediately
                    if opt_mid < entry_opt * 0.50:
                        log.warning(f"  🛑 {symbol}: OPTION PREMIUM STOP "
                                    f"(mid=${opt_mid:.2f} < 50% of entry ${entry_opt:.2f})")
                else:
                    move     = (current - entry_px) / entry_px
                    if direction == "PUT": move = -move
                    pnl_real = round(move * entry_opt * 100, 2)
                    pnl_pct  = round(move * 100, 1)
                    pnl_str  = (f"Est P&L: {'+' if pnl_real>=0 else ''}${abs(pnl_real):.2f} "
                                f"(underlying {'+' if pnl_pct>=0 else ''}{pnl_pct:.2f}%)")
                    pnl_sign = "+" if pnl_real >= 0 else ""

                move     = (current - entry_px) / entry_px
                if direction == "PUT": move = -move
                move_pct = move * 100

                if direction == "CALL":
                    dist_t1   = t1 - current if t1 else 0
                    dist_t2   = t2 - current if t2 else 0
                    dist_stop = current - stop_px if stop_px else 0
                    dir_arrow = "↑" if current > entry_px else "↓"
                else:
                    dist_t1   = current - t1 if t1 else 0
                    dist_t2   = current - t2 if t2 else 0
                    dist_stop = stop_px - current if stop_px else 0
                    dir_arrow = "↓" if current < entry_px else "↑"

                commentary = []
                if pnl_real > 0:
                    if pnl_pct >= 50:  commentary.append("🚀 strong profit!")
                    else:              commentary.append("moving in our favour")
                elif pnl_real < 0:
                    if pnl_pct <= -30: commentary.append("moving against us ⚠️")
                    else:              commentary.append("consolidating / flat")
                else:
                    commentary.append("at breakeven")
                if t1 and dist_t1 <= 0 and not pos.get("t1_hit"):
                    commentary.append("✅ T1 REACHED")
                elif t1 and dist_t1 > 0 and dist_t1 < atr * 0.5:
                    commentary.append(f"approaching T1 (${dist_t1:.2f} away)")
                if stop_px and dist_stop < atr * 0.3:
                    commentary.append(f"⚠️  near stop (${dist_stop:.2f} cushion)")

                entry_time  = pos.get("entry_time", datetime.now())
                elapsed_min = (datetime.now() - entry_time).total_seconds() / 60
                bars_held   = int(elapsed_min / CONFIG["bar_freq_min"])
                time_held   = int(elapsed_min)

                log.info(
                    f"\n"
                    f"  ┌─ 📊 POSITION: {symbol} {direction} "
                    f"Strike:${strike} Entry:${entry_opt:.2f}\n"
                    f"  │  Underlying : entry=${entry_px:.2f} → now=${current:.2f} "
                    f"{dir_arrow} ({move_pct:+.2f}%)\n"
                    f"  │  {pnl_str}\n"
                    f"  │  T1: ${t1:.2f} "
                    f"({'REACHED ✅' if dist_t1<=0 else f'${dist_t1:.2f} to go'})"
                    f"  T2: ${t2:.2f} (${dist_t2:.2f} to go)\n"
                    f"  │  Stop: ${stop_px:.2f} | Check: ${stop_check_price:.2f} "
                    f"({'🟢 safe' if (direction=='CALL' and stop_check_price > stop_px) or (direction=='PUT' and stop_check_price < stop_px) else '🔴 HIT'})\n"
                    f"  │  Held: {bars_held} bars ({time_held}min)\n"
                    f"  │  {' | '.join(commentary)}\n"
                    f"  └─────────────────────────────────────────"
                )

                # ── Exit checks ───────────────────────────────────
                reason = None

                # Option premium stop: lost 50% of entry value
                if opt_mid and opt_mid < entry_opt * 0.50:
                    reason = f"OPTION_STOP (mid=${opt_mid:.2f} < 50% of entry ${entry_opt:.2f})"
                    log.warning(f"  🛑 {symbol}: {reason}")
                if stop_px:
                    if direction == "CALL" and stop_check_price <= stop_px:
                        reason = "STOP_LOSS"
                        log.warning(f"  🛑 {symbol}: STOP HIT "
                                    f"low=${stop_check_price:.2f} ≤ stop=${stop_px:.2f} "
                                    f"(last=${current:.2f})")
                    elif direction == "PUT" and stop_check_price >= stop_px:
                        reason = "STOP_LOSS"
                        log.warning(f"  🛑 {symbol}: STOP HIT "
                                    f"high=${stop_check_price:.2f} ≥ stop=${stop_px:.2f} "
                                    f"(last=${current:.2f})")

                # 2. Percentage stop fallback (10% move against us)
                elif move <= -CONFIG.get("stop_loss_pct", 0.10):
                    reason = "STOP_LOSS_PCT"
                    log.warning(f"  🛑 {symbol}: PCT STOP ({move_pct:.2f}%)")

                # 3. T1 hit — hold for T2
                elif t1 and dist_t1 <= 0 and not pos.get("t1_hit"):
                    pos["t1_hit"] = True
                    log.info(f"  🎯 {symbol}: T1 HIT at ${current:.2f}! "
                             f"Holding for T2=${t2:.2f}")

                # 4. T2 hit — full profit
                elif t2 and dist_t2 <= 0:
                    reason = "TARGET_2_HIT"
                    log.info(f"  🏆 {symbol}: T2 HIT at ${current:.2f}! "
                             f"Taking full profit.")

                # 5. Trailing stop after T1
                elif pos.get("t1_hit"):
                    trail = (entry_px + (current - entry_px) * 0.5
                             if direction == "CALL"
                             else entry_px - (entry_px - current) * 0.5)
                    if direction == "CALL" and current < trail:
                        reason = "TRAIL_STOP"
                        log.info(f"  📉 {symbol}: Trail stop "
                                 f"(${current:.2f} < trail ${trail:.2f})")
                    elif direction == "PUT" and current > trail:
                        reason = "TRAIL_STOP"
                        log.info(f"  📈 {symbol}: Trail stop "
                                 f"(${current:.2f} > trail ${trail:.2f})")

                # 6. Time stop — 0DTE, exit 20min before close
                elif self._near_close():
                    reason = "EOD_CLOSE"
                    log.info(f"  🕐 {symbol}: Closing — 20min to market close")

                if reason:
                    self._exit(symbol, reason)

            except Exception as e:
                log.error(f"Monitor error {symbol}: {e}")

    def _exit(self, symbol: str, reason: str):
        if symbol not in self.positions: return
        pos = self.positions.pop(symbol)
        log.info(f"  📤 Exiting {symbol}: {reason}")
        if self.mode == "live" and pos.get("opt_symbol"):
            OptionsHelper.place_order(
                self.auth, pos["opt_symbol"],
                "SELL_TO_CLOSE", CONFIG["contracts"])
        self.journal.close(0, 0, reason)
        self.risk.record_trade(0)

    def _near_close(self) -> bool:
        now   = datetime.now()
        close = now.replace(hour=16, minute=0, second=0)
        return (close - now).total_seconds() < 20 * 60


# ══════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Schwab Multi-Stock Options Scanner")
    parser.add_argument("--mode",    choices=["shadow", "live"], default="shadow")
    parser.add_argument("--symbols", nargs="+", help="Override watchlist")
    parser.add_argument("--trades",  type=int, default=3, help="Max trades/day")
    args = parser.parse_args()

    if args.symbols:
        CONFIG["watchlist"] = [s.upper() for s in args.symbols]
        log.info(f"Watchlist override: {CONFIG['watchlist']}")

    bot = ScannerBot(mode=args.mode, max_trades=args.trades)
    bot.run()


if __name__ == "__main__":
    main()
