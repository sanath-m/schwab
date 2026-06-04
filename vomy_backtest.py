"""
╔══════════════════════════════════════════════════════════════════╗
║   Vomy Backtest — Visual + Statistical                           ║
║   Tests Vomy detector against real Schwab historical data        ║
║   Shows exactly WHERE signals fired on the price chart           ║
╚══════════════════════════════════════════════════════════════════╝

WHAT THIS DOES:
  1. Fetches real historical bars from Schwab for any stock
  2. Replays bars one by one (like a live feed)
  3. Runs VomyDetector on each bar
  4. Records every signal: when it fired, stage, direction, price
  5. Simulates the trade: entry, stop, target
  6. Generates an HTML chart showing:
       • Candlesticks with EMA8/13/21/48 ribbon
       • Green arrows where inverse Vomy fired (CALL)
       • Red arrows where bearish Vomy fired (PUT)
       • Blue lines for targets, red lines for stops
       • Trade outcome: ✅ win or ❌ loss
  7. Prints full stats: win rate, avg gain, best/worst

USAGE:
  # Test SPY last 5 days
  python3.11 vomy_backtest.py --symbol SPY --days 5

  # Test multiple stocks
  python3.11 vomy_backtest.py --symbol NVDA --days 10
  python3.11 vomy_backtest.py --symbol QQQ --days 5

  # Test with specific minimum stage
  python3.11 vomy_backtest.py --symbol SPY --days 5 --min-stage 4

OUTPUT:
  vomy_backtest_SPY.html  ← open in browser to see visual chart
  vomy_backtest_SPY.json  ← raw signal data
"""

import argparse
import json
import logging
import os
import sys
import requests
import base64
from datetime import datetime, timedelta, date
from pathlib import Path

import pandas as pd
import numpy as np

# Import our Vomy detector
sys.path.insert(0, str(Path(__file__).parent))
from vomy_detector import (VomyDetector, VomySignal, vomy_to_scanner_score,
                           SignalDetector, Signal)

# Import trade logger (must be in same folder as this script)
try:
    from trade_logger import log_trade
    _TRADE_LOGGER_OK = True
except ImportError as _e:
    _TRADE_LOGGER_OK = False
    _TRADE_LOGGER_ERR = str(_e)
except Exception as _e:
    _TRADE_LOGGER_OK = False
    _TRADE_LOGGER_ERR = str(_e)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
#  Schwab Data Fetcher
# ══════════════════════════════════════════════════════════════════
class SchwabData:

    def __init__(self):
        token_file = Path.home() / "Trading" / "schwab_tokens.json"
        if not token_file.exists():
            log.error("No token file. Run schwab_auth.py first.")
            sys.exit(1)
        tokens = json.loads(token_file.read_text())
        self.access_token  = tokens.get("access_token")
        self.refresh_token = tokens.get("refresh_token")
        app_key    = os.getenv("SCHWAB_APP_KEY", "")
        app_secret = os.getenv("SCHWAB_APP_SECRET", "")
        self._maybe_refresh(app_key, app_secret, tokens)

    def _maybe_refresh(self, key, secret, tokens):
        expiry_str = tokens.get("token_expiry")
        if not expiry_str:
            return
        expiry = datetime.fromisoformat(expiry_str)
        if datetime.now() >= expiry - timedelta(minutes=2):
            log.info("Refreshing token...")
            b64 = base64.b64encode(f"{key}:{secret}".encode()).decode()
            resp = requests.post(
                "https://api.schwabapi.com/v1/oauth/token",
                headers={"Authorization": f"Basic {b64}",
                         "Content-Type": "application/x-www-form-urlencoded"},
                data={"grant_type": "refresh_token",
                      "refresh_token": self.refresh_token}
            )
            if resp.status_code == 200:
                self.access_token = resp.json()["access_token"]

    def get_bars(self, symbol: str, days: int,
                  freq_min: int = 10) -> pd.DataFrame:
        """
        Fetch historical bars. Requests days+2 to ensure we always get
        the requested number of complete trading days even when called
        before market open or on a Monday.
        """
        sym = "$SPX" if symbol == "SPX" else symbol
        log.info(f"Fetching {days}D of {freq_min}-min bars for {sym}...")

        now_utc = datetime.utcnow()
        end_ms  = int(now_utc.timestamp() * 1000)

        # Request extra days — Schwab only counts days WITH data
        # so before market open today counts as 0 days
        fetch_days = days + 2

        resp = requests.get(
            "https://api.schwabapi.com/marketdata/v1/pricehistory",
            params={
                "symbol":        sym,
                "periodType":    "day",
                "period":        fetch_days,
                "frequencyType": "minute",
                "frequency":     freq_min,
                "needExtendedHoursData": False,
                "endDate":       end_ms,
            },
            headers={"Authorization": f"Bearer {self.access_token}",
                     "Accept": "application/json"},
            timeout=15,
        )

        if resp.status_code == 429:
            log.error("Rate limited — wait 30 seconds and try again.")
            sys.exit(1)
        resp.raise_for_status()

        candles = resp.json().get("candles", [])
        if not candles:
            log.error(f"No data returned for {symbol}")
            sys.exit(1)

        df = pd.DataFrame(candles)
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

        # Keep only the last `days` worth of unique trading dates
        df["_date"] = df["time"].dt.strftime("%Y-%m-%d")
        unique_dates = sorted(df["_date"].unique())
        keep_dates   = set(unique_dates[-days:])
        df = df[df["_date"].isin(keep_dates)].drop(columns=["_date"])

        # Tag "today" as the LAST date in the dataset.
        # Before market open, actual calendar today has no bars yet,
        # so we treat the most recent trading day as "today".
        last_date_in_data = df["time"].dt.strftime("%Y-%m-%d").max()
        df["is_today"] = df["time"].dt.strftime("%Y-%m-%d") == last_date_in_data

        today_count = int(df["is_today"].sum())
        log.info(f"Received {len(df)} bars: "
                 f"{df.iloc[0]['time'].strftime('%Y-%m-%d %H:%M')} → "
                 f"{df.iloc[-1]['time'].strftime('%Y-%m-%d %H:%M ET')} "
                 f"({today_count} bars on {last_date_in_data})")
        return df.reset_index(drop=True)

    def get_premarket_levels(self, symbol: str,
                              target_date: str = None) -> dict:
        """
        Fetch premarket high/low for target_date (default = today).
        Uses extended hours 5-min bars, filters bars before 9:30 AM.
        """
        sym     = "$SPX" if symbol == "SPX" else symbol
        now_utc = datetime.utcnow()
        end_ms  = int(now_utc.timestamp() * 1000)

        # If target_date is yesterday, set endDate to end of that day
        if target_date:
            from datetime import date as _date
            td = datetime.strptime(target_date, "%Y-%m-%d")
            # end of that trading day ET = 16:00 ET = 20:00 UTC
            end_dt = td.replace(hour=20, minute=0, second=0)
            end_ms = int(end_dt.timestamp() * 1000)
            check_date = target_date
        else:
            check_date = (datetime.utcnow() - timedelta(hours=4)).strftime("%Y-%m-%d")

        try:
            resp = requests.get(
                "https://api.schwabapi.com/marketdata/v1/pricehistory",
                params={
                    "symbol":                sym,
                    "periodType":            "day",
                    "period":                1,
                    "frequencyType":         "minute",
                    "frequency":             5,
                    "needExtendedHoursData": True,
                    "endDate":               end_ms,
                },
                headers={"Authorization": f"Bearer {self.access_token}",
                         "Accept": "application/json"},
                timeout=15,
            )
            if resp.status_code != 200:
                return {}

            candles = resp.json().get("candles", [])
            if not candles:
                return {}

            df = pd.DataFrame(candles)
            df["time"] = (
                pd.to_datetime(df["datetime"], unit="ms", utc=True)
                .dt.tz_convert("America/New_York")
                .dt.tz_localize(None)
            )
            df["high"]  = df["high"].astype(float)
            df["low"]   = df["low"].astype(float)
            df["open"]  = df["open"].astype(float)
            df["close"] = df["close"].astype(float)

            # Keep only premarket bars (before 9:30 AM on check_date)
            pm = df[
                (df["time"].dt.strftime("%Y-%m-%d") == check_date) &
                ((df["time"].dt.hour < 9) |
                 ((df["time"].dt.hour == 9) & (df["time"].dt.minute < 30)))
            ]

            if pm.empty:
                log.info(f"  {symbol}: no premarket bars for {check_date}")
                return {}

            result = {
                "pm_high":  round(float(pm["high"].max()),   2),
                "pm_low":   round(float(pm["low"].min()),    2),
                "pm_open":  round(float(pm.iloc[0]["open"]), 2),
                "pm_close": round(float(pm.iloc[-1]["close"]), 2),
            }
            log.info(f"  {symbol} ({check_date}): "
                     f"PM H=${result['pm_high']:.2f} "
                     f"L=${result['pm_low']:.2f} "
                     f"O=${result['pm_open']:.2f} "
                     f"C=${result['pm_close']:.2f}")
            return result

        except Exception as e:
            log.warning(f"Premarket fetch error: {e}")
            return {}
        """
        Fetch today's premarket high/low using extended hours data.
        Returns {"pm_high": float, "pm_low": float, "pm_open": float}
        or empty dict if not available.
        """
        sym     = "$SPX" if symbol == "SPX" else symbol
        now_utc = datetime.utcnow()
        end_ms  = int(now_utc.timestamp() * 1000)

        try:
            resp = requests.get(
                "https://api.schwabapi.com/marketdata/v1/pricehistory",
                params={
                    "symbol":        sym,
                    "periodType":    "day",
                    "period":        1,
                    "frequencyType": "minute",
                    "frequency":     5,
                    "needExtendedHoursData": True,   # ← include premarket
                    "endDate":       end_ms,
                },
                headers={"Authorization": f"Bearer {self.access_token}",
                         "Accept": "application/json"},
                timeout=15,
            )
            if resp.status_code != 200:
                return {}

            candles = resp.json().get("candles", [])
            if not candles:
                return {}

            df = pd.DataFrame(candles)
            df["time"] = (
                pd.to_datetime(df["datetime"], unit="ms", utc=True)
                .dt.tz_convert("America/New_York")
                .dt.tz_localize(None)
            )
            df["high"]  = df["high"].astype(float)
            df["low"]   = df["low"].astype(float)
            df["open"]  = df["open"].astype(float)
            df["close"] = df["close"].astype(float)

            # Premarket = bars before 9:30 AM today
            pm = df[df["time"].dt.hour < 9]
            pm = pm[~((df["time"].dt.hour == 9) & (df["time"].dt.minute >= 30))]
            pm = pm[pm["time"].dt.strftime("%Y-%m-%d") ==
                    (datetime.utcnow() - timedelta(hours=4)).strftime("%Y-%m-%d")]

            if pm.empty:
                log.info(f"  {symbol}: No premarket data available yet")
                return {}

            pm_high  = float(pm["high"].max())
            pm_low   = float(pm["low"].min())
            pm_open  = float(pm.iloc[0]["open"])
            pm_close = float(pm.iloc[-1]["close"])

            log.info(f"  {symbol}: Premarket H=${pm_high:.2f} "
                     f"L=${pm_low:.2f} O=${pm_open:.2f} C=${pm_close:.2f}")
            return {
                "pm_high":  pm_high,
                "pm_low":   pm_low,
                "pm_open":  pm_open,
                "pm_close": pm_close,
            }
        except Exception as e:
            log.warning(f"Premarket fetch error: {e}")
            return {}


# ══════════════════════════════════════════════════════════════════
#  Vomy Backtest Engine
# ══════════════════════════════════════════════════════════════════
class VomyBacktester:

    def __init__(self, symbol: str, min_stage: int = 3,
                  min_conf: int = 55):
        self.symbol    = symbol
        self.min_stage = min_stage
        self.min_conf  = min_conf
        self.signals   = []
        self.trades    = []
        self.pm_levels = {}   # set externally before run()

    def _check_premarket_break(self, bar, window: pd.DataFrame,
                                pm: dict) -> object | None:
        """
        Detects a clean break above premarket high (CALL)
        or below premarket low (PUT).

        Rules:
          CALL: close > pm_high AND previous bar closed below pm_high
                (fresh break, not already through it)
          PUT:  close < pm_low  AND previous bar closed above pm_low
          Requires: only within first 2 hours of market open (9:30-11:30)
          Stop:  pm_low  (for CALL) or pm_high (for PUT)
          Target: pm_high + 2×ATR (for CALL), pm_low - 2×ATR (for PUT)
        """
        if len(window) < 3:
            return None

        bar_time = pd.to_datetime(bar["time"])
        # Only trade premarket breaks in first 2 hours
        if not (9 <= bar_time.hour < 11 or
                (bar_time.hour == 11 and bar_time.minute == 0)):
            return None
        # Not before market open
        if bar_time.hour < 9 or (bar_time.hour == 9 and bar_time.minute < 30):
            return None

        close = float(bar["close"])
        prev  = float(window.iloc[-2]["close"])
        atr   = float(window["close"].diff().abs().ewm(span=14).mean().iloc[-1])
        if pd.isna(atr) or atr <= 0:
            atr = close * 0.005

        pm_high = pm.get("pm_high", 0)
        pm_low  = pm.get("pm_low",  0)

        direction = None
        if pm_high and close > pm_high and prev <= pm_high:
            direction = "CALL"
            stop   = round(pm_low if pm_low else close - atr * 1.5, 2)
            t1     = round(pm_high + atr * 1.5, 2)
            t2     = round(pm_high + atr * 3.0, 2)
            reason = (f"PREMARKET_BREAK CALL | broke above PM high "
                      f"${pm_high:.2f} (prev=${prev:.2f} now=${close:.2f}) "
                      f"| stop=PM low ${stop:.2f}")
        elif pm_low and close < pm_low and prev >= pm_low:
            direction = "PUT"
            stop   = round(pm_high if pm_high else close + atr * 1.5, 2)
            t1     = round(pm_low - atr * 1.5, 2)
            t2     = round(pm_low - atr * 3.0, 2)
            reason = (f"PREMARKET_BREAK PUT | broke below PM low "
                      f"${pm_low:.2f} (prev=${prev:.2f} now=${close:.2f}) "
                      f"| stop=PM high ${stop:.2f}")

        if not direction:
            return None

        # Build a minimal signal object compatible with the rest of the code
        class PMSignal:
            pass

        s = PMSignal()
        s.direction   = direction
        s.strategy    = "PREMARKET_BREAK"
        s.stage       = 3          # treat as Stage 3 for filtering
        s.confidence  = 80
        s.score       = 80.0
        s.price       = close
        s.ema8        = close
        s.ema13       = close
        s.ema21       = close
        s.ema48       = close
        s.atr         = atr
        s.target_1    = t1
        s.target_2    = t2
        s.stop        = stop
        s.reason      = reason
        s.has_disp    = True
        s.is_pm_break = True
        return s

    def run(self, df: pd.DataFrame) -> list:
        """
        Replay bars bar-by-bar using ALL strategies (Vomy + EMA48_Break + Momentum).
        """
        log.info(f"Replaying {len(df)} bars — Vomy + EMA48_Break + Momentum strategies")
        log.info(f"Min stage: {self.min_stage} | Min conf: {self.min_conf}%")
        log.info("-" * 60)

        in_trade        = False
        trade_entry     = None
        last_signal_bar = -999
        last_exit_reason= None
        last_exit_dir   = None

        df_live = VomyDetector.compute_ribbon(df.copy())

        for i in range(50, len(df_live)):
            window = df_live.iloc[:i+1].copy()
            bar    = window.iloc[-1]

            # ── Monitor open trade for exit ───────────────────────
            if in_trade and trade_entry:
                result = self._check_exit(bar, trade_entry)
                if result:
                    trade_entry["exit_bar"]   = i
                    trade_entry["exit_time"]  = str(bar["time"])
                    trade_entry["exit_price"] = float(bar["close"])
                    trade_entry["exit_reason"]= result

                    move = ((trade_entry["exit_price"] -
                             trade_entry["entry_price"])
                            / trade_entry["entry_price"])
                    if trade_entry["direction"] == "PUT":
                        move = -move

                    pnl = round(move * 100 * 10 * 1, 2)
                    trade_entry["pnl"]      = pnl
                    trade_entry["won"]      = pnl > 0
                    trade_entry["move_pct"] = round(move * 100, 2)

                    self.trades.append(trade_entry)
                    last_exit_reason = result
                    last_exit_dir    = trade_entry["direction"]
                    in_trade         = False
                    trade_entry      = None

                    emoji = "✅" if pnl > 0 else "❌"
                    log.info(f"  {emoji} Exit @ ${bar['close']:.2f} "
                             f"({result}) P&L: ${pnl:+.2f} "
                             f"move: {move*100:+.1f}%")

            if in_trade:
                continue

            if i - last_signal_bar < 6:
                continue

            # ── Run ALL strategies via SignalDetector ─────────────
            sig = SignalDetector.detect(window, self.symbol,
                                        pm_levels=self.pm_levels)

            # ── PREMARKET_BREAK is now handled inside SignalDetector ─
            pm_sig = None  # no longer needed separately

            if not sig and not pm_sig:
                continue

            if not sig:
                continue

            if sig.stage < self.min_stage and not getattr(sig, "is_pm_break", False):
                continue
            if sig.confidence < self.min_conf:
                continue

            # After stop loss: only take opposite direction for 3 bars
            if (last_exit_reason == "STOP_LOSS" and last_exit_dir and
                    i - last_signal_bar <= 3):
                expected = "CALL" if last_exit_dir == "PUT" else "PUT"
                if sig.direction != expected:
                    continue

            # ── Signal accepted ───────────────────────────────────
            signal_info = {
                "bar_index":  i,
                "time":       str(bar["time"]),
                "direction":  sig.direction,
                "strategy":   getattr(sig, "strategy", "VOMY"),
                "stage":      sig.stage,
                "confidence": sig.confidence,
                "score":      round(sig.score, 1),
                "price":      float(bar["close"]),
                "ema8":       sig.ema8,
                "ema13":      sig.ema13,
                "ema21":      sig.ema21,
                "ema48":      sig.ema48,
                "atr":        sig.atr,
                "target_1":   sig.target_1,
                "target_2":   sig.target_2,
                "stop":       sig.stop,
                "has_fins":   getattr(sig, "has_disp", getattr(sig, "has_fins", False)),
                "reason":     sig.reason,
                "is_reentry": False,
                "reentry_why":[],
            }
            self.signals.append(signal_info)
            last_signal_bar = i

            strategy = getattr(sig, "strategy", "VOMY")
            log.info(f"⚡ [{bar['time']}] "
                     f"{strategy} Stage{sig.stage} {sig.direction} "
                     f"@ ${bar['close']:.2f} conf:{sig.confidence}%")
            log.info(f"   {sig.reason}")
            log.info(f"   T1:${sig.target_1} T2:${sig.target_2} Stop:${sig.stop}")

            in_trade    = True
            trade_entry = {
                **signal_info,
                "entry_price":  float(bar["close"]),
                "entry_bar":    i,
                "entry_time":   str(bar["time"]),
                "atr":          sig.atr,
                "current_stop": sig.stop,
                "best_price":   float(bar["close"]),
            }

        return self.trades

    def _check_exit(self, bar, trade: dict) -> str:
        """
        Check exit using trailing stop + EMA-based targets.

        TRAILING STOP LOGIC (step-up):
          Entry → initial stop at EMA48 ± 1 ATR
          Price moves 1 ATR in our favor → stop moves to breakeven
          Price moves 2 ATR in our favor → stop moves to +1 ATR
          Price moves 3 ATR in our favor → stop moves to +2 ATR
          This lets winners run while protecting gains.

        TARGETS: Use EMA levels (natural S/R), not fixed ATR multiples.
          T1 = EMA21 (first natural target — ribbon midpoint)
          T2 = 3× ATR (extended target for strong moves)
        """
        high      = float(bar["high"])
        low       = float(bar["low"])
        close     = float(bar["close"])
        direction = trade["direction"]
        entry     = trade["entry_price"]
        atr       = trade.get("atr", (entry * 0.003))  # fallback ~0.3%
        t2        = trade["target_2"]

        # ── Update trailing stop ──────────────────────────────
        # Track best price seen since entry
        if direction == "CALL":
            best   = trade.get("best_price", entry)
            best   = max(best, high)
            trade["best_price"] = best
            gain_atrs = (best - entry) / atr if atr > 0 else 0

            # Step-up trailing stop levels
            if gain_atrs >= 3.0:
                trail_stop = entry + atr * 2.0   # lock in 2 ATR gain
            elif gain_atrs >= 2.0:
                trail_stop = entry + atr * 1.0   # lock in 1 ATR gain
            elif gain_atrs >= 1.0:
                trail_stop = entry                # move to breakeven
            else:
                trail_stop = trade["stop"]        # original stop

            trade["current_stop"] = max(
                trade.get("current_stop", trade["stop"]), trail_stop)

            # Check stop hit (use LOW of bar)
            if low <= trade["current_stop"]:
                if trade["current_stop"] > entry:
                    return "TRAIL_STOP_PROFIT"
                elif trade["current_stop"] == entry:
                    return "TRAIL_STOP_BREAKEVEN"
                else:
                    return "STOP_LOSS"

            # T2 target (extended move)
            if high >= t2:
                return "TARGET_2_HIT"

        else:  # PUT
            best   = trade.get("best_price", entry)
            best   = min(best, low)
            trade["best_price"] = best
            gain_atrs = (entry - best) / atr if atr > 0 else 0

            if gain_atrs >= 3.0:
                trail_stop = entry - atr * 2.0
            elif gain_atrs >= 2.0:
                trail_stop = entry - atr * 1.0
            elif gain_atrs >= 1.0:
                trail_stop = entry
            else:
                trail_stop = trade["stop"]

            trade["current_stop"] = min(
                trade.get("current_stop", trade["stop"]), trail_stop)

            # Check stop hit (use HIGH of bar)
            if high >= trade["current_stop"]:
                if trade["current_stop"] < entry:
                    return "TRAIL_STOP_PROFIT"
                elif trade["current_stop"] == entry:
                    return "TRAIL_STOP_BREAKEVEN"
                else:
                    return "STOP_LOSS"

            # T2 target
            if low <= t2:
                return "TARGET_2_HIT"

        # Time stop: 25 bars max (~4 hours on 10-min bars)
        bars_held = bar.name - trade["entry_bar"] if hasattr(bar, 'name') else 0
        if bars_held >= 25:
            return "TIME_STOP"

        return None

    def print_summary(self):
        """Print backtest statistics."""
        log.info("\n" + "=" * 60)
        log.info(f"  VOMY BACKTEST — {self.symbol}")
        log.info("=" * 60)
        log.info(f"  Signals detected : {len(self.signals)}")
        log.info(f"  Trades simulated : {len(self.trades)}")

        if not self.trades:
            log.info("  No completed trades.")
            return

        df   = pd.DataFrame(self.trades)
        wins = df[df["won"] == True]

        log.info(f"  Win rate         : "
                 f"{len(wins)/len(df)*100:.0f}% ({len(wins)}/{len(df)})")
        log.info(f"  Avg move         : "
                 f"{df['move_pct'].mean():+.1f}%")
        log.info(f"  Best move        : {df['move_pct'].max():+.1f}%")
        log.info(f"  Worst move       : {df['move_pct'].min():+.1f}%")

        log.info(f"\n  By Stage:")
        for stage in sorted(df["stage"].unique()):
            grp = df[df["stage"] == stage]
            w   = grp[grp["won"] == True]
            log.info(f"    Stage {stage}: "
                     f"{len(grp)} trades | "
                     f"WR:{len(w)/len(grp)*100:.0f}% | "
                     f"Avg:{grp['move_pct'].mean():+.1f}%")

        log.info(f"\n  By Direction:")
        for d in df["direction"].unique():
            grp = df[df["direction"] == d]
            w   = grp[grp["won"] == True]
            log.info(f"    {d}: {len(grp)} trades | "
                     f"WR:{len(w)/len(grp)*100:.0f}% | "
                     f"Avg:{grp['move_pct'].mean():+.1f}%")

        log.info(f"\n  Exit Reasons:")
        for reason, count in df["exit_reason"].value_counts().items():
            log.info(f"    {reason}: {count}")
        log.info("=" * 60)


# ══════════════════════════════════════════════════════════════════
#  HTML Chart Generator
# ══════════════════════════════════════════════════════════════════
def generate_html_chart(df: pd.DataFrame, signals: list,
                         trades: list, symbol: str,
                         output_file: str):
    """
    Self-contained HTML chart — zero external dependencies.
    Uses pure HTML5 Canvas. Works offline, no CDN needed.
    """
    df_ribbon = VomyDetector.compute_ribbon(df.copy())

    # Build data as JSON for inline JS
    candle_list = []
    for _, r in df_ribbon.iterrows():
        candle_list.append({
            "t":  int(r["time"].timestamp() * 1000),
            "o":  round(float(r["open"]),  2),
            "h":  round(float(r["high"]),  2),
            "l":  round(float(r["low"]),   2),
            "c":  round(float(r["close"]), 2),
            "e8": round(float(r["ema8"]),  2) if not pd.isna(r.get("ema8", float("nan"))) else None,
            "e13":round(float(r["ema13"]), 2) if not pd.isna(r.get("ema13",float("nan"))) else None,
            "e21":round(float(r["ema21"]), 2) if not pd.isna(r.get("ema21",float("nan"))) else None,
            "e48":round(float(r["ema48"]), 2) if not pd.isna(r.get("ema48",float("nan"))) else None,
        })

    # Signal markers
    trade_map = {tr["bar_index"]: tr for tr in trades}
    signal_list = []
    for sig in signals:
        trade = trade_map.get(sig["bar_index"])
        won   = trade["won"] if trade else None
        signal_list.append({
            "bar_idx":    sig["bar_index"],
            "direction":  sig["direction"],
            "stage":      sig["stage"],
            "conf":       sig["confidence"],
            "price":      sig["price"],
            "t1":         sig["target_1"],
            "t2":         sig["target_2"],
            "stop":       sig["stop"],
            "won":        won,
            "exit_reason":trade["exit_reason"] if trade else "",
            "pnl":        trade.get("pnl", 0) if trade else 0,
            "is_reentry": sig.get("is_reentry", False),
            "reentry_why":sig.get("reentry_why", []),
        })

    exit_list = []
    for tr in trades:
        # exit_bar may be missing if trade ended at last bar
        exit_bar = tr.get("exit_bar")
        if exit_bar is None:
            exit_bar = tr.get("bar_index", 0)
        exit_price = tr.get("exit_price")
        if exit_price is None:
            exit_price = tr.get("entry_price", 0)
        exit_list.append({
            "bar_idx": int(exit_bar),
            "price":   float(exit_price),
            "reason":  str(tr.get("exit_reason", "UNKNOWN")),
            "pnl":     float(tr.get("pnl", 0)),
            "won":     bool(tr.get("won", False)),
        })

    candles_js  = json.dumps(candle_list)
    signals_js  = json.dumps(signal_list)
    exits_js    = json.dumps(exit_list)

    win_count  = sum(1 for t in trades if t.get("won"))
    loss_count = len(trades) - win_count
    avg_move   = (sum(t.get("move_pct", 0) for t in trades) / len(trades)) if trades else 0
    wr_str     = f"{win_count/len(trades)*100:.0f}%" if trades else "N/A"

    html = """<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Vomy Backtest — """ + symbol + """</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { background:#131722; color:#d1d4dc; font-family:'Segoe UI',Arial,sans-serif; overflow-x:hidden; }
#header { padding:14px 20px; background:#1e222d; border-bottom:1px solid #2a2e39; }
h1 { font-size:18px; color:#fff; margin-bottom:8px; }
#stats { display:flex; gap:12px; flex-wrap:wrap; }
.stat { background:#2a2e39; padding:6px 12px; border-radius:5px; font-size:12px; }
.stat b { display:block; font-size:15px; margin-top:2px; }
#controls { padding:8px 20px; background:#1a1e2d; display:flex; gap:12px; align-items:center; font-size:13px; }
#controls label { color:#9598a1; }
#controls select, #controls input { background:#2a2e39; color:#d1d4dc; border:1px solid #363a45; border-radius:4px; padding:3px 8px; }
#wrap { position:relative; }
canvas { display:block; cursor:crosshair; }
#tooltip { position:absolute; display:none; background:rgba(19,23,34,0.97);
           border:1px solid #363a45; border-radius:6px; padding:8px 12px;
           font-size:12px; pointer-events:none; z-index:10; min-width:160px; }
#legend { position:absolute; top:8px; right:8px; background:rgba(19,23,34,0.92);
          border:1px solid #363a45; border-radius:6px; padding:10px 14px; font-size:12px; }
.leg { display:flex; align-items:center; gap:7px; margin:3px 0; }
.dot { width:9px; height:9px; border-radius:50%; flex-shrink:0; }
</style>
</head>
<body>
<div id="header">
  <h1>&#x1F525; Vomy Backtest &mdash; """ + symbol + """</h1>
  <div id="stats">
    <div class="stat">Signals<b style="color:#00bcd4">""" + str(len(signals)) + """</b></div>
    <div class="stat">Trades<b style="color:#00bcd4">""" + str(len(trades)) + """</b></div>
    <div class="stat">Wins<b style="color:#00E676">""" + str(win_count) + """</b></div>
    <div class="stat">Losses<b style="color:#FF1744">""" + str(loss_count) + """</b></div>
    <div class="stat">Win Rate<b style="color:#00bcd4">""" + wr_str + """</b></div>
    <div class="stat">Avg Move<b style="color:""" + ("#00E676" if avg_move >= 0 else "#FF1744") + """">""" + f"{avg_move:+.2f}%" + """</b></div>
  </div>
</div>
<div id="controls">
  <label>Zoom:</label>
  <input type="range" id="zoom" min="4" max="30" value="8" style="width:120px">
  <label>Scroll:</label>
  <input type="range" id="scroll" min="0" max="100" value="100" style="width:200px">
  <span id="dateLabel" style="color:#00bcd4;margin-left:8px"></span>
</div>
<div id="wrap">
  <canvas id="chart"></canvas>
  <div id="tooltip"></div>
  <div id="legend">
    <div class="leg"><div class="dot" style="background:#00E5FF"></div>EMA 8</div>
    <div class="leg"><div class="dot" style="background:#26C6DA"></div>EMA 13</div>
    <div class="leg"><div class="dot" style="background:#9575CD"></div>EMA 21</div>
    <div class="leg"><div class="dot" style="background:#EF5350"></div>EMA 48</div>
    <div class="leg"><div class="dot" style="background:#00E676"></div>&#9650; CALL win</div>
    <div class="leg"><div class="dot" style="background:#FF1744"></div>&#9660; PUT win</div>
    <div class="leg"><div class="dot" style="background:#757575"></div>Signal loss</div>
    <div class="leg"><div class="dot" style="background:#FFEB3B"></div>&#9679; Exit</div>
  </div>
</div>

<script>
const CANDLES  = """ + candles_js + """;
const SIGNALS  = """ + signals_js + """;
const EXITS    = """ + exits_js + """;

const canvas   = document.getElementById('chart');
const ctx      = canvas.getContext('2d');
const tooltip  = document.getElementById('tooltip');

// Polyfill for roundRect (older browsers)
if (!CanvasRenderingContext2D.prototype.roundRect) {
  CanvasRenderingContext2D.prototype.roundRect = function(x,y,w,h,r) {
    this.beginPath();
    this.moveTo(x+r, y);
    this.lineTo(x+w-r, y);
    this.quadraticCurveTo(x+w, y, x+w, y+r);
    this.lineTo(x+w, y+h-r);
    this.quadraticCurveTo(x+w, y+h, x+w-r, y+h);
    this.lineTo(x+r, y+h);
    this.quadraticCurveTo(x, y+h, x, y+h-r);
    this.lineTo(x, y+r);
    this.quadraticCurveTo(x, y, x+r, y);
    this.closePath();
  };
}
const zoomEl   = document.getElementById('zoom');
const scrollEl = document.getElementById('scroll');
const dateEl   = document.getElementById('dateLabel');

let barW   = 8;
let offset = 0;

function resize() {
  canvas.width  = window.innerWidth;
  canvas.height = window.innerHeight - 120;
  draw();
}

function getView() {
  const w        = canvas.width;
  const padL     = 8, padR = 70, padT = 20, padB = 30;
  const chartW   = w - padL - padR;
  const visCount = Math.floor(chartW / barW);
  const maxOff   = Math.max(0, CANDLES.length - visCount);
  const scrollPct= parseInt(scrollEl.value) / 100;
  offset = Math.floor(scrollPct * maxOff);
  const start = offset;
  const end   = Math.min(CANDLES.length, start + visCount);
  return { start, end, visCount, padL, padR, padT, padB, chartW };
}

function draw() {
  try { _draw(); } catch(e) {
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.fillStyle='#131722'; ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.fillStyle='#FF5252'; ctx.font='14px Arial'; ctx.textAlign='center';
    ctx.fillText('Chart error: ' + e.message, canvas.width/2, canvas.height/2);
    console.error('Draw error:', e);
  }
}
function _draw() {
  const { start, end, padL, padR, padT, padB, chartW } = getView();
  const h = canvas.height;
  const chartH = h - padT - padB;
  const slice  = CANDLES.slice(start, end);
  if (!slice.length) return;

  // Price range
  let minP = Infinity, maxP = -Infinity;
  for (const c of slice) {
    minP = Math.min(minP, c.l, c.e8||c.l, c.e48||c.l);
    maxP = Math.max(maxP, c.h, c.e8||c.h, c.e48||c.h);
  }
  const pad   = (maxP - minP) * 0.05;
  minP -= pad; maxP += pad;
  const pxPerUnit = chartH / (maxP - minP);
  const py = v => padT + (maxP - v) * pxPerUnit;
  const px = i => padL + (i + 0.5) * barW;

  // Clear
  ctx.clearRect(0, 0, canvas.width, h);

  // Background
  ctx.fillStyle = '#131722';
  ctx.fillRect(0, 0, canvas.width, h);

  // Grid lines
  ctx.strokeStyle = '#1e222d';
  ctx.lineWidth = 1;
  const steps = 8;
  for (let i = 0; i <= steps; i++) {
    const y = padT + (chartH / steps) * i;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(canvas.width - padR, y); ctx.stroke();
    const price = maxP - (maxP - minP) / steps * i;
    ctx.fillStyle = '#5d6270'; ctx.font = '11px Arial';
    ctx.fillText(price.toFixed(2), canvas.width - padR + 4, y + 4);
  }

  // EMA lines helper
  function drawEMA(key, color, lw) {
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.beginPath();
    let started = false;
    slice.forEach((c, i) => {
      if (c[key] == null) return;
      const x = px(i), y = py(c[key]);
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  drawEMA('e48', '#EF5350', 2);
  drawEMA('e21', '#9575CD', 1);
  drawEMA('e13', '#26C6DA', 1);
  drawEMA('e8',  '#00E5FF', 1);

  // Candlesticks
  slice.forEach((c, i) => {
    const x   = px(i);
    const cw  = Math.max(1, barW - 2);
    const bull = c.c >= c.o;
    const col  = bull ? '#26a69a' : '#ef5350';

    // Wick
    ctx.strokeStyle = col;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, py(c.h));
    ctx.lineTo(x, py(c.l));
    ctx.stroke();

    // Body
    const top = py(Math.max(c.o, c.c));
    const bot = py(Math.min(c.o, c.c));
    const bh  = Math.max(1, bot - top);
    ctx.fillStyle = col;
    ctx.fillRect(x - cw/2, top, cw, bh);
  });

    // ── Signal markers ───────────────────────────────────────────
  SIGNALS.forEach(sig => {
    const i = sig.bar_idx - start;
    if (i < 0 || i >= slice.length) return;
    const c      = slice[i];
    const x      = px(i);
    const isCall = sig.direction === 'CALL';
    const won    = sig.won;
    const isReentry = sig.is_reentry || false;

    // Color: green=call win, red=put win, gray=loss, orange=reentry
    const winCol = isCall ? '#00E676' : '#FF5252';
    const baseColor = won === true ? winCol :
                      won === false ? '#546E7A' : '#FF9800';
    // Re-entries get a distinct outline color
    const color  = baseColor;
    const outlineColor = isReentry ? '#FFD700' : '#131722';

    // ── Large filled triangle arrow ──────────────────────────
    const arrowSize = Math.max(10, barW * 1.5);
    const arrowY    = isCall ? py(c.l) + arrowSize + 6 : py(c.h) - arrowSize - 6;

    ctx.fillStyle = color;
    ctx.strokeStyle = outlineColor;
    ctx.lineWidth = isReentry ? 2.5 : 1.5;  // thicker border for re-entries
    ctx.beginPath();
    if (isCall) {
      ctx.moveTo(x,              arrowY - arrowSize);
      ctx.lineTo(x - arrowSize,  arrowY);
      ctx.lineTo(x + arrowSize,  arrowY);
    } else {
      ctx.moveTo(x,              arrowY + arrowSize);
      ctx.lineTo(x - arrowSize,  arrowY);
      ctx.lineTo(x + arrowSize,  arrowY);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // ── ENTRY label box ──────────────────────────────────────
    const reentryTag = isReentry ? ' ↩RE' : '';
    const labelY = isCall ? arrowY + arrowSize + 14 : arrowY - arrowSize - 4;
    const label  = (isReentry ? '↩ ' : '') + 'ENTRY V' + sig.stage + ' ' +
                   sig.direction + ' ' + sig.conf + '%' + reentryTag;
    ctx.font = 'bold 11px Arial';
    const tw = ctx.measureText(label).width;
    ctx.fillStyle = isReentry ? '#FFD700' : color;
    ctx.beginPath();
    ctx.roundRect(x - tw/2 - 6, labelY - 13, tw + 12, 17, 3);
    ctx.fill();
    ctx.fillStyle = '#000';
    ctx.textAlign = 'center';
    ctx.fillText(label, x, labelY);

    // Re-entry reason (shown below label)
    if (isReentry && sig.reentry_why && sig.reentry_why.length > 0) {
      ctx.font = '9px Arial';
      ctx.fillStyle = '#FFD700';
      const whyY = isCall ? labelY + 14 : labelY - 14;
      ctx.fillText(sig.reentry_why[0].substring(0, 30), x, whyY);
    }

    // ── Price label at entry ──────────────────────────────────
    ctx.font = '10px Arial';
    ctx.fillStyle = '#d1d4dc';
    ctx.fillText('$' + c.c.toFixed(2), x, isCall ? arrowY - arrowSize - 4 : arrowY + arrowSize + 12);

    // ── Vertical entry line ──────────────────────────────────
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, canvas.height - padB);
    ctx.stroke();
    ctx.setLineDash([]);

    // ── Target lines (solid green) ───────────────────────────
    const lineEnd = Math.min(canvas.width - padR, px(Math.min(i + 20, slice.length - 1)));
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#00E676';
    ctx.setLineDash([6, 3]);
    ctx.beginPath();
    ctx.moveTo(x, py(sig.t1));
    ctx.lineTo(lineEnd, py(sig.t1));
    ctx.stroke();
    // T1 label
    ctx.fillStyle = '#00E676';
    ctx.font = 'bold 10px Arial';
    ctx.textAlign = 'left';
    ctx.fillText('T1 $' + sig.t1.toFixed(2), lineEnd + 2, py(sig.t1) + 4);

    // ── Stop line (solid red) ────────────────────────────────
    ctx.strokeStyle = '#FF5252';
    ctx.beginPath();
    ctx.moveTo(x, py(sig.stop));
    ctx.lineTo(lineEnd, py(sig.stop));
    ctx.stroke();
    // Stop label
    ctx.fillStyle = '#FF5252';
    ctx.fillText('SL $' + sig.stop.toFixed(2), lineEnd + 2, py(sig.stop) + 4);
    ctx.setLineDash([]);
    ctx.textAlign = 'center';
  });

  // ── Exit markers ─────────────────────────────────────────────
  EXITS.forEach(ex => {
    const i = ex.bar_idx - start;
    if (i < 0 || i >= slice.length) return;
    const c   = slice[i];
    const x   = px(i);
    const col = ex.won ? '#00E676' : '#FF5252';
    const pnl = (ex.pnl >= 0 ? '+$' : '-$') + Math.abs(ex.pnl).toFixed(2);

    // ── Large X marker at exit candle ────────────────────────
    const xSize = Math.max(8, barW);
    ctx.strokeStyle = col;
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(x - xSize, py(c.c) - xSize);
    ctx.lineTo(x + xSize, py(c.c) + xSize);
    ctx.moveTo(x + xSize, py(c.c) - xSize);
    ctx.lineTo(x - xSize, py(c.c) + xSize);
    ctx.stroke();
    ctx.lineCap = 'butt';

    // ── EXIT label box ────────────────────────────────────────
    const exitLabel = 'EXIT  ' + ex.reason.replace('_', ' ') + '  ' + pnl;
    ctx.font = 'bold 11px Arial';
    const ew = ctx.measureText(exitLabel).width;
    const ey = py(c.c) - xSize - 20;
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.roundRect(x - ew/2 - 6, ey - 13, ew + 12, 17, 3);
    ctx.fill();
    ctx.fillStyle = '#000';
    ctx.textAlign = 'center';
    ctx.fillText(exitLabel, x, ey);

    // ── Vertical exit line ───────────────────────────────────
    ctx.strokeStyle = col;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, canvas.height - padB);
    ctx.stroke();
    ctx.setLineDash([]);
  });

  ctx.textAlign = 'left';

  // Date label
  if (slice.length > 0) {
    const d = new Date(slice[slice.length-1].t);
    dateEl.textContent = d.toLocaleDateString() + ' ' + d.toLocaleTimeString();
  }
} // end _draw

// Controls
zoomEl.addEventListener('input', () => { barW = parseInt(zoomEl.value); draw(); });
scrollEl.addEventListener('input', draw);
window.addEventListener('resize', resize);

// Mouse tooltip
canvas.addEventListener('mousemove', e => {
  const rect  = canvas.getBoundingClientRect();
  const mx    = e.clientX - rect.left;
  const { start, padL } = getView();
  const idx   = Math.floor((mx - padL) / barW) + start;
  if (idx < 0 || idx >= CANDLES.length) { tooltip.style.display='none'; return; }
  const c = CANDLES[idx];
  const d = new Date(c.t);
  const sig = SIGNALS.find(s => s.bar_idx === idx);
  let html = `<div style="color:#00bcd4;font-weight:600;margin-bottom:4px">${d.toLocaleString()}</div>
    O:<b>${c.o}</b> H:<b>${c.h}</b> L:<b>${c.l}</b> C:<b>${c.c}</b><br>
    EMA8:<b>${c.e8||'—'}</b> EMA48:<b>${c.e48||'—'}</b>`;
  if (sig) {
    const pnl = sig.pnl >= 0 ? '+$'+sig.pnl.toFixed(2) : '-$'+Math.abs(sig.pnl).toFixed(2);
    html += `<hr style="border-color:#363a45;margin:5px 0">
      <b style="color:${sig.direction==='CALL'?'#00E676':'#FF1744'}">${sig.direction} V${sig.stage}</b>
      conf:${sig.conf}% ${sig.won?'✅':'❌'}<br>
      T1:${sig.t1} Stop:${sig.stop}<br>P&L: ${pnl}`;
  }
  tooltip.innerHTML = html;
  tooltip.style.display = 'block';
  tooltip.style.left = (e.clientX + 14) + 'px';
  tooltip.style.top  = (e.clientY - 10) + 'px';
});
canvas.addEventListener('mouseleave', () => { tooltip.style.display='none'; });

// Keyboard scroll
document.addEventListener('keydown', e => {
  const v = parseInt(scrollEl.value);
  if (e.key === 'ArrowRight') scrollEl.value = Math.min(100, v + 2);
  if (e.key === 'ArrowLeft')  scrollEl.value = Math.max(0,   v - 2);
  if (e.key === '+' || e.key === '=') zoomEl.value = Math.min(30, parseInt(zoomEl.value)+1);
  if (e.key === '-') zoomEl.value = Math.max(4, parseInt(zoomEl.value)-1);
  barW = parseInt(zoomEl.value);
  draw();
});

resize();
</script>
</body>
</html>"""

    with open(output_file, "w") as f:
        f.write(html)
    log.info(f"\n✅ Chart saved: {output_file}")
    log.info(f"   Open in browser: open {output_file}")


# ══════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Vomy Backtest — test detection on historical data")
    parser.add_argument("--symbol",    default="SPY",
                        help="Stock symbol (SPY, QQQ, NVDA, etc.)")
    parser.add_argument("--days",      type=int, default=5,
                        help="Days of history (default 5)")
    parser.add_argument("--freq",      type=int, default=10,
                        help="Bar size in minutes (default 10, use 5 or 15)")
    parser.add_argument("--min-stage", type=int, default=3,
                        help="Minimum Vomy stage to flag (1-4, default 3)")
    parser.add_argument("--min-conf",  type=int, default=55,
                        help="Minimum confidence % (default 55)")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info(f"  Vomy Backtest")
    log.info(f"  Symbol    : {args.symbol}")
    log.info(f"  History   : {args.days} days of {args.freq}-min bars")
    log.info(f"  Min stage : {args.min_stage}")
    log.info(f"  Min conf  : {args.min_conf}%")
    log.info("=" * 60)

    # Fetch data
    schwab = SchwabData()
    df     = schwab.get_bars(args.symbol, args.days, args.freq)

    # Run backtest
    bt     = VomyBacktester(args.symbol, args.min_stage, args.min_conf)

    # Fetch premarket levels for the last date in the dataset
    last_date = df["time"].dt.strftime("%Y-%m-%d").max()
    log.info(f"Fetching premarket levels for {last_date}...")
    bt.pm_levels = schwab.get_premarket_levels(args.symbol, target_date=last_date)
    if bt.pm_levels:
        log.info(f"  PM High: ${bt.pm_levels['pm_high']:.2f} "
                 f"PM Low: ${bt.pm_levels['pm_low']:.2f}")
    else:
        log.info("  No premarket data — PREMARKET_BREAK strategy disabled")

    trades = bt.run(df)
    bt.print_summary()

    # Save raw data
    json_file = f"vomy_backtest_{args.symbol}.json"
    with open(json_file, "w") as f:
        json.dump({
            "symbol":  args.symbol,
            "days":    args.days,
            "signals": bt.signals,
            "trades":  trades,
        }, f, indent=2, default=str)
    log.info(f"\n📄 Raw data saved: {json_file}")

    # ── Write all trades to Excel spreadsheet ─────────────────────
    xlsx_dir = str(Path(__file__).resolve().parent)
    if _TRADE_LOGGER_OK and trades:
        log.info(f"\n📊 Writing {len(trades)} trades to Excel...")
        log.info(f"   Folder: {xlsx_dir}")
        for t in trades:
            try:
                log_trade(
                    symbol      = args.symbol,
                    entry_ts    = pd.to_datetime(t["entry_time"]),
                    direction   = t["direction"],
                    entry_price = t["entry_price"],
                    exit_price  = t.get("exit_price", t.get("exit_underlying", 0)),
                    exit_reason = t.get("exit_reason", ""),
                    signal_type = (f"{t.get('strategy', 'VOMY')} "
                                   f"Stage{t.get('stage', '')}"),
                    claude_conf = t.get("confidence"),
                    mode        = "BACKTEST",
                    xlsx_dir    = xlsx_dir,
                )
            except Exception as e:
                log.error(f"Excel write error for trade: {e}")
        xlsx_path = Path(xlsx_dir) / "trades_backtest.xlsx"
        log.info(f"✅ Excel saved: {xlsx_path}")
    elif not _TRADE_LOGGER_OK:
        log.warning(f"⚠️  trade_logger import failed: {_TRADE_LOGGER_ERR}")
        log.warning("    Fix: pip3.11 install openpyxl")
    else:
        log.info("No trades to write to Excel.")

    # Generate HTML chart
    html_file = f"vomy_backtest_{args.symbol}.html"
    generate_html_chart(df, bt.signals, trades, args.symbol, html_file)

    log.info(f"\n🚀 Open the chart:")
    log.info(f"   open {html_file}")


if __name__ == "__main__":
    main()
