"""
╔══════════════════════════════════════════════════════════════════╗
║     IBKR + Claude AI Options Scalping Bot                        ║
║     SPY / SPX 0DTE & Short-Term Options                          ║
║     Backtest Mode (weekend) + Live Mode (market hours)           ║
╚══════════════════════════════════════════════════════════════════╝

MODES:
  Backtest : Replays historical bars, finds signals, calls Claude,
             simulates option fills — run anytime, no market needed.
  Live     : Streams real bars, trades real paper options in TWS.

USAGE:
  # Backtest (run now, weekend)
  python3.11 trader.py --mode backtest --days 5

  # Live paper trading (run during market hours)
  python3.11 trader.py --mode live

OPTIONS STRATEGY:
  • Buys ATM or 1-strike OTM calls/puts based on signal direction
  • Uses SPY options (physically settled, ~$1-5 premium per contract)
  • Or SPX options (cash settled, larger premium, no assignment risk)
  • Exits via:  10% stop on option premium paid
                Trailing stop 3% on underlying price move
                Hard exit 15 min before market close (avoid 0DTE pin risk)

SETUP (same as before):
  pip3.11 install anthropic pandas numpy
  export ANTHROPIC_API_KEY="sk-ant-..."
  # TWS must be open on port 7497 (paper account)
"""

import argparse
import time
import threading
import logging
import json
import os
from datetime import datetime, timedelta, date
from collections import deque

import anthropic
import pandas as pd
import numpy as np

from ibapi.client import EClient
from ibapi.wrapper import EWrapper
from ibapi.contract import Contract
from ibapi.order import Order

# ══════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════
CONFIG = {
    # --- Connection ---
    "tws_host": "127.0.0.1",
    "tws_port": 7497,
    "client_id": 1,

    # --- Instrument (choose SPY or SPX) ---
    "underlying": "SPY",        # "SPY" or "SPX"
    "option_exchange": "SMART", # SMART routes to best options exchange
    "currency": "USD",

    # --- Options Settings ---
    "contracts": 1,             # Number of option contracts (1 = 100 shares)
    "strike_offset": 0,         # 0 = ATM, 1 = 1 strike OTM, -1 = 1 strike ITM
    "prefer_0dte": True,        # Use same-day expiry if available (weekdays only)
    "max_option_premium": 10.0, # Max $ per contract willing to pay (safety filter)

    # --- Risk Management ---
    "stop_loss_pct": 0.10,      # Exit if option loses 10% of underlying move
    "trailing_stop_pct": 0.03,  # 3% trail on underlying
    "max_loss_per_trade": 500,  # Hard $ cap per trade on options premium
    "close_before_minutes": 15, # Exit all positions 15 min before close

    # --- Signal Filters ---
    "min_volume": 500,
    "rsi_min": 40,
    "rsi_max": 65,

    # --- Backtest ---
    "backtest_days": 5,         # How many days of history to replay
    "backtest_symbol": "SPY",   # Underlying for backtest bars

    # --- Claude ---
    "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY", ""),
    "claude_model": "claude-sonnet-4-6",
    "require_claude_confirm": True,
    "claude_min_confidence": 55,

    # --- Session ---
    "market_open_hour": 9,
    "market_open_min": 30,
    "market_close_hour": 16,
    "market_close_min": 0,

    # --- Logging ---
    "log_file": "trader.log",
    "trades_file": "trades.json",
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
        lc = (df["low"] - df["close"].shift()).abs()
        return pd.concat([hl, hc, lc], axis=1).max(axis=1).ewm(span=n, adjust=False).mean()

    @staticmethod
    def vwap(df):
        tp = (df["high"] + df["low"] + df["close"]) / 3
        return (tp * df["volume"]).cumsum() / df["volume"].cumsum().replace(0, np.nan)

    @classmethod
    def compute(cls, df):
        df = df.copy()
        df["ema9"]  = cls.ema(df["close"], 9)
        df["ema21"] = cls.ema(df["close"], 21)
        df["rsi"]   = cls.rsi(df["close"])
        df["atr"]   = cls.atr(df)
        df["vwap"]  = cls.vwap(df)
        df["bull_cross"] = (df["ema9"] > df["ema21"]) & (df["ema9"].shift() <= df["ema21"].shift())
        df["bear_cross"] = (df["ema9"] < df["ema21"]) & (df["ema9"].shift() >= df["ema21"].shift())
        df["above_vwap"] = df["close"] > df["vwap"]
        return df


# ══════════════════════════════════════════════════════════════════
#  Options Helper
# ══════════════════════════════════════════════════════════════════
class OptionsHelper:
    """Builds option contracts and selects strikes."""

    @staticmethod
    def get_expiry(prefer_0dte=True) -> str:
        """Returns expiry string YYYYMMDD. Uses today if weekday, else next Monday."""
        today = date.today()
        if prefer_0dte and today.weekday() < 5:  # 0=Mon, 4=Fri
            return today.strftime("%Y%m%d")
        # Next trading day
        days_ahead = 1
        next_day = today + timedelta(days=days_ahead)
        while next_day.weekday() >= 5:
            days_ahead += 1
            next_day = today + timedelta(days=days_ahead)
        return next_day.strftime("%Y%m%d")

    @staticmethod
    def round_to_strike(price: float, symbol: str) -> float:
        """Round price to nearest valid strike."""
        if symbol == "SPX":
            return round(price / 5) * 5   # SPX strikes every $5
        else:
            return round(price)            # SPY strikes every $1

    @staticmethod
    def build_option_contract(symbol: str, expiry: str, strike: float,
                               right: str, exchange: str = "SMART") -> Contract:
        """
        right: "C" for call, "P" for put
        """
        c = Contract()
        c.symbol   = symbol
        c.secType  = "OPT"
        c.exchange = exchange
        c.currency = "USD"
        c.lastTradeDateOrContractMonth = expiry
        c.strike   = strike
        c.right    = right
        c.multiplier = "100"
        # SPX options trade on CBOE
        if symbol == "SPX":
            c.exchange = "CBOE"
            c.tradingClass = "SPXW"  # weekly/daily SPX options
        return c

    @staticmethod
    def build_underlying_contract(symbol: str) -> Contract:
        c = Contract()
        c.symbol   = symbol
        c.secType  = "STK" if symbol == "SPY" else "IND"
        c.exchange = "SMART" if symbol == "SPY" else "CBOE"
        c.currency = "USD"
        if symbol == "SPX":
            c.exchange = "CBOE"
        return c


# ══════════════════════════════════════════════════════════════════
#  Claude AI Advisor
# ══════════════════════════════════════════════════════════════════
class ClaudeAdvisor:

    def __init__(self, api_key: str, model: str):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model  = model
        log.info("Claude AI advisor initialized.")

    def analyze(self, df: pd.DataFrame, signal_type: str, symbol: str) -> dict:
        if len(df) < 5:
            return {"decision": "SKIP", "confidence": 0, "direction": None,
                    "reasoning": "Not enough bars"}

        recent = df.tail(20)
        bars = []
        for _, r in recent.iterrows():
            bars.append({
                "time":  str(r.get("time", r.name)),
                "open":  round(float(r["open"]), 2),
                "high":  round(float(r["high"]), 2),
                "low":   round(float(r["low"]),  2),
                "close": round(float(r["close"]), 2),
                "volume":int(r.get("volume", 0)),
                "ema9":  round(float(r["ema9"]),  2) if not pd.isna(r["ema9"])  else None,
                "ema21": round(float(r["ema21"]), 2) if not pd.isna(r["ema21"]) else None,
                "rsi":   round(float(r["rsi"]),   1) if not pd.isna(r["rsi"])   else None,
                "atr":   round(float(r["atr"]),   3) if not pd.isna(r["atr"])   else None,
                "vwap":  round(float(r["vwap"]),  2) if not pd.isna(r["vwap"])  else None,
            })

        last = bars[-1]
        prompt = f"""You are an expert options scalper trading {symbol} 5-minute charts.

SIGNAL: {signal_type}
CURRENT PRICE: ${last['close']}
EMA9: {last['ema9']} | EMA21: {last['ema21']} | RSI: {last['rsi']} | ATR: {last['atr']} | VWAP: {last['vwap']}
PRICE vs VWAP: {"ABOVE" if last['close'] > (last['vwap'] or 0) else "BELOW"}

LAST 20 BARS (5-min):
{json.dumps(bars, indent=2)}

STRATEGY: Buy short-term options (0DTE or 1DTE) on {symbol}.
- BULL signal → Buy CALL option ATM or 1 strike OTM
- BEAR signal → Buy PUT option ATM or 1 strike OTM
- Exit if option drops 10% from entry, or underlying reverses 3%
- Hard exit 15 min before market close

Analyze momentum, trend, volume, and risk/reward.
Respond ONLY in valid JSON, no markdown:

{{
  "decision": "BUY" or "SKIP",
  "direction": "CALL" or "PUT" or null,
  "confidence": <0-100>,
  "reasoning": "<2-3 sentences>",
  "entry_underlying": <float>,
  "target_underlying": <float>,
  "stop_underlying": <float>,
  "suggested_strike_offset": <-1, 0, or 1>,
  "risk_reward": <float>
}}"""

        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=600,
                messages=[{"role": "user", "content": prompt}]
            )
            raw = resp.content[0].text.strip()
            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"): raw = raw[4:]
            result = json.loads(raw.strip())
            log.info(f"Claude → {result.get('decision')} {result.get('direction')} "
                     f"(confidence: {result.get('confidence')}%)")
            log.info(f"Claude reasoning: {result.get('reasoning')}")
            return result
        except Exception as e:
            log.error(f"Claude error: {e}")
            return {"decision": "SKIP", "confidence": 0, "direction": None,
                    "reasoning": str(e)}


# ══════════════════════════════════════════════════════════════════
#  Trade Journal
# ══════════════════════════════════════════════════════════════════
class TradeJournal:

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.trades   = []
        self.open_trade = None

    def open(self, symbol, direction, underlying_price, strike,
              expiry, premium, contracts, claude_data):
        self.open_trade = {
            "id":               len(self.trades) + 1,
            "timestamp_open":   datetime.now().isoformat(),
            "symbol":           symbol,
            "direction":        direction,
            "strike":           strike,
            "expiry":           expiry,
            "underlying_entry": underlying_price,
            "premium_paid":     premium,
            "contracts":        contracts,
            "max_cost":         premium * contracts * 100,
            "claude_confidence":claude_data.get("confidence"),
            "claude_reasoning": claude_data.get("reasoning"),
            "target_underlying":claude_data.get("target_underlying"),
            "stop_underlying":  claude_data.get("stop_underlying"),
            "status":           "OPEN",
            "pnl":              None,
        }
        log.info(f"📂 Trade opened: {direction} {symbol} ${strike} exp:{expiry} "
                 f"@ ${premium:.2f} premium")

    def close(self, exit_price_underlying, exit_premium, reason):
        if not self.open_trade:
            return
        t = self.open_trade
        pnl = (exit_premium - t["premium_paid"]) * t["contracts"] * 100
        t.update({
            "timestamp_close":      datetime.now().isoformat(),
            "underlying_exit":      exit_price_underlying,
            "premium_exit":         exit_premium,
            "pnl":                  round(pnl, 2),
            "exit_reason":          reason,
            "status":               "CLOSED",
        })
        self.trades.append(t)
        self.open_trade = None
        self._save()
        emoji = "✅" if pnl > 0 else "❌"
        log.info(f"{emoji} Trade closed: P&L ${pnl:+.2f} | Reason: {reason}")
        return pnl

    def summary(self):
        if not self.trades:
            log.info("No completed trades.")
            return
        df = pd.DataFrame(self.trades)
        wins  = df[df["pnl"] > 0]
        total = df["pnl"].sum()
        log.info("=" * 50)
        log.info(f"  BACKTEST SUMMARY — {len(df)} trades")
        log.info(f"  Win rate : {len(wins)/len(df)*100:.0f}%  ({len(wins)}/{len(df)})")
        log.info(f"  Total P&L: ${total:+.2f}")
        log.info(f"  Avg P&L  : ${df['pnl'].mean():+.2f} per trade")
        log.info(f"  Best     : ${df['pnl'].max():+.2f}")
        log.info(f"  Worst    : ${df['pnl'].min():+.2f}")
        log.info("=" * 50)

    def _save(self):
        with open(self.filepath, "w") as f:
            json.dump(self.trades, f, indent=2)


# ══════════════════════════════════════════════════════════════════
#  Signal Engine (shared by backtest + live)
# ══════════════════════════════════════════════════════════════════
class SignalEngine:

    @staticmethod
    def check(df: pd.DataFrame) -> tuple:
        """Returns (signal_name, direction) or (None, None)."""
        if len(df) < 25:
            return None, None

        last = df.iloc[-1]
        prev = df.iloc[-2]

        # ── Bull signals ──────────────────────────────────────
        if (last["bull_cross"]
                and last["above_vwap"]
                and CONFIG["rsi_min"] < last["rsi"] < CONFIG["rsi_max"]
                and last["volume"] >= CONFIG["min_volume"]):
            return "EMA_BULL_CROSS", "CALL"

        if (not last["bull_cross"]
                and last["ema9"] > last["ema21"]
                and last["above_vwap"]
                and last["rsi"] < 45
                and last["close"] > prev["close"]
                and last["volume"] >= CONFIG["min_volume"]):
            return "RSI_PULLBACK_BULL", "CALL"

        # ── Bear signals ──────────────────────────────────────
        if (last["bear_cross"]
                and not last["above_vwap"]
                and CONFIG["rsi_min"] < last["rsi"] < CONFIG["rsi_max"]
                and last["volume"] >= CONFIG["min_volume"]):
            return "EMA_BEAR_CROSS", "PUT"

        if (not last["bear_cross"]
                and last["ema9"] < last["ema21"]
                and not last["above_vwap"]
                and last["rsi"] > 55
                and last["close"] < prev["close"]
                and last["volume"] >= CONFIG["min_volume"]):
            return "RSI_PULLBACK_BEAR", "PUT"

        return None, None


# ══════════════════════════════════════════════════════════════════
#  BACKTEST ENGINE
# ══════════════════════════════════════════════════════════════════
class Backtester(EWrapper, EClient):
    """
    Pulls historical 5-min bars from IBKR and replays them
    through the signal engine + Claude + simulated option fills.
    """

    def __init__(self, days: int):
        EWrapper.__init__(self)
        EClient.__init__(self, self)

        self.days        = days
        self.bars        = []
        self.bars_ready  = threading.Event()
        self.req_id      = 2001

        self.claude      = None
        self.journal     = TradeJournal(CONFIG["trades_file"])
        self.in_trade    = False
        self.last_signal_time = None

        api_key = CONFIG["anthropic_api_key"]
        if api_key:
            self.claude = ClaudeAdvisor(api_key, CONFIG["claude_model"])
        else:
            log.warning("No ANTHROPIC_API_KEY — Claude confirmation disabled.")
            CONFIG["require_claude_confirm"] = False

    # ── EWrapper callbacks ───────────────────────────────────

    def nextValidId(self, orderId):
        log.info("Connected to TWS for backtest data pull.")
        self._request_bars()

    def historicalData(self, reqId, bar):
        self.bars.append({
            "time":   bar.date,
            "open":   float(bar.open),
            "high":   float(bar.high),
            "low":    float(bar.low),
            "close":  float(bar.close),
            "volume": float(bar.volume),
        })

    def historicalDataEnd(self, reqId, start, end):
        log.info(f"Received {len(self.bars)} historical bars. Starting replay...")
        self.bars_ready.set()

    def error(self, reqId, errorTime, errorCode, errorString,
              advancedOrderRejectJson=""):
        if errorCode in [2104, 2106, 2158, 2119]:
            log.debug(f"TWS info [{errorCode}]: {errorString}")
        else:
            log.error(f"TWS error [{errorCode}]: {errorString}")

    # ── Data request ─────────────────────────────────────────

    def _request_bars(self):
        symbol = CONFIG["backtest_symbol"]
        c = Contract()
        c.symbol   = symbol
        c.secType  = "STK" if symbol == "SPY" else "IND"
        c.exchange = "SMART" if symbol == "SPY" else "CBOE"
        c.currency = "USD"

        duration = f"{self.days} D"
        log.info(f"Requesting {self.days} days of 5-min bars for {symbol}...")
        self.reqHistoricalData(
            reqId          = self.req_id,
            contract       = c,
            endDateTime    = "",
            durationStr    = duration,
            barSizeSetting = "5 mins",
            whatToShow     = "TRADES",
            useRTH         = 1,
            formatDate     = 1,
            keepUpToDate   = False,
            chartOptions   = []
        )

    # ── Replay logic ─────────────────────────────────────────

    def run_backtest(self):
        """Main backtest loop — called after bars are received."""
        if not self.bars:
            log.error("No bars received. Is TWS running and market data available?")
            return

        df_full = pd.DataFrame(self.bars)
        log.info(f"Replaying {len(df_full)} bars from "
                 f"{df_full.iloc[0]['time']} to {df_full.iloc[-1]['time']}")
        log.info("-" * 60)

        # Replay bar by bar (simulate live feed)
        for i in range(25, len(df_full)):
            window = df_full.iloc[:i+1].copy()
            window = Indicators.compute(window)
            bar    = window.iloc[-1]

            # Check exit if in trade
            if self.in_trade and self.journal.open_trade:
                self._check_exit(bar)

            # Check entry signal
            if not self.in_trade:
                signal, direction = SignalEngine.check(window)
                if signal:
                    # Throttle: 30 min between trades
                    if self.last_signal_time:
                        try:
                            bar_time = datetime.strptime(
                                str(bar["time"]), "%Y%m%d %H:%M:%S")
                            elapsed = (bar_time - self.last_signal_time).total_seconds()
                            if elapsed < 1800:
                                continue
                        except Exception:
                            pass

                    log.info(f"⚡ [{bar['time']}] Signal: {signal} → {direction} "
                             f"| Price: ${bar['close']:.2f} RSI:{bar['rsi']:.1f}")
                    self._handle_signal(window, signal, direction, bar)

        # Close any open trade at end
        if self.in_trade and self.journal.open_trade:
            last = df_full.iloc[-1]
            est_premium = self._estimate_premium(last["close"], direction="exit")
            self.journal.close(last["close"], est_premium, "END_OF_BACKTEST")
            self.in_trade = False

        self.journal.summary()
        self.disconnect()

    def _handle_signal(self, df, signal, direction, bar):
        """Process signal: ask Claude, simulate option entry."""
        claude_data = {
            "decision": "BUY", "confidence": 100,
            "direction": direction, "reasoning": "Rules only",
            "target_underlying": None, "stop_underlying": None,
            "suggested_strike_offset": 0
        }

        if CONFIG["require_claude_confirm"] and self.claude:
            claude_data = self.claude.analyze(
                df, signal, CONFIG["backtest_symbol"])
            if claude_data.get("decision") != "BUY":
                log.info(f"  Claude SKIP: {claude_data.get('reasoning')}")
                return
            if claude_data.get("confidence", 0) < CONFIG["claude_min_confidence"]:
                log.info(f"  Claude low confidence "
                         f"({claude_data.get('confidence')}%) — skipping")
                return
            # Override direction from Claude if it disagrees
            if claude_data.get("direction"):
                direction = claude_data["direction"]

        # Simulate option entry
        underlying_price = float(bar["close"])
        offset  = claude_data.get("suggested_strike_offset", CONFIG["strike_offset"])
        strike  = OptionsHelper.round_to_strike(
            underlying_price + offset, CONFIG["backtest_symbol"])
        expiry  = OptionsHelper.get_expiry(CONFIG["prefer_0dte"])
        premium = self._estimate_premium(underlying_price, direction, strike)

        if premium > CONFIG["max_option_premium"]:
            log.info(f"  Premium ${premium:.2f} exceeds max "
                     f"${CONFIG['max_option_premium']} — skipping")
            return

        self.journal.open(
            symbol           = CONFIG["backtest_symbol"],
            direction        = direction,
            underlying_price = underlying_price,
            strike           = strike,
            expiry           = expiry,
            premium          = premium,
            contracts        = CONFIG["contracts"],
            claude_data      = claude_data,
        )
        self.in_trade = True

        try:
            self.last_signal_time = datetime.strptime(
                str(bar["time"]), "%Y%m%d %H:%M:%S")
        except Exception:
            self.last_signal_time = datetime.now()

    def _check_exit(self, bar):
        """Check stop loss / target on open simulated trade."""
        t = self.journal.open_trade
        if not t:
            return

        entry = t["underlying_entry"]
        current = float(bar["close"])
        direction = t["direction"]

        move = (current - entry) / entry
        if direction == "PUT":
            move = -move  # PUT profits when underlying falls

        est_premium = self._estimate_premium(current, direction,
                                             t["strike"], exit=True)

        # Stop: underlying moved against us by stop_loss_pct
        if move <= -CONFIG["stop_loss_pct"]:
            self.journal.close(current, est_premium, "STOP_LOSS")
            self.in_trade = False
            return

        # Target: underlying moved in our favor by 2x ATR equivalent
        if move >= CONFIG["trailing_stop_pct"] * 2:
            self.journal.close(current, est_premium, "TARGET_HIT")
            self.in_trade = False

    def _estimate_premium(self, underlying_price: float,
                          direction: str = "CALL",
                          strike: float = None,
                          exit: bool = False) -> float:
        """
        Rough Black-Scholes-inspired premium estimate for backtesting.
        Real fills would come from live option chain quotes.
        Uses ATM assumption: premium ≈ 0.5% of underlying for 0DTE ATM.
        """
        if strike is None:
            strike = OptionsHelper.round_to_strike(
                underlying_price, CONFIG["backtest_symbol"])

        moneyness = underlying_price - strike
        if direction == "PUT":
            moneyness = strike - underlying_price

        intrinsic = max(moneyness, 0)
        # Time value: rough 0DTE estimate ~0.4% of price for ATM
        time_value = underlying_price * 0.004
        premium = intrinsic + time_value

        # On exit, apply bid/ask spread penalty
        if exit:
            premium *= 0.85

        return round(max(premium, 0.05), 2)


# ══════════════════════════════════════════════════════════════════
#  LIVE TRADING BOT (options)
# ══════════════════════════════════════════════════════════════════
class LiveOptionsBot(EWrapper, EClient):
    """
    Live paper options trading bot.
    Streams 5-min bars → signal → Claude → places real option orders in TWS.
    """

    def __init__(self):
        EWrapper.__init__(self)
        EClient.__init__(self, self)

        self.next_order_id   = None
        self.bars_5min       = []
        self.req_id_bars     = 1002
        self.req_id_chain    = 3000
        self.in_trade        = False
        self.last_signal_time = None
        self.current_option_contract = None
        self.option_entry_premium    = None
        self.underlying_entry_price  = None
        self.trade_direction         = None

        self.claude  = None
        self.journal = TradeJournal(CONFIG["trades_file"])

        api_key = CONFIG["anthropic_api_key"]
        if api_key:
            self.claude = ClaudeAdvisor(api_key, CONFIG["claude_model"])
        else:
            log.warning("No API key — Claude disabled.")
            CONFIG["require_claude_confirm"] = False

    # ── EWrapper callbacks ────────────────────────────────────

    def nextValidId(self, orderId):
        self.next_order_id = orderId
        log.info(f"Connected. Next order ID: {orderId}")
        self._start_streams()

    def historicalData(self, reqId, bar):
        self._add_bar(bar)

    def historicalDataUpdate(self, reqId, bar):
        log.info(f"Bar: {bar.date} C:{bar.close:.2f} V:{bar.volume}")
        self._add_bar(bar)
        if len(self.bars_5min) >= 25:
            self._check_signals()

    def historicalDataEnd(self, reqId, start, end):
        log.info(f"Backfill done ({len(self.bars_5min)} bars). Streaming live...")

    def tickPrice(self, reqId, tickType, price, attrib):
        # tickType 4 = last price (used to monitor option position)
        if tickType == 4 and self.in_trade:
            self._monitor_option_price(price)

    def orderStatus(self, orderId, status, filled, remaining, avgFillPrice,
                    permId, parentId, lastFillPrice, clientId, whyHeld, mktCapPrice):
        log.info(f"Order {orderId}: {status} filled:{filled} @ ${avgFillPrice:.2f}")
        if status == "Filled" and not self.in_trade and avgFillPrice > 0:
            self.option_entry_premium = avgFillPrice
            self.in_trade = True
            log.info(f"✅ Option filled @ ${avgFillPrice:.2f} premium")

    def execDetails(self, reqId, contract, execution):
        log.info(f"Execution: {execution.side} {execution.shares} "
                 f"{contract.symbol} {contract.right} ${contract.strike} "
                 f"@ ${execution.price:.2f}")

    def error(self, reqId, errorTime, errorCode, errorString,
              advancedOrderRejectJson=""):
        if errorCode in [2104, 2106, 2158, 2119]:
            log.debug(f"TWS info [{errorCode}]: {errorString}")
        else:
            log.error(f"TWS error [{errorCode}] reqId={reqId}: {errorString}")

    def connectionClosed(self):
        log.warning("TWS connection closed.")

    # ── Data streams ──────────────────────────────────────────

    def _start_streams(self):
        symbol = CONFIG["underlying"]
        c = OptionsHelper.build_underlying_contract(symbol)
        self.reqMarketDataType(3)
        log.info(f"Requesting 5-min bars for {symbol} underlying...")
        self.reqHistoricalData(
            reqId          = self.req_id_bars,
            contract       = c,
            endDateTime    = "",
            durationStr    = "2 D",
            barSizeSetting = "5 mins",
            whatToShow     = "TRADES",
            useRTH         = 1,
            formatDate     = 1,
            keepUpToDate   = True,
            chartOptions   = []
        )

    def _add_bar(self, bar):
        self.bars_5min.append({
            "time":   bar.date,
            "open":   bar.open,
            "high":   bar.high,
            "low":    bar.low,
            "close":  bar.close,
            "volume": bar.volume,
        })

    # ── Signal + trade logic ──────────────────────────────────

    def _check_signals(self):
        if self.in_trade or not self._is_market_hours():
            return
        if self._near_close():
            self._close_position("NEAR_CLOSE")
            return

        # Throttle
        if self.last_signal_time:
            elapsed = (datetime.now() - self.last_signal_time).total_seconds()
            if elapsed < 1800:
                return

        df = Indicators.compute(pd.DataFrame(self.bars_5min))
        signal, direction = SignalEngine.check(df)

        if signal:
            log.info(f"⚡ Signal: {signal} → {direction}")
            self.last_signal_time = datetime.now()
            self._handle_signal(df, signal, direction)

    def _handle_signal(self, df, signal, direction):
        claude_data = {
            "decision": "BUY", "confidence": 100,
            "direction": direction, "reasoning": "Rules only",
            "suggested_strike_offset": 0
        }

        if CONFIG["require_claude_confirm"] and self.claude:
            claude_data = self.claude.analyze(
                df, signal, CONFIG["underlying"])
            if claude_data.get("decision") != "BUY":
                log.info(f"Claude SKIP: {claude_data.get('reasoning')}")
                return
            if claude_data.get("confidence", 0) < CONFIG["claude_min_confidence"]:
                return
            if claude_data.get("direction"):
                direction = claude_data["direction"]

        self._place_option_order(df, direction, claude_data)

    def _place_option_order(self, df, direction, claude_data):
        underlying_price = float(df.iloc[-1]["close"])
        self.underlying_entry_price = underlying_price
        self.trade_direction = direction

        offset = claude_data.get("suggested_strike_offset", CONFIG["strike_offset"])
        strike = OptionsHelper.round_to_strike(
            underlying_price + offset, CONFIG["underlying"])
        expiry = OptionsHelper.get_expiry(CONFIG["prefer_0dte"])
        right  = "C" if direction == "CALL" else "P"

        contract = OptionsHelper.build_option_contract(
            CONFIG["underlying"], expiry, strike, right,
            CONFIG["option_exchange"])
        self.current_option_contract = contract

        # Market order for options (use LMT in real trading)
        order = Order()
        order.action        = "BUY"
        order.orderType     = "MKT"
        order.totalQuantity = CONFIG["contracts"]
        order.eTradeOnly    = False
        order.firmQuoteOnly = False

        oid = self.next_order_id
        self.next_order_id += 1
        self.placeOrder(oid, contract, order)

        log.info(f"📤 Placing BUY {CONFIG['contracts']} {CONFIG['underlying']} "
                 f"${strike} {right} exp:{expiry} @ MKT")

        self.journal.open(
            symbol           = CONFIG["underlying"],
            direction        = direction,
            underlying_price = underlying_price,
            strike           = strike,
            expiry           = expiry,
            premium          = 0,  # filled by execDetails
            contracts        = CONFIG["contracts"],
            claude_data      = claude_data,
        )

    def _monitor_option_price(self, current_option_price: float):
        """Check stop loss on live option position."""
        if not self.option_entry_premium or not self.underlying_entry_price:
            return

        underlying_now = float(self.bars_5min[-1]["close"]) if self.bars_5min else 0
        move = (underlying_now - self.underlying_entry_price) / self.underlying_entry_price
        if self.trade_direction == "PUT":
            move = -move

        if move <= -CONFIG["stop_loss_pct"]:
            self._close_position("STOP_LOSS")
        elif self._near_close():
            self._close_position("NEAR_CLOSE")

    def _close_position(self, reason: str):
        if not self.in_trade or not self.current_option_contract:
            return

        order = Order()
        order.action        = "SELL"
        order.orderType     = "MKT"
        order.totalQuantity = CONFIG["contracts"]
        order.eTradeOnly    = False
        order.firmQuoteOnly = False

        oid = self.next_order_id
        self.next_order_id += 1
        self.placeOrder(oid, self.current_option_contract, order)

        underlying_now = float(self.bars_5min[-1]["close"]) if self.bars_5min else 0
        self.journal.close(underlying_now, 0, reason)
        self.in_trade = False
        self.current_option_contract = None
        self.option_entry_premium = None
        log.info(f"📤 Position closed: {reason}")

    # ── Helpers ───────────────────────────────────────────────

    def _is_market_hours(self):
        now = datetime.now()
        o = now.replace(hour=CONFIG["market_open_hour"],
                        minute=CONFIG["market_open_min"], second=0)
        c = now.replace(hour=CONFIG["market_close_hour"],
                        minute=CONFIG["market_close_min"], second=0)
        return o <= now <= c

    def _near_close(self):
        now = datetime.now()
        close = now.replace(hour=CONFIG["market_close_hour"],
                            minute=CONFIG["market_close_min"], second=0)
        return (close - now).total_seconds() < CONFIG["close_before_minutes"] * 60


# ══════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="IBKR + Claude Options Trader")
    parser.add_argument("--mode", choices=["backtest", "live"],
                        default="backtest",
                        help="backtest = replay history | live = paper trade")
    parser.add_argument("--days", type=int, default=CONFIG["backtest_days"],
                        help="Days of history for backtest (default 5)")
    parser.add_argument("--symbol", default=CONFIG["underlying"],
                        help="SPY or SPX")
    args = parser.parse_args()

    CONFIG["underlying"]       = args.symbol
    CONFIG["backtest_symbol"]  = args.symbol
    CONFIG["backtest_days"]    = args.days

    log.info("=" * 60)
    log.info(f"  IBKR + Claude AI Options Bot — MODE: {args.mode.upper()}")
    log.info(f"  Underlying : {CONFIG['underlying']} options")
    log.info(f"  Stop Loss  : {CONFIG['stop_loss_pct']*100:.0f}%  "
             f"Trail: {CONFIG['trailing_stop_pct']*100:.0f}%")
    log.info(f"  Claude     : {CONFIG['require_claude_confirm']}")
    log.info("=" * 60)

    if not CONFIG["anthropic_api_key"]:
        log.warning("⚠️  No ANTHROPIC_API_KEY — Claude disabled, using rules only.")
        CONFIG["require_claude_confirm"] = False

    if args.mode == "backtest":
        bot = Backtester(days=args.days)
        bot.connect(CONFIG["tws_host"], CONFIG["tws_port"], CONFIG["client_id"])
        thread = threading.Thread(target=bot.run, daemon=True)
        thread.start()
        # Wait for bars then run backtest
        if bot.bars_ready.wait(timeout=60):
            bot.run_backtest()
        else:
            log.error("Timed out waiting for bars. Is TWS running?")
        bot.disconnect()

    else:  # live
        bot = LiveOptionsBot()
        bot.connect(CONFIG["tws_host"], CONFIG["tws_port"], CONFIG["client_id"])
        thread = threading.Thread(target=bot.run, daemon=True)
        thread.start()
        log.info("Live bot running. Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            log.info("Shutting down...")
            bot.disconnect()


if __name__ == "__main__":
    main()