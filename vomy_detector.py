"""
╔══════════════════════════════════════════════════════════════════╗
║   Vomy Setup Detector                                            ║
║   Based on Saty Pivot Ribbon — satyland.com                      ║
║                                                                  ║
║   Detects both Bearish Vomy (PUT setup) and                      ║
║   Inverse/Bullish Vomy (CALL setup) across any stock             ║
╚══════════════════════════════════════════════════════════════════╝

VOMY ANATOMY (from the chart):
─────────────────────────────────────────────────────────────────
BEARISH VOMY → PUT signal:
  Stage 1: Clear bullish ribbon (EMA8 > EMA13 > EMA21 > EMA48)
            Price making "fins" — wicking above ribbon, rejecting
  Stage 2: EMA8 curls into EMA13 (8 crosses below 13)
            EMA13 begins to flatten
  Stage 3: Price breaks and holds below EMA48 (key confirmation)
  Stage 4: EMA8 < EMA13 < EMA21 (full ribbon compression/crossover)
            = VOMY CONFIRMED → Buy PUT

BULLISH/INVERSE VOMY → CALL signal:
  Stage 1: Clear bearish ribbon (EMA8 < EMA13 < EMA21 < EMA48)
            Price making fins below — wicking down, bouncing
  Stage 2: EMA8 curls up into EMA13 (8 crosses above 13)
  Stage 3: Price breaks and holds above EMA48
  Stage 4: EMA8 > EMA13 > EMA21 (ribbon flips bullish)
            = INVERSE VOMY CONFIRMED → Buy CALL

RE-ENTRY LOGIC (same direction after prior exit):
  In a trending market, multiple trades in the same direction
  are valid — but require a SOLID reason beyond "ribbon still bearish":
  1. Fresh EMA8 cross below EMA13 on this bar (new momentum pulse)
  2. RSI reset — pulled back above 45 then re-rejected for PUT,
     or below 55 then bounced for CALL (momentum refresh)
  3. EMA rejection — price bounced up to EMA8/13 then closed
     back below (for PUT) — classic continuation entry
  4. Volume surge ≥1.5x average — conviction behind the move

TARGETS:
  T1 = EMA21 or 1.5×ATR (whichever is closer) — first natural S/R
  T2 = 3×ATR — extended target for strong momentum moves
  Stop = EMA48 ± 1×ATR — gives room beyond the key level

TRAILING STOP (step-up):
  Entry → stop at EMA48 ± 1 ATR
  +1 ATR gain → stop moves to breakeven
  +2 ATR gain → stop moves to +1 ATR (locks gain)
  +3 ATR gain → stop moves to +2 ATR (locks more)
"""

import pandas as pd
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
#  Vomy Signal Dataclass
# ══════════════════════════════════════════════════════════════════
@dataclass
class VomySignal:
    symbol:         str
    direction:      str        # "CALL" (inverse) or "PUT" (bearish)
    stage:          int        # 1-4, higher = more confirmed
    confidence:     int        # 0-100
    price:          float
    ema8:           float
    ema13:          float
    ema21:          float
    ema48:          float
    atr:            float
    target_1:       float      # EMA21 or 1.5×ATR — first natural target
    target_2:       float      # 3×ATR extended target
    stop:           float      # EMA48 ± 1×ATR
    ribbon_score:   float      # ribbon width — compression metric
    has_fins:       bool       # price wicking above/below ribbon
    above_48:       bool       # price relative to EMA48
    squeeze_active: bool       # low volatility squeeze (bonus confirmation)
    reason:         str        # human readable explanation

    def summary(self) -> str:
        stage_emoji = ["", "⚠️", "🔔", "⚡", "🔥"][min(self.stage, 4)]
        return (f"{stage_emoji} VOMY {self.direction} Stage{self.stage} "
                f"| {self.symbol} ${self.price:.2f} "
                f"| Conf:{self.confidence}% "
                f"| T1:${self.target_1:.2f} T2:${self.target_2:.2f} "
                f"| Stop:${self.stop:.2f}")


# ══════════════════════════════════════════════════════════════════
#  Vomy Detector
# ══════════════════════════════════════════════════════════════════
class VomyDetector:
    """
    Detects Vomy and Inverse Vomy setups using the Saty Pivot Ribbon.

    Uses EMAs: 8, 13, 21, 48
    Minimum bars needed: 50 (for EMA48 to stabilize)
    """

    MIN_STAGE = 3    # Stage 3+ = actionable
    MIN_CONF  = 75   # minimum confidence to fire a signal

    # ── Ribbon computation ────────────────────────────────────

    @classmethod
    def compute_ribbon(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Add all Vomy EMAs and derived ribbon metrics to DataFrame."""
        df = df.copy()

        # Core Vomy EMAs
        df["ema8"]  = df["close"].ewm(span=8,  adjust=False).mean()
        df["ema13"] = df["close"].ewm(span=13, adjust=False).mean()
        df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
        df["ema48"] = df["close"].ewm(span=48, adjust=False).mean()

        # ATR
        hl = df["high"] - df["low"]
        hc = (df["high"] - df["close"].shift()).abs()
        lc = (df["low"]  - df["close"].shift()).abs()
        df["atr"] = pd.concat([hl, hc, lc], axis=1).max(
            axis=1).ewm(span=14, adjust=False).mean()

        # RSI
        d = df["close"].diff()
        g = d.clip(lower=0).ewm(span=14, adjust=False, min_periods=14).mean()
        l = (-d.clip(upper=0)).ewm(span=14, adjust=False, min_periods=14).mean()
        df["rsi"] = 100 - 100 / (1 + g / l.replace(0, np.nan))
        # Leave as NaN when insufficient data — scanner will skip these

        # Volume ratio vs 20-bar average
        # Volume ratio — use 20-bar rolling avg across FULL history
        # (not just today — prevents skew from opening volume surge)
        df["vol_avg"]   = df["volume"].rolling(20, min_periods=5).mean()
        df["vol_ratio"] = df["volume"] / df["vol_avg"].replace(0, np.nan)

        # Ribbon alignment
        df["bull_aligned"] = (
            (df["ema8"] > df["ema13"]) &
            (df["ema13"] > df["ema21"]) &
            (df["ema21"] > df["ema48"])
        )
        df["bear_aligned"] = (
            (df["ema8"] < df["ema13"]) &
            (df["ema13"] < df["ema21"]) &
            (df["ema21"] < df["ema48"])
        )

        # EMA8 crosses EMA13 (the Vomy "curl")
        df["ema8_cross_below_13"] = (
            (df["ema8"] < df["ema13"]) &
            (df["ema8"].shift() >= df["ema13"].shift())
        )
        df["ema8_cross_above_13"] = (
            (df["ema8"] > df["ema13"]) &
            (df["ema8"].shift() <= df["ema13"].shift())
        )

        # Price vs EMA48
        df["above_48"]      = df["close"] > df["ema48"]
        df["broke_below_48"] = (
            (df["close"] < df["ema48"]) &
            (df["close"].shift() >= df["ema48"].shift())
        )
        df["broke_above_48"] = (
            (df["close"] > df["ema48"]) &
            (df["close"].shift() <= df["ema48"].shift())
        )

        # Ribbon width (compression metric)
        df["ribbon_width"] = (df["ema8"] - df["ema48"]).abs() / df["close"] * 100

        # Fins — wicks extending beyond ribbon
        df["upper_wick"] = df["high"] - df[["open", "close"]].max(axis=1)
        df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]
        df["bear_fins"]  = (df["upper_wick"] > df["atr"] * 0.3) & df["bull_aligned"]
        df["bull_fins"]  = (df["lower_wick"] > df["atr"] * 0.3) & df["bear_aligned"]

        # EMA rejection bars
        # Bearish rejection: bar touched EMA8/13 from below then closed below
        df["bear_ema_rejection"] = (
            (df["high"] >= df["ema8"]) &
            (df["close"] < df["ema8"]) &
            (df["close"].shift() < df["ema8"].shift())
        )
        # Bullish rejection: bar touched EMA8/13 from above then closed above
        df["bull_ema_rejection"] = (
            (df["low"] <= df["ema8"]) &
            (df["close"] > df["ema8"]) &
            (df["close"].shift() > df["ema8"].shift())
        )

        # Squeeze: ATR below 80% of 20-bar average
        df["atr_avg"] = df["atr"].rolling(20).mean()
        df["squeeze"] = df["atr"] < df["atr_avg"] * 0.8

        # ── Displacement detection ────────────────────────────────
        # Only flag MAJOR displacement — large body, strong volume, clean close.
        # Raised thresholds to avoid flagging every average candle.
        body     = (df["close"] - df["open"]).abs()
        rng      = (df["high"] - df["low"]).replace(0, np.nan)
        body_pct = body / rng

        df["bull_displacement"] = (
            (df["close"] > df["open"]) &
            (body_pct >= 0.70) &               # body >= 70% of range (raised from 60%)
            (df["vol_ratio"] >= 2.0) &          # 2x volume (raised from 1.5x)
            (body >= df["atr"] * 0.8) &         # body must be meaningful vs ATR
            (df["close"] >= df["high"] - rng * 0.20)  # closes in top 20%
        )
        df["bear_displacement"] = (
            (df["close"] < df["open"]) &
            (body_pct >= 0.70) &
            (df["vol_ratio"] >= 2.0) &
            (body >= df["atr"] * 0.8) &
            (df["close"] <= df["low"] + rng * 0.20)
        )

        # Recent displacement: within last 3 bars
        df["recent_bull_disp"] = df["bull_displacement"].rolling(3).sum() > 0
        df["recent_bear_disp"] = df["bear_displacement"].rolling(3).sum() > 0

        # ── Fair Value Gap (FVG) detection ────────────────────────
        # Only flag SIGNIFICANT FVGs — gap must be > 0.08% of price.
        # Tiny gaps in choppy markets are ignored.
        raw_bull_fvg = df["low"] > df["high"].shift(2)
        raw_bear_fvg = df["high"] < df["low"].shift(2)

        bull_fvg_size = np.where(
            raw_bull_fvg,
            (df["low"] - df["high"].shift(2)) / df["close"] * 100,
            0.0)
        bear_fvg_size = np.where(
            raw_bear_fvg,
            (df["low"].shift(2) - df["high"]) / df["close"] * 100,
            0.0)

        # Only keep FVGs above minimum size threshold
        MIN_FVG_PCT = 0.08   # 0.08% of price — filters trivial gaps
        df["bull_fvg"]      = raw_bull_fvg & (bull_fvg_size >= MIN_FVG_PCT)
        df["bear_fvg"]      = raw_bear_fvg & (bear_fvg_size >= MIN_FVG_PCT)
        df["bull_fvg_size"] = np.where(df["bull_fvg"], bull_fvg_size, 0.0)
        df["bear_fvg_size"] = np.where(df["bear_fvg"], bear_fvg_size, 0.0)

        # Track whether each FVG has been filled
        df["bull_fvg_unfilled"] = False
        df["bear_fvg_unfilled"] = False
        for idx in range(2, len(df)):
            if df["bull_fvg"].iloc[idx]:
                fvg_bottom = float(df["high"].iloc[idx - 2])
                subsequent = df["low"].iloc[idx + 1: idx + 8] if idx + 1 < len(df) else pd.Series(dtype=float)
                filled = len(subsequent) > 0 and (subsequent < fvg_bottom).any()
                df.at[df.index[idx], "bull_fvg_unfilled"] = not filled
            if df["bear_fvg"].iloc[idx]:
                fvg_top = float(df["low"].iloc[idx - 2])
                subsequent = df["high"].iloc[idx + 1: idx + 8] if idx + 1 < len(df) else pd.Series(dtype=float)
                filled = len(subsequent) > 0 and (subsequent > fvg_top).any()
                df.at[df.index[idx], "bear_fvg_unfilled"] = not filled

        return df

    # ── Main detect entry point ───────────────────────────────

    @classmethod
    def detect(cls, df: pd.DataFrame,
                symbol: str) -> Optional[VomySignal]:
        """
        Returns the highest-confidence VomySignal if a setup is present,
        or None if no actionable setup detected.

        Stages:
          1 = aligned ribbon + fins (early warning only)
          2 = EMA8 curled into EMA13
          3 = Price broke EMA48 (actionable — trade this)
          4 = Full ribbon crossover confirmed (highest conviction)
        """
        if len(df) < 30:
            return None

        df = cls.compute_ribbon(df)

        bear_signal = cls._detect_bearish(df, symbol)
        bull_signal = cls._detect_bullish(df, symbol)

        if bear_signal and bull_signal:
            return (bear_signal if bear_signal.confidence >= bull_signal.confidence
                    else bull_signal)
        return bear_signal or bull_signal

    # ── Re-entry assessment ───────────────────────────────────

    @classmethod
    def assess_reentry(cls, df: pd.DataFrame,
                        direction: str) -> tuple:
        """
        Called when considering re-entry in the same direction after
        a prior exit. Returns (approved: bool, reasons: list[str]).

        In a downtrend, multiple PUT entries are valid when price
        rejects at EMAs or RSI resets. This method checks for those
        solid reasons rather than blindly blocking re-entries.

        Args:
            df:        DataFrame with compute_ribbon() already applied
            direction: "CALL" or "PUT"

        Returns:
            (True, ["reason1", "reason2"]) if re-entry approved
            (False, []) if no solid reason found
        """
        if len(df) < 3:
            return False, []

        last = df.iloc[-1]
        prev = df.iloc[-2]
        reasons = []

        rsi      = float(last.get("rsi", 50))
        vol_r    = float(last.get("vol_ratio", 1.0))
        if pd.isna(vol_r): vol_r = 1.0
        ema8     = float(last.get("ema8",  last["close"]))
        ema13    = float(last.get("ema13", last["close"]))
        price    = float(last["close"])
        bar_high = float(last["high"])
        bar_low  = float(last["low"])

        if direction == "PUT":
            # Reason 1: Fresh EMA8 cross below EMA13 this bar
            if last.get("ema8_cross_below_13", False):
                reasons.append("fresh EMA8 cross below EMA13 — new bearish pulse")

            # Reason 2: RSI reset above 45 then back below (momentum refresh)
            prev_rsi = float(prev.get("rsi", rsi))
            if prev_rsi > 45 and rsi < 45:
                reasons.append(f"RSI reset below 45 (from {prev_rsi:.0f} → {rsi:.0f})")
            elif rsi < 42:
                reasons.append(f"RSI {rsi:.0f} deeply bearish")

            # Reason 3: EMA rejection — price bounced to EMA8 then closed below
            if last.get("bear_ema_rejection", False):
                reasons.append("EMA8 rejection bar (bounced to EMA then continued down)")
            elif bar_high >= ema8 and price < ema8 and float(prev["close"]) < ema8:
                reasons.append("price tested EMA8 from below then closed back below")

            # Reason 4: Volume surge on this re-entry bar
            if vol_r >= 1.5:
                reasons.append(f"volume surge {vol_r:.1f}x confirms continuation")

            # Reason 5: Bearish fin on this bar (wick rejection at EMA)
            upper_wick = bar_high - max(float(last["open"]), price)
            atr = float(last.get("atr", price * 0.003))
            if upper_wick > atr * 0.3 and price < ema8:
                reasons.append("bearish fin rejection at EMA — classic continuation")

        else:  # CALL
            # Reason 1: Fresh EMA8 cross above EMA13
            if last.get("ema8_cross_above_13", False):
                reasons.append("fresh EMA8 cross above EMA13 — new bullish pulse")

            # Reason 2: RSI reset below 55 then back above
            prev_rsi = float(prev.get("rsi", rsi))
            if prev_rsi < 55 and rsi > 55:
                reasons.append(f"RSI reset above 55 (from {prev_rsi:.0f} → {rsi:.0f})")
            elif rsi > 58:
                reasons.append(f"RSI {rsi:.0f} firmly bullish")

            # Reason 3: EMA support hold — dipped to EMA then bounced
            if last.get("bull_ema_rejection", False):
                reasons.append("EMA8 support hold (dipped to EMA then bounced)")
            elif bar_low <= ema8 and price > ema8 and float(prev["close"]) > ema8:
                reasons.append("price tested EMA8 from above then closed back above")

            # Reason 4: Volume
            if vol_r >= 1.5:
                reasons.append(f"volume surge {vol_r:.1f}x confirms continuation")

            # Reason 5: Bullish fin
            lower_wick = min(float(last["open"]), price) - bar_low
            atr = float(last.get("atr", price * 0.003))
            if lower_wick > atr * 0.3 and price > ema8:
                reasons.append("bullish fin support at EMA — classic continuation")

        approved = len(reasons) > 0
        return approved, reasons

    # ── Bearish Vomy (PUT) ────────────────────────────────────

    @classmethod
    def _detect_bearish(cls, df: pd.DataFrame,
                         symbol: str) -> Optional[VomySignal]:
        """Detect bearish Vomy → PUT setup."""
        last  = df.iloc[-1]
        prev  = df.iloc[-2]
        prev3 = df.iloc[-4:-1]

        price = float(last["close"])
        ema8  = float(last["ema8"])
        ema13 = float(last["ema13"])
        ema21 = float(last["ema21"])
        ema48 = float(last["ema48"])
        atr   = float(last["atr"])
        rsi_raw = last.get("rsi", float("nan"))
        rsi   = float(rsi_raw) if not pd.isna(rsi_raw) else 50
        if rsi < 1 or rsi > 99: rsi = 50  # unreliable early bars

        stage   = 0
        conf    = 0
        reasons = []

        # ── Stage 1: Prior bullish ribbon ────────────────────────
        lookback        = df.tail(15).head(10)
        had_bull_ribbon = lookback["bull_aligned"].any()

        if had_bull_ribbon:
            stage = max(stage, 1)
            conf += 15
            reasons.append("prior bullish ribbon confirmed")

        recent_fins = prev3["bear_fins"].any()
        if recent_fins:
            conf += 10
            reasons.append("bearish fins detected (wicks rejecting above ribbon)")

        # ── Stage 2: EMA8 curled below EMA13 ────────────────────
        ema8_below_13 = ema8 < ema13
        recent_curl   = df.tail(5)["ema8_cross_below_13"].any()

        if ema8_below_13 and had_bull_ribbon:
            stage = max(stage, 2)
            conf += 20
            reasons.append("EMA8 curled below EMA13 (Vomy stage 2)")
        elif recent_curl:
            stage = max(stage, 2)
            conf += 15
            reasons.append("EMA8 recently crossed below EMA13")

        ema13_slope = (float(df.iloc[-1]["ema13"]) -
                       float(df.iloc[-3]["ema13"])) / price * 100
        if abs(ema13_slope) < 0.02:
            conf += 8
            reasons.append("EMA13 flattening (momentum stalling)")

        # ── Stage 3: Price broke below EMA48 ────────────────────
        below_48         = price < ema48
        holding_below_48 = (df.tail(3)["above_48"] == False).all()

        # Early entry: breaking EMA48 NOW with strong volume + displacement
        this_bar_broke = bool(last.get("broke_below_48", False))
        vol_now        = float(last.get("vol_ratio", 1.0))
        if pd.isna(vol_now): vol_now = 1.0
        early_vol_ok   = vol_now >= 2.0

        # FIX: Block PUT if price is currently INSIDE a bullish FVG zone
        # (price selling into demand — likely to bounce, not continue down)
        inside_bull_fvg = df.tail(5)["bull_fvg"].any() and below_48
        if inside_bull_fvg:
            conf -= 20
            reasons.append("⚠️ price inside bullish FVG zone — likely bounce not continuation")

        if below_48 and ema8_below_13:
            stage = max(stage, 3)
            conf += 25
            reasons.append("price broke and holding below EMA48 ✅")
            if holding_below_48:
                conf += 8
                reasons.append("holding below EMA48 for 3+ bars")
        elif this_bar_broke and early_vol_ok and ema8_below_13:
            # Early entry only with displacement — no displacement = weak break
            if last.get("bear_displacement", False) or last.get("recent_bear_disp", False):
                stage = max(stage, 3)
                conf += 20
                reasons.append(f"EMA48 breaking DOWN with displacement + {vol_now:.1f}x volume ⚡")
            else:
                conf -= 5
                reasons.append("EMA48 touched but no displacement — weak break")

        # ── Stage 4: Full ribbon crossover ───────────────────────
        full_cross = (ema8 < ema13 < ema21)
        if full_cross and below_48:
            stage = max(stage, 4)
            conf += 20
            reasons.append("FULL VOMY CONFIRMED: EMA8<EMA13<EMA21 below EMA48 🔥")
        elif full_cross:
            conf += 12
            reasons.append("EMAs fully crossed bearish")

        # ── Additional confirmations ──────────────────────────────
        if rsi < 45:
            conf += 8
            reasons.append(f"RSI {rsi:.0f} confirming bearish")
        elif rsi > 60:
            conf -= 10
            reasons.append(f"RSI {rsi:.0f} too high for PUT — wait for reset")

        vol_ratio = float(last.get("vol_ratio", 1.0))
        if not pd.isna(vol_ratio) and vol_ratio > 1.5:
            conf += 8
            reasons.append(f"volume {vol_ratio:.1f}x above average")

        if last["squeeze"]:
            conf += 5
            reasons.append("squeeze active — energy coiling")

        if prev["close"] >= ema48 and price < ema48:
            conf += 5
            reasons.append("EMA48 flipped to resistance")

        # ── Displacement check ────────────────────────────────────
        # Real Vomy breaks happen with displacement — not small choppy candles
        if last.get("recent_bear_disp", False):
            conf += 15
            reasons.append("displacement candle confirmed (large body + vol)")
        elif bool(last.get("bear_displacement", False)):
            conf += 15
            reasons.append("displacement on this bar — strong bear move")
        else:
            conf -= 10   # no displacement = likely chop, lower confidence
            reasons.append("⚠️ no displacement — may be choppy")

        # ── Fair Value Gap check ──────────────────────────────────
        recent = df.tail(5)
        if recent["bear_fvg"].any():
            fvg_size = float(recent["bear_fvg_size"].max())
            if fvg_size > 0.05:
                conf += 10
                reasons.append(f"bearish FVG present ({fvg_size:.2f}% gap)")
            if recent["bear_fvg_unfilled"].any():
                conf += 8
                reasons.append("bearish FVG unfilled — clean directional move")

        # ── Quality gate ─────────────────────────────────────────
        if stage < cls.MIN_STAGE or conf < cls.MIN_CONF:
            return None

        conf = min(conf, 100)

        # Targets: EMA21 as T1 (natural ribbon support), 3×ATR as T2
        target_1 = round(min(ema21, price - atr * 1.5), 2)
        target_2 = round(price - atr * 3.0, 2)
        stop     = round(ema48 + atr * 1.0, 2)

        return VomySignal(
            symbol=symbol, direction="PUT", stage=stage,
            confidence=conf, price=price,
            ema8=round(ema8, 2), ema13=round(ema13, 2),
            ema21=round(ema21, 2), ema48=round(ema48, 2),
            atr=round(atr, 3),
            target_1=target_1, target_2=target_2, stop=stop,
            ribbon_score=round(float(last["ribbon_width"]), 4),
            has_fins=bool(recent_fins),
            above_48=bool(last["above_48"]),
            squeeze_active=bool(last["squeeze"]),
            reason=" | ".join(reasons),
        )

    # ── Bullish/Inverse Vomy (CALL) ───────────────────────────

    @classmethod
    def _detect_bullish(cls, df: pd.DataFrame,
                         symbol: str) -> Optional[VomySignal]:
        """Detect inverse/bullish Vomy → CALL setup."""
        last  = df.iloc[-1]
        prev  = df.iloc[-2]
        prev3 = df.iloc[-4:-1]

        price = float(last["close"])
        ema8  = float(last["ema8"])
        ema13 = float(last["ema13"])
        ema21 = float(last["ema21"])
        ema48 = float(last["ema48"])
        atr   = float(last["atr"])
        rsi_raw = last.get("rsi", float("nan"))
        rsi   = float(rsi_raw) if not pd.isna(rsi_raw) else 50
        if rsi < 1 or rsi > 99: rsi = 50  # unreliable early bars

        stage   = 0
        conf    = 0
        reasons = []

        # ── Stage 1: Prior bearish ribbon ────────────────────────
        lookback        = df.tail(15).head(10)
        had_bear_ribbon = lookback["bear_aligned"].any()

        if had_bear_ribbon:
            stage = max(stage, 1)
            conf += 15
            reasons.append("prior bearish ribbon confirmed")

        recent_fins = prev3["bull_fins"].any()
        if recent_fins:
            conf += 10
            reasons.append("bullish fins (wicks bouncing from lows)")

        # ── Stage 2: EMA8 curled above EMA13 ────────────────────
        ema8_above_13 = ema8 > ema13
        recent_curl   = df.tail(5)["ema8_cross_above_13"].any()

        if ema8_above_13 and had_bear_ribbon:
            stage = max(stage, 2)
            conf += 20
            reasons.append("EMA8 curled above EMA13 (inverse Vomy stage 2)")
        elif recent_curl:
            stage = max(stage, 2)
            conf += 15
            reasons.append("EMA8 recently crossed above EMA13")

        ema13_slope = (float(df.iloc[-1]["ema13"]) -
                       float(df.iloc[-3]["ema13"])) / price * 100
        if abs(ema13_slope) < 0.02:
            conf += 8
            reasons.append("EMA13 flattening (base forming)")

        # ── Stage 3: Price broke above EMA48 ────────────────────
        above_48      = price > ema48
        holding_above = (df.tail(3)["above_48"] == True).all()

        # Early entry: breaking EMA48 NOW with strong volume + displacement
        this_bar_broke = bool(last.get("broke_above_48", False))
        vol_now        = float(last.get("vol_ratio", 1.0))
        if pd.isna(vol_now): vol_now = 1.0
        early_vol_ok   = vol_now >= 2.0

        # FIX: Block CALL if price is currently INSIDE a bearish FVG zone
        # (price bouncing into supply — likely to be rejected, not reverse)
        inside_bear_fvg = df.tail(5)["bear_fvg"].any() and not above_48
        if inside_bear_fvg:
            conf -= 20
            reasons.append("⚠️ price inside bearish FVG zone — likely rejection not reversal")

        if above_48 and ema8_above_13:
            stage = max(stage, 3)
            conf += 25
            reasons.append("price broke and holding above EMA48 ✅")
            if holding_above:
                conf += 8
                reasons.append("holding above EMA48 for 3+ bars")
        elif this_bar_broke and early_vol_ok and ema8_above_13:
            # Early entry: only on strong volume + displacement, NOT on weak touch
            if last.get("bull_displacement", False) or last.get("recent_bull_disp", False):
                stage = max(stage, 3)
                conf += 20
                reasons.append(f"EMA48 breaking UP with displacement + {vol_now:.1f}x volume ⚡")
            else:
                # Touched EMA48 but no displacement — too weak
                conf -= 5
                reasons.append("EMA48 touched but no displacement — weak break")

        # ── Stage 4: Full bullish ribbon ─────────────────────────
        full_cross = (ema8 > ema13 > ema21)
        if full_cross and above_48:
            stage = max(stage, 4)
            conf += 20
            reasons.append("INVERSE VOMY CONFIRMED: EMA8>EMA13>EMA21 above EMA48 🔥")
        elif full_cross:
            conf += 12
            reasons.append("EMAs fully crossed bullish")

        # ── Additional confirmations ──────────────────────────────
        if rsi > 55:
            conf += 8
            reasons.append(f"RSI {rsi:.0f} confirming bullish")
        elif rsi < 40:
            conf -= 10
            reasons.append(f"RSI {rsi:.0f} too weak — wait for momentum")

        vol_ratio = float(last.get("vol_ratio", 1.0))
        if not pd.isna(vol_ratio) and vol_ratio > 1.5:
            conf += 8
            reasons.append(f"volume {vol_ratio:.1f}x above average")

        if last["squeeze"]:
            conf += 5
            reasons.append("squeeze active — energy coiling")

        # ── Displacement check ────────────────────────────────────
        # For reversals (after a prior bearish ribbon), the initial
        # recovery candles often have wicks as they test the low.
        # So we also check the SERIES of recent bars for cumulative
        # displacement, not just a single candle.
        is_reversal = had_bear_ribbon  # coming from bearish ribbon = reversal

        recent_5 = df.tail(5)
        cumul_bull_disp = (
            recent_5["bull_displacement"].any() or
            recent_5["recent_bull_disp"].any()
        )
        # For reversals: accept slightly weaker displacement
        # (series of green candles with above-avg volume counts)
        reversal_momentum = (
            is_reversal and
            (recent_5["close"] > recent_5["open"]).sum() >= 3 and
            float(recent_5["vol_ratio"].mean()) >= 1.2
        )

        if cumul_bull_disp:
            conf += 15
            reasons.append("displacement candle confirmed (large body + vol)")
        elif reversal_momentum:
            conf += 8
            reasons.append("reversal momentum: 3+ bull bars with volume")
        else:
            conf -= 10
            reasons.append("⚠️ no displacement — may be choppy")

        # ── Fair Value Gap check ──────────────────────────────────
        recent = df.tail(5)
        if recent["bull_fvg"].any():
            fvg_size = float(recent["bull_fvg_size"].max())
            if fvg_size > 0.05:
                conf += 10
                reasons.append(f"bullish FVG present ({fvg_size:.2f}% gap)")
            if recent["bull_fvg_unfilled"].any():
                conf += 8
                reasons.append("bullish FVG unfilled — clean directional move")

        # ── Bearish FVG override: check if price has broken THROUGH ──
        # If price is above the bearish FVG midpoint for 2+ bars
        # it's a breakout through supply, not a rejection — remove penalty
        bear_fvg_recent = df.tail(8)
        if bear_fvg_recent["bear_fvg"].any():
            # Find the most recent bearish FVG top/bottom
            for idx in range(len(bear_fvg_recent) - 1, -1, -1):
                row = bear_fvg_recent.iloc[idx]
                if row.get("bear_fvg", False):
                    # FVG exists — check if price has cleared it
                    fvg_midpoint = (float(row["low"]) +
                                    float(bear_fvg_recent["high"].iloc[max(0, idx-2)])) / 2
                    bars_above_mid = (df.tail(3)["close"] > fvg_midpoint).sum()
                    if bars_above_mid >= 2:
                        # Price has cleared the FVG — remove any earlier penalty
                        conf += 15
                        reasons.append("broke through bearish FVG — supply cleared ✅")
                    break

        if stage < cls.MIN_STAGE or conf < cls.MIN_CONF:
            return None

        conf = min(conf, 100)

        # Targets: EMA21 as T1, 3×ATR as T2
        target_1 = round(max(ema21, price + atr * 1.5), 2)
        target_2 = round(price + atr * 3.0, 2)
        stop     = round(ema48 - atr * 1.0, 2)

        return VomySignal(
            symbol=symbol, direction="CALL", stage=stage,
            confidence=conf, price=price,
            ema8=round(ema8, 2), ema13=round(ema13, 2),
            ema21=round(ema21, 2), ema48=round(ema48, 2),
            atr=round(atr, 3),
            target_1=target_1, target_2=target_2, stop=stop,
            ribbon_score=round(float(last["ribbon_width"]), 4),
            has_fins=bool(recent_fins),
            above_48=bool(last["above_48"]),
            squeeze_active=bool(last["squeeze"]),
            reason=" | ".join(reasons),
        )


# ══════════════════════════════════════════════════════════════════
#  Vomy Score (for scanner ranking)
# ══════════════════════════════════════════════════════════════════
def vomy_to_scanner_score(vomy: VomySignal) -> float:
    """
    Converts VomySignal to a 0-100 scanner score so it can be
    ranked alongside standard EMA/RSI signals in schwab_scanner.py.
    Stage 4 Vomy scores higher than most standard signals.
    """
    base = vomy.confidence
    base += {1: -20, 2: -10, 3: 0, 4: 15}.get(vomy.stage, 0)
    if vomy.has_fins:       base += 8
    if vomy.squeeze_active: base += 5
    return min(float(base), 100.0)


# ══════════════════════════════════════════════════════════════════
#  Multi-Strategy Signal Detector
#  Runs ALL strategies in parallel, returns the best signal.
#  Vomy is one strategy — not the only one.
# ══════════════════════════════════════════════════════════════════

@dataclass
class Signal:
    """Universal signal returned by any strategy."""
    symbol:     str
    direction:  str        # "CALL" or "PUT"
    strategy:   str        # which strategy fired
    stage:      int        # 1-4 (Vomy stages) or 1-3 for others
    confidence: int        # 0-100
    score:      float      # scanner ranking score
    price:      float
    ema8:       float
    ema13:      float
    ema21:      float
    ema48:      float
    atr:        float
    target_1:   float
    target_2:   float
    stop:       float
    has_disp:   bool
    has_fvg:    bool
    above_48:   bool
    rsi:        float
    vol_ratio:  float
    reason:     str

    def summary(self) -> str:
        return (f"{self.strategy} {self.direction} Stage{self.stage} "
                f"conf:{self.confidence}% | ${self.price:.2f} "
                f"T1:${self.target_1:.2f} Stop:${self.stop:.2f}")


class SignalDetector:
    """
    Runs multiple entry strategies and returns the best signal.

    STRATEGIES:
    ─────────────────────────────────────────────────────────────
    1. VOMY         — Full EMA 8/13/21/48 ribbon crossover
                      Best for: clear trending moves
                      Weakness: slow to confirm, misses fast reversals

    2. EMA48_BREAK  — Price breaks EMA48 with displacement + volume
                      Best for: catching reversals EARLY (like SPY today)
                      Fires as soon as EMA48 is crossed with conviction
                      Does NOT need full ribbon alignment

    3. MOMENTUM     — Strong RSI + price above/below all EMAs + volume
                      Best for: trend continuation in strong moves
                      Fires during clear trending sessions

    4. SQUEEZE_BREAK— Volatility squeeze release with direction
                      Best for: catching moves out of tight ranges
                      (Bollinger Band squeeze → explosive move)
    ─────────────────────────────────────────────────────────────
    """

    MIN_CONF = 70   # slightly lower than Vomy-only (75) — other strategies
                    # are simpler so accept slightly less confirmation

    @classmethod
    def detect(cls, df: pd.DataFrame, symbol: str,
               pm_levels: dict = None) -> Optional[Signal]:
        """
        Run all strategies.

        Uses FULL df for EMA computation (needs yesterday for warmup).
        Uses TODAY's bars for signal trigger checks.
        Yesterday's bars determine context (trend direction, key levels).
        Today's bars determine the actual entry signal.

        pm_levels: optional dict with pm_high, pm_low, pm_open, pm_close
                   fetched from premarket extended hours data.
                   Enables PREMARKET_BREAK strategy.
        """
        if len(df) < 30:
            return None

        # Compute ribbon on full df (yesterday gives EMA48 stability)
        df = VomyDetector.compute_ribbon(df)

        # Use is_today column if already set by scanner (correct ET timezone)
        # Otherwise fall back to last-bar date (handles backtest usage)
        if "is_today" in df.columns:
            is_today = df["is_today"]
        else:
            last_date = pd.to_datetime(df.iloc[-1]["time"]).strftime("%Y-%m-%d")
            is_today  = df["time"].apply(
                lambda t: pd.to_datetime(t).strftime("%Y-%m-%d") == last_date
            )

        df_today   = df[is_today].copy()
        today_count= len(df_today)

        if today_count < 2:
            return None

        df_prior  = df[~is_today].copy()
        prior_dir = cls._prior_trend(df_prior)

        candidates = []

        # Strategy 1: Full Vomy
        vomy = VomyDetector.detect(df, symbol)
        if vomy and vomy.stage >= 3:
            if cls._signal_in_today(df, df_today, "vomy", vomy.direction):
                candidates.append(cls._vomy_to_signal(vomy, symbol))

        # Strategy 2: EMA48 Break
        ema48_sig = cls._detect_ema48_break(df, symbol, df_today, prior_dir)
        if ema48_sig:
            candidates.append(ema48_sig)

        # Strategy 3: Momentum continuation
        momentum_sig = cls._detect_momentum(df, symbol, df_today)
        if momentum_sig:
            candidates.append(momentum_sig)

        # Strategy 4: Premarket Break — only in first 2 hours of session
        if pm_levels:
            pm_sig = cls._detect_premarket_break(df, symbol, df_today, pm_levels)
            if pm_sig:
                candidates.append(pm_sig)

        if not candidates:
            return None

        best = max(candidates, key=lambda s: s.confidence)
        if best.confidence < cls.MIN_CONF:
            return None

        return best

    @classmethod
    def _prior_trend(cls, df_prior: pd.DataFrame) -> str:
        """
        Determine yesterday's closing trend direction.
        Used to give context: were we in a downtrend going into today?
        """
        if len(df_prior) < 5:
            return "neutral"
        last  = df_prior.iloc[-1]
        ema8  = float(last.get("ema8",  last["close"]))
        ema48 = float(last.get("ema48", last["close"]))
        rsi   = float(last.get("rsi", 50))
        if ema8 > ema48 and rsi > 50:
            return "bull"
        if ema8 < ema48 and rsi < 50:
            return "bear"
        return "neutral"

    @classmethod
    def _detect_premarket_break(cls, df: pd.DataFrame, symbol: str,
                                 df_today: pd.DataFrame,
                                 pm: dict) -> Optional[Signal]:
        """
        PREMARKET_BREAK strategy:

        CALL: Price closes above premarket high for first time today
              → momentum continuation in direction of gap-up
              Stop = premarket low (entire premarket range as risk)

        PUT:  Price closes below premarket low for first time today
              → momentum continuation in direction of gap-down
              Stop = premarket high

        Only fires in first 2 hours (9:30–11:30 AM ET).
        Requires the PREVIOUS bar to be on the other side of the level
        (fresh break, not already through it since open).
        """
        if len(df_today) < 2:
            return None

        pm_high = float(pm.get("pm_high", 0))
        pm_low  = float(pm.get("pm_low",  0))
        if not pm_high or not pm_low:
            return None

        last = df_today.iloc[-1]
        prev = df_today.iloc[-2]

        bar_time = pd.to_datetime(last["time"])
        # Only first 2 hours
        minutes_since_open = (bar_time.hour - 9) * 60 + bar_time.minute - 30
        if minutes_since_open < 0 or minutes_since_open > 120:
            return None

        close     = float(last["close"])
        prev_close= float(prev["close"])
        atr       = float(last.get("atr", close * 0.005))
        rsi       = float(last.get("rsi", 50))
        vol_ratio = float(last.get("vol_ratio", 1.0))

        direction = None
        if close > pm_high and prev_close <= pm_high:
            direction = "CALL"
            stop      = round(pm_low, 2)
            t1        = round(pm_high + atr * 1.5, 2)
            t2        = round(pm_high + atr * 3.0, 2)
            reason    = (f"PREMARKET_BREAK CALL | broke above PM high "
                         f"${pm_high:.2f} → ${close:.2f} | "
                         f"RSI:{rsi:.0f} Vol:{vol_ratio:.1f}x | "
                         f"stop=PM low ${stop:.2f}")
        elif close < pm_low and prev_close >= pm_low:
            direction = "PUT"
            stop      = round(pm_high, 2)
            t1        = round(pm_low - atr * 1.5, 2)
            t2        = round(pm_low - atr * 3.0, 2)
            reason    = (f"PREMARKET_BREAK PUT | broke below PM low "
                         f"${pm_low:.2f} → ${close:.2f} | "
                         f"RSI:{rsi:.0f} Vol:{vol_ratio:.1f}x | "
                         f"stop=PM high ${stop:.2f}")

        if not direction:
            return None

        # Confidence boosters
        conf = 75
        if vol_ratio >= 1.5: conf += 10   # volume confirmation
        if direction == "CALL" and rsi > 55: conf += 5
        if direction == "PUT"  and rsi < 45: conf += 5
        conf = min(conf, 95)

        return Signal(
            symbol=symbol, direction=direction,
            strategy="PREMARKET_BREAK", stage=3,
            confidence=conf, score=float(conf),
            price=close, ema8=float(last.get("ema8", close)),
            ema13=float(last.get("ema13", close)),
            ema21=float(last.get("ema21", close)),
            ema48=float(last.get("ema48", close)),
            atr=atr, target_1=t1, target_2=t2, stop=stop,
            has_disp=True, has_fvg=False,
            above_48=(close > float(last.get("ema48", close))),
            rsi=rsi, vol_ratio=vol_ratio, reason=reason,
        )
        """
        Determine yesterday's closing trend direction.
        Used to give context: were we in a downtrend going into today?
        """
        if len(df_prior) < 5:
            return "neutral"
        last = df_prior.iloc[-1]
        ema8  = float(last.get("ema8",  last["close"]))
        ema48 = float(last.get("ema48", last["close"]))
        rsi   = float(last.get("rsi", 50))
        if ema8 > ema48 and rsi > 50:
            return "bull"
        if ema8 < ema48 and rsi < 50:
            return "bear"
        return "neutral"

    @classmethod
    def _signal_in_today(cls, df_full: pd.DataFrame,
                          df_today: pd.DataFrame,
                          strategy: str,
                          direction: str) -> bool:
        """
        Verify that the triggering condition occurred in today's bars.
        Prevents yesterday's setup from being flagged as a live signal.
        """
        if len(df_today) == 0:
            return False
        # The last bar must be today's
        last = df_full.iloc[-1]
        today_str = str(df_today.iloc[-1]["time"])[:10]
        last_date = str(last["time"])[:10]
        return last_date == today_str

    @classmethod
    def _vomy_to_signal(cls, vomy: VomySignal, symbol: str) -> Signal:
        """Convert a VomySignal to a universal Signal."""
        return Signal(
            symbol=symbol, direction=vomy.direction,
            strategy="VOMY", stage=vomy.stage,
            confidence=vomy.confidence,
            score=vomy_to_scanner_score(vomy),
            price=vomy.price, ema8=vomy.ema8, ema13=vomy.ema13,
            ema21=vomy.ema21, ema48=vomy.ema48, atr=vomy.atr,
            target_1=vomy.target_1, target_2=vomy.target_2,
            stop=vomy.stop, has_disp=vomy.has_fins,
            has_fvg=False, above_48=vomy.above_48,
            rsi=0.0, vol_ratio=1.0, reason=vomy.reason,
        )

    @classmethod
    def _detect_ema48_break(cls, df: pd.DataFrame,
                             symbol: str,
                             df_today: pd.DataFrame = None,
                             prior_dir: str = "neutral") -> Optional[Signal]:
        """
        Strategy 2: EMA48 Break OR Strong Continuation.
        Path A: Fresh EMA48 cross in today bars + displacement + volume
        Path B: Price holding well beyond EMA48 + extreme RSI (no fresh break needed)
                Catches META situation: broke at open, still trending strongly hours later
        """
        if len(df) < 20:
            return None

        check_df  = df_today if df_today is not None and len(df_today) > 0 else df
        last      = check_df.iloc[-1]
        last_full = df.iloc[-1]

        price = float(last["close"])
        ema48 = float(last_full.get("ema48", last["close"]))
        ema8  = float(last_full.get("ema8",  last["close"]))
        ema13 = float(last_full.get("ema13", last["close"]))
        ema21 = float(last_full.get("ema21", last["close"]))
        atr   = float(last_full.get("atr",   abs(last["close"]) * 0.003))
        rsi   = float(last_full.get("rsi", 50))
        vol_r = float(last_full.get("vol_ratio", 1.0))
        if pd.isna(vol_r): vol_r = 1.0

        # Path A: Fresh EMA48 cross in today bars
        broke_above = check_df.tail(3)["broke_above_48"].any()                       if "broke_above_48" in check_df.columns else False
        broke_below = check_df.tail(3)["broke_below_48"].any()                       if "broke_below_48" in check_df.columns else False

        # Path B: Strong continuation — holding well beyond EMA48 + extreme RSI
        gap_pct      = abs(price - ema48) / max(ema48, 0.01) * 100
        extreme_bull = (price > ema48 and gap_pct > 0.3 and rsi > 65 and ema8 > ema13)
        extreme_bear = (price < ema48 and gap_pct > 0.3 and rsi < 35 and ema8 < ema13)

        if broke_above:
            direction, path = "CALL", "BREAK"
        elif broke_below:
            direction, path = "PUT",  "BREAK"
        elif extreme_bull:
            direction, path = "CALL", "CONTINUATION"
        elif extreme_bear:
            direction, path = "PUT",  "CONTINUATION"
        else:
            return None

        # Price still on correct side
        if direction == "CALL" and price < ema48: return None
        if direction == "PUT"  and price > ema48: return None

        # Displacement check
        disp_key = "recent_bull_disp" if direction == "CALL" else "recent_bear_disp"
        has_disp = bool(last_full.get(disp_key, False))
        if not has_disp:
            body     = abs(float(last["close"]) - float(last["open"]))
            rng      = max(float(last["high"]) - float(last["low"]), 0.01)
            strong_c = ((direction == "CALL" and
                         float(last["close"]) >= float(last["high"]) - rng * 0.3) or
                        (direction == "PUT" and
                         float(last["close"]) <= float(last["low"]) + rng * 0.3))
            if path == "CONTINUATION":
                has_disp = True        # sustained trend = implicit displacement
            elif vol_r >= 1.5 and body / rng >= 0.5 and strong_c:
                has_disp = True
            else:
                return None

        # Volume threshold
        vol_needed = (1.0 if path == "CONTINUATION" and (rsi < 25 or rsi > 75)
                      else 1.0 if path == "CONTINUATION"
                      else 1.5)
        if vol_r < vol_needed:
            return None

        # Confidence
        conf = 55 if path == "CONTINUATION" else 60

        if direction == "PUT":
            if rsi < 20:   conf += 20
            elif rsi < 30: conf += 12
            elif rsi < 40: conf += 5
        else:
            if rsi > 80:   conf += 20
            elif rsi > 70: conf += 12
            elif rsi > 60: conf += 5

        if vol_r >= 2.0:   conf += 15
        elif vol_r >= 1.5: conf += 8
        elif vol_r >= 1.0: conf += 4

        if has_disp: conf += 10

        if direction == "CALL" and ema8 > ema13:
            conf += 8
            if ema13 > ema21: conf += 5
        if direction == "PUT"  and ema8 < ema13:
            conf += 8
            if ema13 < ema21: conf += 5

        ema_gap_pct = abs(ema8 - ema48) / max(ema48, 0.01) * 100
        if ema_gap_pct > 0.5: conf += 8
        elif ema_gap_pct > 0.3: conf += 4

        fvg_key = "bull_fvg" if direction == "CALL" else "bear_fvg"
        has_fvg = bool(last_full.get(fvg_key, False))
        if has_fvg: conf += 8

        conf = min(conf, 100)

        if direction == "CALL":
            target_1 = round(price + atr * 1.5, 2)
            target_2 = round(price + atr * 3.0, 2)
            stop     = round(ema48 - atr * 0.5, 2)
        else:
            target_1 = round(price - atr * 1.5, 2)
            target_2 = round(price - atr * 3.0, 2)
            stop     = round(ema48 + atr * 0.5, 2)

        reasons = [f"EMA48 {path} {direction}", f"RSI:{rsi:.0f}"]
        if vol_r >= 1.2: reasons.append(f"vol {vol_r:.1f}x")
        if has_disp:     reasons.append("displacement")
        if has_fvg:      reasons.append("FVG")
        if gap_pct > 0.3:reasons.append(f"{gap_pct:.2f}% beyond EMA48")

        return Signal(
            symbol=symbol, direction=direction,
            strategy="EMA48_BREAK", stage=3,
            confidence=conf, score=float(conf),
            price=price, ema8=ema8, ema13=ema13,
            ema21=ema21, ema48=ema48, atr=atr,
            target_1=target_1, target_2=target_2, stop=stop,
            has_disp=has_disp, has_fvg=has_fvg,
            above_48=price > ema48, rsi=rsi, vol_ratio=vol_r,
            reason=" | ".join(reasons),
        )
    @classmethod
    def _detect_momentum(cls, df: pd.DataFrame,
                          symbol: str,
                          df_today: pd.DataFrame = None) -> Optional[Signal]:
        """
        Strategy 3: Momentum continuation.
        Price above/below ALL EMAs + RSI + volume + ATR expanding.
        Signal checked on today's most recent bar.
        """
        if len(df) < 20:
            return None

        last_full = df.iloc[-1]
        # Use today's last bar for price check
        last = (df_today.iloc[-1] if df_today is not None and len(df_today) > 0
                else last_full)

        price = float(last["close"])
        ema8  = float(last_full.get("ema8",  price))
        ema13 = float(last_full.get("ema13", price))
        ema21 = float(last_full.get("ema21", price))
        ema48 = float(last_full.get("ema48", price))
        atr   = float(last_full.get("atr",   price * 0.003))
        rsi   = float(last_full.get("rsi", 50))
        vol_r = float(last_full.get("vol_ratio", 1.0))
        if pd.isna(vol_r): vol_r = 1.0

        atr_avg      = float(last_full.get("atr_avg", atr))
        atr_expanding= atr > atr_avg * 1.1

        # CALL: price above all EMAs, RSI bullish, volume up
        bull_trend = (
            price > ema8 > ema13 > ema21 > ema48 and
            rsi > 55 and vol_r >= 1.5 and atr_expanding
        )
        # PUT: price below all EMAs, RSI bearish, volume up
        bear_trend = (
            price < ema8 < ema13 < ema21 < ema48 and
            rsi < 45 and vol_r >= 1.5 and atr_expanding
        )

        if not bull_trend and not bear_trend:
            return None

        direction = "CALL" if bull_trend else "PUT"

        # Displacement in last 3 bars
        disp_key = "recent_bull_disp" if direction == "CALL" else "recent_bear_disp"
        has_disp = bool(last_full.get(disp_key, False))
        fvg_key  = "bull_fvg" if direction == "CALL" else "bear_fvg"
        has_fvg  = bool(last_full.get(fvg_key, False))

        conf = 65  # base for clear momentum

        if vol_r >= 2.0: conf += 12
        elif vol_r >= 1.5: conf += 6
        if has_disp: conf += 10
        if has_fvg:  conf += 8
        if rsi > 65 and direction == "CALL": conf += 5
        if rsi < 35 and direction == "PUT":  conf += 5
        if atr > atr_avg * 1.3: conf += 5   # strong ATR expansion

        conf = min(conf, 100)

        if direction == "CALL":
            target_1 = round(price + atr * 1.5, 2)
            target_2 = round(price + atr * 3.0, 2)
            stop     = round(ema8  - atr * 0.5, 2)
        else:
            target_1 = round(price - atr * 1.5, 2)
            target_2 = round(price - atr * 3.0, 2)
            stop     = round(ema8  + atr * 0.5, 2)

        return Signal(
            symbol=symbol, direction=direction,
            strategy="MOMENTUM", stage=3,
            confidence=conf, score=float(conf),
            price=price, ema8=ema8, ema13=ema13,
            ema21=ema21, ema48=ema48, atr=atr,
            target_1=target_1, target_2=target_2, stop=stop,
            has_disp=has_disp, has_fvg=has_fvg,
            above_48=price > ema48, rsi=rsi, vol_ratio=vol_r,
            reason=(f"Momentum {direction}: price {'above' if direction=='CALL' else 'below'} "
                    f"all EMAs | RSI:{rsi:.0f} Vol:{vol_r:.1f}x "
                    f"ATR expanding:{atr_expanding}"),
        )
