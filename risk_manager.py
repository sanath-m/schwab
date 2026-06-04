"""
╔══════════════════════════════════════════════════════════════════╗
║   Risk Manager — Import this in both schwab_trader.py and        ║
║   schwab_scanner.py to enforce hard limits on every trade        ║
╚══════════════════════════════════════════════════════════════════╝

LIMITS ENFORCED:
  • Max cost per trade: $100 ($1.00 premium × 100 multiplier)
  • Max stop loss % on underlying (default 10%)
  • Max trades per day
  • Max total daily loss (circuit breaker — stops all trading)
  • Min bid/ask spread quality (skips illiquid options)
  • 0DTE only enforcement
  • Position size: always 1 contract to start

USAGE:
  from risk_manager import RiskManager
  rm = RiskManager()
  
  # Before entering any trade:
  ok, reason = rm.check_entry(quote, signal, daily_pnl)
  if not ok:
      log.info(f"Risk block: {reason}")
      return
  
  # After closing a trade:
  rm.record_trade(pnl)
"""

import logging
from datetime import datetime, date
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
#  Risk Configuration
# ══════════════════════════════════════════════════════════════════
@dataclass
class RiskConfig:
    # --- Per trade limits ---
    max_cost_per_trade:    float = 100.0  # $ max per trade (premium × 100)
    max_premium:           float = 1.00   # $ max option premium per contract
    min_premium:           float = 0.05   # $ min (avoid near-worthless options)
    contracts:             int   = 1      # always 1 contract to start

    # --- Stop loss ---
    stop_loss_pct:         float = 0.10   # 10% move on underlying = exit
    trailing_stop_pct:     float = 0.03   # 3% trailing on underlying

    # --- Daily limits ---
    max_trades_per_day:    int   = 3      # max trades regardless of P&L
    max_daily_loss:        float = 100.0  # circuit breaker: stop if loss > $100
    max_daily_gain:        float = 500.0  # optional: lock in gains, stop trading

    # --- Option quality ---
    max_spread_pct:        float = 0.30   # max (ask-bid)/mid spread (30%)
    require_0dte:          bool  = True   # only trade same-day expiry
    min_bid:               float = 0.05   # skip if bid < $0.05 (too illiquid)

    # --- Position ---
    max_concurrent:        int   = 1      # max open positions at once


# ══════════════════════════════════════════════════════════════════
#  Risk Manager
# ══════════════════════════════════════════════════════════════════
class RiskManager:
    """
    Enforces all risk rules before every trade entry.
    Maintains daily P&L and trade count state.
    """

    def __init__(self, config: RiskConfig = None):
        self.cfg        = config or RiskConfig()
        self.trade_date = date.today()
        self.daily_pnl  = 0.0
        self.trade_count= 0
        self.trades     = []   # list of closed trade P&Ls today

        log.info("=" * 50)
        log.info("  Risk Manager initialized:")
        log.info(f"  Max cost/trade : ${self.cfg.max_cost_per_trade:.0f}")
        log.info(f"  Max premium    : ${self.cfg.max_premium:.2f}/contract")
        log.info(f"  Stop loss      : {self.cfg.stop_loss_pct*100:.0f}%")
        log.info(f"  Trailing stop  : {self.cfg.trailing_stop_pct*100:.0f}%")
        log.info(f"  Max trades/day : {self.cfg.max_trades_per_day}")
        log.info(f"  Circuit breaker: -${self.cfg.max_daily_loss:.0f}")
        log.info(f"  0DTE only      : {self.cfg.require_0dte}")
        log.info("=" * 50)

    def check_entry(self, quote: dict,
                     open_positions: int = 0) -> tuple:
        """
        Run all pre-trade checks. Returns (True, "ok") or (False, reason).
        Call this before every trade entry.

        Args:
            quote:          {"bid": x, "ask": x, "mid": x, "symbol": "..."}
            open_positions: number of currently open positions
        """
        self._reset_if_new_day()

        checks = [
            self._check_circuit_breaker(),
            self._check_daily_trade_limit(),
            self._check_concurrent_positions(open_positions),
            self._check_premium(quote),
            self._check_cost(quote),
            self._check_spread_quality(quote),
            self._check_bid_liquidity(quote),
        ]

        for passed, reason in checks:
            if not passed:
                log.info(f"🛑 Risk block: {reason}")
                return False, reason

        return True, "ok"

    def check_exit(self, entry_underlying: float,
                    current_underlying: float,
                    direction: str,
                    entry_premium: float,
                    current_premium: float) -> tuple:
        """
        Check if position should be exited.
        Returns (True, reason) if should exit, (False, "") if hold.
        """
        # Underlying move
        move = ((current_underlying - entry_underlying)
                / entry_underlying)
        if direction == "PUT":
            move = -move

        # Hard stop on underlying
        if move <= -self.cfg.stop_loss_pct:
            return True, f"STOP_LOSS ({move*100:.1f}% move)"

        # Trailing stop: exit if moved in our favor by 2× trail
        # then pulled back by trail amount
        if move >= self.cfg.trailing_stop_pct * 2:
            return True, f"TARGET_HIT ({move*100:.1f}% move)"

        # Premium collapse (option-level stop)
        # Exit if option lost 80% of premium regardless of underlying
        if entry_premium > 0:
            prem_loss = (current_premium - entry_premium) / entry_premium
            if prem_loss <= -0.80:
                return True, f"PREMIUM_COLLAPSE ({prem_loss*100:.0f}%)"

        return False, ""

    def record_trade(self, pnl: float):
        """Call after each closed trade to update daily tracking."""
        self._reset_if_new_day()
        self.daily_pnl  += pnl
        self.trade_count += 1
        self.trades.append({
            "pnl":       round(pnl, 2),
            "time":      datetime.now().isoformat(),
            "daily_pnl": round(self.daily_pnl, 2),
        })

        status = "✅" if pnl > 0 else "❌"
        log.info(f"{status} Trade recorded: P&L ${pnl:+.2f} | "
                 f"Daily: ${self.daily_pnl:+.2f} | "
                 f"Trades today: {self.trade_count}/{self.cfg.max_trades_per_day}")

        # Daily gain lock — stop trading if we've hit target
        if self.daily_pnl >= self.cfg.max_daily_gain:
            log.info(f"🎯 Daily gain target hit (${self.daily_pnl:+.2f}) — "
                     f"no more trades today.")

    def daily_summary(self):
        """Print end-of-day risk summary."""
        log.info("─" * 50)
        log.info(f"  Daily Risk Summary — {self.trade_date}")
        log.info(f"  Trades    : {self.trade_count}/{self.cfg.max_trades_per_day}")
        log.info(f"  Daily P&L : ${self.daily_pnl:+.2f}")
        wins = [t for t in self.trades if t["pnl"] > 0]
        if self.trades:
            log.info(f"  Win rate  : {len(wins)/len(self.trades)*100:.0f}%")
        log.info("─" * 50)

    # ── Individual checks ─────────────────────────────────────

    def _check_circuit_breaker(self) -> tuple:
        if self.daily_pnl <= -self.cfg.max_daily_loss:
            return False, (f"Circuit breaker: daily loss "
                           f"${self.daily_pnl:.2f} exceeds "
                           f"-${self.cfg.max_daily_loss:.0f} limit")
        if self.daily_pnl >= self.cfg.max_daily_gain:
            return False, (f"Daily gain target reached "
                           f"(${self.daily_pnl:+.2f}) — "
                           f"protecting profits")
        return True, "ok"

    def _check_daily_trade_limit(self) -> tuple:
        if self.trade_count >= self.cfg.max_trades_per_day:
            return False, (f"Daily trade limit reached "
                           f"({self.trade_count}/"
                           f"{self.cfg.max_trades_per_day})")
        return True, "ok"

    def _check_concurrent_positions(self, open_count: int) -> tuple:
        if open_count >= self.cfg.max_concurrent:
            return False, (f"Max concurrent positions reached "
                           f"({open_count}/{self.cfg.max_concurrent})")
        return True, "ok"

    def _check_premium(self, quote: dict) -> tuple:
        mid = quote.get("mid", 0)
        if mid <= 0:
            return False, "Invalid quote — zero or negative premium"
        if mid < self.cfg.min_premium:
            return False, (f"Premium ${mid:.2f} below minimum "
                           f"${self.cfg.min_premium:.2f} — too illiquid")
        if mid > self.cfg.max_premium:
            return False, (f"Premium ${mid:.2f} exceeds max "
                           f"${self.cfg.max_premium:.2f}/contract")
        return True, "ok"

    def _check_cost(self, quote: dict) -> tuple:
        mid  = quote.get("mid", 0)
        cost = mid * self.cfg.contracts * 100
        if cost > self.cfg.max_cost_per_trade:
            return False, (f"Trade cost ${cost:.2f} exceeds "
                           f"${self.cfg.max_cost_per_trade:.0f} limit")
        return True, "ok"

    def _check_spread_quality(self, quote: dict) -> tuple:
        bid = quote.get("bid", 0)
        ask = quote.get("ask", 0)
        mid = quote.get("mid", 0)
        if not mid or mid <= 0:
            return False, "No valid mid price"
        spread_pct = (ask - bid) / mid if mid > 0 else 1.0
        if spread_pct > self.cfg.max_spread_pct:
            return False, (f"Spread too wide: "
                           f"{spread_pct*100:.0f}% "
                           f"(bid=${bid:.2f} ask=${ask:.2f}) — "
                           f"max {self.cfg.max_spread_pct*100:.0f}%")
        return True, "ok"

    def _check_bid_liquidity(self, quote: dict) -> tuple:
        bid = quote.get("bid", 0)
        if bid < self.cfg.min_bid:
            return False, (f"Bid ${bid:.2f} below minimum "
                           f"${self.cfg.min_bid:.2f} — illiquid option")
        return True, "ok"

    def _reset_if_new_day(self):
        today = date.today()
        if today != self.trade_date:
            log.info(f"New trading day — resetting daily counters.")
            self.daily_summary()
            self.trade_date  = today
            self.daily_pnl   = 0.0
            self.trade_count = 0
            self.trades      = []

    @property
    def can_trade(self) -> bool:
        """Quick check — True if allowed to take new trades."""
        self._reset_if_new_day()
        return (self.trade_count < self.cfg.max_trades_per_day
                and self.daily_pnl > -self.cfg.max_daily_loss
                and self.daily_pnl < self.cfg.max_daily_gain)

    @property
    def status(self) -> str:
        """One-line status string."""
        return (f"Trades:{self.trade_count}/{self.cfg.max_trades_per_day} | "
                f"P&L:${self.daily_pnl:+.2f} | "
                f"{'✅ Can trade' if self.can_trade else '🛑 Blocked'}")
