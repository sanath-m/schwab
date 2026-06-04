"""
trade_logger.py — Shared Excel trade logger for schwab_scanner and vomy_backtest.

LIVE trades   → trades_live.xlsx      (appends daily, full history)
BACKTEST trades → trades_backtest.xlsx (appends daily, full history)

Columns:
  Symbol | Date | Entry Timestamp | Call/Put | Entry Price | Exit Price |
  Win/Loss | P&L Amount | P&L % | Exit Reason | Signal Type | Claude Conf | Mode
"""

import os
import sys
from datetime import datetime
from pathlib import Path
from openpyxl import Workbook, load_workbook
from openpyxl.styles import (Font, PatternFill, Alignment, Border, Side)
from openpyxl.utils import get_column_letter

# Default save location = current working directory (where you ran the script from)
# This is always /Users/leelasanath/Downloads/Trading/Schwab/ when you cd there first
_DEFAULT_DIR = Path.cwd()

# ── Column definitions ────────────────────────────────────────────
COLUMNS = [
    ("Symbol",           14),
    ("Date",             12),
    ("Entry Timestamp",  20),
    ("Call/Put",          9),
    ("Entry Price",      13),
    ("Exit Price",       13),
    ("Win/Loss",         10),
    ("P&L Amount ($)",   15),
    ("P&L %",            10),
    ("Exit Reason",      22),
    ("Signal Type",      22),
    ("Claude Conf",      13),
    ("Mode",             10),
]

# ── Colors ────────────────────────────────────────────────────────
HDR_BG    = "1F2D3D"   # dark navy header
HDR_FG    = "FFFFFF"   # white text
WIN_BG    = "D6F0D6"   # light green for wins
LOSS_BG   = "FAD7D7"   # light red for losses
ALT_BG    = "F5F7FA"   # alternating row tint
BORDER_C  = "CCCCCC"

def _thin_border():
    s = Side(style="thin", color=BORDER_C)
    return Border(left=s, right=s, top=s, bottom=s)

def _header_row(ws):
    """Write styled header row."""
    for col, (name, width) in enumerate(COLUMNS, 1):
        cell = ws.cell(row=1, column=col, value=name)
        cell.font      = Font(bold=True, color=HDR_FG, name="Arial", size=10)
        cell.fill      = PatternFill("solid", fgColor=HDR_BG)
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
        cell.border    = _thin_border()
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"

def _style_data_row(ws, row: int, win: bool):
    """Apply alternating + win/loss colour to a data row."""
    if win:
        bg = WIN_BG
    else:
        bg = LOSS_BG

    for col in range(1, len(COLUMNS) + 1):
        cell = ws.cell(row=row, column=col)
        cell.fill      = PatternFill("solid", fgColor=bg)
        cell.border    = _thin_border()
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.font      = Font(name="Arial", size=10)

    # Right-align numeric columns
    for col in [5, 6, 8, 9]:   # entry, exit, pnl$, pnl%
        ws.cell(row=row, column=col).alignment = Alignment(
            horizontal="right", vertical="center")

    # Format P&L amount as currency
    ws.cell(row=row, column=8).number_format = '$#,##0.00;($#,##0.00);"-"'
    # Format P&L % as percentage
    ws.cell(row=row, column=9).number_format = '0.00%;(0.00%);"-"'
    # Bold win/loss flag
    ws.cell(row=row, column=7).font = Font(
        name="Arial", size=10, bold=True,
        color="217346" if win else "C00000")

def _add_summary(ws):
    """No summary in spreadsheet — keep it clean for daily review."""
    pass


def log_trade(
    symbol: str,
    entry_ts: datetime,
    direction: str,
    entry_price: float,
    exit_price: float,
    exit_reason: str,
    signal_type: str  = "",
    claude_conf: float = None,
    mode: str         = "LIVE",
    xlsx_dir: str     = None,
):
    """
    Append one completed trade to the correct Excel file.
    Creates the file with headers if it doesn't exist.

    Files are saved to xlsx_dir (defaults to same folder as the running script):
      trades_live.xlsx      ← LIVE and SHADOW mode trades
      trades_backtest.xlsx  ← BACKTEST mode trades
    """
    if xlsx_dir is None:
        xlsx_dir = str(_DEFAULT_DIR)

    fname = "trades_backtest.xlsx" if mode.upper() == "BACKTEST" else "trades_live.xlsx"
    fpath = Path(xlsx_dir) / fname

    # Always print so you know exactly where the file is going
    print(f"[trade_logger] Saving to: {fpath.resolve()}")

    # ── Open or create workbook ───────────────────────────────────
    if fpath.exists():
        wb = load_workbook(fpath)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "Trades"
        _header_row(ws)

    # ── Calculate P&L ─────────────────────────────────────────────
    if entry_price and entry_price > 0 and exit_price is not None:
        pnl_amt = round((exit_price - entry_price) * 100, 2)
        pnl_pct = round((exit_price - entry_price) / entry_price, 6) if entry_price else 0
    else:
        pnl_amt = 0.0
        pnl_pct = 0.0

    win_loss = "WIN" if pnl_amt > 0 else ("LOSS" if pnl_amt < 0 else "EVEN")

    # ── Find last real data row ───────────────────────────────────
    last_data = 1
    for r in range(ws.max_row, 1, -1):
        val = ws.cell(row=r, column=1).value
        if val and str(val).strip():
            last_data = r
            break

    # ── Append new trade row ──────────────────────────────────────
    new_row = last_data + 1
    row_data = [
        symbol.upper(),
        entry_ts.strftime("%Y-%m-%d"),
        entry_ts.strftime("%Y-%m-%d %H:%M:%S"),
        direction.upper(),
        entry_price,
        exit_price if exit_price is not None else 0,
        win_loss,
        pnl_amt,
        pnl_pct,
        exit_reason,
        signal_type,
        f"{claude_conf:.0f}%" if claude_conf is not None else "N/A",
        mode.upper(),
    ]

    for col, val in enumerate(row_data, 1):
        ws.cell(row=new_row, column=col, value=val)

    _style_data_row(ws, new_row, win=(pnl_amt > 0))

    # ── Rebuild summary ───────────────────────────────────────────
    _add_summary(ws)

    # ── Auto-filter on header row ─────────────────────────────────
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}1"

    try:
        wb.save(fpath)
        print(f"[trade_logger] ✅ Written: {fpath.resolve()}")
    except Exception as e:
        print(f"[trade_logger] ❌ FAILED to save {fpath.resolve()}: {e}")
        raise
    return str(fpath.resolve())


# ── Convenience wrapper used by schwab_scanner.TradingJournal ────
def log_trade_from_journal(trade: dict, mode: str = "LIVE", xlsx_dir: str = "."):
    """
    Accepts the dict stored in TradingJournal.trades and logs it.
    """
    try:
        entry_ts = datetime.fromisoformat(trade.get("timestamp", datetime.now().isoformat()))
    except Exception:
        entry_ts = datetime.now()

    entry_price = float(trade.get("entry_price") or 0)
    exit_price  = float(trade.get("exit_price")  or 0)

    return log_trade(
        symbol      = trade.get("symbol", ""),
        entry_ts    = entry_ts,
        direction   = trade.get("direction", ""),
        entry_price = entry_price,
        exit_price  = exit_price,
        exit_reason = trade.get("exit_reason", ""),
        signal_type = trade.get("signal_type", ""),
        claude_conf = trade.get("claude_conf"),
        mode        = mode,
        xlsx_dir    = xlsx_dir,
    )


# ── Convenience wrapper used by vomy_backtest ─────────────────────
def log_trade_from_backtest(symbol: str, signal: dict, exit_info: dict,
                             xlsx_dir: str = "."):
    """
    Accepts signal + exit dicts from VomyBacktester and logs them.
    """
    try:
        entry_ts = datetime.fromisoformat(str(signal.get("time", datetime.now())))
    except Exception:
        entry_ts = datetime.now()

    entry_price = float(signal.get("price", 0))
    exit_price  = float(exit_info.get("exit_price", 0))

    return log_trade(
        symbol      = symbol,
        entry_ts    = entry_ts,
        direction   = signal.get("direction", ""),
        entry_price = entry_price,
        exit_price  = exit_price,
        exit_reason = exit_info.get("reason", ""),
        signal_type = signal.get("signal_type", ""),
        claude_conf = signal.get("conf"),
        mode        = "BACKTEST",
        xlsx_dir    = xlsx_dir,
    )
