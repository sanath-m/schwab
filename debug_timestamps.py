"""
Quick debug — show exactly what timestamps Schwab returns for SPY bars.
Run this to diagnose the timezone issue.

Usage: python3.11 debug_timestamps.py
"""
import json, requests, base64
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd

TOKEN_FILE = Path.home() / "Trading" / "schwab_tokens.json"
APP_KEY    = __import__("os").getenv("SCHWAB_APP_KEY", "")
APP_SECRET = __import__("os").getenv("SCHWAB_APP_SECRET", "")

def get_headers():
    tokens = json.loads(TOKEN_FILE.read_text())
    access = tokens.get("access_token")
    expiry = tokens.get("token_expiry")
    if expiry and datetime.now() >= datetime.fromisoformat(expiry) - timedelta(minutes=2):
        b64  = base64.b64encode(f"{APP_KEY}:{APP_SECRET}".encode()).decode()
        resp = requests.post(
            "https://api.schwabapi.com/v1/oauth/token",
            headers={"Authorization": f"Basic {b64}",
                     "Content-Type": "application/x-www-form-urlencoded"},
            data={"grant_type": "refresh_token",
                  "refresh_token": tokens["refresh_token"]}
        )
        if resp.status_code == 200:
            access = resp.json()["access_token"]
    return {"Authorization": f"Bearer {access}"}

headers = get_headers()
resp = requests.get(
    "https://api.schwabapi.com/marketdata/v1/pricehistory",
    params={"symbol":"SPY","periodType":"day","period":2,
            "frequencyType":"minute","frequency":10,
            "needExtendedHoursData":False},
    headers=headers, timeout=10
)
print(f"HTTP status: {resp.status_code}")
print(f"Response headers: {dict(resp.headers)}")
print(f"Raw response (first 500 chars): {resp.text[:500]}")

if resp.status_code != 200:
    print(f"\n❌ Bad status — run: python3.11 schwab_auth.py to re-auth")
    exit(1)

try:
    data = resp.json()
except Exception as e:
    print(f"❌ JSON parse error: {e}")
    print(f"Full response: {resp.text}")
    exit(1)

candles = data.get("candles", [])
print(f"Total candles: {len(candles)}")
print(f"\nFirst 3 candles (raw datetime ms):")
for c in candles[:3]:
    ms = c["datetime"]
    print(f"  raw ms: {ms}  → UTC: {pd.to_datetime(ms, unit='ms')}  "
          f"→ ET: {pd.to_datetime(ms, unit='ms', utc=True).tz_convert('America/New_York')}")

print(f"\nLast 5 candles:")
for c in candles[-5:]:
    ms = c["datetime"]
    et = pd.to_datetime(ms, unit='ms', utc=True).tz_convert('America/New_York')
    print(f"  raw ms: {ms}  → ET: {et}  date: {et.strftime('%Y-%m-%d')}")

print(f"\nToday's date (system): {datetime.now().strftime('%Y-%m-%d')}")
print(f"\nConclusion:")
last_ms = candles[-1]["datetime"]
et_date = pd.to_datetime(last_ms, unit='ms', utc=True)\
           .tz_convert('America/New_York').strftime('%Y-%m-%d')
sys_date = datetime.now().strftime('%Y-%m-%d')
print(f"  Last bar ET date : {et_date}")
print(f"  System date      : {sys_date}")
print(f"  Match?           : {et_date == sys_date}")
