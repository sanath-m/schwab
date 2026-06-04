"""
Schwab Authentication — Fast Flow
Codes expire in ~30 seconds so we optimize for speed.

Usage:
  python3.11 schwab_auth.py
"""

import os
import base64
import json
import requests
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote
from datetime import datetime, timedelta

APP_KEY    = os.getenv("SCHWAB_APP_KEY",    "")
APP_SECRET = os.getenv("SCHWAB_APP_SECRET", "")
TOKEN_FILE = Path.home() / "Trading" / "schwab_tokens.json"

def exchange_code(code: str) -> bool:
    """Exchange auth code for tokens. Returns True on success."""
    credentials = f"{APP_KEY}:{APP_SECRET}"
    b64 = base64.b64encode(credentials.encode()).decode()

    headers = {
        "Authorization": f"Basic {b64}",
        "Content-Type":  "application/x-www-form-urlencoded",
    }
    payload = {
        "grant_type":   "authorization_code",
        "code":         code,
        "redirect_uri": "https://127.0.0.1",
    }

    resp = requests.post(
        "https://api.schwabapi.com/v1/oauth/token",
        headers=headers,
        data=payload,
        timeout=15,
    )

    if resp.status_code != 200:
        print(f"\n❌ Failed: {resp.status_code} — {resp.text}")
        return False

    tokens = resp.json()
    expiry = (datetime.now() + timedelta(
        seconds=tokens.get("expires_in", 1800))).isoformat()

    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_text(json.dumps({
        "access_token":  tokens["access_token"],
        "refresh_token": tokens["refresh_token"],
        "token_expiry":  expiry,
    }, indent=2))

    print(f"\n✅ Authenticated successfully!")
    print(f"   Tokens saved to: {TOKEN_FILE}")
    print(f"\n   Now run:")
    print(f"   python3.11 schwab_trader.py --mode backtest --symbol SPY")
    return True


def main():
    if not APP_KEY or not APP_SECRET:
        print("❌ Missing credentials.")
        print("   export SCHWAB_APP_KEY='your-key'")
        print("   export SCHWAB_APP_SECRET='your-secret'")
        return

    # Build auth URL
    auth_url = (
        "https://api.schwabapi.com/v1/oauth/authorize"
        f"?client_id={APP_KEY}"
        f"&redirect_uri=https://127.0.0.1"
    )

    print("\n" + "=" * 60)
    print("  Schwab Authentication — Fast Flow")
    print("=" * 60)
    print("\nSTEP 1: Copy this URL and open it in your browser:")
    print(f"\n  {auth_url}\n")
    print("STEP 2: Log in with your BROKERAGE credentials")
    print("STEP 3: Select account → click Allow/Accept")
    print("STEP 4: Browser shows a blank page — IMMEDIATELY copy")
    print("        the full URL from the address bar")
    print("STEP 5: Come back here and paste it — be fast!\n")
    print("─" * 60)

    # Keep trying until success — handles expired codes gracefully
    while True:
        raw_url = input("\nPaste redirect URL (or 'q' to quit): ").strip()

        if raw_url.lower() == "q":
            break

        # Fix common paste issues
        if raw_url.startswith("ttps://"):
            raw_url = "h" + raw_url
        if not raw_url.startswith("http"):
            raw_url = "https://" + raw_url

        # Parse code
        try:
            parsed = urlparse(raw_url)
            params = parse_qs(parsed.query)

            if "code" not in params:
                print(f"❌ No code found. Keys in URL: {list(params.keys())}")
                print("   Make sure you copied the full URL including ?code=...")
                continue

            code = unquote(params["code"][0])
            print(f"\n   Code: {code[:25]}...{code[-5:]}")
            print("   Exchanging for tokens (be quick!)...")

            if exchange_code(code):
                break
            else:
                print("\n   Code expired or invalid.")
                print("   → Go back to your browser, log in again,")
                print("     and paste the new URL here immediately.")

        except Exception as e:
            print(f"❌ Parse error: {e}")
            print("   Try copying the URL again.")


if __name__ == "__main__":
    main()
