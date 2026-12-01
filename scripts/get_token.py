"""One-time helper: get a Strava refresh token with activity:read_all scope.

1. Create an app at https://www.strava.com/settings/api
   (Authorization Callback Domain: localhost)
2. Put STRAVA_CLIENT_ID and STRAVA_CLIENT_SECRET in .env
3. Run:  python scripts/get_token.py
"""

import os
import sys
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import requests
from dotenv import load_dotenv, set_key

ENV_FILE = Path(".env")


def main() -> None:
    load_dotenv(ENV_FILE)
    client_id = os.getenv("STRAVA_CLIENT_ID")
    client_secret = os.getenv("STRAVA_CLIENT_SECRET")
    if not client_id or not client_secret:
        sys.exit("Set STRAVA_CLIENT_ID and STRAVA_CLIENT_SECRET in .env first (copy .env.example).")

    url = "https://www.strava.com/oauth/authorize?" + urlencode({
        "client_id": client_id,
        "redirect_uri": "http://localhost/exchange_token",
        "response_type": "code",
        "approval_prompt": "force",
        "scope": "read,activity:read_all",
    })
    print("Opening Strava in your browser. Click 'Authorize'.")
    print("The next page will fail to load - that's expected. Copy its full URL.\n")
    print(url, "\n")
    webbrowser.open(url)

    redirected = input("Paste the URL you were redirected to: ").strip()
    code = parse_qs(urlparse(redirected).query).get("code", [None])[0]
    if not code:
        sys.exit("No ?code= found in that URL.")

    resp = requests.post("https://www.strava.com/oauth/token", data={
        "client_id": client_id,
        "client_secret": client_secret,
        "code": code,
        "grant_type": "authorization_code",
    }, timeout=15)
    resp.raise_for_status()
    tokens = resp.json()
    ENV_FILE.touch()
    set_key(str(ENV_FILE), "STRAVA_REFRESH_TOKEN", tokens["refresh_token"])
    name = tokens.get("athlete", {}).get("firstname", "athlete")
    print(f"\nDone, {name}! Refresh token saved to .env. Now run: python -m stravadash.sync")


if __name__ == "__main__":
    main()
