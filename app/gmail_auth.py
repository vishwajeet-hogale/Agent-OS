"""One-time Gmail sign-in (OAuth loopback flow with PKCE), one scope per token.

`gmail.readonly` for the read-only Gmail MCP server (GMAIL_TOKEN_PATH), or `gmail.send` for
the coldmail server (COLDMAIL_GMAIL_TOKEN_PATH). Each token is asked for exactly one Gmail
scope and refused if Google grants anything else. Written chmod 600, in the "authorized user"
shape the cold mail app uses.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets as pysecrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

READONLY = "https://www.googleapis.com/auth/gmail.readonly"
SEND = "https://www.googleapis.com/auth/gmail.send"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"


class AuthError(Exception):
    pass


def _pkce() -> tuple[str, str]:
    verifier = pysecrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=")
    return verifier, challenge.decode()


def authorize(
    client_id: str,
    client_secret: str,
    token_path: Path,
    timeout_s: int = 300,
    scope: str = READONLY,
) -> Path:
    if scope not in (READONLY, SEND):
        raise AuthError(f"unsupported scope {scope}")
    verifier, challenge = _pkce()
    state = pysecrets.token_urlsafe(16)
    result: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            q = parse_qs(urlparse(self.path).query)
            if q.get("state", [""])[0] != state:
                self.send_response(400)
                self.end_headers()
                return
            result.update({k: v[0] for k, v in q.items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<p>agent-os: Gmail access granted. You can close this tab.</p>")

        def log_message(self, *args):  # keep the terminal clean
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    redirect = f"http://127.0.0.1:{server.server_port}"
    url = (
        AUTH_URL
        + "?"
        + urlencode(
            {
                "client_id": client_id,
                "redirect_uri": redirect,
                "response_type": "code",
                "scope": scope,
                "access_type": "offline",
                "prompt": "consent",
                "state": state,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
    )
    thread = threading.Thread(target=server.handle_request, daemon=True)
    server.timeout = timeout_s
    thread.start()
    print(f"Opening your browser to sign in. If it does not open, visit:\n{url}\n")
    webbrowser.open(url)
    thread.join(timeout_s + 5)
    server.server_close()
    if "error" in result:
        raise AuthError(f"Google returned: {result['error']}")
    if "code" not in result:
        raise AuthError("no authorization code received (timed out?)")
    r = httpx.post(
        TOKEN_URL,
        data={
            "code": result["code"],
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect,
            "grant_type": "authorization_code",
            "code_verifier": verifier,
        },
        timeout=30,
    )
    if r.status_code != 200:
        raise AuthError(f"token exchange failed: HTTP {r.status_code}")
    data = r.json()
    scopes = data.get("scope", "").split()
    if set(s for s in scopes if "gmail" in s or "mail.google" in s) != {scope}:
        raise AuthError(f"unexpected scopes granted: {scopes}")
    if "refresh_token" not in data:
        raise AuthError(
            "no refresh token returned; remove agent-os access in your Google account and retry"
        )
    token_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(token_path.parent, 0o700)
    payload = {
        "token_uri": TOKEN_URL,
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": data["refresh_token"],
        "scopes": [scope],
    }
    fd = os.open(token_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(payload, fh)
    return token_path


def client_from_token(token_path: Path) -> tuple[str, str] | None:
    """The OAuth client an existing token was issued to (so a renewal reuses it)."""
    try:
        tok = json.loads(token_path.read_text())
        return tok["client_id"], tok["client_secret"]
    except (OSError, ValueError, KeyError):
        return None
