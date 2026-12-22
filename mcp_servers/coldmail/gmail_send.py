"""Send mail through the Gmail API (gmail.send scope only), building the same MIME message as the
cold mail app: multipart/alternative (quoted-printable plain text with format=flowed + HTML), plus an
optional attachment. Unlike the app, errors raise and the Gmail message and thread ids are returned.
"""

from __future__ import annotations

import base64
import html
import json
import os
import re
import time
from email import policy
from email.message import EmailMessage
from pathlib import Path

import httpx

SEND_URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"


class GmailSendError(Exception):
    pass


def _normalize_newlines(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.replace("\n", "\r\n")


def _plain_to_html(body: str) -> str:
    lf = body.replace("\r\n", "\n").replace("\r", "\n")
    paras = [p for p in lf.split("\n\n") if p.strip()]
    inner = "\n".join(
        f'<p style="margin:0 0 12px 0; line-height:1.4">{html.escape(p).replace(chr(10), "<br>")}</p>'
        for p in paras
    )
    return (
        '<!doctype html>\n<html>\n  <body style="font-family: -apple-system, Segoe UI, Roboto, '
        f'Arial, sans-serif; font-size: 14px; color:#111;">\n    {inner}\n  </body>\n</html>'
    )


def safe_attachment_name(name: str | None, attachment_path: str | None) -> str | None:
    """A display name for the attachment, or None (keep the file's own name)."""
    if not name or not attachment_path:
        return None
    name = Path(name).name
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", name):
        return None
    if Path(name).suffix.lower() != Path(attachment_path).suffix.lower():
        return None
    return name


def build_message(
    to: str,
    subject: str,
    body: str,
    attachment_path: str | None,
    attachment_name: str | None = None,
) -> EmailMessage:
    msg = EmailMessage(policy=policy.SMTP)
    msg["To"] = to
    msg["Subject"] = str(subject)
    msg.set_content(
        _normalize_newlines(body),
        subtype="plain",
        charset="utf-8",
        cte="quoted-printable",
        params={"format": "flowed"},
    )
    msg.add_alternative(_plain_to_html(body), subtype="html", charset="utf-8")
    if attachment_path:
        p = Path(attachment_path)
        if not p.is_file():
            raise GmailSendError(f"attachment not found: {p}")
        msg.add_attachment(
            p.read_bytes(),
            maintype="application",
            subtype="octet-stream",
            filename=safe_attachment_name(attachment_name, str(p)) or p.name,
        )
    return msg


def _access_token(token_path: Path) -> str:
    if not token_path.is_file():
        raise GmailSendError(f"Gmail token not found at {token_path}")
    tok = json.loads(token_path.read_text())
    if "gmail.send" not in " ".join(tok.get("scopes") or []):
        raise GmailSendError("token does not have the gmail.send scope")
    r = httpx.post(
        tok["token_uri"],
        data={
            "client_id": tok["client_id"],
            "client_secret": tok["client_secret"],
            "refresh_token": tok["refresh_token"],
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    if r.status_code != 200:
        raise GmailSendError(f"token refresh failed: HTTP {r.status_code}")
    return r.json()["access_token"]


def send(
    to: str,
    subject: str,
    body: str,
    attachment_path: str | None = None,
    thread_id: str | None = None,
    token_path: str | None = None,
    attachment_name: str | None = None,
) -> dict:
    path = Path(
        token_path
        or os.environ.get("COLDMAIL_GMAIL_TOKEN_PATH", "./secrets/coldmail_gmail_token.json")
    )
    raw = base64.urlsafe_b64encode(
        build_message(to, subject, body, attachment_path, attachment_name).as_bytes()
    )
    payload: dict = {"raw": raw.decode()}
    if thread_id:
        payload["threadId"] = thread_id
    headers = {"Authorization": f"Bearer {_access_token(path)}"}
    for attempt in range(3):
        r = httpx.post(SEND_URL, json=payload, headers=headers, timeout=60)
        if r.status_code == 200:
            data = r.json()
            return {"message_id": data["id"], "thread_id": data["threadId"]}
        # retry only rate limits: after a 5xx the message may already have been sent
        if r.status_code == 429 and attempt < 2:
            time.sleep(2**attempt)
            continue
        raise GmailSendError(f"Gmail send failed: HTTP {r.status_code}")
    raise GmailSendError("Gmail send failed")
