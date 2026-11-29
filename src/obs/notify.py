"""Phone notifications through free channels; never raises, never sends data.

Configure any subset with environment variables (or Kaggle/Colab/GitHub secrets):

  Telegram (recommended: free, instant)   TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
  ntfy app (free push)                    NTFY_TOPIC  [NTFY_SERVER=https://ntfy.sh]
  Discord / Slack webhook                 DISCORD_WEBHOOK_URL | SLACK_WEBHOOK_URL
  Email (e.g. Gmail app password)         SMTP_USER, SMTP_PASS, NOTIFY_EMAIL_TO [SMTP_HOST, SMTP_PORT]
  Real SMS (Twilio trial credit)          TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM, TWILIO_TO

Levels:  info    progress (stage finished, run relaunched)
         action  YOU are needed (repeated failures, quota exhausted, gate failed)
         done    the run finished
SMS and email go out only for `action` and `done`, so a text means "look now".
NOTIFY_MIN_LEVEL=action silences info pushes. The same message is not repeated within an hour.

Messages carry counts and stage names only -- never case text, scores or credentials.

  python -m src.obs.notify "C2 finished on ieee" --level info
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import smtplib
import time
import urllib.parse
import urllib.request
from email.message import EmailMessage
from pathlib import Path

LEVELS = {"info": 0, "action": 1, "done": 2}
PREFIX = {"info": "ℹ️", "action": "🚨 ACTION NEEDED", "done": "✅ DONE"}
_DEDUP = Path(os.environ.get("TOPIC1_NOTIFY_STATE", Path.home() / ".topic1_notify.json"))


def _post(url: str, data: bytes, headers: dict) -> None:
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    urllib.request.urlopen(req, timeout=10).read()


def _seen_recently(key: str, window_s: int = 3600) -> bool:
    try:
        seen = json.loads(_DEDUP.read_text()) if _DEDUP.exists() else {}
    except Exception:
        seen = {}
    now = time.time()
    seen = {k: t for k, t in seen.items() if now - t < window_s}
    hit = key in seen
    seen[key] = seen.get(key, now) if hit else now
    try:
        _DEDUP.write_text(json.dumps(seen))
    except Exception:
        pass
    return hit


def _explain(ch: str, exc: Exception) -> str:
    """Human-readable failure reason, never including the token."""
    import urllib.error
    if isinstance(exc, urllib.error.HTTPError):
        try:
            desc = json.loads(exc.read().decode()).get("description", "")
        except Exception:
            desc = ""
        hint = ""
        if ch == "telegram":
            hint = {401: "bot token wrong or revoked: update TELEGRAM_BOT_TOKEN with the current token",
                    400: "chat not found: TELEGRAM_CHAT_ID wrong, or press Start in your bot first",
                    403: "bot cannot message you: open your bot and press Start (or unblock it)",
                    404: "bot token malformed: copy it again from @BotFather"}.get(exc.code, "")
        return f"HTTP {exc.code} {desc} {('-> ' + hint) if hint else ''}".strip()
    if ch == "email":
        import smtplib as _s
        if isinstance(exc, _s.SMTPAuthenticationError):
            return ("SMTPAuthenticationError -> use a Gmail APP password (16 chars, 2-Step "
                    "Verification on), and SMTP_USER = the same Gmail address")
        return f"{type(exc).__name__}: {str(exc)[:120]}"
    return type(exc).__name__


def _send_email(msg: EmailMessage) -> None:
    """STARTTLS on 587, falling back to implicit TLS on 465 (some networks drop 587).
    On failure the error names the last step reached (never the credentials)."""
    e = os.environ.get
    host = e("SMTP_HOST") or "smtp.gmail.com"
    user, pw = (e("SMTP_USER") or "").strip(), (e("SMTP_PASS") or "").replace(" ", "").strip()
    errors = []
    for port in (int(e("SMTP_PORT") or 587), 465):
        step = "connect"
        try:
            s = (smtplib.SMTP_SSL(host, port, timeout=20) if port == 465
                 else smtplib.SMTP(host, port, timeout=20))
            with s:
                step = "ehlo"; s.ehlo()
                if port != 465:
                    step = "starttls"; s.starttls(); s.ehlo()
                step = f"login(user has @: {'@' in user}, pass len {len(pw)})"; s.login(user, pw)
                step = "send"; s.send_message(msg)
            return
        except smtplib.SMTPAuthenticationError:
            raise
        except Exception as exc:
            errors.append(f"port {port} at {step}: {type(exc).__name__} {str(exc)[:60]}")
    raise smtplib.SMTPException("; ".join(errors))


def channels() -> list:
    e = os.environ.get
    out = []
    if e("TELEGRAM_BOT_TOKEN") and e("TELEGRAM_CHAT_ID"):
        out.append("telegram")
    if e("NTFY_TOPIC"):
        out.append("ntfy")
    if e("DISCORD_WEBHOOK_URL"):
        out.append("discord")
    if e("SLACK_WEBHOOK_URL"):
        out.append("slack")
    if e("SMTP_USER") and e("SMTP_PASS") and e("NOTIFY_EMAIL_TO"):
        out.append("email")
    if all(e(k) for k in ("TWILIO_SID", "TWILIO_TOKEN", "TWILIO_FROM", "TWILIO_TO")):
        out.append("sms")
    return out


def notify(message: str, level: str = "info", where: str = "") -> list:
    """Send to every configured channel; returns the channels that succeeded."""
    e = os.environ.get
    if LEVELS.get(level, 0) < LEVELS.get(e("NOTIFY_MIN_LEVEL", "info"), 0):
        return []
    where = where or e("TOPIC1_WORKER", "") or os.uname().nodename
    text = f"{PREFIX[level]} topic1 [{where}] {message}"[:900]
    if _seen_recently(hashlib.md5(f"{level}|{message}".encode()).hexdigest()):
        return []
    ok = []
    for ch in channels():
        if ch in ("sms", "email") and level == "info":
            continue
        try:
            if ch == "telegram":
                _post(f"https://api.telegram.org/bot{e('TELEGRAM_BOT_TOKEN')}/sendMessage",
                      urllib.parse.urlencode({"chat_id": e("TELEGRAM_CHAT_ID"), "text": text}).encode(),
                      {"Content-Type": "application/x-www-form-urlencoded"})
            elif ch == "ntfy":
                _post(f"{e('NTFY_SERVER', 'https://ntfy.sh')}/{e('NTFY_TOPIC')}", text.encode(),
                      {"Priority": "high" if level != "info" else "default"})
            elif ch == "discord":
                _post(e("DISCORD_WEBHOOK_URL"), json.dumps({"content": text}).encode(),
                      {"Content-Type": "application/json"})
            elif ch == "slack":
                _post(e("SLACK_WEBHOOK_URL"), json.dumps({"text": text}).encode(),
                      {"Content-Type": "application/json"})
            elif ch == "email":
                msg = EmailMessage()
                msg["Subject"] = text[:120]
                msg["From"] = (e("SMTP_USER") or "").strip()
                msg["To"] = (e("NOTIFY_EMAIL_TO") or "").strip()
                msg.set_content(text)
                _send_email(msg)
            elif ch == "sms":
                import base64
                auth = base64.b64encode(f"{e('TWILIO_SID')}:{e('TWILIO_TOKEN')}".encode()).decode()
                _post(f"https://api.twilio.com/2010-04-01/Accounts/{e('TWILIO_SID')}/Messages.json",
                      urllib.parse.urlencode({"From": e("TWILIO_FROM"), "To": e("TWILIO_TO"),
                                              "Body": text[:300]}).encode(),
                      {"Authorization": f"Basic {auth}",
                       "Content-Type": "application/x-www-form-urlencoded"})
            ok.append(ch)
        except Exception as exc:                      # a notifier must never break a run
            print(f"[notify] {ch} failed: {_explain(ch, exc)}")
    configured = channels()
    print(f"[notify:{level}] {message}  -> "
          f"{ok or ('none delivered' if configured else 'no channel configured')}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("message")
    ap.add_argument("--level", default="info", choices=list(LEVELS))
    ap.add_argument("--where", default="")
    a = ap.parse_args()
    notify(a.message, a.level, a.where)


if __name__ == "__main__":
    main()
