import json, smtplib, threading, time
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
import requests


class Notifier:
    """Sends a drowsiness alert to emergency contacts (Telegram, optional email)."""

    def __init__(self, path="config.json", log=None):
        self.cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        self.log = log or (lambda event, detail="": print(event, detail))
        self.last_sent = 0.0
        self.status = ""
        self.lock = threading.Lock()

    def send_alert(self, reason, snapshot=None):
        """reason: 'eyes_closed' or 'eyes_not_visible'. Returns False if skipped (cooldown)."""
        with self.lock:
            now = time.time()
            if now - self.last_sent < self.cfg.get("cooldown_seconds", 300):
                return False
            self.last_sent = now
        self.status = "Sending alert..."
        threading.Thread(target=self._send_all, args=(reason, snapshot), daemon=True).start()
        return True

    def _text(self, reason):
        c = self.cfg
        why = ("eyes closed for more than 2 seconds" if reason == "eyes_closed"
               else "eyes not visible for several seconds (looking away or down)")
        return (f"DROWSINESS ALERT\n"
                f"Driver: {c['driver_name']}\n"
                f"Vehicle: {c.get('vehicle', '-')}\n"
                f"Time: {datetime.now():%d-%m-%Y %H:%M:%S}\n"
                f"Reason: {why}\n"
                f"Please call the driver now: {c['driver_phone']}")

    def _telegram(self, text, snapshot):
        tg = self.cfg.get("telegram")
        if not tg:
            return False
        base = f"https://api.telegram.org/bot{tg['bot_token']}"
        sent = False
        for chat in tg["chat_ids"]:
            try:
                r = requests.post(base + "/sendMessage",
                                  data={"chat_id": chat, "text": text}, timeout=10)
                sent = sent or r.ok
                if r.ok and snapshot and self.cfg.get("send_snapshot") and Path(snapshot).exists():
                    with open(snapshot, "rb") as f:
                        requests.post(base + "/sendPhoto", data={"chat_id": chat},
                                      files={"photo": f}, timeout=20)
            except requests.RequestException as e:
                self.log("MESSAGE_ERROR", f"telegram chat={chat} {type(e).__name__}")
        return sent

    def _email(self, text):
        em = self.cfg.get("email")
        if not em or not em.get("enabled"):
            return False
        try:
            msg = EmailMessage()
            msg["Subject"] = f"Drowsiness alert: {self.cfg['driver_name']}"
            msg["From"] = em["user"]
            msg["To"] = ", ".join(em["to"])
            msg.set_content(text)
            with smtplib.SMTP_SSL(em["smtp_host"], em["smtp_port"], timeout=15) as s:
                s.login(em["user"], em["app_password"])
                s.send_message(msg)
            return True
        except Exception as e:
            self.log("MESSAGE_ERROR", f"email {type(e).__name__}")
            return False

    def _send_all(self, reason, snapshot):
        text = self._text(reason)
        ok_tg = self._telegram(text, snapshot)
        ok_mail = self._email(text)
        if ok_tg or ok_mail:
            self.status = "Alert sent to contacts"
            self.log("MESSAGE_SENT", f"telegram={ok_tg} email={ok_mail} reason={reason}")
        else:
            self.last_sent = 0.0          # nothing got through, so allow a retry on the next alarm
            self.status = "Message FAILED"
            self.log("MESSAGE_FAILED", f"reason={reason}")