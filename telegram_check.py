import json, re
from pathlib import Path
import requests

cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
tg = cfg["telegram"]
token = tg["bot_token"].strip()
base = f"https://api.telegram.org/bot{token}"

print("1) Checking the token...")
data = requests.get(base + "/getMe", timeout=10).json()
if not data.get("ok"):
    raise SystemExit("   Token problem: " + str(data.get("description")))
print("   Token OK. Bot username: @" + data["result"]["username"])

print("2) Sending a test message to each chat id...")
for chat in tg["chat_ids"]:
    chat = str(chat).strip()
    if not re.fullmatch(r"-?\d{5,15}", chat):
        print("   INVALID chat id: it must be only digits (with an optional minus sign). Fix chat_ids in config.json.")
        continue
    data = requests.post(base + "/sendMessage",
                         data={"chat_id": chat, "text": "Test message from the drowsiness project"},
                         timeout=10).json()
    print("   chat", chat, "->", "sent" if data.get("ok") else data.get("description"))