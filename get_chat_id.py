import json
from pathlib import Path
import requests

tok = json.loads(Path("config.json").read_text(encoding="utf-8"))["telegram"]["bot_token"]
data = requests.get(f"https://api.telegram.org/bot{tok}/getUpdates", timeout=10).json()

seen = {}
for u in data.get("result", []):
    m = u.get("message") or u.get("my_chat_member") or {}
    chat = m.get("chat")
    if chat and chat["id"] not in seen:
        seen[chat["id"]] = chat
        frm = m.get("from", {})
        name = chat.get("first_name") or chat.get("title") or "-"
        print(f"chat id {chat['id']} | type {chat['type']} | name {name} | sender is a bot: {frm.get('is_bot')}")

if not seen:
    print("No messages found. Open your bot, press Start, send 'hi', then run this again.")