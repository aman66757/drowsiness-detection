import getpass, json, re
from pathlib import Path
import requests

p = Path("config.json")
cfg = json.loads(p.read_text(encoding="utf-8"))

raw = getpass.getpass("Paste the token (it will not show on screen), then press Enter: ")
tok = raw.strip().strip('"').strip("'").strip("<>")
if tok.lower().startswith("bot"):
    tok = tok[3:]
m = re.search(r"\d{6,12}:[A-Za-z0-9_-]{30,}", tok)
if not m:
    raise SystemExit("That does not look like a bot token (numbers, a colon, then about 35 letters and numbers). Copy it again from BotFather.")
tok = m.group(0)

r = requests.get(f"https://api.telegram.org/bot{tok}/getMe", timeout=10).json()
if not r.get("ok"):
    raise SystemExit("Telegram says: " + str(r.get("description")))

cfg["telegram"]["bot_token"] = tok
p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
print("Token OK. Bot username: @" + r["result"]["username"], "| saved to config.json")