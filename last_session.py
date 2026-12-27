import csv, re
from pathlib import Path
import cv2
import numpy as np

rows = list(csv.DictReader(open("logs/events.csv")))
start = max(i for i, r in enumerate(rows) if r["event"] == "SESSION_START")
SHOW = ("DROWSY_ALARM", "EYES_NOT_VISIBLE_WARNING", "MESSAGE_SENT",
        "MESSAGE_FAILED", "MESSAGE_ERROR", "CALIBRATED", "CONDITION")

snaps = []
for r in rows[start:]:
    if r["event"] in SHOW:
        print(r["timestamp"][11:], r["event"], re.sub(r" ?snapshot=\S+", "", r["detail"]))
    m = re.search(r"snapshot=(\S+)", r["detail"])
    if r["event"] == "DROWSY_ALARM" and m:
        snaps.append((r["timestamp"][11:], m.group(1)))

tiles = []
for t, p in snaps:
    img = cv2.imread(p)
    if img is None:
        continue
    img = cv2.resize(img, (320, 240))
    cv2.putText(img, t, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    tiles.append(img)
if tiles:
    while len(tiles) % 3:
        tiles.append(np.zeros((240, 320, 3), np.uint8))
    cv2.imwrite("alarm_sheet.png", np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
    print("Saved alarm_sheet.png: one picture per alarm, taken the moment the alarm started")