import csv, re
from collections import defaultdict

cond = "unlabelled"
stats = defaultdict(lambda: {"alarms": 0, "warnings": 0, "delays": []})

for r in csv.DictReader(open("logs/events.csv")):
    e = r["event"]
    if e == "CONDITION":
        cond = r["detail"]
    elif e == "DROWSY_ALARM":
        stats[cond]["alarms"] += 1
        m = re.search(r"delay_after_eyes_closed=([\d.]+)s", r["detail"])
        if m:
            stats[cond]["delays"].append(float(m.group(1)))
    elif e == "EYES_NOT_VISIBLE_WARNING":
        stats[cond]["warnings"] += 1

print(f"{'condition':<16}{'alarms':>7}{'warnings':>10}{'mean delay (s)':>16}")
for c, s in stats.items():
    d = f"{sum(s['delays']) / len(s['delays']):.2f}" if s["delays"] else "-"
    print(f"{c:<16}{s['alarms']:>7}{s['warnings']:>10}{d:>16}")