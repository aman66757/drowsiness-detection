import time
from notifier import Notifier

n = Notifier(log=lambda event, detail="": print(event, detail))
n.send_alert("eyes_closed")
time.sleep(8)          # wait for the background thread to finish
print("Status:", n.status)