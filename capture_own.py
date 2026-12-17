import time
from pathlib import Path
import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
for label in ("Open", "Closed"):
    Path(f"data/own/{label}").mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(0)
mode, n, frame_no = None, {"Open": 0, "Closed": 0}, 0
tag = str(int(time.time()))   # keeps file names unique between runs

while True:
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        # approximate left and right eye boxes inside the face box
        boxes = [(int(x + 0.12 * w), int(y + 0.20 * h), int(0.34 * w), int(0.26 * h)),
                 (int(x + 0.54 * w), int(y + 0.20 * h), int(0.34 * w), int(0.26 * h))]
        for (ex, ey, ew, eh) in boxes:
            cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (0, 255, 255), 2)
            if mode and frame_no % 3 == 0:
                crop = cv2.resize(gray[ey:ey + eh, ex:ex + ew], (64, 64))
                cv2.imwrite(f"data/own/{mode}/{tag}_{n[mode]:04d}.png", crop)
                n[mode] += 1
    frame_no += 1
    cv2.putText(frame, f"mode: {mode}  Open {n['Open']}  Closed {n['Closed']}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, "o=open  c=closed  s=stop  q=quit", (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Capture own eyes", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("o"): mode = "Open"
    elif k == ord("c"): mode = "Closed"
    elif k == ord("s"): mode = None
    elif k == ord("q"): break

cap.release()
cv2.destroyAllWindows()
print(n)