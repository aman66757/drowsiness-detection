import csv, math, struct, time, wave
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import pygame
import tensorflow as tf

# ---------------- settings ----------------
MODEL_OWN = "models/drowsiness_model_own.keras"          # fine-tuned on your webcam (optional)
MODEL_MRL = "models/drowsiness_model_subject.keras"      # fallback
USE_FIXED_BOXES = True      # front face: classify fixed eye regions
CLOSED_THRESHOLD = 0.5      # change live with the - and = keys
DROWSY_SECONDS = 2.0        # closed-eye time needed for the alarm
HIDDEN_SECONDS = 2.0        # no face / no eye visible -> warning beeps
ESCALATE_SECONDS = 5.0      # hidden this long -> full alarm
SMOOTHING = 0.5             # 0-1, higher = reacts faster, lower = steadier
# ------------------------------------------

Path("assets").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)
Path("screenshots").mkdir(exist_ok=True)
LOG = Path("logs/events.csv")
if not LOG.exists():
    LOG.write_text("timestamp,event,detail\n")


def log_event(event, detail=""):
    with LOG.open("a", newline="") as f:
        csv.writer(f).writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), event, detail])


def make_wav(path, freq, on_secs, total_secs):
    rate = 44100
    with wave.open(str(path), "w") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate)
        for i in range(int(rate * total_secs)):
            v = int(32767 * 0.8 * math.sin(2 * math.pi * freq * i / rate)) if i < rate * on_secs else 0
            f.writeframes(struct.pack("<h", v))


if not Path("assets/alarm.wav").exists():
    make_wav("assets/alarm.wav", 880, 1.0, 1.0)          # continuous alarm
if not Path("assets/warning.wav").exists():
    make_wav("assets/warning.wav", 1200, 0.25, 0.6)      # short warning beeps

model_path = MODEL_OWN if Path(MODEL_OWN).exists() else MODEL_MRL
print("Using model:", model_path)
model = tf.keras.models.load_model(model_path)

H = cv2.data.haarcascades
frontal = cv2.CascadeClassifier(H + "haarcascade_frontalface_default.xml")
profile = cv2.CascadeClassifier(H + "haarcascade_profileface.xml")
eye_cascade = cv2.CascadeClassifier(H + "haarcascade_eye.xml")

pygame.mixer.init()
alarm = pygame.mixer.Sound("assets/alarm.wav")
warn = pygame.mixer.Sound("assets/warning.wav")
playing = None


def set_sound(want):
    global playing
    if want == playing:
        return
    alarm.stop(); warn.stop()
    if want == "alarm":
        alarm.play(loops=-1)
    elif want == "warn":
        warn.play(loops=-1)
    playing = want


class Timer:
    """Builds up while the condition is true and drains when it is false,
    so a flickering detector does not reset the count to zero."""
    def __init__(self, cap, drain):
        self.t, self.cap, self.drain = 0.0, cap, drain

    def update(self, cond, dt):
        self.t = min(self.t + dt, self.cap) if cond else max(0.0, self.t - self.drain * dt)
        return self.t


def biggest(faces):
    return max(faces, key=lambda f: f[2] * f[3])


def find_face(gray):
    """Returns ((x, y, w, h), kind) with kind 'frontal' or 'profile', or (None, None)."""
    faces = frontal.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))
    if len(faces) > 0:
        return biggest(faces), "frontal"
    faces = profile.detectMultiScale(gray, 1.2, 4, minSize=(100, 100))
    if len(faces) > 0:
        return biggest(faces), "profile"
    flipped = cv2.flip(gray, 1)                           # the profile cascade sees one side only
    faces = profile.detectMultiScale(flipped, 1.2, 4, minSize=(100, 100))
    if len(faces) > 0:
        x, y, w, h = biggest(faces)
        return (gray.shape[1] - x - w, y, w, h), "profile"
    return None, None


def fixed_eye_boxes(w, h):
    """Approximate left and right eye regions inside the face box (face coordinates)."""
    return [(int(0.12 * w), int(0.20 * h), int(0.34 * w), int(0.26 * h)),
            (int(0.54 * w), int(0.20 * h), int(0.34 * w), int(0.26 * h))]


def p_closed(roi, box, size):
    ex, ey, ew, eh = box
    crop = roi[ey:ey + eh, ex:ex + ew]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, size).astype("float32")                      # raw 0-255 pixels
    return float(model(crop.reshape(1, size[1], size[0], 1), training=False).numpy()[0][0])   # index 0 = Closed


SIZE = (model.input_shape[2], model.input_shape[1])
cap = cv2.VideoCapture(0)
closed_timer = Timer(cap=DROWSY_SECONDS + 0.5, drain=2.0)
hidden_timer = Timer(cap=ESCALATE_SECONDS + 0.5, drain=4.0)
drowsy = drowsy_prev = warn_prev = paused = False
smooth_p, closed_began = None, None
alarms = warnings = frames = 0
started = last = time.time()
log_event("SESSION_START", f"model={model_path}")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    if paused:
        set_sound(None)
        cv2.putText(frame, "PAUSED - press SPACE to resume", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        last = time.time()
        cv2.imshow("Driver Drowsiness Detection", frame)
        k = cv2.waitKey(30) & 0xFF
        if k == ord(" "):
            paused = False
        elif k == ord("q"):
            break
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face, kind = find_face(gray)
    probs, source = [], ""

    if face is not None:
        x, y, w, h = face
        cv2.rectangle(frame, (x, y), (x + w, y + h),
                      (255, 0, 0) if kind == "frontal" else (0, 165, 255), 2)
        roi = gray[y:y + int(0.6 * h), x:x + w]
        if kind == "frontal" and USE_FIXED_BOXES:
            boxes, source = fixed_eye_boxes(w, h), "fixed"
        else:
            eyes = eye_cascade.detectMultiScale(roi, 1.1, 3, minSize=(w // 10, w // 10))
            boxes, source = sorted(eyes, key=lambda e: -e[2] * e[3])[:2], "haar"
            if len(boxes) == 0 and kind == "frontal":
                boxes, source = fixed_eye_boxes(w, h), "fixed"
        for box in boxes:
            p = p_closed(roi, box, SIZE)
            if p is None:
                continue
            probs.append(p)
            ex, ey, ew, eh = box
            cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh),
                          (0, 0, 255) if p > CLOSED_THRESHOLD else (0, 255, 0), 2)

    now = time.time()
    dt = now - last
    last = now
    frames += 1

    eyes_seen = len(probs) > 0
    if eyes_seen:
        cur = float(np.mean(probs))
        smooth_p = cur if smooth_p is None else SMOOTHING * cur + (1 - SMOOTHING) * smooth_p
    closed_now = eyes_seen and smooth_p > CLOSED_THRESHOLD
    hidden_now = not eyes_seen                    # no face, or turned face with no eye visible

    closed_t = closed_timer.update(closed_now, dt)
    hidden_t = hidden_timer.update(hidden_now, dt)
    if closed_now and closed_began is None:
        closed_began = now
    elif not closed_now and closed_t <= 0.0:
        closed_began = None

    if closed_t >= DROWSY_SECONDS or hidden_t >= ESCALATE_SECONDS:
        drowsy = True
    elif closed_t < 1.0 and hidden_t < ESCALATE_SECONDS - 1.5:
        drowsy = False
    warn_on = hidden_t >= HIDDEN_SECONDS and not drowsy
    set_sound("alarm" if drowsy else "warn" if warn_on else None)

    if drowsy and not drowsy_prev:
        alarms += 1
        if hidden_t >= ESCALATE_SECONDS:
            log_event("DROWSY_ALARM", "reason=eyes_not_visible")
        else:
            delay = now - closed_began if closed_began else 0.0
            log_event("DROWSY_ALARM", f"delay_after_eyes_closed={delay:.2f}s")
    if warn_on and not warn_prev:
        warnings += 1
        log_event("EYES_NOT_VISIBLE_WARNING")
    drowsy_prev, warn_prev = drowsy, warn_on

    if drowsy:
        status = "DROWSY! WAKE UP"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 255), -1)
    elif warn_on:
        status = "EYES NOT VISIBLE - LOOK AHEAD"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 140, 255), -1)
    elif closed_now:
        status = "Eyes closed..."
    elif eyes_seen:
        status = "Alert" + (" (side view)" if kind == "profile" else "")
    else:
        status = "Searching for eyes..." if face is not None else "Face not detected"

    fh, fw = frame.shape[:2]
    pc = f"{smooth_p:.2f}" if (eyes_seen and smooth_p is not None) else "--"
    cv2.putText(frame, status, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, "SPACE pause | S screenshot | -/= sensitivity | Q quit",
                (10, fh - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(frame, f"P(closed)={pc} [{source}] thr={CLOSED_THRESHOLD:.2f}  "
                       f"closed={closed_t:.1f}s  hidden={hidden_t:.1f}s",
                (10, fh - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"FPS {1 / (dt + 1e-6):.0f}", (10, fh - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Alarms {alarms}  Warnings {warnings}", (fw - 250, fh - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    cv2.imshow("Driver Drowsiness Detection", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    elif k == ord(" "):
        paused = True
    elif k == ord("s"):
        name = f"screenshots/{datetime.now():%Y%m%d_%H%M%S}.png"
        cv2.imwrite(name, frame)
        print("Saved", name)
    elif k == ord("-"):
        CLOSED_THRESHOLD = max(0.1, CLOSED_THRESHOLD - 0.05)
    elif k == ord("="):
        CLOSED_THRESHOLD = min(0.9, CLOSED_THRESHOLD + 0.05)

set_sound(None)
cap.release()
cv2.destroyAllWindows()
secs = time.time() - started
log_event("SESSION_END", f"alarms={alarms} warnings={warnings} avg_fps={frames / max(secs, 1):.1f}")
print(f"Session {secs:.0f}s | alarms {alarms} | warnings {warnings} | average FPS {frames / max(secs, 1):.1f}")