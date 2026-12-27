import csv, json, math, struct, time, wave
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import pygame
import tensorflow as tf

try:
    from notifier import Notifier          # optional emergency-contact alert
except ImportError:
    Notifier = None

# ---------------- settings ----------------
MODEL_OWN = "models/drowsiness_model_own.keras"          # fine-tuned on your webcam
MODEL_MRL = "models/drowsiness_model_subject.keras"      # fallback
USE_FIXED_BOXES = True      # front face: classify fixed eye regions
CLOSED_THRESHOLD = 0.5      # press K to calibrate, or - and = to change
DROWSY_SECONDS = 2.0        # closed-eye time needed for the alarm
HIDDEN_SECONDS = 2.0        # no face / no eye visible -> warning beeps
ESCALATE_SECONDS = 5.0      # hidden this long -> full alarm
SMOOTHING = 0.5             # 0-1, higher = reacts faster, lower = steadier
# ------------------------------------------

for d in ("assets", "logs", "screenshots"):
    Path(d).mkdir(exist_ok=True)
LOG = Path("logs/events.csv")
if not LOG.exists():
    LOG.write_text("timestamp,event,detail\n")
CAL = Path("calibration.json")
if CAL.exists():
    try:
        CLOSED_THRESHOLD = float(json.loads(CAL.read_text())["threshold"])
    except Exception:
        pass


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
print("Using model:", model_path, "| threshold:", round(CLOSED_THRESHOLD, 2))
model = tf.keras.models.load_model(model_path)
SIZE = (model.input_shape[2], model.input_shape[1])

notifier = None
if Notifier and Path("config.json").exists():
    try:
        notifier = Notifier(log=log_event)
        print("Emergency alerts: ON")
    except Exception as e:
        print("Emergency alerts: OFF (", type(e).__name__, ")")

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


def classify(roi, box, size):
    """Returns (P(closed), the small crop the model sees) or None."""
    ex, ey, ew, eh = box
    crop = roi[ey:ey + eh, ex:ex + ew]
    if crop.size == 0:
        return None
    small = cv2.resize(crop, size)
    x = small.astype("float32").reshape(1, size[1], size[0], 1)          # raw 0-255 pixels
    return float(model(x, training=False).numpy()[0][0]), small          # index 0 = Closed


def finish_calibration(vals):
    if len(vals["open"]) < 10 or len(vals["closed"]) < 10:
        return None, "Calibration failed: eyes not seen. Press K to retry"
    po, pc = float(np.median(vals["open"])), float(np.median(vals["closed"]))
    if pc - po < 0.25:
        return None, f"Poor separation (open {po:.2f}, closed {pc:.2f}) - not saved"
    thr = min(0.8, max(0.2, (po + pc) / 2))
    return thr, f"Calibrated: threshold {thr:.2f} (open {po:.2f}, closed {pc:.2f})"


CONDITIONS = {ord("1"): "normal_light", ord("2"): "dim_light", ord("3"): "bright_light",
              ord("4"): "glasses", ord("5"): "head_turned", ord("6"): "looking_down"}
condition = "unlabelled"

cap = cv2.VideoCapture(0)
closed_timer = Timer(cap=DROWSY_SECONDS + 0.5, drain=2.0)
hidden_timer = Timer(cap=ESCALATE_SECONDS + 0.5, drain=4.0)
drowsy = drowsy_prev = warn_prev = paused = show_crops = False
smooth_p, closed_began, face_s = None, None, None
calib, calib_msg, calib_msg_until = None, "", 0.0
alarms = warnings = frames = 0
started = last = time.time()
log_event("SESSION_START", f"model={model_path} threshold={CLOSED_THRESHOLD:.2f}")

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
    probs, crops, source = [], [], ""

    # smooth the face box so the eye crops do not jitter
    if face is not None and kind == "frontal":
        arr = np.array(face, dtype=float)
        face_s = arr if face_s is None else 0.6 * face_s + 0.4 * arr
        face = tuple(int(v) for v in face_s)
    else:
        face_s = None

    if face is not None:
        x, y, w, h = face
        cv2.rectangle(frame, (x, y), (x + w, y + h),
                      (255, 0, 0) if kind == "frontal" else (0, 165, 255), 2)
        roi = gray[y:y + int(0.6 * h), x:x + w]
        if kind == "frontal" and USE_FIXED_BOXES:
            boxes, source = fixed_eye_boxes(w, h), "fixed"
        else:
            eyes = eye_cascade.detectMultiScale(roi, 1.1, 3, minSize=(max(w // 10, 8), max(w // 10, 8)))
            boxes, source = sorted(eyes, key=lambda e: -e[2] * e[3])[:2], "haar"
            if len(boxes) == 0 and kind == "frontal":
                boxes, source = fixed_eye_boxes(w, h), "fixed"
        for box in boxes:
            res = classify(roi, box, SIZE)
            if res is None:
                continue
            p, small = res
            probs.append(p)
            crops.append(small)
            ex, ey, ew, eh = box
            cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh),
                          (0, 0, 255) if p > CLOSED_THRESHOLD else (0, 255, 0), 2)

    now = time.time()
    dt = now - last
    last = now
    frames += 1

    eyes_seen = len(probs) > 0
    cur = float(np.mean(probs)) if eyes_seen else None
    if eyes_seen:
        smooth_p = cur if smooth_p is None else SMOOTHING * cur + (1 - SMOOTHING) * smooth_p

    # ---- calibration (press K): 1 s settle + 3 s of readings for each phase ----
    if calib:
        el = now - calib["start"]
        if el >= 1.0 and cur is not None:
            calib["vals"][calib["phase"]].append(cur)
        if el >= 4.0:
            if calib["phase"] == "open":
                calib["phase"], calib["start"] = "closed", now
            else:
                thr, calib_msg = finish_calibration(calib["vals"])
                if thr is not None:
                    CLOSED_THRESHOLD = thr
                    CAL.write_text(json.dumps({"threshold": round(thr, 3)}))
                    log_event("CALIBRATED", f"threshold={thr:.2f}")
                calib_msg_until = now + 6
                calib = None

    closed_now = eyes_seen and smooth_p > CLOSED_THRESHOLD
    hidden_now = not eyes_seen                    # no face, or turned face with no eye visible
    if calib:
        closed_now = hidden_now = False           # no alarms while calibrating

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
        snap = f"screenshots/alarm_{datetime.now():%H%M%S}.png"
        cv2.imwrite(snap, frame)
        hidden_reason = hidden_t >= ESCALATE_SECONDS
        if hidden_reason:
            log_event("DROWSY_ALARM", f"reason=eyes_not_visible snapshot={snap}")
        else:
            delay = now - closed_began if closed_began else 0.0
            pc_txt = f"{smooth_p:.2f}" if smooth_p is not None else "-"
            log_event("DROWSY_ALARM", f"delay_after_eyes_closed={delay:.2f}s p_closed={pc_txt} snapshot={snap}")
        if notifier:
            notifier.send_alert("eyes_not_visible" if hidden_reason else "eyes_closed", snap)
    if warn_on and not warn_prev:
        warnings += 1
        log_event("EYES_NOT_VISIBLE_WARNING")
    drowsy_prev, warn_prev = drowsy, warn_on

    # ---- status text and banner ----
    if calib:
        status = (f"CALIBRATING {1 if calib['phase'] == 'open' else 2}/2: keep eyes "
                  f"{'OPEN' if calib['phase'] == 'open' else 'CLOSED'} "
                  f"({max(0.0, 4.0 - (now - calib['start'])):.0f}s)")
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (160, 100, 0), -1)
    elif drowsy:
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
    cv2.putText(frame, status, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if now < calib_msg_until:
        cv2.putText(frame, calib_msg, (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.putText(frame, "SPACE pause | S shot | K calibrate | D crops | -/= threshold | 1-6 condition | Q quit",
                (10, fh - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    cv2.putText(frame, f"P(closed)={pc} [{source}] thr={CLOSED_THRESHOLD:.2f}  "
                       f"closed={closed_t:.1f}s  hidden={hidden_t:.1f}s",
                (10, fh - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"FPS {1 / (dt + 1e-6):.0f}", (10, fh - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Alarms {alarms}  Warnings {warnings}", (fw - 250, fh - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, f"Condition: {condition}", (fw - 250, fh - 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    if notifier and notifier.status:
        cv2.putText(frame, notifier.status, (fw - 250, fh - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    if show_crops:                                # what the model actually sees (enlarged)
        for i, c in enumerate(crops[:2]):
            x0 = fw - 78 * (i + 1)
            if x0 < 0:
                break
            big = cv2.resize(c, (72, 72), interpolation=cv2.INTER_NEAREST)
            frame[60:132, x0:x0 + 72] = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)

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
    elif k == ord("d"):
        show_crops = not show_crops
    elif k == ord("k") and calib is None:
        calib = {"phase": "open", "start": time.time(), "vals": {"open": [], "closed": []}}
        log_event("CALIBRATION_START")
    elif k in CONDITIONS:
        condition = CONDITIONS[k]
        log_event("CONDITION", condition)

set_sound(None)
cap.release()
cv2.destroyAllWindows()
secs = time.time() - started
log_event("SESSION_END", f"alarms={alarms} warnings={warnings} avg_fps={frames / max(secs, 1):.1f}")
print(f"Session {secs:.0f}s | alarms {alarms} | warnings {warnings} | average FPS {frames / max(secs, 1):.1f}")