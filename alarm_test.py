import math, struct, wave, time
from pathlib import Path
import pygame

# 1. Generate a beep sound file (no download needed)
Path("assets").mkdir(exist_ok=True)
rate, secs, freq = 44100, 1.0, 880
with wave.open("assets/alarm.wav", "w") as f:
    f.setnchannels(1)
    f.setsampwidth(2)
    f.setframerate(rate)
    for i in range(int(rate * secs)):
        v = int(32767 * 0.8 * math.sin(2 * math.pi * freq * i / rate))
        f.writeframes(struct.pack("<h", v))

# 2. Play it in a loop, then stop it
pygame.mixer.init()
alarm = pygame.mixer.Sound("assets/alarm.wav")
alarm.play(loops=-1)        # loops=-1 means repeat until stopped
print("Alarm ON (3 seconds)")
time.sleep(3)
alarm.stop()
print("Alarm OFF")