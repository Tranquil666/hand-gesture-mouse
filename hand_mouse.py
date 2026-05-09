"""
hand_mouse.py — Hand Gesture Mouse (PyTorch + MPS)
"""

import cv2
import numpy as np
import pickle
import json
import pyautogui
import time
import urllib.request
import sys
from pathlib import Path
from collections import deque, Counter

import torch
import torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

ROOT       = Path(__file__).parent
HAND_TASK  = ROOT / "hand_landmarker.task"
MODEL_FILE = ROOT / "model.pt"
SCALER_FILE= ROOT / "scaler.pkl"
CLASSES_FILE = ROOT / "classes.json"

HAND_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

PAIRS = [(4,8),(8,12),(12,16),(16,20),(4,12),(8,16),(4,20),(0,8),(0,12),(0,4)]

SMOOTH_ALPHA   = 0.35
CLICK_COOLDOWN = 0.5
BUFFER_SIZE    = 6

GESTURE_COLOR = {
    "move":        (0, 220, 80),
    "click":       (0, 140, 255),
    "right_click": (60,  60, 255),
    "scroll_up":   (220, 200, 0),
    "scroll_down": (220, 100, 0),
    "idle":        (160, 160, 160),
}
GESTURE_LABEL = {
    "move":        "MOVE        [index finger up]",
    "click":       "CLICK       [OK sign]",
    "right_click": "RIGHT CLICK [3 fingers]",
    "scroll_up":   "SCROLL UP   [peace / V]",
    "scroll_down": "SCROLL DOWN [fist]",
    "idle":        "IDLE        [open palm]",
}


def extract_features(landmarks) -> np.ndarray:
    lm = np.array([[l.x, l.y] for l in landmarks])
    dists = np.array([np.linalg.norm(lm[a] - lm[b]) for a, b in PAIRS])
    return np.concatenate([lm.flatten(), dists])


def build_model(input_dim, num_classes):
    return nn.Sequential(
        nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(256, 128),       nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(128, 64),        nn.BatchNorm1d(64),  nn.ReLU(),
        nn.Linear(64, num_classes)
    )


def main():
    for f in [MODEL_FILE, SCALER_FILE, CLASSES_FILE]:
        if not f.exists():
            print(f"[!] Missing: {f} — run the notebook first.")
            sys.exit(1)

    with open(SCALER_FILE,  "rb") as f: scaler  = pickle.load(f)
    with open(CLASSES_FILE)       as f: classes = json.load(f)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running on: {device}")

    model = build_model(scaler.n_features_in_, len(classes)).to(device)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
    model.eval()

    if not HAND_TASK.exists():
        print("Downloading hand_landmarker.task ...")
        urllib.request.urlretrieve(HAND_TASK_URL, HAND_TASK)

    base_options = mp_python.BaseOptions(model_asset_path=str(HAND_TASK))
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)

    sw, sh = pyautogui.size()
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE    = 0.0

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] Cannot open webcam.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    buf          = deque(maxlen=BUFFER_SIZE)
    last_click_t = 0
    smooth_x, smooth_y = sw // 2, sh // 2
    frame_ts     = 0

    print("\nHand Gesture Mouse running — press Q to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame  = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        frame_ts += 33
        result = detector.detect_for_video(mp_img, frame_ts)

        raw_gesture  = "idle"
        index_tip_xy = None

        if result.hand_landmarks:
            lms  = result.hand_landmarks[0]
            feat = extract_features(lms).reshape(1, -1)
            feat_t = torch.tensor(
                scaler.transform(feat), dtype=torch.float32
            ).to(device)

            with torch.no_grad():
                probs = torch.softmax(model(feat_t), dim=1)
                raw_gesture = classes[probs.argmax().item()]

            index_tip_xy = (lms[8].x, lms[8].y)

            for lm in lms:
                cv2.circle(frame, (int(lm.x*fw), int(lm.y*fh)), 3, (255,255,255), -1)
            cv2.circle(frame,
                       (int(lms[8].x*fw), int(lms[8].y*fh)),
                       10, GESTURE_COLOR.get(raw_gesture, (200,200,200)), -1)

        buf.append(raw_gesture)
        gesture = Counter(buf).most_common(1)[0][0]

        now = time.time()
        if gesture == "move" and index_tip_xy:
            tx = int(index_tip_xy[0] * sw)
            ty = int(index_tip_xy[1] * sh)
            smooth_x = int(SMOOTH_ALPHA*tx + (1-SMOOTH_ALPHA)*smooth_x)
            smooth_y = int(SMOOTH_ALPHA*ty + (1-SMOOTH_ALPHA)*smooth_y)
            try: pyautogui.moveTo(smooth_x, smooth_y)
            except pyautogui.FailSafeException: pass

        elif gesture == "click" and now - last_click_t > CLICK_COOLDOWN:
            pyautogui.click(); last_click_t = now

        elif gesture == "right_click" and now - last_click_t > CLICK_COOLDOWN:
            pyautogui.rightClick(); last_click_t = now

        elif gesture == "scroll_up":
            pyautogui.scroll(3)

        elif gesture == "scroll_down":
            pyautogui.scroll(-3)

        color = GESTURE_COLOR.get(gesture, (200,200,200))
        cv2.rectangle(frame, (0,0), (fw,50), (20,20,20), -1)
        cv2.putText(frame, GESTURE_LABEL.get(gesture, gesture),
                    (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        y0 = fh - len(GESTURE_LABEL)*22 - 10
        cv2.rectangle(frame, (0, y0-5), (280, fh), (15,15,15), -1)
        for i, (g, desc) in enumerate(GESTURE_LABEL.items()):
            cv2.putText(frame, desc, (5, y0+i*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        GESTURE_COLOR.get(g,(200,200,200)), 1)

        cv2.imshow("Hand Mouse — press Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
