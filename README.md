# 🖐️ Hand Gesture Mouse — Real Data Training

Trains a hand gesture classifier on **HaGRID** — a real dataset of 554,800 images
from 37,583 unique subjects, published at WACV 2024.

---

## Quick Start

### 1. Install dependencies
```bash
pip install mediapipe opencv-python scikit-learn pyautogui kaggle tqdm
```

### 2. Get Kaggle credentials
Go to → https://www.kaggle.com/settings → API → **Create New Token**
This downloads `kaggle.json`. Put it at `~/.kaggle/kaggle.json`.

### 3. Train
```bash
python train.py
```
Downloads ~3 GB of real gesture images, extracts MediaPipe landmarks,
trains a Random Forest, saves `model.pkl` / `scaler.pkl` / `labels.json`.

### 4. Run the mouse
```bash
python hand_mouse.py
```

---

## Dataset: HaGRID

| Property | Value |
|---|---|
| Images | 554,800 (sample: ~120,000) |
| Subjects | 37,583 unique people |
| Classes | 18 gestures + no_gesture |
| Resolution | 384p (sample) / 1080p (full) |
| Source | https://github.com/hukenovs/hagrid |
| Paper | https://arxiv.org/abs/2206.08219 |
| Kaggle | https://www.kaggle.com/datasets/innominate817/hagrid-sample-120k-384p |

We use the 120k sample (~3 GB). The full dataset is 1.5 TB — skip it unless
you have a GPU cluster.

---

## Gesture Mapping

Only 6 of HaGRID's 18 classes are used. The rest are ignored during training.

| HaGRID class | Hand shape | Mouse action |
|---|---|---|
| `one` | ☝️ Index finger up | Move cursor |
| `ok` | 👌 OK / pinch sign | Left click |
| `three2` | 🤟 Three fingers | Right click |
| `two_up` | ✌️ Peace / V | Scroll up |
| `fist` | ✊ Fist | Scroll down |
| `stop` / `no_gesture` | 🖐️ Open palm | Idle |

To change this, edit `GESTURE_MAP` in `train.py` and delete `hagrid_data/features.npz`
to force re-extraction.

---

## CLI options

```bash
# Quick test with 500 images per class (fast, ~2 min)
python train.py --max-per-class 500

# Full 3000 images per class (recommended, ~20 min on first run)
python train.py --max-per-class 3000

# Force re-extract features (e.g. after changing GESTURE_MAP)
python train.py --no-cache

# If you downloaded the dataset manually
python train.py --skip-download
```

---

## Manual dataset download (no Kaggle CLI)

1. Go to https://www.kaggle.com/datasets/innominate817/hagrid-sample-120k-384p
2. Download and unzip
3. Place so the structure looks like:
```
hagrid_data/
  images/
    one/       ← index up
    fist/      ← fist
    ok/        ← OK sign
    two_up/    ← peace/V
    three2/    ← three fingers
    stop/      ← open palm
    ...
```
4. Run:
```bash
python train.py --skip-download
```

---

## Files

```
hand_mouse_v2/
├── train.py         ← Download data, extract landmarks, train model
├── hand_mouse.py    ← Webcam → gesture → mouse actions
├── model.pkl        ← Trained classifier (created after train.py)
├── scaler.pkl       ← Feature scaler
├── labels.json      ← Class names
└── hand_landmarker.task  ← MediaPipe runtime model (auto-downloaded)
```

---

## How it works

### Feature Extraction
Each image is run through **MediaPipe Hand Landmarker** to get 21 hand joint positions
(x, y normalized to [0,1]). Features are:
- **42** raw coordinates (21 × x, y)
- **10** pairwise distances (thumb-index, fingertip pairs, etc.)
- Total: **52 features** per sample

### Model
**Random Forest** (200 trees). Fast, works well on tabular landmark features,
no GPU needed, ~200ms inference on CPU. To squeeze more accuracy, swap in the
commented-out MLP in `train.py`.

### Runtime
```
Webcam frame
  → MediaPipe hand detector (21 landmarks)
  → 52-dim feature vector
  → StandardScaler → Random Forest
  → 6-frame majority vote buffer
  → PyAutoGUI action
```
