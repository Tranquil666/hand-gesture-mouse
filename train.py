"""
train.py — Hand Gesture Mouse Controller
=========================================
Trains a gesture classifier on the HaGRID dataset.

Dataset: HaGRID (HAnd Gesture Recognition Image Dataset)
  - 554,800 real images, 37,583 subjects, 18 gesture classes
  - Annotations include MediaPipe hand landmarks (x, y per joint)
  - Paper: https://arxiv.org/abs/2206.08219

Two ways to get the data:
  Option A (recommended, fast): Kaggle subset — ~3 GB, 120k images
    kaggle datasets download innominate817/hagrid-sample-120k-384p
  Option B: Full HaGRID v2 from GitHub releases — 1.5 TB, skip unless you
    have serious compute.

Pipeline:
  1. Download HaGRID sample from Kaggle
  2. Extract landmark features from each image using MediaPipe
  3. Train + evaluate a Random Forest / MLP classifier
  4. Save model artefacts (model.pkl, scaler.pkl, labels.json)
  5. The saved model is plug-and-play with hand_mouse.py

Usage:
  pip install mediapipe opencv-python scikit-learn kaggle tqdm
  python train.py
"""

import os, sys, json, pickle, time, urllib.request, zipfile, shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
import cv2
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent
DATA_DIR    = ROOT / "hagrid_data"
IMAGES_DIR  = DATA_DIR / "images"
MODEL_DIR   = ROOT
HAND_TASK   = ROOT / "hand_landmarker.task"

# ── Gesture → mouse action mapping ───────────────────────────────────────────
# HaGRID class names → what we want the mouse to do
# Only map gestures that are unambiguous for mouse control
GESTURE_MAP = {
    "one":           "move",          # ☝️ index up → move cursor
    "two_up":        "scroll_up",     # ✌️ V/peace → scroll up
    "fist":          "scroll_down",   # ✊ fist → scroll down
    "ok":            "click",         # 👌 ok sign → left click
    "three2":        "right_click",   # 🤟 three fingers → right click
    "stop":          "idle",          # 🖐️ open palm → idle / no action
    "no_gesture":    "idle",          # background / no hand
}

# To keep only the mapped classes (set to False to train on all 18+)
FILTER_TO_MAPPED = True

# ── Feature config ────────────────────────────────────────────────────────────
NUM_LANDMARKS = 21
# Extra distance features between key joint pairs
PAIRS = [(4,8),(8,12),(12,16),(16,20),(4,12),(8,16),(4,20),(0,8),(0,12),(0,4)]

# ── Step 0: Download MediaPipe hand landmarker model ─────────────────────────
HAND_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

def download_hand_model():
    if HAND_TASK.exists():
        print(f"[✓] MediaPipe model already at {HAND_TASK}")
        return
    print("Downloading MediaPipe hand_landmarker.task …")
    urllib.request.urlretrieve(HAND_TASK_URL, HAND_TASK)
    print(f"[✓] Saved to {HAND_TASK}")


# ── Step 1: Download HaGRID via Kaggle API ────────────────────────────────────
def download_hagrid_kaggle():
    """
    Requires the Kaggle API key at ~/.kaggle/kaggle.json
    Get it from: https://www.kaggle.com/settings → API → Create New Token

    Dataset: innominate817/hagrid-sample-120k-384p (~3 GB, 120k images)
    Organized as:  images/<class_name>/<image>.jpg
    """
    if IMAGES_DIR.exists() and any(IMAGES_DIR.iterdir()):
        print(f"[✓] Images already at {IMAGES_DIR}")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "hagrid.zip"

    if not zip_path.exists():
        print("\nDownloading HaGRID dataset via Kaggle API …")
        print("(Requires ~/.kaggle/kaggle.json — see https://www.kaggle.com/settings)")
        ret = os.system(
            f"kaggle datasets download innominate817/hagrid-sample-120k-384p "
            f"-p {DATA_DIR} --unzip"
        )
        if ret != 0:
            print("\n[!] Kaggle download failed. Alternatives:")
            print("    1. Install kaggle:   pip install kaggle")
            print("    2. Get API token:    kaggle.com → Settings → API → Create Token")
            print("    3. Or manually download from:")
            print("       https://www.kaggle.com/datasets/innominate817/hagrid-sample-120k-384p")
            print(f"       and extract to {IMAGES_DIR}/ so it looks like:")
            print("       hagrid_data/images/one/*.jpg")
            print("       hagrid_data/images/fist/*.jpg  …etc")
            sys.exit(1)
    else:
        print("Extracting …")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA_DIR)

    # Normalise: find where images landed
    extracted = [p for p in DATA_DIR.iterdir() if p.is_dir() and p.name != "images"]
    if extracted and not IMAGES_DIR.exists():
        extracted[0].rename(IMAGES_DIR)

    print(f"[✓] Dataset ready at {IMAGES_DIR}")


# ── Step 2: Extract features with MediaPipe ───────────────────────────────────
def extract_features_from_lm(lm_array: np.ndarray) -> np.ndarray:
    """
    lm_array: (21, 2) or (21, 3) — normalized (x, y[, z]) coords
    Returns a flat feature vector of shape (21*2 + 10,) = 52  or (21*3 + 10,) = 73
    """
    flat = lm_array.flatten()
    dists = np.array([np.linalg.norm(lm_array[a] - lm_array[b]) for a, b in PAIRS])
    return np.concatenate([flat, dists])


def build_feature_dataset(max_per_class: int = 3000, use_cache: bool = True):
    """
    Walk IMAGES_DIR/<class>/*.jpg, run MediaPipe on each image, extract features.
    Caches to DATA_DIR/features.npz for speed on subsequent runs.
    """
    cache_path = DATA_DIR / "features.npz"
    if use_cache and cache_path.exists():
        print(f"[✓] Loading cached features from {cache_path}")
        d = np.load(cache_path, allow_pickle=True)
        return d["X"], d["y"], list(d["labels"])

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    base_options = mp_python.BaseOptions(model_asset_path=str(HAND_TASK))
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.4,
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)

    all_classes = sorted([d.name for d in IMAGES_DIR.iterdir() if d.is_dir()])
    print(f"\nFound {len(all_classes)} gesture classes: {all_classes}")

    if FILTER_TO_MAPPED:
        target_classes = [c for c in all_classes if c in GESTURE_MAP]
        print(f"Filtering to {len(target_classes)} mapped classes: {target_classes}")
    else:
        target_classes = all_classes

    X, y = [], []
    label_set = []

    for cls in target_classes:
        label = GESTURE_MAP.get(cls, cls) if FILTER_TO_MAPPED else cls
        if label not in label_set:
            label_set.append(label)

        img_paths = list((IMAGES_DIR / cls).glob("*.jpg"))[:max_per_class]
        ok, skip = 0, 0

        for img_path in tqdm(img_paths, desc=f"  {cls:20s}", ncols=80):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                skip += 1
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

            try:
                result = detector.detect(mp_img)
            except Exception:
                skip += 1
                continue

            if not result.hand_landmarks:
                skip += 1
                continue

            lm = np.array([[l.x, l.y] for l in result.hand_landmarks[0]])
            feat = extract_features_from_lm(lm)
            X.append(feat)
            y.append(label)
            ok += 1

        print(f"    → {ok} features extracted, {skip} skipped (no hand detected)")

    X = np.array(X)
    y = np.array(y)
    np.savez(cache_path, X=X, y=y, labels=np.array(label_set))
    print(f"\n[✓] Features saved to cache: {cache_path}")
    print(f"    Total samples: {len(X)}, classes: {np.unique(y)}")
    return X, y, label_set


# ── Step 3: Train ─────────────────────────────────────────────────────────────
def train(X: np.ndarray, y: np.ndarray, labels: list):
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import classification_report, confusion_matrix

    print("\n" + "="*60)
    print("Training gesture classifier")
    print("="*60)
    print(f"  Samples : {len(X)}")
    print(f"  Features: {X.shape[1]}")
    print(f"  Classes : {np.unique(y)}\n")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.15, stratify=y, random_state=42
    )

    # ── Model choice: RF is fast and robust; uncomment MLP for higher accuracy
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    # Alternatively, an MLP often does slightly better on real landmark data:
    # clf = MLPClassifier(
    #     hidden_layer_sizes=(256, 128, 64),
    #     activation="relu",
    #     max_iter=500,
    #     random_state=42,
    # )

    print("Fitting model …")
    t0 = time.time()
    clf.fit(X_train, y_train)
    print(f"  Done in {time.time()-t0:.1f}s")

    # Evaluate
    test_acc = clf.score(X_test, y_test)
    print(f"\n  Hold-out accuracy : {test_acc:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, clf.predict(X_test)))

    print("\nConfusion Matrix:")
    classes = sorted(np.unique(y))
    cm = confusion_matrix(y_test, clf.predict(X_test), labels=classes)
    header = " " * 14 + "  ".join(f"{c[:8]:>8}" for c in classes)
    print(header)
    for i, row_label in enumerate(classes):
        row = "  ".join(f"{v:>8}" for v in cm[i])
        print(f"  {row_label[:12]:>12}  {row}")

    return clf, scaler


# ── Step 4: Save ──────────────────────────────────────────────────────────────
def save_model(clf, scaler, labels):
    with open(MODEL_DIR / "model.pkl",   "wb") as f: pickle.dump(clf, f)
    with open(MODEL_DIR / "scaler.pkl",  "wb") as f: pickle.dump(scaler, f)
    with open(MODEL_DIR / "labels.json", "w")  as f: json.dump(labels, f)
    print(f"\n[✓] Model saved to {MODEL_DIR}/")
    print("    model.pkl | scaler.pkl | labels.json")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train hand gesture mouse model on HaGRID")
    parser.add_argument("--max-per-class", type=int, default=3000,
                        help="Max images per gesture class (default: 3000). "
                             "Use 500 for a quick test run.")
    parser.add_argument("--no-cache", action="store_true",
                        help="Re-extract features even if cache exists")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip Kaggle download (if you placed data manually)")
    args = parser.parse_args()

    print("\n🖐️  Hand Gesture Mouse — Training Pipeline")
    print("=" * 60)

    # 0. MediaPipe runtime model
    download_hand_model()

    # 1. Dataset
    if not args.skip_download:
        download_hagrid_kaggle()
    else:
        if not IMAGES_DIR.exists():
            print(f"[!] --skip-download set but {IMAGES_DIR} not found.")
            print(f"    Put HaGRID images at: {IMAGES_DIR}/<class>/*.jpg")
            sys.exit(1)

    # 2. Extract features
    X, y, labels = build_feature_dataset(
        max_per_class=args.max_per_class,
        use_cache=not args.no_cache,
    )

    # 3. Train
    clf, scaler = train(X, y, labels)

    # 4. Save
    save_model(clf, scaler, labels)

    print("\nDone! Run  python hand_mouse.py  to start the mouse controller.")
