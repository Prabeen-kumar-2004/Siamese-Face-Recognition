"""Dataset loading, preprocessing, pair generation and Siamese-network utilities."""
from pathlib import Path
import random
import numpy as np
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset" / "att_faces"
REG_DIR = BASE_DIR / "registered_users"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "siamese_nn.keras"
WEIGHTS_PATH = MODEL_DIR / "shared_cnn.weights.h5"
THRESH_PATH = MODEL_DIR / "threshold.json"
DB_PATH = REG_DIR / "users.db"
IMG_H, IMG_W = 112, 92
INPUT_SHAPE = (IMG_H, IMG_W, 1)
for folder in (REG_DIR, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)

def preprocess_face(gray):
    """Convert a grayscale uint8 image to a normalised (112, 92, 1) float32 array."""
    if gray is None:
        raise ValueError("Could not read the image")
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (IMG_W, IMG_H))
    gray = cv2.equalizeHist(gray)
    return (gray.astype("float32") / 255.0).reshape(IMG_H, IMG_W, 1)

img_to_array = preprocess_face

def load_img(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

def get_data(dataset_dir=DATASET_DIR, num_train_ids=32):
    """Load AT&T faces; split by identity (first 32 identities train, remainder test)."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_dir}. Add the AT&T s1...s40 folders.")
    num = lambda s: int("".join(c for c in s if c.isdigit()) or 0)
    people = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()], key=num)
    X, y = [], []
    for label, person in enumerate(people):
        for path in sorted((dataset_dir / person).iterdir()):
            if path.suffix.lower() in (".pgm", ".png", ".jpg", ".jpeg"):
                image = load_img(path)
                if image is not None:
                    X.append(preprocess_face(image)); y.append(label)
    if not X:
        raise ValueError(f"No images found in {dataset_dir}")
    X, y = np.asarray(X, dtype="float32"), np.asarray(y)
    train_mask = y < min(num_train_ids, len(people))
    return X[train_mask], y[train_mask], X[~train_mask], y[~train_mask], people

def create_pairs(x, y, pairs_per_image=5, seed=0, return_ids=False):
    """Create balanced positive (1=same) and negative (0=different) pairs."""
    rng = random.Random(seed)
    classes = np.unique(y)
    idx = {c: np.where(y == c)[0].tolist() for c in classes}
    if len(classes) < 2 or any(len(v) < 2 for v in idx.values()):
        raise ValueError("Need at least two identities and two images per identity")
    pairs, labels, ids = [], [], []
    for c in classes:
        for i in idx[c]:
            for _ in range(pairs_per_image):
                j = rng.choice([k for k in idx[c] if k != i])
                pairs.append([x[i], x[j]]); labels.append(1.0); ids.append((y[i], y[j]))
                other = rng.choice([k for k in classes if k != c])
                j = rng.choice(idx[other])
                pairs.append([x[i], x[j]]); labels.append(0.0); ids.append((y[i], y[j]))
    order = list(range(len(pairs))); rng.shuffle(order)
    pairs = np.asarray(pairs, dtype="float32")[order]
    labels = np.asarray(labels, dtype="float32")[order]
    ids = np.asarray(ids)[order]
    return (pairs, labels, ids) if return_ids else (pairs, labels)

def show_samples(x, y, n=10, title="Pre-processed images"):
    n = min(n, len(x)); plt.figure(figsize=(1.6*n, 2.2))
    for i, k in enumerate(np.linspace(0, len(x)-1, n).astype(int)):
        plt.subplot(1, n, i+1); plt.imshow(x[k].squeeze(), cmap="gray")
        plt.title(f"ID {y[k]}", fontsize=8); plt.axis("off")
    plt.suptitle(title); plt.tight_layout(); plt.show()

def show_pairs(pairs, labels, n=5):
    pos = np.where(labels == 1)[0][:n]; neg = np.where(labels == 0)[0][:n]
    fig, ax = plt.subplots(2, n, figsize=(2.6*n, 5))
    for row, (group, name) in enumerate(((pos, "Positive (1)"), (neg, "Negative (0)"))):
        for col, k in enumerate(group):
            ax[row, col].imshow(np.hstack([pairs[k, 0].squeeze(), pairs[k, 1].squeeze()]), cmap="gray")
            ax[row, col].set_title(name, fontsize=9); ax[row, col].axis("off")
    plt.tight_layout(); plt.show()

# Retain the spelling used in the original notebook for compatibility.
show_samples = show_samples
show_pairs = show_pairs

def create_shared_network(input_shape=INPUT_SHAPE):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.Flatten(),
        layers.Dense(128, activation="sigmoid"),
    ], name="shared_cnn")

create_shared_netvork = create_shared_network

def euclidean_distance(vects):
    a, b = vects
    squared = tf.reduce_sum(tf.square(a-b), axis=1, keepdims=True)
    return tf.sqrt(tf.maximum(squared, tf.keras.backend.epsilon()))

def contrastive_loss(y_true, y_pred, margin=1.0):
    y_true = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    d = tf.reshape(y_pred, [-1])
    return tf.reduce_mean(y_true*tf.square(d) + (1-y_true)*tf.square(tf.maximum(margin-d, 0.0)))

def accuracy(y_true, y_pred, threshold=0.5):
    y_true = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    d = tf.reshape(y_pred, [-1])
    predicted_same = tf.cast(d < threshold, tf.float32)
    return tf.reduce_mean(tf.cast(tf.equal(y_true, predicted_same), tf.float32))
