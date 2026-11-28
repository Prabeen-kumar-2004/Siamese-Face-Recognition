"""Load the trained embedding model, compare faces and authenticate users."""
import json
import numpy as np
import tensorflow as tf
from utils import MODEL_PATH, WEIGHTS_PATH, THRESH_PATH, create_shared_network, euclidean_distance, contrastive_loss, accuracy
from face_detection import capture_frames, detect_faces, crop_face, draw_box, show
from database import get_all_users

_shared = None

def load_embedding_model():
    global _shared
    if _shared is None:
        if MODEL_PATH.exists():
            try:
                full = tf.keras.models.load_model(
                    MODEL_PATH, custom_objects={"euclidean_distance": euclidean_distance,
                    "contrastive_loss": contrastive_loss, "accuracy": accuracy}, compile=False)
                _shared = full.get_layer("shared_cnn")
            except Exception as exc:
                print("Full-model load failed; trying saved shared weights:", type(exc).__name__)
        if _shared is None:
            _shared = create_shared_network()
            if not WEIGHTS_PATH.exists():
                raise FileNotFoundError("Trained model not found. Run: python train_pipeline.py")
            _shared.load_weights(WEIGHTS_PATH)
    return _shared

def get_embeddings(faces):
    return load_embedding_model().predict(np.asarray(faces, dtype="float32"), verbose=0)

def get_threshold(default=0.5):
    if THRESH_PATH.exists():
        with open(THRESH_PATH, encoding="utf-8") as f: return float(json.load(f)["threshold"])
    return default

def verify(embedding, users, threshold):
    scores = {}
    for name, vectors in users:
        if len(vectors):
            distances = np.sort(np.linalg.norm(vectors-embedding, axis=1))
            scores[name] = float(distances[:3].mean())
    if not scores: return None, float("inf"), scores
    best = min(scores, key=scores.get)
    return (best if scores[best] < threshold else None), scores[best], scores

def run_recognition(num_frames=1, threshold=None):
    users = get_all_users()
    if not users: print("No registered users. Register someone first."); return
    thr = get_threshold() if threshold is None else threshold
    print(f"Decision threshold T = {thr:.4f}")
    frames = capture_frames(num_frames, interval=1.0)
    for frame in frames:
        boxes = detect_faces(frame)
        if not boxes:
            print("No face detected in frame - please face the camera."); show(frame); continue
        if len(boxes) > 1: print(f"{len(boxes)} faces detected - authenticating each one.")
        for box in boxes:
            emb = get_embeddings([crop_face(frame, box)])[0]
            name, dist, scores = verify(emb, users, thr)
            print("Distances:", {k: round(v, 3) for k, v in scores.items()})
            if name:
                print(f"AUTHENTICATED: {name} (distance {dist:.3f} < {thr:.3f})")
                draw_box(frame, box, f"{name} d={dist:.2f}", (0, 255, 0))
            else:
                print(f"UNKNOWN USER (closest distance {dist:.3f} >= {thr:.3f})")
                draw_box(frame, box, f"Unknown d={dist:.2f}", (0, 0, 255))
        show(frame)
    import cv2
    cv2.destroyAllWindows()
