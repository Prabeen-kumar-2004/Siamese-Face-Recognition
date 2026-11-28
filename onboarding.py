"""Register a new user from webcam images."""
from pathlib import Path
import cv2
import numpy as np
from utils import REG_DIR
from face_detection import capture_frames, detect_and_crop
from face_recognition_system import get_embeddings
from database import init_db, add_user, user_exists

def register_user(name, n_images=10):
    init_db(); name = name.strip()
    if not name: print("Name cannot be empty."); return False
    if user_exists(name): print(f"User '{name}' is already registered."); return False
    frames = capture_frames(n_images, interval=0.6)
    faces, folder = [], REG_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        face, _, n_faces = detect_and_crop(frame)
        if face is None: print(f"Frame {i+1}: no face detected - skipped"); continue
        if n_faces > 1: print(f"Frame {i+1}: {n_faces} faces, using the largest")
        faces.append(face)
        cv2.imwrite(str(folder / f"{i+1}.png"), (face.squeeze()*255).astype("uint8"))
    if len(faces) < 3:
        print(f"Registration failed: only {len(faces)} usable face image(s). Try again with better lighting.")
        return False
    embeddings = get_embeddings(np.asarray(faces, dtype="float32"))
    add_user(name, embeddings)
    print(f"Registration successful: '{name}' stored with {len(faces)} embeddings of size {embeddings.shape[1]}.")
    return True
