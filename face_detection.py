"""OpenCV Viola-Jones face detection and webcam capture (local desktop)."""
import time
import cv2
from utils import preprocess_face

CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
if CASCADE.empty():
    raise RuntimeError("OpenCV Haar cascade could not be loaded")

def capture_frames(n=1, interval=0.6):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions/connection.")
    frames = []
    try:
        for _ in range(n):
            ok, frame = cap.read()
            if ok: frames.append(frame)
            time.sleep(interval)
    finally:
        cap.release()
    return frames

def detect_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = CASCADE.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
    return [tuple(int(v) for v in box) for box in boxes]

def crop_face(frame, box):
    x, y, w, h = box
    gray = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
    return preprocess_face(gray)

def detect_and_crop(frame):
    boxes = detect_faces(frame)
    if len(boxes) == 0: return None, None, 0
    box = max(boxes, key=lambda b: b[2]*b[3])
    return crop_face(frame, box), box, len(boxes)

def draw_box(frame, box, text="", color=(0, 255, 0)):
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    if text: cv2.putText(frame, text, (x, max(y-8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame

def show(frame):
    cv2.imshow("Face Recognition", frame)
    cv2.waitKey(1)

def demo_detection():
    frames = capture_frames(1)
    if not frames:
        print("No webcam frame captured."); return
    frame = frames[0]
    boxes = detect_faces(frame)
    for box in boxes: draw_box(frame, box, "face")
    print(f"{len(boxes)} face(s) detected" if boxes else "No face detected")
    show(frame)
    face, _, _ = detect_and_crop(frame)
    if face is not None: show((face.squeeze()*255).astype("uint8"))
    cv2.destroyAllWindows()
