# Siamese Neural Network Face Recognition System

Python implementation of the Siamese CNN face-verification project described in the supplied LAB 6 PDF.

## Project files

- `utils.py` — dataset loading, preprocessing, balanced pair generation, shared CNN, Euclidean distance and contrastive loss.
- `siamese_nn.py` — Siamese model construction, training, threshold selection and model saving.
- `face_detection.py` — OpenCV Haar-cascade face detection and webcam capture.
- `database.py` — SQLite user and embedding storage.
- `onboarding.py` — webcam-based user enrolment.
- `face_recognition_system.py` — embedding extraction and identity verification.
- `app.py` — menu-driven application.
- `train_pipeline.py` — training/evaluation driver.
- `test_cases.py` — basic automated checks.

## Setup

Use Python 3.10 or 3.11 in a virtual environment (TensorFlow compatibility varies by Python version):

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset

Download the AT&T Database of Faces (40 subject folders, `s1` through `s40`) and place those folders inside:

```text
dataset/att_faces/
```

The original notebook used KaggleHub to download `kasikrit/att-database-of-faces`. You can run `python download_dataset.py` to fetch and arrange it automatically (Kaggle access may be required). The dataset itself is not included in this repository.

## Train and run

```bash
python download_dataset.py  # optional automatic dataset download
python train_pipeline.py
python test_cases.py
python app.py
```

Training saves the model, shared CNN weights and selected threshold in `models/`. The app uses the local webcam for enrolment and recognition. Make sure camera permissions are enabled.

## Notes

- The implementation follows the module layout and model design in the PDF, with OCR-induced spelling/syntax damage repaired and notebook-only `%%writefile`/Colab capture code converted into ordinary Python modules.
- Face recognition is a biometric application. Use only with informed consent and for a legitimate, non-sensitive demonstration; the threshold and accuracy are dataset-dependent.
