"""Download the AT&T face dataset used in the original notebook via KaggleHub."""
import shutil
import kagglehub
from utils import DATASET_DIR

if __name__ == "__main__":
    source = kagglehub.dataset_download("kasikrit/att-database-of-faces")
    root = None
    for current, dirs, _ in __import__("os").walk(source):
        if "s1" in dirs and "s40" in dirs:
            root = current
            break
    if root is None:
        raise FileNotFoundError("Could not locate the s1...s40 subject folders in the downloaded dataset.")
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    for subject in __import__("os").listdir(root):
        src = __import__("os").path.join(root, subject)
        if subject.startswith("s") and subject[1:].isdigit() and __import__("os").path.isdir(src):
            shutil.copytree(src, DATASET_DIR / subject, dirs_exist_ok=True)
    print(f"Dataset copied to: {DATASET_DIR}")
