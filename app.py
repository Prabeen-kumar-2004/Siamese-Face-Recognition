"""Menu-driven local desktop application."""
from utils import MODEL_PATH
from database import init_db, list_users, delete_user
from onboarding import register_user
from face_recognition_system import run_recognition, get_threshold

MENU = """
========== FACE RECOGNITION SYSTEM ==========
1. Home
2. Register New User
3. Start Face Recognition
4. View Registered Users
5. Delete Registered User
6. Exit Application
============================================
"""

def home():
    print("\nSiamese Neural Network - Face Verification System")
    print("Model file:", "found" if MODEL_PATH.exists() else "NOT FOUND (train first)")
    print("Threshold:", round(get_threshold(), 4))
    print("Users:", len(list_users()))

def view_users():
    rows = list_users()
    if not rows: print("No registered users."); return
    print(f"{'ID':<6}{'Name':<24}{'Registered at':<24}{'Embeddings'}")
    for row in rows: print(f"{row[0]:<6}{row[1]:<24}{row[2]:<24}{row[3]}")

def main():
    init_db()
    while True:
        print(MENU); choice = input("Enter choice (1-6): ").strip()
        if choice == "1": home()
        elif choice == "2": register_user(input("Enter name/ID: "))
        elif choice == "3":
            try: count = int(input("Frames to check (e.g. 3): ") or "1")
            except ValueError: print("Enter a valid number."); continue
            run_recognition(num_frames=max(1, count))
        elif choice == "4": view_users()
        elif choice == "5":
            name = input("Name to delete: ").strip()
            print("Deleted." if delete_user(name) else "User not found.")
        elif choice == "6": print("Goodbye."); break
        else: print("Invalid choice.")

if __name__ == "__main__": main()
