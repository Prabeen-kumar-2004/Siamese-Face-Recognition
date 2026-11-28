"""SQLite storage for registered users and their face embeddings."""
import shutil
import sqlite3
import numpy as np
from utils import DB_PATH, REG_DIR

def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)

def init_db():
    with _conn() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            registered_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            vector BLOB NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id))""")

def user_exists(name):
    init_db()
    with _conn() as conn:
        return conn.execute("SELECT 1 FROM users WHERE name=?", (name,)).fetchone() is not None

def add_user(name, embeddings):
    init_db()
    if user_exists(name): raise ValueError(f"User '{name}' already exists")
    with _conn() as conn:
        cursor = conn.execute("INSERT INTO users(name) VALUES (?)", (name,))
        uid = cursor.lastrowid
        conn.executemany("INSERT INTO embeddings(user_id, vector) VALUES (?, ?)",
                         [(uid, np.asarray(e, dtype="float32").tobytes()) for e in embeddings])
    return uid

def get_all_users():
    init_db(); output = []
    with _conn() as conn:
        rows = conn.execute("SELECT id, name FROM users ORDER BY id").fetchall()
        for uid, name in rows:
            vectors = conn.execute("SELECT vector FROM embeddings WHERE user_id=?", (uid,)).fetchall()
            arr = np.asarray([np.frombuffer(row[0], dtype="float32") for row in vectors])
            output.append((name, arr))
    return output

def list_users():
    init_db()
    with _conn() as conn:
        return conn.execute("""SELECT u.id, u.name, u.registered_at, COUNT(e.id)
            FROM users u LEFT JOIN embeddings e ON e.user_id=u.id
            GROUP BY u.id ORDER BY u.id""").fetchall()

def delete_user(name):
    init_db()
    with _conn() as conn:
        row = conn.execute("SELECT id FROM users WHERE name=?", (name,)).fetchone()
        if not row: return False
        conn.execute("DELETE FROM embeddings WHERE user_id=?", (row[0],))
        conn.execute("DELETE FROM users WHERE id=?", (row[0],))
    shutil.rmtree(REG_DIR / name, ignore_errors=True)
    return True
