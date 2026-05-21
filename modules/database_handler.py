"""
modules/database_handler.py
============================
Handles all persistence for the face recognition system:

  1. Embedding Store  — a pickle file (embeddings.pkl) mapping
                        person names → list of 512-dim embedding vectors.
                        Fast in-memory lookup at runtime.

  2. Attendance Log   — a SQLite database (attendance_log.db) recording
                        every recognition event with name, timestamp,
                        confidence score, and frame metadata.

Why pickle for embeddings?
  Pickle is simple, fast, and requires no schema. For a capstone-scale dataset
  (< 10,000 embeddings) it is perfectly sufficient. If you later need to scale,
  you can swap this for FAISS or Chroma without changing the rest of the system.
"""

import os
import pickle
import sqlite3
import numpy as np
from datetime import datetime
from typing import Optional

# ──────────────────────────────────────────────
# Paths (resolved relative to project root)
# ──────────────────────────────────────────────
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBEDDINGS_PATH = os.path.join(_PROJECT_ROOT, "database", "embeddings.pkl")
DB_PATH         = os.path.join(_PROJECT_ROOT, "database", "attendance_log.db")


# ══════════════════════════════════════════════
# Embedding Store
# ══════════════════════════════════════════════

def load_embeddings() -> dict[str, list[np.ndarray]]:
    """
    Load the embedding dictionary from disk.

    The dictionary structure is:
        {
          "Alice": [embedding_vec_1, embedding_vec_2, ...],
          "Bob":   [embedding_vec_1, ...],
          ...
        }

    Each embedding is a 512-dimensional numpy float32 array (Facenet512 output).

    Returns:
        Dict mapping name → list of embeddings.
        Returns an empty dict if the file does not exist yet.
    """
    os.makedirs(os.path.dirname(EMBEDDINGS_PATH), exist_ok=True)

    if not os.path.exists(EMBEDDINGS_PATH):
        print("[DB] No existing embeddings found. Starting fresh.")
        return {}

    with open(EMBEDDINGS_PATH, "rb") as f:
        data = pickle.load(f)

    total = sum(len(v) for v in data.values())
    print(f"[DB] Loaded embeddings for {len(data)} person(s), {total} vector(s) total.")
    return data


def save_embeddings(embeddings: dict[str, list[np.ndarray]]) -> None:
    """
    Persist the embedding dictionary to disk (atomic write via temp file).

    Args:
        embeddings: The full {name: [vectors]} dictionary to save.
    """
    os.makedirs(os.path.dirname(EMBEDDINGS_PATH), exist_ok=True)

    # Write to a temp file first, then rename → prevents corruption on crash
    tmp_path = EMBEDDINGS_PATH + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(embeddings, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, EMBEDDINGS_PATH)

    total = sum(len(v) for v in embeddings.values())
    print(f"[DB] Saved {len(embeddings)} person(s), {total} embedding(s) → {EMBEDDINGS_PATH}")


def add_face(
    embeddings: dict[str, list[np.ndarray]],
    name: str,
    embedding: np.ndarray
) -> dict[str, list[np.ndarray]]:
    """
    Add a single embedding vector to a person's entry in the database.

    Storing multiple embeddings per person improves recognition accuracy
    across different angles, lighting conditions, and expressions.

    Args:
        embeddings: The in-memory embedding dict (will be modified in-place).
        name:       The person's name (case-sensitive, use consistent casing).
        embedding:  512-dim numpy array from DeepFace.

    Returns:
        The updated embeddings dict.
    """
    name = name.strip()
    if not name:
        raise ValueError("Name cannot be empty.")

    if name not in embeddings:
        embeddings[name] = []

    embeddings[name].append(embedding.astype(np.float32))
    print(f"[DB] Added embedding for '{name}' (total: {len(embeddings[name])} vector(s)).")
    return embeddings


def remove_person(
    embeddings: dict[str, list[np.ndarray]],
    name: str
) -> dict[str, list[np.ndarray]]:
    """
    Remove all embeddings for a person from the database.

    Args:
        embeddings: The in-memory embedding dict.
        name:       The person's name to remove.

    Returns:
        Updated embeddings dict with person removed.
    """
    if name in embeddings:
        del embeddings[name]
        print(f"[DB] Removed all embeddings for '{name}'.")
    else:
        print(f"[DB] Person '{name}' not found in database.")
    return embeddings


def list_registered_persons(embeddings: dict[str, list[np.ndarray]]) -> list[str]:
    """
    Return a sorted list of all registered person names.

    Args:
        embeddings: The in-memory embedding dict.

    Returns:
        List of names.
    """
    return sorted(embeddings.keys())


# ══════════════════════════════════════════════
# Attendance Log (SQLite)
# ══════════════════════════════════════════════

def init_attendance_db() -> None:
    """
    Initialize the SQLite attendance log database.

    Creates the `recognition_events` table if it doesn't already exist.
    This is safe to call every time the app starts.

    Table schema:
        id         — auto-increment primary key
        name       — recognized person name (or "Unknown")
        timestamp  — ISO 8601 datetime string
        confidence — cosine similarity score (float, 0–1)
        camera_id  — which camera was used (default 0)
    """
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS recognition_events (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT    NOT NULL,
            timestamp  TEXT    NOT NULL,
            confidence REAL    NOT NULL,
            camera_id  INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()
    print(f"[DB] Attendance log initialized → {DB_PATH}")


def log_recognition(
    name: str,
    confidence: float,
    camera_id: int = 0
) -> None:
    """
    Insert a single recognition event into the attendance log.

    Called every time a face is successfully matched (or marked Unknown).
    To avoid log spam, the calling code should throttle how often this
    is called per face (e.g., log at most once every 5 seconds per person).

    Args:
        name:       Recognized name or "Unknown".
        confidence: Cosine similarity score (0.0–1.0).
        camera_id:  Camera index (for multi-camera setups).
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO recognition_events (name, timestamp, confidence, camera_id) VALUES (?, ?, ?, ?)",
        (name, timestamp, float(confidence), camera_id)
    )
    conn.commit()
    conn.close()


def get_recent_logs(n: int = 20) -> list[dict]:
    """
    Retrieve the N most recent recognition events from the attendance log.

    Args:
        n: Number of records to return (most recent first).

    Returns:
        List of dicts, each with keys: id, name, timestamp, confidence, camera_id.
    """
    if not os.path.exists(DB_PATH):
        return []

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Allows dict-style access
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM recognition_events ORDER BY id DESC LIMIT ?",
        (n,)
    )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_attendance_summary(date: Optional[str] = None) -> list[dict]:
    """
    Get a summary of unique persons recognized on a given date.

    Useful for generating attendance reports.

    Args:
        date: Date string in 'YYYY-MM-DD' format.
              Defaults to today if None.

    Returns:
        List of dicts: {name, first_seen, last_seen, occurrences}
    """
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")

    if not os.path.exists(DB_PATH):
        return []

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            name,
            MIN(timestamp) AS first_seen,
            MAX(timestamp) AS last_seen,
            COUNT(*)       AS occurrences
        FROM recognition_events
        WHERE timestamp LIKE ? AND name != 'Unknown'
        GROUP BY name
        ORDER BY first_seen ASC
    """, (f"{date}%",))

    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows
