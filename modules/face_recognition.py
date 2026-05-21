"""
modules/face_recognition.py
============================
Face Encoding & Recognition Layer.

Responsibilities:
  1. Generate face embeddings — turn a face image into a 512-dim vector
     using Facenet512 via DeepFace.
  2. Compare a live embedding against all stored embeddings for every
     registered person.
  3. Return the best match name + confidence score, or "Unknown" if
     no match exceeds the similarity threshold.

Why Facenet512?
  - State-of-the-art accuracy for face verification.
  - 512-dimensional embeddings are compact yet highly discriminative.
  - Works well on Apple Silicon via tensorflow-macos.

Why cosine similarity?
  Cosine similarity measures the *angle* between two embedding vectors,
  making it invariant to lighting-induced magnitude differences.
  A cosine similarity of 1.0 means identical vectors; 0.0 means orthogonal.
  In practice, same-person embeddings score > 0.60, different-person < 0.40.
"""

import numpy as np
from typing import Optional

# ──────────────────────────────────────────────
# Configuration Constants
# ──────────────────────────────────────────────

# Facenet512 produces 512-dimensional embeddings.
# Other options: "VGG-Face" (4096-dim), "ArcFace" (512-dim), "Dlib" (128-dim)
MODEL_NAME = "Facenet512"

# Cosine similarity threshold.
# Score >= THRESHOLD → recognized as that person.
# Score <  THRESHOLD → marked "Unknown".
# 0.68 is a strong default for Facenet512 (tune based on your test set).
SIMILARITY_THRESHOLD = 0.68

# Whether to use the GPU (tensorflow-metal) for embedding generation.
# Set to False if you hit memory issues; CPU is fast enough for real-time.
USE_GPU = True


# ──────────────────────────────────────────────
# Model Preloading
# ──────────────────────────────────────────────

_model_loaded = False


def preload_model() -> None:
    """
    Pre-warm the DeepFace model at startup.

    DeepFace downloads model weights on first use (~200 MB) and
    caches them in ~/.deepface/weights/. Subsequent runs load from cache.
    Call this once during app initialization to avoid a ~3-second delay
    on the first recognition request.
    """
    global _model_loaded
    if _model_loaded:
        return

    from deepface import DeepFace
    print(f"[Recognition] Pre-loading {MODEL_NAME} model (first run may download weights)...")
    try:
        DeepFace.build_model(MODEL_NAME)
        _model_loaded = True
        print(f"[Recognition] {MODEL_NAME} model ready.")
    except Exception as exc:
        print(f"[Recognition] Warning: Model pre-load failed: {exc}")
        print("[Recognition] Will attempt lazy-load on first use.")


# ──────────────────────────────────────────────
# Embedding Generation
# ──────────────────────────────────────────────

def generate_embedding(face_img: np.ndarray) -> Optional[np.ndarray]:
    """
    Convert a face image into a 512-dimensional embedding vector.

    The embedding is a compressed, numerical representation of a person's
    facial features. Similar faces produce similar (high cosine similarity)
    embedding vectors.

    Args:
        face_img: BGR numpy array of the face crop. Should be at least
                  60×60 pixels. Larger is better (160×160 is ideal).

    Returns:
        512-dim float32 numpy array, or None if extraction fails.
    """
    from deepface import DeepFace

    try:
        results = DeepFace.represent(
            img_path=face_img,
            model_name=MODEL_NAME,
            enforce_detection=False,  # Skip internal detection (we already detected)
            detector_backend="skip",   # We pass a pre-cropped face
            align=False,              # Already aligned during detection
            normalization="Facenet2018",  # Correct normalization for Facenet512
        )

        if not results:
            return None

        # DeepFace.represent returns a list of dicts; take the first result
        embedding = results[0].get("embedding")
        if embedding is None:
            return None

        return np.array(embedding, dtype=np.float32)

    except Exception as exc:
        print(f"[Recognition] Embedding error: {exc}")
        return None


# ──────────────────────────────────────────────
# Similarity Comparison
# ──────────────────────────────────────────────

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute the cosine similarity between two embedding vectors.

    Cosine similarity = dot(a, b) / (||a|| × ||b||)
    Range: -1.0 (opposite) to 1.0 (identical). For face embeddings,
    values are typically in [0.0, 1.0].

    Args:
        vec_a: First embedding vector (512-dim float32).
        vec_b: Second embedding vector (512-dim float32).

    Returns:
        Cosine similarity score as a float in [0.0, 1.0].
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def best_match_for_person(
    live_embedding: np.ndarray,
    stored_embeddings: list[np.ndarray]
) -> float:
    """
    Find the maximum cosine similarity between a live embedding and
    all stored embeddings for a single person.

    Storing multiple embeddings per person (different angles, lighting)
    and taking the MAX similarity gives better recall without sacrificing precision.

    Args:
        live_embedding:     512-dim embedding from the current frame.
        stored_embeddings:  List of stored 512-dim embeddings for one person.

    Returns:
        Best (maximum) similarity score for this person.
    """
    if not stored_embeddings:
        return 0.0

    scores = [cosine_similarity(live_embedding, stored) for stored in stored_embeddings]
    return max(scores)


# ──────────────────────────────────────────────
# Recognition — Main Entry Point
# ──────────────────────────────────────────────

def recognize_face(
    face_img: np.ndarray,
    embeddings_db: dict[str, list[np.ndarray]],
    threshold: float = SIMILARITY_THRESHOLD
) -> tuple[str, float]:
    """
    Recognize a face by comparing its embedding against the database.

    Pipeline:
      1. Generate embedding from face_img.
      2. For each person in the database, compute best cosine similarity.
      3. If the best score >= threshold, return that person's name.
      4. Otherwise, return ("Unknown", best_score).

    Args:
        face_img:      BGR numpy array of the face crop.
        embeddings_db: Dict mapping name → list of stored embeddings.
        threshold:     Minimum similarity score to consider a match.

    Returns:
        Tuple of (name: str, confidence: float).
        name is the recognized person's name, or "Unknown".
        confidence is the best cosine similarity score found (0–1).
    """
    if not embeddings_db:
        return "Unknown", 0.0

    # Step 1: Generate embedding for the live face
    live_embedding = generate_embedding(face_img)
    if live_embedding is None:
        return "Unknown", 0.0

    # Step 2: Compare against every registered person
    best_name  = "Unknown"
    best_score = 0.0

    for person_name, stored_embeddings in embeddings_db.items():
        score = best_match_for_person(live_embedding, stored_embeddings)

        if score > best_score:
            best_score = score
            best_name  = person_name

    # Step 3: Apply threshold
    if best_score < threshold:
        return "Unknown", best_score

    return best_name, best_score


# ──────────────────────────────────────────────
# Batch Registration Helper
# ──────────────────────────────────────────────

def generate_embeddings_from_images(
    image_paths: list[str],
    verbose: bool = True
) -> list[np.ndarray]:
    """
    Generate embeddings for a list of image file paths.

    Used during face registration to encode multiple reference images
    of the same person in one batch call.

    Args:
        image_paths: List of absolute paths to image files.
        verbose:     If True, print progress information.

    Returns:
        List of successfully generated 512-dim embedding vectors.
        Images that fail to produce an embedding are skipped.
    """
    import cv2
    from tqdm import tqdm

    embeddings = []
    iterator = tqdm(image_paths, desc="Generating embeddings") if verbose else image_paths

    for path in iterator:
        img = cv2.imread(path)
        if img is None:
            print(f"[Registration] Warning: Could not read image: {path}")
            continue

        embedding = generate_embedding(img)
        if embedding is not None:
            embeddings.append(embedding)
        else:
            if verbose:
                print(f"[Registration] Warning: No face found in {path}")

    if verbose:
        print(f"[Registration] Generated {len(embeddings)}/{len(image_paths)} embeddings.")

    return embeddings
