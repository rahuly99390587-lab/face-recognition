"""
modules/face_detection.py
==========================
Face Detection Layer — locates faces in a video frame.

Strategy:
  Primary  → DeepFace.extract_faces() using the RetinaFace backend.
             RetinaFace is highly accurate for small/angled faces and
             includes built-in landmark detection.
  Fallback → OpenCV Haar Cascade (very fast, less accurate) used
             when DeepFace is slow or a faster-but-rougher detect
             pass is needed (e.g., for thumbnail streaming).

Why not dlib?
  dlib requires compilation from source on Apple Silicon and often fails
  on Python 3.10+. DeepFace provides equally accurate alternatives with
  zero compilation pain.

Output format:
  Each detected face is returned as a dict:
  {
    "face":       np.ndarray  — BGR face crop,
    "region":     dict        — {"x", "y", "w", "h"} bounding box,
    "confidence": float       — detection confidence (0–1)
  }
"""

import os
import cv2
import numpy as np
from typing import Optional

# ──────────────────────────────────────────────
# Haar Cascade (fallback)
# ──────────────────────────────────────────────
# OpenCV ships the cascade XML with the package — no extra download needed.
_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_haar_cascade: Optional[cv2.CascadeClassifier] = None


def _get_haar_cascade() -> cv2.CascadeClassifier:
    """Lazy-load the Haar cascade (singleton)."""
    global _haar_cascade
    if _haar_cascade is None:
        _haar_cascade = cv2.CascadeClassifier(_CASCADE_PATH)
        if _haar_cascade.empty():
            raise RuntimeError(
                f"Failed to load Haar cascade from: {_CASCADE_PATH}"
            )
    return _haar_cascade


# ──────────────────────────────────────────────
# DeepFace detection wrapper
# ──────────────────────────────────────────────

def detect_faces_deepface(
    frame: np.ndarray,
    detector_backend: str = "retinaface",
    enforce_detection: bool = False
) -> list[dict]:
    """
    Detect faces using DeepFace's built-in detector.

    DeepFace supports several backends: 'opencv', 'ssd', 'mtcnn',
    'retinaface', 'mediapipe'. RetinaFace gives the best accuracy;
    MTCNN is a good speed/accuracy balance; 'opencv' is fastest.

    Args:
        frame:             BGR numpy array (from OpenCV).
        detector_backend:  Which backend to use.
        enforce_detection: If True, raises an error when no face is found.
                           Set to False for real-time use to avoid crashes.

    Returns:
        List of face dicts: [{"face": np.ndarray, "region": dict, "confidence": float}]
        Returns an empty list if no face is detected.
    """
    # Lazy import DeepFace — its import takes ~2 s on first run due to TF loading.
    # Subsequent calls are instant.
    from deepface import DeepFace

    try:
        results = DeepFace.extract_faces(
            img_path=frame,
            detector_backend=detector_backend,
            enforce_detection=enforce_detection,
            align=True,           # Align face to canonical pose for better embeddings
            anti_spoofing=False,  # Set True to enable liveness detection (slower)
        )
    except Exception as exc:
        # No faces found or model error — silently return empty list
        return []

    faces = []
    for r in results:
        face_img = r.get("face")
        region   = r.get("facial_area", {})
        conf     = r.get("confidence", 1.0)

        # DeepFace returns face_img as float32 in [0,1] → convert back to uint8 BGR
        if face_img is not None and face_img.dtype != np.uint8:
            face_img = (face_img * 255).clip(0, 255).astype(np.uint8)

        # DeepFace uses "x","y","w","h" keys in facial_area
        faces.append({
            "face":       face_img,
            "region":     {
                "x": region.get("x", 0),
                "y": region.get("y", 0),
                "w": region.get("w", 0),
                "h": region.get("h", 0),
            },
            "confidence": float(conf),
        })

    return faces


def detect_faces_haar(
    frame: np.ndarray,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: tuple = (60, 60)
) -> list[dict]:
    """
    Detect faces using OpenCV Haar Cascade (fast but less accurate).

    Use this as a fallback or in conditions where latency is critical.
    Does NOT perform face alignment.

    Args:
        frame:         BGR numpy array.
        scale_factor:  How much the image size is reduced at each image scale.
        min_neighbors: How many neighbors each candidate rectangle should have.
        min_size:      Minimum possible object size. Smaller faces are ignored.

    Returns:
        List of face dicts (same format as detect_faces_deepface).
        The "face" crop is a BGR sub-image of the original frame.
        Confidence is set to 1.0 (Haar doesn't produce a confidence score).
    """
    cascade = _get_haar_cascade()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    detections = cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    faces = []
    if len(detections) == 0:
        return faces

    for (x, y, w, h) in detections:
        face_crop = frame[y:y + h, x:x + w]
        faces.append({
            "face":       face_crop,
            "region":     {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
            "confidence": 1.0,
        })

    return faces


# ──────────────────────────────────────────────
# Primary Entry Point
# ──────────────────────────────────────────────

def detect_faces(
    frame: np.ndarray,
    use_deepface: bool = True,
    detector_backend: str = "retinaface"
) -> list[dict]:
    """
    Detect all faces in a video frame.

    This is the main function called by the recognition pipeline.
    It tries DeepFace first (if enabled), then falls back to Haar
    if DeepFace returns nothing.

    Args:
        frame:            BGR numpy array from OpenCV.
        use_deepface:     If False, skip directly to Haar cascade.
        detector_backend: Which DeepFace backend to use.

    Returns:
        List of detected face dicts (may be empty if no faces found).
    """
    if use_deepface:
        faces = detect_faces_deepface(frame, detector_backend=detector_backend)
        if faces:
            return faces
        # Fall through to Haar if DeepFace finds nothing
        # (e.g., partially-visible faces, unusual angles)

    return detect_faces_haar(frame)
