"""
utils/helper_functions.py
=========================
Utility functions used across the face recognition system:
  - Frame preprocessing (resize, normalize)
  - Visual output (bounding boxes, labels, FPS counter)
  - Logging helpers
"""

import cv2
import numpy as np
import time
from datetime import datetime


# ──────────────────────────────────────────────
# Frame Utilities
# ──────────────────────────────────────────────

def resize_frame(frame: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """
    Resize a video frame by a scale factor.

    Scaling down (e.g. 0.5) before running detection halves the pixel count,
    significantly speeding up inference without losing much accuracy.

    Args:
        frame: Original BGR frame from OpenCV.
        scale: Fraction to scale by (0.5 = half size).

    Returns:
        Resized frame as a numpy array.
    """
    if scale == 1.0:
        return frame
    width = int(frame.shape[1] * scale)
    height = int(frame.shape[0] * scale)
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def preprocess_face(face_img: np.ndarray, target_size: tuple = (160, 160)) -> np.ndarray:
    """
    Normalize a face crop for model input.

    Resizes to the model's expected input size and converts to float32
    in the [0, 1] range. Facenet512 expects (160, 160) inputs.

    Args:
        face_img: BGR face crop as numpy array.
        target_size: Target (width, height) for the model.

    Returns:
        Preprocessed face as a float32 numpy array.
    """
    resized = cv2.resize(face_img, target_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized


# ──────────────────────────────────────────────
# Visual Output Utilities
# ──────────────────────────────────────────────

# Color palette for bounding boxes — cycling through different colors for multiple faces
_BOX_COLORS = [
    (0, 255, 120),   # green-cyan (known)
    (0, 191, 255),   # deep sky blue
    (255, 165, 0),   # orange
    (180, 0, 255),   # purple
]
_UNKNOWN_COLOR = (0, 0, 255)   # Red for unknown faces
_TEXT_BG_COLOR = (20, 20, 20)  # Dark background behind text


def draw_face_box(
    frame: np.ndarray,
    region: dict,
    name: str,
    confidence: float,
    face_index: int = 0
) -> np.ndarray:
    """
    Draw a bounding box and name label over a detected face on the frame.

    The box color is green for known faces, red for unknowns.
    A semi-transparent filled rectangle is drawn behind the name text for readability.

    Args:
        frame:       The full BGR video frame (will be modified in-place).
        region:      Dict with keys 'x', 'y', 'w', 'h' (face bounding box).
        name:        Recognized name or "Unknown".
        confidence:  Similarity score (0–1); higher = more similar.
        face_index:  Index of the face in the frame (for color cycling).

    Returns:
        Frame with annotations drawn on it.
    """
    x = region.get("x", 0)
    y = region.get("y", 0)
    w = region.get("w", 0)
    h = region.get("h", 0)

    # Choose color based on whether the face is recognized
    if name.lower() == "unknown":
        box_color = _UNKNOWN_COLOR
    else:
        box_color = _BOX_COLORS[face_index % len(_BOX_COLORS)]

    # Draw bounding box (2px thickness)
    cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)

    # Build the label string
    label = f"{name}  ({confidence:.0%})"

    # Calculate text size so we can draw a background rectangle
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    # Filled rectangle behind text (sits just above the bounding box)
    label_y = max(y - 10, text_h + 10)
    cv2.rectangle(
        frame,
        (x, label_y - text_h - baseline - 4),
        (x + text_w + 4, label_y + baseline - 4),
        box_color,
        cv2.FILLED
    )

    # Draw text in dark color over the colored background
    cv2.putText(
        frame, label,
        (x + 2, label_y - baseline - 2),
        font, font_scale,
        (10, 10, 10),   # near-black text
        thickness,
        cv2.LINE_AA
    )

    return frame


def display_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    """
    Overlay a real-time FPS counter in the top-left corner of the frame.

    Args:
        frame: BGR video frame.
        fps:   Current frames-per-second value.

    Returns:
        Frame with FPS counter drawn on it.
    """
    label = f"FPS: {fps:.1f}"
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Semi-transparent background pill
    cv2.rectangle(frame, (8, 8), (110, 36), (20, 20, 20), cv2.FILLED)
    cv2.putText(frame, label, (14, 28), font, 0.65, (0, 255, 120), 1, cv2.LINE_AA)
    return frame


def display_status(frame: np.ndarray, message: str, color=(200, 200, 200)) -> np.ndarray:
    """
    Display a status message at the bottom of the frame (e.g., 'Press Q to quit').

    Args:
        frame:   BGR video frame.
        message: Text to display.
        color:   BGR tuple for text color.

    Returns:
        Annotated frame.
    """
    h = frame.shape[0]
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(frame, (0, h - 36), (frame.shape[1], h), (20, 20, 20), cv2.FILLED)
    cv2.putText(frame, message, (10, h - 10), font, 0.55, color, 1, cv2.LINE_AA)
    return frame


# ──────────────────────────────────────────────
# Coordinate Scaling
# ──────────────────────────────────────────────

def scale_region(region: dict, scale: float) -> dict:
    """
    Scale bounding box coordinates back to the original frame size.

    When we resize a frame for faster detection, the bounding box coordinates
    are relative to the *small* frame. We need to scale them up to draw
    correctly on the *original* full-size frame.

    Args:
        region: Dict with keys 'x', 'y', 'w', 'h'.
        scale:  The same scale factor used in resize_frame().

    Returns:
        New region dict with coordinates scaled back up.
    """
    if scale == 1.0:
        return region

    inv = 1.0 / scale
    return {
        "x": int(region.get("x", 0) * inv),
        "y": int(region.get("y", 0) * inv),
        "w": int(region.get("w", 0) * inv),
        "h": int(region.get("h", 0) * inv),
    }


# ──────────────────────────────────────────────
# Timing
# ──────────────────────────────────────────────

class FPSCounter:
    """
    Rolling FPS counter using a sliding window of frame timestamps.

    More accurate than simple frame-delta because it averages over
    the last N frames, smoothing out per-frame spikes.

    Usage:
        fps_counter = FPSCounter(window=30)
        while True:
            # ... process frame ...
            fps = fps_counter.tick()
    """

    def __init__(self, window: int = 30):
        """
        Args:
            window: Number of recent frames to average over.
        """
        self.window = window
        self._timestamps: list[float] = []

    def tick(self) -> float:
        """
        Record a new frame timestamp and return the current FPS.

        Returns:
            Current FPS as a float (0.0 until at least 2 frames are recorded).
        """
        now = time.monotonic()
        self._timestamps.append(now)

        # Keep only the last `window` timestamps
        if len(self._timestamps) > self.window:
            self._timestamps.pop(0)

        if len(self._timestamps) < 2:
            return 0.0

        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed == 0:
            return 0.0

        return (len(self._timestamps) - 1) / elapsed


def current_timestamp() -> str:
    """Return current local datetime as a formatted string for logging."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
