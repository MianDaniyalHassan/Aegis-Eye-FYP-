"""
Step 3 — Severity Engine (F3)
Uses OpenCV optical flow on pre-crash frames to estimate severity.
NOT a model — just math on pixel motion.
"""

import cv2
import numpy as np


def compute_severity(pre_crash_frames: list, vehicle_count: int) -> str:
    """
    Analyzes frames before the crash using optical flow.

    Args:
        pre_crash_frames: list of frames (numpy arrays) from the rolling buffer
        vehicle_count: number of vehicles detected by Model B

    Returns:
        "Low", "Medium", or "High"
    """
    if len(pre_crash_frames) < 2:
        return "Low"

    # Sample frames (don't process all 300 — too slow)
    step = max(1, len(pre_crash_frames) // 30)  # analyze ~30 frame pairs
    sampled = pre_crash_frames[::step]

    speeds = []
    for i in range(1, len(sampled)):
        prev_gray = cv2.cvtColor(sampled[i - 1], cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(sampled[i], cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        avg_speed = float(np.mean(magnitude))
        speeds.append(avg_speed)

    max_speed = max(speeds) if speeds else 0

    # ── Scoring ─────────────────────────────────────────
    score = 0

    # Speed component
    if max_speed > 15:
        score += 3      # high speed
    elif max_speed > 8:
        score += 2      # moderate speed
    else:
        score += 1      # low speed

    # Vehicle count component
    score += min(vehicle_count, 3)

    # ── Map to severity level ───────────────────────────
    if score >= 5:
        return "High"
    elif score >= 3:
        return "Medium"
    else:
        return "Low"
