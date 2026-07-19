"""
Step 4 — Digital Blackbox (F4)
Dumps the rolling buffer to an MP4 file when accident detected.
Gives you a 10-second pre-crash clip automatically.
"""

import cv2
import os
from datetime import datetime


def save_blackbox_clip(frames: list, output_dir: str = "clips/", fps: int = 30) -> str:
    """
    Saves a list of frames to an MP4 video file.

    Args:
        frames: list of numpy array frames from the buffer
        output_dir: directory to save clips
        fps: frames per second for the output video

    Returns:
        path to the saved MP4 file
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"blackbox_{timestamp}.mp4")

    if not frames:
        print("WARNING: No frames in buffer to save.")
        return ""

    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        filename,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    for frame in frames:
        writer.write(frame)

    writer.release()
    return filename
