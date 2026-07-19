"""
AegisEye Configuration
Edit these values for your setup.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Models ──────────────────────────────────────────────────
MODEL_A_PATH = os.path.join(BASE_DIR, "models", "model_A_v2_best.pt")
MODEL_B_PATH = os.path.join(BASE_DIR, "models", "model_B_best.pt")

# ── Detection ───────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.5   # minimum confidence for Model A
MODEL_B_CONFIDENCE = 0.3     # minimum confidence for Model B vehicle detection
FRAME_SKIP = 15              # process every Nth frame (15 = ~2fps from 30fps source)
BUFFER_SECONDS = 10          # seconds of pre-crash footage to keep
BUFFER_FPS = 30              # frames per second of source video

# ── Camera(s) ───────────────────────────────────────────────
CAMERAS = [
    {
        "id": "cam_01",
        "url": os.path.join(BASE_DIR, "test_videos", "sample.mp4"),
        "gps": {"lat": 31.5204, "lng": 74.3587},
    },
    # Add more cameras here:
    # {
    #     "id": "cam_02",
    #     "url": "rtsp://192.168.1.11/stream",
    #     "gps": {"lat": 31.53, "lng": 74.36},
    # },
]

# ── Twilio (Emergency Alerts) ──────────────────────────────
TWILIO_SID = "your_account_sid"         # from twilio.com/console
TWILIO_TOKEN = "your_auth_token"        # from twilio.com/console
TWILIO_FROM = "+1234567890"             # your Twilio phone number
EMERGENCY_TO = "+923001234567"          # who gets the SMS (for demo)

# ── Output Directories ─────────────────────────────────────
CLIPS_DIR = os.path.join(BASE_DIR, "clips")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
