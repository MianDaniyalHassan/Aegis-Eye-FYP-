"""
Step 1 — Core Detection Loop
Opens camera feed → runs Model A → if accident → runs Model B
This is the heart of AegisEye.
"""

import cv2
import time
from ultralytics import YOLO
from datetime import datetime
from core.buffer import FrameBuffer
from core.severity import compute_severity
from core.blackbox import save_blackbox_clip
from services.alert import send_alert
from services.report import generate_report
import config

COOLDOWN_SECONDS = 30
INFERENCE_SIZE = (320, 240)


def draw_boxes(frame, boxes, names, color, conf_threshold=0.0, scale_x=1.0, scale_y=1.0):
    """Draw bounding boxes with labels on frame, scaling coords back to original size."""
    for box in boxes:
        conf = float(box.conf[0])
        if conf < conf_threshold:
            continue
        class_id = int(box.cls[0])
        label = f"{names[class_id]} {conf:.2f}"
        x1, y1, x2, y2 = box.xyxy[0]
        x1 = int(x1 * scale_x)
        y1 = int(y1 * scale_y)
        x2 = int(x2 * scale_x)
        y2 = int(y2 * scale_y)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
        cv2.putText(frame, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def run_detection_loop(camera: dict):
    """
    Main loop for one camera.
    Called once per camera (each in its own thread for multi-cam).
    """
    model_a = YOLO(config.MODEL_A_PATH)
    model_b = YOLO(config.MODEL_B_PATH)
    buffer = FrameBuffer(max_seconds=config.BUFFER_SECONDS, fps=config.BUFFER_FPS)

    cap = cv2.VideoCapture(camera["url"])
    if not cap.isOpened():
        print(f"[{camera['id']}] ERROR: Cannot open {camera['url']}")
        return

    print(f"[{camera['id']}] Detection loop started on {camera['url']}")
    print("Press 'q' to quit.")
    frame_count = 0
    last_alert_time = 0
    last_results_a = None
    last_results_b = None
    last_scale = (1.0, 1.0)
    last_was_accident = False

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print(f"[{camera['id']}] Stream ended or lost connection.")
            break

        buffer.add(frame)
        frame_count += 1

        # Always show the frame and process GUI events to stay responsive
        display_frame = frame.copy()

        if frame_count % config.FRAME_SKIP == 0:
            # Resize for faster inference
            orig_h, orig_w = frame.shape[:2]
            small = cv2.resize(frame, INFERENCE_SIZE)
            scale_x = orig_w / INFERENCE_SIZE[0]
            scale_y = orig_h / INFERENCE_SIZE[1]
            last_scale = (scale_x, scale_y)

            # ── Run Model A ─────────────────────────────────────
            results_a = model_a(small, verbose=False)
            last_results_a = results_a
            last_results_b = None
            accident_detected = False
            accident_conf = 0.0

            for box in results_a[0].boxes:
                class_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = results_a[0].names[class_id]
                if class_name == "accident" and conf > config.CONFIDENCE_THRESHOLD:
                    accident_detected = True
                    accident_conf = conf

            last_was_accident = accident_detected

            # ── If accident and not in cooldown, run full pipeline ──
            if accident_detected and (time.time() - last_alert_time >= COOLDOWN_SECONDS):
                # ── Run Model B ─────────────────────────────────
                results_b = model_b(small, verbose=False)
                last_results_b = results_b
                vehicles = []
                for box in results_b[0].boxes:
                    conf = float(box.conf[0])
                    if conf >= config.MODEL_B_CONFIDENCE:
                        vclass = results_b[0].names[int(box.cls[0])]
                        vehicles.append(vclass)

                # ── Build event object ──────────────────────────
                last_alert_time = time.time()
                event = {
                    "accident": True,
                    "confidence": accident_conf,
                    "vehicles": list(set(vehicles)),
                    "timestamp": datetime.now().isoformat(),
                    "camera_id": camera["id"],
                    "gps": camera["gps"],
                    "frame": frame,
                }

                print(f"[{camera['id']}] ACCIDENT — conf: {accident_conf:.2f}, vehicles: {event['vehicles']}")

                # ── Severity ────────────────────────────────────
                pre_crash_frames = buffer.get_frames()
                severity = compute_severity(pre_crash_frames, len(vehicles))
                event["severity"] = severity
                print(f"[{camera['id']}] Severity: {severity}")

                # ── Blackbox clip ───────────────────────────────
                clip_path = save_blackbox_clip(pre_crash_frames, output_dir=config.CLIPS_DIR)
                event["clip_path"] = clip_path
                print(f"[{camera['id']}] Blackbox saved: {clip_path}")

                # ── Alert ───────────────────────────────────────
                try:
                    send_alert(event)
                    print(f"[{camera['id']}] Alert sent!")
                except Exception as e:
                    print(f"[{camera['id']}] Alert failed: {e}")

                # ── Report ──────────────────────────────────────
                report_path = generate_report(event, clip_path, output_dir=config.REPORTS_DIR)
                event["report_path"] = report_path
                print(f"[{camera['id']}] Report saved: {report_path}")

        # ── Draw saved boxes on every frame ─────────────────────
        scale_x, scale_y = last_scale
        if last_results_a is not None:
            color = (0, 0, 255) if last_was_accident else (0, 200, 0)
            draw_boxes(display_frame, last_results_a[0].boxes, last_results_a[0].names, color, 0.0, scale_x, scale_y)
        if last_results_b is not None:
            draw_boxes(display_frame, last_results_b[0].boxes, last_results_b[0].names, (0, 255, 255), config.MODEL_B_CONFIDENCE, scale_x, scale_y)

        # Always display and check for quit
        cv2.imshow("AegisEye", display_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[{camera['id']}] Detection loop ended.")
