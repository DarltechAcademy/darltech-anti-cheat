
import cv2
import time
import csv

from pathlib import Path
from datetime import datetime, timezone
from ultralytics import YOLO

# =====================================
# CONFIGURATION
# =====================================

MODEL_PATH = "yolov8n.pt"

CONFIDENCE_THRESHOLD = 0.45
SUSTAINED_DURATION = 1.5
ABSENCE_RESET_TIME = 1.5

# COCO class ID for mobile phone
PHONE_CLASS_ID = 67

# =====================================
# EVENT LOGGING
# =====================================

LOG_FILE = Path(__file__).with_name(
    "phone_detection_events.csv"
)

def log_phone_event(duration, confidence, phone_count):

    file_exists = LOG_FILE.exists()

    with open(LOG_FILE, "a", newline="") as file:

        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "event",
                "duration_seconds",
                "confidence",
                "phone_count"
            ])

        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            "PHONE_DETECTED",
            round(duration, 2),
            round(confidence, 3),
            phone_count
        ])

    print("PHONE DETECTION EVENT RECORDED")

# =====================================
# LOAD YOLO MODEL
# =====================================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("YOLO model loaded successfully")

# =====================================
# OPEN WEBCAM
# =====================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Cannot access webcam")

print("DarlTech Phone Detection Started")
print("Press Q to exit")

# =====================================
# MONITORING VARIABLES
# =====================================

phone_start = None
last_phone_seen = None
event_recorded = False

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Camera capture failed")
            break

        now = time.monotonic()

        # =================================
        # YOLO OBJECT DETECTION
        # =================================

        results = model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            classes=[PHONE_CLASS_ID],
            verbose=False
        )

        result = results[0]

        phone_count = 0
        highest_confidence = 0.0

        # Draw phone detection boxes
        for box in result.boxes:

            phone_count += 1

            confidence = float(box.conf[0])

            highest_confidence = max(
                highest_confidence,
                confidence
            )

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"Mobile Phone: {confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # =================================
        # SUSTAINED DETECTION TRACKING
        # =================================

        if phone_count > 0:

            if phone_start is None:
                phone_start = now

            last_phone_seen = now

            duration = now - phone_start

            if duration >= SUSTAINED_DURATION:

                if not event_recorded:

                    log_phone_event(
                        duration,
                        highest_confidence,
                        phone_count
                    )

                    event_recorded = True

                status = "PHONE DETECTED - REVIEW"
                color = (0, 0, 255)

            else:

                status = f"PHONE DETECTED: {duration:.1f}s"
                color = (0, 165, 255)

        else:

            if (
                last_phone_seen is not None
                and now - last_phone_seen >= ABSENCE_RESET_TIME
            ):

                phone_start = None
                last_phone_seen = None
                event_recorded = False

            status = "NO PHONE DETECTED"
            color = (0, 255, 0)

        # =================================
        # DISPLAY INFORMATION
        # =================================

        cv2.putText(
            frame,
            f"Phones: {phone_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            status,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        cv2.imshow(
            "DarlTech Anti-Cheat - Phone Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    cv2.destroyAllWindows()

    print("Phone detection stopped.")