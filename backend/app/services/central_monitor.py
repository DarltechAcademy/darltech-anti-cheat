
import cv2
import time
import csv
import mediapipe as mp
import numpy as np

from pathlib import Path
from datetime import datetime, timezone
from ultralytics import YOLO

# ==========================================
# DARLTECH ANTI-CHEAT
# CENTRAL MONITORING ENGINE
# ==========================================

CAMERA_INDEX = 0

PHONE_CONFIDENCE = 0.45
PHONE_CLASS_ID = 67

PHONE_SUSTAINED_DURATION = 1.5
LOOKING_AWAY_DURATION = 5.0

YAW_THRESHOLD = 20
PITCH_THRESHOLD = 20

EVENT_COOLDOWN = 15

BASE_DIR = Path(__file__).resolve().parent

EVENT_LOG = BASE_DIR / "central_monitor_events.csv"

MODEL_PATH = Path.cwd() / "yolov8n.pt"

if not MODEL_PATH.exists():
    MODEL_PATH = Path(__file__).resolve().parents[3] / "yolov8n.pt"

# ==========================================
# CENTRAL EVENT LOGGER
# ==========================================

last_event_times = {}

def log_event(
    event,
    duration=0,
    reason="",
    confidence=0,
    count=0
):
    now = time.monotonic()

    if now - last_event_times.get(event, 0) < EVENT_COOLDOWN:
        return

    file_exists = EVENT_LOG.exists()

    with open(EVENT_LOG, "a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "event",
                "duration_seconds",
                "reason",
                "confidence",
                "count"
            ])

        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            event,
            round(duration, 2),
            reason,
            round(confidence, 3),
            count
        ])

    last_event_times[event] = now

    print(f"[EVENT] {event}: {reason}")

# ==========================================
# FACE DETECTION INITIALIZATION
# ==========================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Face detection model failed to load")

# ==========================================
# MEDIAPIPE INITIALIZATION
# ==========================================

face_mesh = None
HEAD_POSE_AVAILABLE = False

try:
    if hasattr(mp, "solutions"):
        face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        HEAD_POSE_AVAILABLE = True

except Exception as error:
    print(f"[WARNING] Head pose unavailable: {error}")

if not HEAD_POSE_AVAILABLE:
    print(
        "[WARNING] MediaPipe Face Mesh is unavailable. "
        "Head-pose and looking-away monitoring are disabled."
    )

# ==========================================
# HEAD POSE CONFIGURATION
# ==========================================

MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)

LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]

# ==========================================
# YOLO PHONE DETECTION INITIALIZATION
# ==========================================

print("[SYSTEM] Loading YOLO phone detection model...")

phone_model = YOLO(str(MODEL_PATH))

print("[SYSTEM] YOLO model loaded successfully")

# ==========================================
# MONITORING VARIABLES
# ==========================================

away_start = None

phone_start = None
last_phone_seen = None

current_status = "INITIALIZING"

monitoring_active = False

# ==========================================
# CENTRAL MONITORING ENGINE
# ==========================================

def start_monitoring():

    global away_start
    global phone_start
    global last_phone_seen
    global current_status
    global monitoring_active

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError("Cannot access webcam")

    monitoring_active = True

    log_event(
        "MONITORING_STARTED",
        reason="Central monitoring engine initialized"
    )

    print("\n===================================")
    print("DARLTECH ANTI-CHEAT")
    print("CENTRAL MONITORING ENGINE STARTED")
    print("Press Q to stop monitoring")
    print("===================================\n")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("[ERROR] Camera frame unavailable")
                break

            now = time.monotonic()

            height, width = frame.shape[:2]

            statuses = []

            # ==================================
            # 1. CANDIDATE PRESENCE
            # ==================================

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(40, 40)
            )

            face_count = len(faces)

            for (x, y, w, h) in faces:

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

            if face_count == 0:

                statuses.append("NO CANDIDATE")

                log_event(
                    "CANDIDATE_ABSENT",
                    reason="No face detected"
                )

            elif face_count == 1:

                statuses.append("CANDIDATE PRESENT")

            else:

                statuses.append("MULTIPLE FACES")

                log_event(
                    "MULTIPLE_FACES",
                    reason="More than one face detected",
                    count=face_count
                )

            # ==================================
            # 2. HEAD POSE AND LOOKING AWAY
            # ==================================

            head_status = "UNAVAILABLE"

            if HEAD_POSE_AVAILABLE and face_count > 0:

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                results = face_mesh.process(rgb_frame)

                if results.multi_face_landmarks:

                    landmarks = results.multi_face_landmarks[0]

                    image_points = []

                    for index in LANDMARK_INDICES:

                        landmark = landmarks.landmark[index]

                        image_points.append((
                            landmark.x * width,
                            landmark.y * height
                        ))

                    image_points = np.array(
                        image_points,
                        dtype=np.float64
                    )

                    focal_length = width

                    camera_matrix = np.array([
                        [focal_length, 0, width / 2],
                        [0, focal_length, height / 2],
                        [0, 0, 1]
                    ], dtype=np.float64)

                    distortion = np.zeros(
                        (4, 1),
                        dtype=np.float64
                    )

                    pose_success, rotation_vector, translation_vector = (
                        cv2.solvePnP(
                            MODEL_POINTS,
                            image_points,
                            camera_matrix,
                            distortion,
                            flags=cv2.SOLVEPNP_ITERATIVE
                        )
                    )

                    if pose_success:

                        rotation_matrix, _ = cv2.Rodrigues(
                            rotation_vector
                        )

                        angles = cv2.RQDecomp3x3(
                            rotation_matrix
                        )[0]

                        pitch = angles[0]
                        yaw = angles[1]
                        roll = angles[2]

                        cv2.putText(
                            frame,
                            f"Yaw: {yaw:.1f} Pitch: {pitch:.1f}",
                            (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 255, 255),
                            2
                        )

                        reason = None

                        if abs(yaw) > YAW_THRESHOLD:
                            reason = "HEAD TURNED"

                        elif abs(pitch) > PITCH_THRESHOLD:
                            reason = "HEAD LOOKING UP/DOWN"

                        if reason:

                            if away_start is None:
                                away_start = now

                            away_duration = now - away_start

                            head_status = (
                                f"LOOKING AWAY: "
                                f"{away_duration:.1f}s"
                            )

                            statuses.append(head_status)

                            if away_duration >= LOOKING_AWAY_DURATION:

                                log_event(
                                    "LOOKING_AWAY",
                                    duration=away_duration,
                                    reason=reason
                                )

                        else:

                            away_start = None

                            head_status = "FACING SCREEN"

                            statuses.append(head_status)

                else:

                    away_start = None
                    head_status = "FACE LANDMARKS UNAVAILABLE"

            elif not HEAD_POSE_AVAILABLE:

                statuses.append("HEAD POSE UNAVAILABLE")

            # ==================================
            # 3. MOBILE PHONE DETECTION
            # ==================================

            phone_results = phone_model.predict(
                source=frame,
                conf=PHONE_CONFIDENCE,
                classes=[PHONE_CLASS_ID],
                verbose=False
            )

            phone_boxes = phone_results[0].boxes

            phone_count = 0
            highest_confidence = 0.0

            if phone_boxes is not None:

                for box in phone_boxes:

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

                    cv2.putText(
                        frame,
                        f"PHONE: {confidence:.2f}",
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

            if phone_count > 0:

                if phone_start is None:
                    phone_start = now

                last_phone_seen = now

                phone_duration = now - phone_start

                if phone_duration >= PHONE_SUSTAINED_DURATION:

                    statuses.append("PHONE DETECTED - REVIEW")

                    log_event(
                        "PHONE_DETECTED",
                        duration=phone_duration,
                        reason="Sustained mobile phone detection",
                        confidence=highest_confidence,
                        count=phone_count
                    )

                else:

                    statuses.append("PHONE DETECTED")

            else:

                if (
                    last_phone_seen is not None
                    and now - last_phone_seen >= 1.5
                ):

                    phone_start = None
                    last_phone_seen = None

                statuses.append("NO PHONE")

            # ==================================
            # 4. CENTRAL MONITORING STATUS
            # ==================================

            if face_count == 0:

                current_status = "CANDIDATE NOT PRESENT"
                status_color = (0, 0, 255)

            elif face_count > 1:

                current_status = "MULTIPLE FACES - REVIEW"
                status_color = (0, 165, 255)

            elif (
                phone_count > 0
                and phone_start is not None
                and now - phone_start >= PHONE_SUSTAINED_DURATION
            ):

                current_status = "POTENTIAL VIOLATION - REVIEW"
                status_color = (0, 0, 255)

            elif (
                away_start is not None
                and now - away_start >= LOOKING_AWAY_DURATION
            ):

                current_status = "LOOKING AWAY - REVIEW"
                status_color = (0, 0, 255)

            else:

                current_status = "MONITORING ACTIVE"
                status_color = (0, 255, 0)

            # ==================================
            # 5. DISPLAY MONITORING INFORMATION
            # ==================================

            cv2.putText(
                frame,
                f"Faces: {face_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Phones: {phone_count}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                current_status,
                (20, height - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_color,
                2
            )

            cv2.imshow(
                "DarlTech Anti-Cheat - Central Monitoring",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        monitoring_active = False

        camera.release()

        if face_mesh is not None:
            face_mesh.close()

        cv2.destroyAllWindows()

        log_event(
            "MONITORING_STOPPED",
            reason="Central monitoring engine stopped"
        )

        current_status = "MONITORING STOPPED"

        print("\n[DARLTECH] Monitoring stopped.")

# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    start_monitoring()