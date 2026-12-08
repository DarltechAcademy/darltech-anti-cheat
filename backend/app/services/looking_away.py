
import cv2
import mediapipe as mp
import numpy as np
import time
import csv
from pathlib import Path
from datetime import datetime, timezone

# =====================================
# CONFIGURATION
# =====================================

YAW_THRESHOLD = 20
PITCH_THRESHOLD = 20

SUSTAINED_DURATION = 5
EVENT_COOLDOWN = 15

# =====================================
# EVENT LOGGING
# =====================================

LOG_FILE = Path(__file__).with_name(
    "looking_away_events.csv"
)

def log_event(duration, reason):
    file_exists = LOG_FILE.exists()

    with open(LOG_FILE, "a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "event",
                "duration_seconds",
                "reason"
            ])

        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            "LOOKING_AWAY",
            round(duration, 2),
            reason
        ])

    print(f"EVENT RECORDED: {reason} ({duration:.1f}s)")


# =====================================
# MEDIAPIPE INITIALIZATION
# =====================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

landmark_indices = [1, 152, 33, 263, 61, 291]

model_points = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)


# =====================================
# MONITORING VARIABLES
# =====================================

away_start = None
last_event_time = 0
event_recorded = False

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Cannot access webcam")

print("DarlTech Looking-Away Monitoring Started")
print("Press Q to exit")


# =====================================
# MAIN MONITORING LOOP
# =====================================

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Camera capture failed")
            break

        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        results = face_mesh.process(rgb_frame)

        status = "NO FACE DETECTED"
        color = (0, 0, 255)

        now = time.monotonic()

        if results.multi_face_landmarks:

            landmarks = results.multi_face_landmarks[0]

            image_points = []

            for index in landmark_indices:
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

            distortion = np.zeros((4, 1))

            success_pose, rotation_vector, translation_vector = (
                cv2.solvePnP(
                    model_points,
                    image_points,
                    camera_matrix,
                    distortion,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
            )

            if success_pose:

                rotation_matrix, _ = cv2.Rodrigues(
                    rotation_vector
                )

                angles = cv2.RQDecomp3x3(
                    rotation_matrix
                )[0]

                pitch = angles[0]
                yaw = angles[1]
                roll = angles[2]

                # Determine whether candidate
                # is looking away from the screen.

                reason = None

                if abs(yaw) > YAW_THRESHOLD:
                    reason = "HEAD TURNED"

                elif abs(pitch) > PITCH_THRESHOLD:
                    reason = "HEAD LOOKING UP/DOWN"

                if reason:

                    if away_start is None:
                        away_start = now

                    duration = now - away_start

                    status = f"LOOKING AWAY: {duration:.1f}s"
                    color = (0, 165, 255)

                    # Record only after sustained movement.
                    if (
                        duration >= SUSTAINED_DURATION
                        and not event_recorded
                        and now - last_event_time >= EVENT_COOLDOWN
                    ):

                        log_event(duration, reason)

                        last_event_time = now
                        event_recorded = True

                        status = "REVIEW EVENT RECORDED"
                        color = (0, 0, 255)

                else:

                    away_start = None
                    event_recorded = False

                    status = "FACING SCREEN"
                    color = (0, 255, 0)

                # Display head orientation
                cv2.putText(
                    frame,
                    f"Yaw: {yaw:.1f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Pitch: {pitch:.1f}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Roll: {roll:.1f}",
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Events: {1 if event_recorded else 0}",
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

        else:

            # Reset timer when face disappears.
            away_start = None
            event_recorded = False

        # Display monitoring status
        cv2.putText(
            frame,
            status,
            (20, height - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        cv2.imshow(
            "DarlTech - Looking Away Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    face_mesh.close()
    cv2.destroyAllWindows()

    print("Looking-away monitoring stopped.")
