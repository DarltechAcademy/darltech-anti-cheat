
import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# 3D reference face model points
model_points = np.array([
    (0.0, 0.0, 0.0),           # Nose tip
    (0.0, -330.0, -65.0),      # Chin
    (-225.0, 170.0, -135.0),   # Left eye corner
    (225.0, 170.0, -135.0),    # Right eye corner
    (-150.0, -150.0, -125.0),  # Left mouth corner
    (150.0, -150.0, -125.0)    # Right mouth corner
], dtype=np.float64)

# Corresponding Face Mesh landmark indices
landmark_indices = [1, 152, 33, 263, 61, 291]

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Cannot access webcam")

print("DarlTech Head Pose Detection Started")
print("Press Q to exit")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Camera frame unavailable")
            break

        height, width = frame.shape[:2]

        # Convert frame for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = face_mesh.process(rgb_frame)

        status = "NO FACE DETECTED"
        color = (0, 0, 255)

        if results.multi_face_landmarks:

            face_landmarks = results.multi_face_landmarks[0]

            # Extract selected facial landmarks
            image_points = []

            for index in landmark_indices:
                landmark = face_landmarks.landmark[index]

                x = landmark.x * width
                y = landmark.y * height

                image_points.append((x, y))

            image_points = np.array(
                image_points,
                dtype=np.float64
            )

            # Camera calibration approximation
            focal_length = width

            camera_matrix = np.array([
                [focal_length, 0, width / 2],
                [0, focal_length, height / 2],
                [0, 0, 1]
            ], dtype=np.float64)

            distortion_coefficients = np.zeros(
                (4, 1), dtype=np.float64
            )

            # Estimate head orientation
            success, rotation_vector, translation_vector = (
                cv2.solvePnP(
                    model_points,
                    image_points,
                    camera_matrix,
                    distortion_coefficients,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
            )

            if success:

                rotation_matrix, _ = cv2.Rodrigues(
                    rotation_vector
                )

                angles = cv2.RQDecomp3x3(rotation_matrix)[0]

                pitch = angles[0]
                yaw = angles[1]
                roll = angles[2]

                # Basic head orientation classification
                if yaw > 20:
                    status = "HEAD TURNING LEFT"
                    color = (0, 165, 255)

                elif yaw < -20:
                    status = "HEAD TURNING RIGHT"
                    color = (0, 165, 255)

                elif pitch > 20:
                    status = "LOOKING DOWN"
                    color = (0, 165, 255)

                elif pitch < -20:
                    status = "LOOKING UP"
                    color = (0, 165, 255)

                else:
                    status = "FACING SCREEN"
                    color = (0, 255, 0)

                # Display estimated angles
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

        # Display monitoring status
        cv2.putText(
            frame,
            status,
            (20, height - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.imshow(
            "DarlTech Anti-Cheat - Head Pose Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    face_mesh.close()
    cv2.destroyAllWindows()
    print("Head pose monitoring stopped.")
