
import cv2

# Load OpenCV face detection model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Face detection model could not be loaded")

# Start webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Cannot access webcam")

print("DarlTech Anti-Cheat Monitoring Started")
print("Press Q to exit")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Unable to capture camera frame")
            break

        # Improve detection by converting to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        face_count = len(faces)

        # Determine monitoring status
        if face_count == 0:
            status = "NO FACE DETECTED"
            status_color = (0, 0, 255)

        elif face_count == 1:
            status = "CANDIDATE PRESENT"
            status_color = (0, 255, 0)

        else:
            status = "MULTIPLE FACES DETECTED"
            status_color = (0, 165, 255)

        # Draw rectangles around detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        # Display monitoring information
        cv2.putText(
            frame,
            f"Faces: {face_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            status,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2
        )

        cv2.imshow(
            "DarlTech Anti-Cheat Monitoring",
            frame
        )

        # Exit when Q is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
    print("Monitoring stopped.")