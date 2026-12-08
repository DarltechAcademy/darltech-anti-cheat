
import cv2

def start_camera(camera_index=0):
    camera = cv2.VideoCapture(camera_index)

    if not camera.isOpened():
        print("ERROR: Could not connect to the camera.")
        print("Check that your webcam is connected and camera access is enabled.")
        return

    print("Camera connected successfully!")
    print("Press Q to close the camera window.")

    while True:
        success, frame = camera.read()

        if not success:
            print("ERROR: Unable to receive video from camera.")
            break

        cv2.imshow("DarlTech Anti-Cheating CCTV", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()
    print("Camera connection closed.")

if __name__ == "__main__":
    start_camera()