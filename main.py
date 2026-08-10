import cv2
import mediapipe as mp
import pyautogui
import time

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"

base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = mp.solutions.hands.HAND_CONNECTIONS if hasattr(mp, "solutions") else [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

cap = cv2.VideoCapture(0)

state_before_open = False
time_last_gesture = 0

print("Camera on. Press 'q' over the window to close it.")

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    results = detector.detect(mp_image)

    if results.hand_landmarks:
        h, w, _ = img.shape

        for hand_landmarks in results.hand_landmarks:
            # Dibujar los puntos
            for landmark in hand_landmarks:
                x, y = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(img, (x, y), 4, (0, 255, 0), -1)

            # Dibujar las conexiones
            for start_idx, end_idx in HAND_CONNECTIONS:
                x1, y1 = int(hand_landmarks[start_idx].x * w), int(hand_landmarks[start_idx].y * h)
                x2, y2 = int(hand_landmarks[end_idx].x * w), int(hand_landmarks[end_idx].y * h)
                cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            finger_top = [8, 12, 16, 20]
            finger_knuckle = [6, 10, 14, 18]

            open_finger = 0

            for top, knuckle in zip(finger_top, finger_knuckle):
                if hand_landmarks[top].y < hand_landmarks[knuckle].y:
                    open_finger += 1

            if open_finger == 4:
                state_before_open = True
                cv2.putText(img, "Open Hand", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            elif open_finger == 0:
                cv2.putText(img, "Fist!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                if state_before_open and (time.time() - time_last_gesture > 2):
                    print("Gesture Detected: Close Windows")

                    pyautogui.hotkey('win', 'd')

                    state_before_open = False
                    time_last_gesture = time.time()

    cv2.imshow("Gesture Control", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()