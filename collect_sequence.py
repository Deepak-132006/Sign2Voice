import cv2
import os
import numpy as np
import mediapipe as mp
import time

# ==============================
# MediaPipe Setup
# ==============================
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# ==============================
# Configuration
# ==============================
DATA_PATH = "dataset"
actions = ["hello", "yes", "no", "nothing"]

no_sequences = 5
sequence_length = 30

# ==============================
# Helper Functions
# ==============================

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR), results


def draw_landmarks(image, results):
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)

    if results.face_landmarks:
        mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS)

    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)


def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] 
                     for res in results.pose_landmarks.landmark]).flatten() \
        if results.pose_landmarks else np.zeros(33 * 4)

    face = np.array([[res.x, res.y, res.z] 
                     for res in results.face_landmarks.landmark]).flatten() \
        if results.face_landmarks else np.zeros(468 * 3)

    lh = np.array([[res.x, res.y, res.z] 
                   for res in results.left_hand_landmarks.landmark]).flatten() \
        if results.left_hand_landmarks else np.zeros(21 * 3)

    rh = np.array([[res.x, res.y, res.z] 
                   for res in results.right_hand_landmarks.landmark]).flatten() \
        if results.right_hand_landmarks else np.zeros(21 * 3)

    return np.concatenate([pose, face, lh, rh])


def show_text(image, text, y=30, scale=0.7, color=(0, 255, 0)):
    cv2.putText(image, text, (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def countdown(cap, seconds=3):
    for i in range(seconds, 0, -1):
        ret, frame = cap.read()
        if not ret:
            continue
        show_text(frame, f"Starting in {i}...", 200, 1.2, (0, 0, 255))
        cv2.imshow("OpenCV Feed", frame)
        cv2.waitKey(1000)


# ==============================
# Create Dataset Folders
# ==============================
for action in actions:
    for seq in range(no_sequences):
        os.makedirs(os.path.join(DATA_PATH, action, str(seq)), exist_ok=True)


# ==============================
# Start Capture
# ==============================
cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as holistic:

    for action in actions:
        print(f"\n=== ACTION: {action} ===")

        for sequence in range(no_sequences):
            print(f"Preparing Sequence {sequence}")

            # Wait for user to start
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue

                show_text(frame, f"Action: {action}", 30)
                show_text(frame, f"Sequence: {sequence}", 60)
                show_text(frame, "Press 's' to start", 200, 1, (255, 255, 0))

                cv2.imshow("OpenCV Feed", frame)

                key = cv2.waitKey(10) & 0xFF
                if key == ord('s'):
                    break
                elif key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()

            # Countdown
            countdown(cap, 3)

            print(f"Recording {action} - Sequence {sequence}")

            for frame_num in range(sequence_length):
                ret, frame = cap.read()
                if not ret:
                    break

                image, results = mediapipe_detection(frame, holistic)
                draw_landmarks(image, results)

                show_text(image, f"{action} | Seq {sequence}", 30)
                show_text(image, f"Frame {frame_num+1}/{sequence_length}", 60)

                # Save keypoints
                keypoints = extract_keypoints(results)
                npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                np.save(npy_path, keypoints)

                cv2.imshow("OpenCV Feed", image)

                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break

            print(f"Sequence {sequence} completed!")

            # Pause before next sequence
            while True:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                show_text(blank, f"Sequence {sequence} DONE", 200, 1)
                show_text(blank, "Press 'n' for next | 'q' to quit", 260, 0.7)

                cv2.imshow("OpenCV Feed", blank)

                key = cv2.waitKey(0) & 0xFF
                if key == ord('n'):
                    break
                elif key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()

cap.release()
cv2.destroyAllWindows()
print("\n✅ Data collection completed!")