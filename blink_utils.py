# blink_utils.py
import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def euclidean_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def eye_aspect_ratio(eye_points, landmarks, w, h):
    coords = [(int(landmarks[idx].x * w), int(landmarks[idx].y * h)) for idx in eye_points]
    A = euclidean_distance(coords[1], coords[5])
    B = euclidean_distance(coords[2], coords[4])
    C = euclidean_distance(coords[0], coords[3])
    ear = (A + B) / (2.0 * C)
    return ear

def detect_blink(frame, blink_threshold=0.20):
    """Return True if blink detected in this frame"""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    if not results.multi_face_landmarks:
        return False

    landmarks = results.multi_face_landmarks[0].landmark
    h, w, _ = frame.shape
    left_ear = eye_aspect_ratio(LEFT_EYE, landmarks, w, h)
    right_ear = eye_aspect_ratio(RIGHT_EYE, landmarks, w, h)
    ear = (left_ear + right_ear) / 2.0
    return ear < blink_threshold
