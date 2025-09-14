import cv2
import numpy as np
import face_recognition
from database import get_all_embeddings

def get_face_embedding(frame):
    """
    Extract 128-D embedding from a face in the frame.
    Returns numpy array or None if no face detected.
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes = face_recognition.face_locations(rgb)

    if len(boxes) == 0:
        return None

    encodings = face_recognition.face_encodings(rgb, boxes)
    if len(encodings) == 0:
        return None

    return encodings[0]  # first face only


def recognize_face(frame, tolerance=0.5):
    """
    Compare live frame with DB embeddings.
    Returns (name, distance) if match found, else (None, None).
    """
    encoding = get_face_embedding(frame)
    if encoding is None:
        return None, None

    known_embeddings = get_all_embeddings()  # {name: list of floats}
    if not known_embeddings:
        return None, None

    names = []
    encs = []
    for name, emb in known_embeddings.items():
        names.append(name)
        encs.append(np.array(emb))

    # Compare
    distances = face_recognition.face_distance(encs, encoding)
    best_idx = np.argmin(distances)
    best_dist = distances[best_idx]

    if best_dist <= tolerance:
        return names[best_idx], best_dist
    return None, None
