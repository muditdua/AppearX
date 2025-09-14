from flask import Flask, render_template, request, jsonify, Response
import cv2
import numpy as np
import base64
import json
import os
from deepface import DeepFace
from numpy.linalg import norm
import threading

app = Flask(__name__)

DB_FILE = "students_db.json"
students_db = {}

# Load DB
if os.path.exists(DB_FILE):
    with open(DB_FILE, "r") as f:
        students_db = json.load(f)

def save_db():
    with open(DB_FILE, "w") as f:
        json.dump(students_db, f)

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (norm(a) * norm(b))

# ---- CAMERA SETUP ----
camera = cv2.VideoCapture(0)
camera_lock = threading.Lock()

def get_frame():
    with camera_lock:
        ret, frame = camera.read()
    if not ret:
        return None
    ret, buffer = cv2.imencode('.jpg', frame)
    return buffer.tobytes()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            frame = get_frame()
            if frame is None:
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

# ---- REGISTER STUDENT ----
@app.route('/register', methods=["POST"])
def register():
    data = request.json
    name = data.get("name")
    image_data = data.get("image")

    if not name or not image_data:
        return jsonify({"status": "error", "msg": "Missing name or image"})

    try:
        img_bytes = base64.b64decode(image_data.split(",")[1])
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception as e:
        return jsonify({"status": "error", "msg": f"Image decode failed: {str(e)}"})

    try:
        result = DeepFace.represent(frame, model_name="Facenet", enforce_detection=True)
        if not result or "embedding" not in result[0]:
            return jsonify({"status": "error", "msg": "No face detected"})

        embedding = result[0]["embedding"]
        students_db[name] = embedding
        save_db()
        return jsonify({"status": "success", "msg": f"Registered {name}"})
    except Exception as e:
        return jsonify({"status": "error", "msg": f"Registration failed: {str(e)}"})

# ---- MARK ATTENDANCE ----
@app.route('/mark_attendance', methods=["POST"])
def mark_attendance():
    data = request.json
    image_data = data.get("image")
    if not image_data:
        return jsonify({"status": "error", "msg": "No image provided"})

    try:
        img_bytes = base64.b64decode(image_data.split(",")[1])
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception as e:
        return jsonify({"status": "error", "msg": f"Image decode failed: {str(e)}"})

    try:
        embedding = DeepFace.represent(frame, model_name="Facenet", enforce_detection=True)[0]["embedding"]

        best_match = None
        best_score = 0
        for name, stored_embedding in students_db.items():
            score = cosine_similarity(embedding, stored_embedding)
            if score > best_score:
                best_score = score
                best_match = name

        if best_score > 0.8:  # safer threshold
            return jsonify({"status": "success", "msg": f"Attendance marked for {best_match}"})
        else:
            return jsonify({"status": "error", "msg": "Face not recognized"})
    except Exception as e:
        return jsonify({"status": "error", "msg": str(e)})

# ---- CLEAN UP ----
@app.route('/shutdown', methods=["GET"])
def shutdown():
    camera.release()
    return "Camera released"

if __name__ == "__main__":
    app.run(debug=True)
