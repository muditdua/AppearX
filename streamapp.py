import streamlit as st
import sqlite3
import base64
import cv2
import numpy as np
import torch
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity

# ========== DATABASE SETUP ==========
def get_db():
    conn = sqlite3.connect("attendance.db")
    return conn

def create_tables():
    conn = get_db()
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        email TEXT,
        embedding BLOB
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    conn.commit()
    conn.close()

create_tables()

# ========== FACE UTILS ==========
def get_embedding(frame):
    try:
        embedding = DeepFace.represent(frame, model_name="Facenet")[0]["embedding"]
        return np.array(embedding)
    except:
        return None

def match_embedding(new_emb, stored_embs, threshold=0.7):
    sims = [cosine_similarity([new_emb], [e])[0][0] for e in stored_embs]
    return max(sims) if sims else 0

# ========== STREAMLIT APP ==========
st.set_page_config(page_title="Face Attendance System", layout="wide")
st.title("📸 Face Attendance System")

menu = ["Login", "Register", "Register Face", "Attendance Dashboard"]
choice = st.sidebar.selectbox("Menu", menu)

# ----- LOGIN -----
if choice == "Login":
    st.subheader("Login")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        # TODO: check DB for credentials
        st.success(f"Logged in as {email}")

# ----- USER REGISTRATION -----
elif choice == "Register":
    st.subheader("Register User")
    name = st.text_input("Name")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")
    if st.button("Register"):
        conn = get_db()
        c = conn.cursor()
        c.execute("INSERT INTO students (name, email) VALUES (?, ?)", (name, email))
        conn.commit()
        conn.close()
        st.success("User registered successfully")

# ----- FACE REGISTRATION -----
elif choice == "Register Face":
    st.subheader("Register Face")
    uploaded = st.file_uploader("Upload Face Image", type=["jpg", "jpeg", "png"])
    if uploaded:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)
        st.image(frame, channels="BGR")

        embedding = get_embedding(frame)
        if embedding is not None:
            conn = get_db()
            c = conn.cursor()
            c.execute("UPDATE students SET embedding=? WHERE email=?", 
                      (embedding.tobytes(), st.session_state.get("email", "")))
            conn.commit()
            conn.close()
            st.success("Face registered successfully")
        else:
            st.error("Could not extract face embedding")

# ----- ATTENDANCE -----
elif choice == "Attendance Dashboard":
    st.subheader("Mark Attendance")
    uploaded = st.file_uploader("Upload Image for Attendance", type=["jpg", "jpeg", "png"])
    if uploaded:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)
        st.image(frame, channels="BGR")

        new_emb = get_embedding(frame)
        if new_emb is not None:
            conn = get_db()
            c = conn.cursor()
            c.execute("SELECT id, embedding FROM students WHERE embedding IS NOT NULL")
            rows = c.fetchall()
            matches = []
            for student_id, blob in rows:
                emb = np.frombuffer(blob, dtype=np.float64)
                sim = cosine_similarity([new_emb], [emb])[0][0]
                matches.append((student_id, sim))

            if matches:
                best_match = max(matches, key=lambda x: x[1])
                if best_match[1] > 0.7:
                    c.execute("INSERT INTO attendance (student_id) VALUES (?)", (best_match[0],))
                    conn.commit()
                    st.success(f"Attendance marked for student {best_match[0]}")
                else:
                    st.warning("No matching student found")
            else:
                st.warning("No students registered")
            conn.close()
