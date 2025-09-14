import sqlite3
import json
import datetime

DB_NAME = "attendance.db"


# ---------- INIT ----------
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    # Students table
    c.execute('''CREATE TABLE IF NOT EXISTS students (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE,
                    embedding TEXT
                )''')

    # Attendance table
    c.execute('''CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_name TEXT,
                    timestamp TEXT
                )''')

    conn.commit()
    conn.close()


# ---------- STUDENTS ----------
def add_student(name, embedding):
    """Add a new student with face embedding"""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO students (name, embedding) VALUES (?, ?)",
              (name, json.dumps(embedding)))
    conn.commit()
    conn.close()


def get_students():
    """Return all registered students"""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT name FROM students")
    students = [row[0] for row in c.fetchall()]
    conn.close()
    return students


def get_all_embeddings():
    """Return all embeddings as dict {name: embedding}"""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT name, embedding FROM students")
    rows = c.fetchall()
    conn.close()

    data = {}
    for name, embedding_str in rows:
        data[name] = json.loads(embedding_str)
    return data


# ---------- ATTENDANCE ----------
def mark_attendance(name):
    """Mark attendance with timestamp"""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT INTO attendance (student_name, timestamp) VALUES (?, ?)",
              (name, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()


def get_attendance():
    """Return attendance logs"""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT student_name, timestamp FROM attendance ORDER BY timestamp DESC")
    records = c.fetchall()
    conn.close()
    return records


# ---------- RUN ON IMPORT ----------
init_db()
