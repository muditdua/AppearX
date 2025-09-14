from flask import Flask, render_template, request, jsonify, redirect, session, flash
from flask_session import Session
from werkzeug.security import check_password_hash, generate_password_hash
import torch
from cs50 import SQL
from functools import wraps
import uuid
import cv2
import numpy as np
import base64
import sqlite3
from deepface import DeepFace
from numpy.linalg import norm
import re
from glasses_detector import EyeglassesClassifier   # ✅ MantastB ka classifier use ho raha hai
# ---------- FLASK APP ----------
app = Flask(__name__)
app.config["SESSION_PERMANENT"] = False
app.config["SESSION_TYPE"] = "filesystem"
Session(app)
app.secret_key = "SecretKey"
db = SQL("sqlite:///database.db")  # SQLite DB file
DB_FILE = "database.db"
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if session.get("user_id") is None:
            return redirect("/login")
        return f(*args, **kwargs)
    return decorated_function
def apology(message, code=400):
    """Render message as an apology to user (Bootstrap card style)."""
    return render_template("apology.html", message=message, code=code), code

@app.route("/change_password", methods=["GET", "POST"])
@login_required
def change_password():
    if request.method == "POST":
        curr_pw = request.form.get("curr_pw")
        new_pw = request.form.get("new-password")
        confirm_pw = request.form.get("confirmation-new-pw")

        if not curr_pw:
            return apology(f"{session['role'].capitalize()} must provide current password", 400)
        if not new_pw:
            return apology("Must provide new password", 400)
        if not confirm_pw:
            return apology("Must provide confirmation password", 400)

        # Fetch current user
        rows = db.execute("SELECT * FROM users WHERE id = ?", session["user_id"])
        if not rows:
            return apology("User not found", 404)

        stored_hash = rows[0]["hash"]

        if not check_password_hash(stored_hash, curr_pw):
            return apology("Current password is incorrect", 400)

        if new_pw != confirm_pw:
            return apology("Passwords do not match", 400)

        if check_password_hash(stored_hash, new_pw):
            return apology("New password cannot be the same as old password", 400)

        # Update password
        hash_new = generate_password_hash(new_pw)
        db.execute("UPDATE users SET hash = ? WHERE id = ?", hash_new, session["user_id"])

        flash("✅ Password changed successfully! Please log in again.")
        session.clear()
        return redirect(url_for("login", msg="Password changed successfully"))
    else:
        return render_template("change_password.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        enrollment = request.form.get("enrollment_number", "").strip()
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password")
        confirmation = request.form.get("confirmation")
        role = request.form.get("role")
        campus_id = request.form.get("campus_id")  # Only for students

        # Basic validations
        if not enrollment or not username or not email or not password or not role:
            return apology("Missing required fields", 403)
        if password != confirmation:
            return apology("Passwords do not match", 403)

        # Campus validation only for students
        if role == "student" and not campus_id:
            return apology("Assign a campus to the student", 400)

        # Uniqueness checks
        if db.execute("SELECT id FROM users WHERE email = ?", email):
            return apology("This Email is already registered.")
        if db.execute("SELECT id FROM users WHERE enrollment_number = ?", enrollment):
            return apology("This Enrollment Number is already registered.")

        # Password hash
        hash_pw = generate_password_hash(password)
        account_uuid = str(uuid.uuid4())

        try:
            # Insert into users table
            if role == "student":
                db.execute(
                    "INSERT INTO users (enrollment_number, username, email, hash, role, campus_id, account_uuid) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    enrollment, username, email, hash_pw, role, campus_id, account_uuid
                )
            else:
                # Teachers/admins: campus_id NULL
                db.execute(
                    "INSERT INTO users (enrollment_number, username, email, hash, role, account_uuid) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    enrollment, username, email, hash_pw, role, account_uuid
                )

        except Exception as e:
            flash("User already exists or DB error")
            return redirect("/register")

        flash("✅ Registration successful! Please log in.")
        return redirect("/")

    # GET request: render appropriate form
    role = request.args.get("role", "student")  # optional query param to pre-set form
    campuses = []
    if role == "student":
        campuses = db.execute("SELECT id, name FROM campuses ORDER BY name ASC")

    return render_template("register.html", role=role, campuses=campuses)

@app.route("/confirm_delete_user/<uuid>")
@login_required
def confirm_delete_user(uuid):
    if session.get("role") != "admin":
        return apology("Access Denied", 403)

    user = db.execute("SELECT * FROM users WHERE account_uuid = ?", uuid)
    if not user:
        return apology("User not found", 404)

    return render_template("confirm_delete_user.html", user=user[0])

@app.route("/delete_user/<uuid>", methods=["POST"])
@login_required
def delete_user(uuid):
    if session.get("role") != "admin":
        return apology("Access Denied", 403)

    confirm_uuid = request.form.get("confirm_uuid")
    if confirm_uuid != uuid:
        flash("❌ UUID mismatch. Deletion cancelled.")
        return redirect(f"/confirm_delete_user/{uuid}")

    # Delete user
    db.execute("DELETE FROM users WHERE account_uuid = ?", uuid)
    flash("✅ User account deleted successfully.")
    return redirect("/admin_dashboard")



@app.route("/login", methods=["GET", "POST"])
def login():
    session.clear()
    if request.method == "POST":
        enrollment = request.form.get("enrollment_number").strip()
        email = request.form.get("email").strip().lower()
        password = request.form.get("password")
        if not enrollment:
            return apology("Must provide a Enrollment Number", 403)
        if not email:
            return apology("Must provide a Email", 403)
        if not password:
            return apology("Must provide a Password", 403)
        email = email.strip().lower()
        email_regex = r"^[^\s@]+@[^\s@]+\.[^\s@]+$"
        enroll_regex = r"^\d{11}$"
        if re.match(email_regex, email):
            rows = db.execute("SELECT * FROM users WHERE email = ?", email)
        elif re.match(enroll_regex, enrollment):
            rows = db.execute("SELECT * FROM users WHERE enrollment_number = ?", enrollment)
        else:
            return apology("Invalid Format",403)
        if len(rows) != 1 or not check_password_hash(rows[0]["hash"], password):
            return apology("Invalid Credentials", 403)

        session["user_id"] = rows[0]["id"]
        session["role"] = rows[0]["role"]
        session["username"] = rows[0]["username"]
        session["enrollment_number"] = rows[0]["enrollment_number"]
        session["face_registered"] = rows[0]["face_registered"]

        if session["role"] == "student":
            return redirect("/student_dashboard")
        elif session["role"] == "teacher":
            return redirect("/teacher_dashboard")
        else:
            return redirect("/admin_dashboard")

    return render_template("login.html")

@app.route("/student_dashboard")
@login_required
def student_dashboard():
    if session.get("role") != "student":
        flash("Access denied")
        return redirect("/login")
    return render_template("student_dashboard.html")


@app.route("/teacher_dashboard")
@login_required
def teacher_dashboard():
    if session.get("role") != "teacher":
        flash("Access denied")
        return redirect("/login")
    return render_template("teacher_dashboard.html")

@app.route("/logout")
def logout():
    """Log user out"""

    # Forget any user_id
    session.clear()

    # Redirect user to login form
    return redirect("/")
# ---------- DATABASE ----------
def init_db():
    """Initialize SQLite DB"""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    # Students table
    c.execute('''
    CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        embedding_specs BLOB,
        embedding_nospecs BLOB
    )
    ''')
    # Attendance table
    c.execute('''
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_name TEXT NOT NULL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    conn.commit()
    conn.close()

def save_student(name, embedding, phase=1):
    """Save student embeddings into DB"""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    embedding_bytes = np.array(embedding, dtype=np.float32).tobytes()

    if phase == 1:
        c.execute(
            "INSERT INTO students (name, embedding_specs) VALUES (?, ?) "
            "ON CONFLICT(name) DO UPDATE SET embedding_specs=excluded.embedding_specs",
            (name, embedding_bytes)
        )
    else:
        c.execute(
            "UPDATE students SET embedding_nospecs=? WHERE name=?",
            (embedding_bytes, name)
        )
    conn.commit()
    conn.close()

# ---------- UTILS ----------
def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (norm(a) * norm(b))

# ---------- Glasses Detector (MantastB) ----------
classifier = EyeglassesClassifier(base_model="small", pretrained=False).eval()
classifier.load_state_dict(torch.load("models/eyeglasses_classifier.pth", map_location="cpu"))
classifier.eval()

def is_wearing_glasses(frame):
    """Deep learning based glasses detection"""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224))  # MantastB input size
    rgb = rgb.astype(np.float32) / 255.0
    rgb = np.transpose(rgb, (2, 0, 1))  # CHW
    rgb = np.expand_dims(rgb, 0)        # batch dim (1,3,224,224)

    with torch.no_grad():
        pred = classifier(torch.tensor(rgb)).detach().cpu().numpy()[0][0]

    return pred > 0.5   # True = wearing glasses

# ---------- ROUTES ----------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/register_page')
def register_page():
    return render_template("register_face.html")

@app.route('/attendance_page')
def attendance_page():
    return render_template("mark_attendance.html")

# ---------- REGISTER ----------
@app.route('/register_face', methods=["POST"])
def register_face():
    data = request.json
    name = data.get("name")
    image_data = data.get("image")
    phase = int(data.get("phase", 1))   # default = phase 1
    with_specs = bool(data.get("with_specs", False))
    face_uuid = str(uuid.uuid4())
    if not name or not image_data:
        return jsonify({"status": "error", "msg": "Missing name or image"})

    # Check if already registered
    row = db.execute("SELECT face_registered FROM users WHERE id = ?", session["user_id"])
    if row and row[0]["face_registered"]:
        return jsonify({"status": "error", "msg": "Face already registered!"})

    # Decode base64 → OpenCV frame
    try:
        img_bytes = base64.b64decode(image_data.split(",")[1])
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return jsonify({"status": "error", "msg": "Invalid image data"})

    try:
        # Glasses enforcement logic
        if phase == 1 and with_specs:
            # Ensure user is actually wearing specs
            if not is_wearing_glasses(frame):
                return jsonify({"status": "error", "msg": "❌ Please wear your specs for Phase 1!"})
        elif phase == 2 and with_specs:
            # Specs users must remove specs in Phase 2
            if is_wearing_glasses(frame):
                return jsonify({"status": "error", "msg": "❌ Remove your specs to continue Phase 2!"})
        elif not with_specs:
            # If user chose no-specs option → any phase should NOT have specs
            if is_wearing_glasses(frame):
                return jsonify({"status": "error", "msg": "❌ Please remove your specs for registration!"})

        # Generate face embedding
        embedding = DeepFace.represent(
            frame, model_name="Facenet", enforce_detection=True
        )[0]["embedding"]

        # Save embedding to DB (phase decides which column is updated)
        save_student(name, embedding, phase=phase)

        # Mark registration complete
        if not with_specs or phase == 2:
            db.execute("UPDATE users SET face_registered = 1 , face_uuid = ? WHERE id = ?",face_uuid, session["user_id"])
            session["face-registered"] = True

        return jsonify({"status": "success", "msg": f"✅ Phase {phase} registered for {name}"})

    except Exception as e:
        return jsonify({"status": "error", "msg": f"Registration failed: {str(e)}"})

# ---------- ATTENDANCE ----------
@app.route("/admin_dashboard")
@login_required
def admin_dashboard():
    # Check if logged-in user is admin
    if session.get("role") != "admin":
        return apology("Access Denied!")

    # Optional: you can fetch some summary stats
    total_students = db.execute("SELECT COUNT(*) as count FROM users WHERE role='student'")[0]['count']
    total_teachers = db.execute("SELECT COUNT(*) as count FROM users WHERE role='teacher'")[0]['count']

    return render_template(
        "admin_dashboard.html",
        total_students=total_students,
        total_teachers=total_teachers
    )

@app.route("/teacher_manage_students")
@login_required
def teacher_manage_students():
    if session.get("role") != "teacher":
        flash("Access denied")
        return redirect("/login")

    students = db.execute("""
        SELECT id, username, email, enrollment_number, account_uuid, face_uuid
        FROM users
        WHERE role='student'
    """)

    return render_template("teacher_manage_students.html", students=students)


import uuid

@app.route("/admin_manage_students")
@login_required
def admin_manage_students():
    if session.get("role") != "admin":
        flash("Access denied")
        return redirect("/login")

    students = db.execute("""
        SELECT id, username, email, enrollment_number, account_uuid, face_uuid
        FROM users
        WHERE role='student'
    """)

    return render_template("admin_manage_students.html", students=students)
@app.route("/admin_manage_teachers")
@login_required
def admin_manage_teachers():
    if session.get("role") != "admin":
        flash("Access denied")
        return redirect("/login")

    teachers = db.execute("""
        SELECT id, username, email, account_uuid
        FROM users
        WHERE role='teacher'
    """)

    return render_template("admin_manage_teachers.html", teachers=teachers)

@app.route("/register_student", methods=["GET"])
@login_required
def register_student_page():
    if session.get("role") != "admin":
        flash("Access denied")
        return redirect("/login")
    
    # Fetch campuses from DB
    campuses = db.execute("SELECT id, name FROM campuses ORDER BY name ASC")
    
    return render_template("register_student.html", campuses=campuses)


@app.route("/register_teacher", methods=["GET"])
@login_required
def register_teacher_page():
    if session.get("role") != "admin":
        flash("Access denied")
        return redirect("/login")
    return render_template("register_teacher.html")



@app.route("/delete_account", methods=["POST"])
@login_required
def delete_account():
    if session.get("role") != "admin":
        return apology("Access denied", 403)

    account_uuid = request.form.get("account_uuid")
    if not account_uuid:
        return apology("Missing account UUID", 400)

    db.execute("DELETE FROM users WHERE account_uuid = ?", account_uuid)
    flash("Student account deleted successfully!")
    return redirect("/admin_manage_students")


@app.route("/deregister_face", methods=["POST"])
@login_required
def deregister_face():
    if session.get("role") != "admin":
        return apology("Access denied", 403)

    face_uuid = request.form.get("face_uuid")
    if not face_uuid:
        return apology("Missing face UUID", 400)

    db.execute("UPDATE users SET face_uuid = NULL, face_registered = 0 WHERE face_uuid = ?", face_uuid)
    flash("Face deregistered successfully!")
    return redirect("/admin_manage_students")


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
        embedding = DeepFace.represent(
            frame, model_name="Facenet", enforce_detection=True
        )[0]["embedding"]

        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("SELECT name, embedding_specs, embedding_nospecs FROM students")
        students = c.fetchall()
        conn.close()

        best_match, best_score = None, 0.0
        for name, emb_specs, emb_nospecs in students:
            for emb_bytes in (emb_specs, emb_nospecs):
                if emb_bytes is None:
                    continue
                stored_embedding = np.frombuffer(emb_bytes, dtype=np.float32)
                score = cosine_similarity(embedding, stored_embedding)
                if score > best_score:
                    best_score, best_match = score, name

        if best_match and best_score > 0.65:
            conn = sqlite3.connect(DB_FILE)
            c = conn.cursor()
            c.execute("INSERT INTO attendance (student_name) VALUES (?)", (best_match,))
            conn.commit()
            conn.close()
            return jsonify({"status": "success", "msg": f"Attendance marked for {best_match}"})
        else:
            return jsonify({"status": "error", "msg": "Face not recognized"})

    except Exception as e:
        return jsonify({"status": "error", "msg": str(e)})
    
# ---------- ADMIN: Attendance Records ----------
@app.route("/attendance_records")
@login_required
def attendance_records():
    role = session.get("role")
    if role not in ["admin", "teacher"]:
        return apology("Access denied", 403)

    attendance = db.execute("""
    SELECT student_name, timestamp
    FROM attendance
    ORDER BY timestamp DESC
""")
    return render_template("attendance_records.html", attendance=attendance)

# ---------- ADMIN: Settings ----------
@app.route("/settings")
@login_required
def settings():
    if session.get("role") != "admin":
        return apology("Access denied", 403)

    # Fetch admins for existing card
    admins = db.execute("SELECT id, username, email FROM users WHERE role='admin'")

    # Fetch existing campuses
    campuses = db.execute("SELECT id, name FROM campuses")

    return render_template("settings.html", admins=admins, campuses=campuses)

# ---------- ADD CAMPUS ----------
# ---------- LIST CAMPUSES ----------
@app.route("/campuses")
@login_required
def campuses():
    if session.get("role") != "admin":
        return apology("Access denied", 403)

    campuses = db.execute("SELECT * FROM campuses ORDER BY name ASC")
    return render_template("campuses.html", campuses=campuses)


# ---------- ADD CAMPUS ----------
@app.route("/add_campus", methods=["GET", "POST"])
@login_required
def add_campus():
    if session.get("role") != "admin":
        return apology("Access denied", 403)

    if request.method == "POST":
        name = request.form.get("name").strip()
        latitudes = request.form.getlist("latitude[]")
        longitudes = request.form.getlist("longitude[]")

        if not name:
            return apology("Campus name is required", 400)
        if len(latitudes) != len(longitudes):
            return apology("Invalid boundary points", 400)

        # insert campus
        try:
            db.execute("INSERT INTO campuses (name) VALUES (?)", name)
            campus_id = db.execute("SELECT id FROM campuses WHERE name = ?", name)[0]["id"]
        except:
            return apology("Campus name already exists!", 400)

        # insert boundary points
        for order, (lat, lon) in enumerate(zip(latitudes, longitudes), start=1):
            db.execute(
                "INSERT INTO campus_boundaries (campus_id, latitude, longitude, point_order) VALUES (?, ?, ?, ?)",
                campus_id, float(lat), float(lon), order
            )

        flash("Campus added successfully!")
        return redirect("/settings")

    else:
        return render_template("add_campus.html")


# ---------- EDIT CAMPUS ----------
@app.route("/edit_campus/<int:campus_id>", methods=["GET", "POST"])
@login_required
def edit_campus(campus_id):
    if session.get("role") != "admin":
        return apology("Access denied", 403)

    if request.method == "POST":
        name = request.form.get("name").strip()
        latitudes = request.form.getlist("latitude[]")
        longitudes = request.form.getlist("longitude[]")

        if not name:
            return apology("Campus name is required", 400)
        if len(latitudes) != len(longitudes):
            return apology("Invalid boundary points", 400)

        # update campus name
        try:
            db.execute("UPDATE campuses SET name = ? WHERE id = ?", name, campus_id)
        except:
            return apology("Campus name already exists!", 400)

        # delete old boundary points
        db.execute("DELETE FROM campus_boundaries WHERE campus_id = ?", campus_id)

        # insert new boundary points
        for order, (lat, lon) in enumerate(zip(latitudes, longitudes), start=1):
            db.execute(
                "INSERT INTO campus_boundaries (campus_id, latitude, longitude, point_order) VALUES (?, ?, ?, ?)",
                campus_id, float(lat), float(lon), order
            )

        flash("Campus updated successfully!")
        return redirect("/settings")

    else:
        # fetch campus
        campus = db.execute("SELECT * FROM campuses WHERE id = ?", campus_id)
        if not campus:
            return apology("Campus not found", 404)
        campus = campus[0]

        # fetch boundaries
        boundaries = db.execute(
            "SELECT * FROM campus_boundaries WHERE campus_id = ? ORDER BY point_order ASC",
            campus_id
        )
        campus["boundaries"] = boundaries

        return render_template("edit_campus.html", campus=campus)



@app.route("/edit_admin/<int:user_id>", methods=["GET", "POST"])
@login_required
def edit_admin(user_id):
    if session.get("role") != "admin":
        return apology("Access denied", 403)

    if request.method == "POST":
        username = request.form.get("username").strip()
        email = request.form.get("email").strip().lower()
        if not username or not email:
            return apology("Missing fields", 400)

        # Update DB
        db.execute(
            "UPDATE users SET username=?, email=? WHERE id=? AND role='admin'",
            username, email, user_id
        )
        flash("Admin updated successfully!")
        return redirect("/settings")

    # GET: fetch existing admin data
    admin = db.execute("SELECT id, username, email FROM users WHERE id=? AND role='admin'", user_id)
    if not admin:
        return apology("Admin not found", 404)

    return render_template("edit_admin.html", admin=admin[0])

# ---------- MAIN ----------
if __name__ == "__main__":
    init_db()
    app.run(debug=True)
