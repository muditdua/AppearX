import sys
import os
import warnings, logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # 0=all, 1=INFO, 2=WARNING, 3=ERROR
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("jax").setLevel(logging.ERROR)
logging.getLogger("absl").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=DeprecationWarning)
from flask import Flask, render_template, request, jsonify, redirect, session, flash, url_for
from flask_session import Session
from werkzeug.security import check_password_hash, generate_password_hash
import torch
import time
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from datetime import datetime , timedelta
import pytz
from cs50 import SQL
import json
from functools import wraps
import uuid
import cv2
import numpy as np
import base64
import sqlite3
from deepface import DeepFace
from numpy.linalg import norm
import re
import random
import string
from glasses_detector import EyeglassesClassifier   # ---------- FLASK APP ----------
sys.path.append(os.path.join(os.path.dirname(__file__), "Silent-Face-Anti-Spoofing-master/src"))
from model_lib.MiniFASNet import MiniFASNetV2
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address



# For India Standard Time (IST)


model = MiniFASNetV2(conv6_kernel=(5,5), num_classes=3).to(device)

# Load checkpoint trained with DataParallel
checkpoint = torch.load(r"D:\Bca Sem 3\Python\AppearX\2.7_80x80_MiniFASNetV2.pth", map_location=device)
# Setup Limiter: Ye user ke IP address se unhe track karega




# remove 'module.' prefix
from collections import OrderedDict
new_state_dict = OrderedDict()
for k, v in checkpoint.items():
    name = k.replace("module.", "")  # remove `module.` prefix
    new_state_dict[name] = v

model.load_state_dict(new_state_dict)
model.eval()

app = Flask(__name__)
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=1)
app.config["SESSION_REFRESH_EACH_REQUEST"] = True
app.config["SESSION_PERMANENT"] = False
app.config["SESSION_TYPE"] = "filesystem"
Session(app)
app.secret_key = "SecretKey"
db = SQL("sqlite:///database.db")  # SQLite DB file
DB_FILE = "database.db"
def get_config():
    try:
        with open("config.json", "r") as f:
            return json.load(f)
    except Exception as e:
        # Fallback settings agar file delete ho jaye
        return {
            "admin_login_enabled": True, 
            "rate_limit_enabled": True, 
            "login_limit": "5 per minute"
        }
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://", # Isse limits RAM mein store hongi
    enabled=get_config().get("rate_limit_enabled")
)

@app.errorhandler(429)
def ratelimit_handler(e):
    return apology(
        "Too Many Requests", 
        429,
        back_url=url_for('home')
    )
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if session.get("user_id") is None:
            return redirect("/login")
        return f(*args, **kwargs)
    return decorated_function
@app.before_request
def manage_session_timeout():
    config = get_config()
    user_role = session.get("role") 

    # Agar Admin ya Teacher hai, toh unhe 'Permanent' hone se bachao
    if user_role in ['admin', 'teacher']:
        session.permanent = False
        session.pop("end_time", None)
        return # Seedha yahan se return kar jao, niche mat jao

    # Sirf Students ke liye timeout logic
    if config.get("session_timeout_enabled") and user_role == 'student':
        session.permanent = True
        current_time = time.time()
        if "end_time" not in session or session["end_time"] < current_time:
            session["end_time"] = current_time + 120
    else:
        session.permanent = False
        session.pop("end_time", None)
    
    session.modified = True
def apology(message, code=400, mst="🚑 Please check your input and try again.", back_url=None):
    """Render message as an apology to user (Bootstrap card style)."""
    if not back_url:
        back_url = request.referrer or url_for('index')
    return render_template("apology.html", message=message, code=code, mst=mst, back_url=back_url), code
def is_real_face(frame):
    try:
        # Convert OpenCV BGR to RGB
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Resize if model expects fixed size (e.g., 80x80)
        img = cv2.resize(img, (80, 80))

        # Convert to tensor: HWC -> CHW, normalize
        img_tensor = torch.from_numpy(img).float() / 255.0
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0).to(device)  # [1, 3, 80, 80]

        # Forward pass
        model.eval()
        with torch.no_grad():
            output = model(img_tensor)
            pred = torch.argmax(output, dim=1).item()
            # Assuming 1 = real, 0 = spoof
            return pred == 1
    except Exception as e:
        print("Anti-spoofing error:", e)
        return False

# ---------- Recognize Face ----------
def recognize_face(frame):
    try:
        # First check anti-spoofing
        if not is_real_face(frame):
            return None, "❌ Spoofing detected! Face not real."

        # Convert frame to RGB for DeepFace
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        embedding = DeepFace.represent(rgb_frame, model_name="Facenet", enforce_detection=True)[0]["embedding"]
        return embedding, None
    except Exception as e:
        return None, f"Face recognition error: {str(e)}"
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
            ist = pytz.timezone('Asia/Kolkata')
            now = datetime.now(ist).strftime('%Y-%m-%d %H:%M:%S')
            # Insert into users table
            if role == "student":
                db.execute(
                    "INSERT INTO users (enrollment_number, username, email, hash, role, campus_id, account_uuid, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    enrollment, username, email, hash_pw, role, campus_id, account_uuid, now
                )
            else:
                # Teachers/admins: campus_id NULL
                db.execute(
                    "INSERT INTO users (enrollment_number, username, email, hash, role, account_uuid, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    enrollment, username, email, hash_pw, role, account_uuid, now
                )

        except Exception as e:
            flash("User already exists or DB error")
            return redirect("/register")

        flash("✅ Registration successful!")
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
@app.route("/toggle_setting/<setting_name>")
def toggle_setting(setting_name):
    if session.get("role") != "admin":
        return redirect("/")

    # 1. Read the current file
    with open("config.json", "r") as f:
        config = json.load(f)

    # 2. Flip the boolean (True to False, or False to True)
    if setting_name in config and isinstance(config[setting_name], bool):
        config[setting_name] = not config[setting_name]

        # 3. Save it back to the file
        with open("config.json", "w") as f:
            json.dump(config, f, indent=4)

    return redirect(request.referrer or "/admin_dashboard")


@app.route("/login", methods=["GET", "POST"])
@limiter.limit(
    lambda: get_config().get("login_limit"), 
    methods=["POST"],
    exempt_when=lambda: get_config().get("rate_limit_enabled") == False )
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
        session["face-registered"] = rows[0]["face_registered"]
        config = get_config()
        # Condition: Timeout ON ho AND user Student ho
        if config.get("session_timeout_enabled") and session["role"] == 'student':
            session.permanent = True
            session["end_time"] = time.time() + 120
        else:
            # Admins/Teachers/Disabled switch ke liye non-permanent
            session.permanent = False
            session.pop("end_time", None)

        session.modified = True
        if session["role"] == "admin" and not get_config().get("admin_login_enabled"):
            session.clear() # Kill the session so they don't stay logged in
            return apology("Admin login is disabled.", 403, "Please contact the IT department.")
        elif session["role"] == "student":
            return redirect("/student_dashboard")
        elif session["role"] == "teacher":
            return redirect("/teacher_dashboard")
        elif session["role"] == "admin":
            return redirect("/admin_dashboard")
        else:
            session.clear()
            return apology("""How did you get here? Trying to be sneaky huh bitch
                           how the hell did you get this role
                           tryna become a smart ahh nihha?""", 696969, """Go back where you belong kiddo
                           your mum didnt feed you enough bud to break in here,
                           go back and do something real bro go touch grass
                           you aint got enough guts to break into this pandora's box child
                           😝""")

    return render_template("login.html")

@app.context_processor
def inject_user():
    return dict(
        username=session.get("username"),
        role=session.get("role"),
        config=get_config(),          # Sends the live JSON settings
        now_ts=int(time.time())       # Sends the current server time
    )


@app.route("/student_dashboard")
@login_required
def student_dashboard():
    if session.get("role") != "student":
        flash("Access denied")
        return redirect("/login")
    user = db.execute("SELECT face_registered FROM users WHERE id = ?", session["user_id"])
    face_registered = user[0]["face_registered"] if user else 0
    return render_template("student_dashboard.html", face_registered=face_registered)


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

    return pred > 0.7   # True = wearing glasses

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

def is_face_already_registered(new_embedding, phase=1, threshold=0.65):
    """
    Check if the new_embedding is already registered for any student.
    Phase 1 -> check only embedding_specs
    Phase 2 -> check only embedding_nospecs
    """
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT name, embedding_specs, embedding_nospecs FROM students")
    students = c.fetchall()
    conn.close()

    for name, emb_specs, emb_nospecs in students:
        if phase == 1 and emb_specs is not None:
            stored_embedding = np.frombuffer(emb_specs, dtype=np.float32)
            score = cosine_similarity(new_embedding, stored_embedding)
            if score > threshold:
                return name
        elif phase == 2 and emb_nospecs is not None:
            stored_embedding = np.frombuffer(emb_nospecs, dtype=np.float32)
            score = cosine_similarity(new_embedding, stored_embedding)
            if score > threshold:
                return name
    return None



# ---------- REGISTER ----------
@app.route("/register_face", methods=["POST"])
@login_required
def register_face():
    data = request.json
    name = data.get("name")
    image_data = data.get("image")
    phase = int(data.get("phase", 1))
    with_specs = bool(data.get("with_specs", False))
    face_uuid = str(uuid.uuid4())

    if not name or not image_data:
        return jsonify({"status": "error", "msg": "Missing name or image"})

    try:
        img_bytes = base64.b64decode(image_data.split(",")[1])
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return jsonify({"status": "error", "msg": "Invalid image data"})

    try:
        # Glasses validation
        if phase == 1 and with_specs:
            wearing = is_wearing_glasses(frame)
            print("DEBUG >>> Glasses detector output:", wearing)
            if not wearing:
                return jsonify({"status": "error", "msg": "❌ Please wear your specs for Phase 1!"})
            elif wearing is None:
                # uncertain, let it pass but warn
                return jsonify({"status": "warning", "msg": "⚠️ Specs not clearly detected, continue carefully."})

        elif phase == 2 and not with_specs:
            wearing = is_wearing_glasses(frame)
            if wearing:
                return jsonify({"status": "error", "msg": "❌ Remove your specs for Phase 2!"})
            elif wearing is None:
                return jsonify({"status": "warning", "msg": "⚠️ Specs detection uncertain, continue carefully."})


        # Generate embedding
        embedding = DeepFace.represent(frame, model_name="Facenet", enforce_detection=True)[0]["embedding"]

        # Phase-specific duplicate check
        existing_student = is_face_already_registered(embedding, phase=phase)
        if existing_student:
            return jsonify({"status": "error", "msg": f"Face already registered for {existing_student}"})

        # Save embedding
        save_student(name, embedding, phase=phase)

        # Mark complete only when:
        # - Phase 2 done (if specs flow), OR
        # - Phase 1 done (if no-specs flow)
        if (not with_specs) or (phase == 2):
            db.execute("UPDATE users SET face_registered = 1, face_uuid = ? WHERE id = ?", face_uuid, session["user_id"])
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

@app.route("/manage_admins")
@login_required
def manage_admins():
    if session.get("role") != "admin":
        flash("Access denied")
        return redirect("/login")

    admins = db.execute("SELECT id, username, email FROM users WHERE role = 'admin'")
    return render_template("manage_admins.html", admins=admins)

@app.route("/add_admin", methods=["GET", "POST"])
@login_required
def add_admin():
    if session.get("role") != "admin":
        flash("Access denied")
        return redirect("/login")

    if request.method == "GET":
        # Show the form
        return render_template("add_admin.html")

    # POST -> create admin
    enrollment_number = request.form.get("enrollment_number")
    username = request.form.get("username", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    confirmation = request.form.get("confirmation", "")

    if not username or not email or not password or not confirmation:
        flash("All fields are required")
        return redirect("/add_admin")

    if password != confirmation:
        flash("Passwords do not match")
        return redirect("/add_admin")

    # hash password
    hash_pw = generate_password_hash(password)

    # make a unique enrollment_number and account_uuid for admin so UNIQUE constraint won't fail
    account_uuid = str(uuid.uuid4())

    try:
        # NOTE: columns listed here must match number of placeholders and number of values passed
        db.execute(
            """
            INSERT INTO users (
                enrollment_number, username, email, hash, role,
                face_registered, account_uuid
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            enrollment_number, username, email, hash_pw, "admin", 0, account_uuid
        )

        flash("✅ Admin added successfully")
    except Exception as e:
        # show helpful message (unique/email collisions etc)
        flash("❌ Error adding admin: " + str(e))

    return redirect("/manage_admins")



import uuid

from datetime import datetime, timedelta

@app.route("/admin_manage_students")
@login_required
def admin_manage_students():
    if session.get("role") != "admin":
        flash("Access denied")
        return redirect("/login")

    # Current UTC time
    now = datetime.utcnow()
    threshold = now - timedelta(seconds=10)
    threshold_str = threshold.strftime("%Y-%m-%d %H:%M:%S")  # pass as string to SQLite

    students = db.execute("""
        SELECT u.id, u.username, u.email, u.enrollment_number, u.account_uuid, u.face_uuid, u.current_page,
               c.name AS campus_name,
               CASE WHEN u.last_active > ? THEN 1 ELSE 0 END AS online
        FROM users u
        LEFT JOIN campuses c ON u.campus_id = c.id
        WHERE u.role = 'student';
    """, threshold_str)

    return render_template("admin_manage_students.html", students=students)




@app.route("/edit_student/<int:student_id>", methods=["GET", "POST"])
@login_required
def edit_student(student_id):
    if session.get("role") != "admin":
        return apology("Access Denied", 403)

    student = db.execute("SELECT * FROM users WHERE id = ? AND role='student'", student_id)
    if not student:
        return apology("Student not found", 404)
    student = student[0]

    campuses = db.execute("SELECT id, name FROM campuses ORDER BY name ASC")

    if request.method == "POST":
        username = request.form.get("username").strip()
        email = request.form.get("email").strip().lower()
        campus_id = request.form.get("campus_id")

        if not username or not email or not campus_id:
            return apology("Missing fields", 400)

        # Email uniqueness check
        exists = db.execute("SELECT id FROM users WHERE email=? AND id!=?", email, student_id)
        if exists:
            return apology("Email already in use", 400)

        # Update DB
        db.execute("""
            UPDATE users SET username=?, email=?, campus_id=?
            WHERE id=? AND role='student'
        """, username, email, campus_id, student_id)

        flash("✅ Student updated successfully!")
        return redirect("/admin_manage_students")

    return render_template("edit_student.html", student=student, campuses=campuses)




@app.route("/admin_manage_teachers")
@login_required
def admin_manage_teachers():
    if session.get("role") != "admin":
        flash("Access denied")
        return redirect("/login")

    teachers = db.execute("""
        SELECT enrollment_number, id, username, email, account_uuid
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
        return apology("Access denied", 405)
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


@app.route("/confirm_deregister_face/<face_uuid>")
@login_required
def confirm_deregister_face(face_uuid):
    if session.get("role") != "admin":
        return apology("Access denied", 403)

    user = db.execute(
        "SELECT * FROM users WHERE face_uuid = ?", face_uuid
    )
    if not user:
        return apology("Face UUID not found", 404)

    return render_template("confirm_deregister_face.html", user=user[0])

@app.route("/student_attendance_history")
@login_required
def attendance_history():
    user_id = session["username"]

    # Apne user ke records hi fetch karo
    rows = db.execute(
        "SELECT timestamp FROM attendance WHERE student_name = ? ORDER BY timestamp DESC",
        user_id,
    )

    return render_template("student_attendance_history.html", attendance=rows)



@app.route("/deregister_face/<face_uuid>", methods=["POST"])
@login_required
def deregister_face(face_uuid):
    if session.get("role") != "admin":
        return apology("Access denied", 403)

    confirm_uuid = request.form.get("confirm_uuid")
    if confirm_uuid != face_uuid:
        flash("❌ UUID mismatch. Face deregistration aborted.")
        return redirect("/admin_manage_students")

    # Clear embeddings from students
    db.execute("UPDATE students SET embedding_specs = NULL, embedding_nospecs = NULL WHERE name = (SELECT username FROM users WHERE face_uuid = ?)", face_uuid)

    # Clear user face data
    db.execute("UPDATE users SET face_uuid = NULL, face_registered = 0 WHERE face_uuid = ?", face_uuid)
    session["face-registered"] = 0
    flash("✅ Face deregistered successfully!")
    return redirect("/admin_manage_students")





# @app.route('/mark_attendance', methods=["POST"])
# def mark_attendance():
#     try:
#         data = request.json
#         frames = data.get("frames", [])
#         latitude = float(data.get("latitude"))
#         longitude = float(data.get("longitude"))

#         if not frames:
#             return jsonify({"status": "error", "msg": "No frames provided"})
#         if latitude is None or longitude is None:
#             return jsonify({"status": "error", "msg": "Geolocation not provided"})

#         # ---------- Geofencing ----------
#         student_row = db.execute("SELECT campus_id FROM users WHERE id = ?", session["user_id"])
#         if not student_row or not student_row[0]["campus_id"]:
#             return jsonify({"status": "error", "msg": "Student not assigned to any campus"})
#         campus_id = student_row[0]["campus_id"]
#         boundaries = db.execute(
#             "SELECT latitude, longitude FROM campus_boundaries WHERE campus_id = ? ORDER BY point_order ASC",
#             campus_id
#         )
#         polygon = [(float(b["latitude"]), float(b["longitude"])) for b in boundaries]

#         def point_in_polygon(lat, lon, poly):
#             num = len(poly)
#             j = num - 1
#             inside = False
#             for i in range(num):
#                 yi, xi = poly[i]
#                 yj, xj = poly[j]
#                 if ((xi > lon) != (xj > lon)) and (lat < (yj - yi) * (lon - xi) / (xj - xi + 1e-10) + yi):
#                     inside = not inside
#                 j = i
#             return inside

#         if not point_in_polygon(latitude, longitude, polygon):
#             return jsonify({"status": "error", "msg": "❌ You are outside your campus! Attendance denied."})

#         # ---------- Anti-Spoofing ----------
#         for idx, image_data in enumerate(frames):
#             try:
#                 img_bytes = base64.b64decode(image_data.split(",")[1])
#                 np_arr = np.frombuffer(img_bytes, np.uint8)
#                 face_frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

#                 # Face extraction
#                 faces = DeepFace.extract_faces(img_path=face_frame, detector_backend='opencv', enforce_detection=True)
#                 if len(faces) == 0:
#                     return jsonify({"status": "error", "msg": f"❌ No face detected in frame {idx+1}"})
#                 face_cropped = faces[0]["face"]

#                 # Resize + RGB
#                 face_resized = cv2.resize(face_cropped, (80, 80)).astype(np.uint8)
#                 if len(face_resized.shape) == 2:
#                     face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_GRAY2RGB)
#                 else:
#                     face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)

#                 # Tensor
#                 img_tensor = torch.tensor(face_rgb.transpose(2,0,1)).unsqueeze(0).float().to(device)/255.0

#                 output = model(img_tensor)
#                 probs = torch.softmax(output, dim=1).detach().cpu().numpy()[0]

#                 # Calibrate REAL_CLASS only on first run
#                 if idx == 0:
#                     REAL_CLASS = np.argmax(probs)
#                 pred_class = np.argmax(probs)

#                 if pred_class != REAL_CLASS:
#                     return jsonify({"status": "error", "msg": f"❌ Spoof detected in frame {idx+1}"})

#             except Exception as e:
#                 return jsonify({"status": "error", "msg": f"Anti-spoofing failed on frame {idx+1}: {str(e)}"})

#         # ---------- Face Recognition ----------
#         first_frame = frames[0]
#         img_bytes = base64.b64decode(first_frame.split(",")[1])
#         np_arr = np.frombuffer(img_bytes, np.uint8)
#         frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

#         embedding = DeepFace.represent(frame, model_name="Facenet", enforce_detection=False)[0]["embedding"]

#         # ---------- Match embedding ----------
#         conn = sqlite3.connect(DB_FILE)
#         c = conn.cursor()
#         c.execute("SELECT name, embedding_specs, embedding_nospecs FROM students")
#         students = c.fetchall()
#         conn.close()

#         best_match, best_score = None, 0.0
#         for name, emb_specs, emb_nospecs in students:
#             for emb_bytes in (emb_specs, emb_nospecs):
#                 if emb_bytes is None:
#                     continue
#                 stored_embedding = np.frombuffer(emb_bytes, dtype=np.float32)
#                 score = cosine_similarity(embedding, stored_embedding)
#                 if score > best_score:
#                     best_score, best_match = score, name

#         if not best_match or best_score < 0.65:
#             return jsonify({"status": "error", "msg": "Face not recognized"})

#         # Check logged-in user
#         user_row = db.execute("SELECT username FROM users WHERE id = ?", session["user_id"])
#         if user_row[0]["username"] != best_match:
#             return jsonify({"status": "error", "msg": f"Face does not match logged-in account ({user_row[0]['username']})"})

#         # Mark attendance
#         conn = sqlite3.connect(DB_FILE)
#         c = conn.cursor()
#         ist = pytz.timezone('Asia/Kolkata')
#         now = datetime.now(ist).strftime('%Y-%m-%d %H:%M:%S')
#         c.execute("INSERT INTO attendance (student_name, timestamp) VALUES (?, ?)", (best_match, now))
#         conn.commit()
#         conn.close()

#         return jsonify({"status": "success", "msg": f"✅ Attendance marked for {best_match}"})

#     except Exception as e:
#         return jsonify({"status": "error", "msg": str(e)})
@app.route('/mark_attendance', methods=["POST"])
def mark_attendance():
    data = request.json
    image_data = data.get("image")
    latitude = data.get("latitude")   # student's current latitude
    longitude = data.get("longitude") # student's current longitude

    if not image_data:
        return jsonify({"status": "error", "msg": "No image provided"})
    if latitude is None or longitude is None:
        return jsonify({"status": "error", "msg": "Geolocation not provided"})

    # ---------- Geofencing Helper ----------
    def point_in_polygon(lat, lon, polygon):
        num = len(polygon)
        j = num - 1
        inside = False
        for i in range(num):
            yi, xi = polygon[i]
            yj, xj = polygon[j]
            if ((xi > lon) != (xj > lon)) and (lat < (yj - yi) * (lon - xi) / (xj - xi + 1e-10) + yi):
                inside = not inside
            j = i
        return inside

    # ---------- Decode face image ----------
    try:
        img_bytes = base64.b64decode(image_data.split(",")[1])
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception as e:
        return jsonify({"status": "error", "msg": f"Image decode failed: {str(e)}"})

    # ---------- Geofencing Check ----------
    try:
        student_row = db.execute("SELECT campus_id FROM users WHERE id = ?", session["user_id"])
        if not student_row or not student_row[0]["campus_id"]:
            return jsonify({"status": "error", "msg": "Student not assigned to any campus"})

        campus_id = student_row[0]["campus_id"]
        boundaries = db.execute(
            "SELECT latitude, longitude FROM campus_boundaries WHERE campus_id = ? ORDER BY point_order ASC",
            campus_id
        )
        polygon = [(b["latitude"], b["longitude"]) for b in boundaries]

        if not point_in_polygon(latitude, longitude, polygon):
            return jsonify({"status": "error", "msg": "❌ You are outside your campus! Attendance denied."})

    except Exception as e:
        return jsonify({"status": "error", "msg": f"Geofencing check failed: {str(e)}"})

    # ---------- Face Recognition + Attendance ----------
    try:
        embedding = DeepFace.represent(frame, model_name="Facenet", enforce_detection=True)[0]["embedding"]

        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("SELECT name, embedding_specs, embedding_nospecs FROM students")
        students = c.fetchall()
        conn.close()

        # ----- NEW: Only mark attendance for unique student -----
        best_match, best_score = None, 0.0
        for name, emb_specs, emb_nospecs in students:
            for emb_bytes in (emb_specs, emb_nospecs):
                if emb_bytes is None:
                    continue
                stored_embedding = np.frombuffer(emb_bytes, dtype=np.float32)
                score = cosine_similarity(embedding, stored_embedding)
                if score > best_score:
                    best_score, best_match = score, name

        # ----- NEW: Threshold check -----
        if not best_match or best_score < 0.65:
            return jsonify({"status": "error", "msg": "Face not recognized"})

        # ----- NEW: Ensure this student's face is registered to their account -----
        user_row = db.execute("SELECT username FROM users WHERE id = ?", session["user_id"])
        if user_row[0]["username"] != best_match:
            return jsonify({"status": "error", "msg": f"Face does not match logged-in account ({user_row[0]['username']})"})

        # ----- Mark attendance -----
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        ist = pytz.timezone('Asia/Kolkata')
        now = datetime.now(ist).strftime('%Y-%m-%d %H:%M:%S')
        c.execute("INSERT INTO attendance (student_name, timestamp) VALUES (?, ?)", (best_match, now))
        conn.commit()
        conn.close()
        return jsonify({"status": "success", "msg": f"Attendance marked for {best_match}"})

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

    # attach number of boundary points to each campus
    for campus in campuses:
        count = db.execute(
            "SELECT COUNT(*) as cnt FROM campus_boundaries WHERE campus_id=?",
            campus["id"]
        )[0]["cnt"]
        campus["boundary_count"] = count

    return render_template("campuses.html", campuses=campuses)



# ---------- ADD CAMPUS ----------
@app.route("/add_campus", methods=["GET", "POST"])
@login_required
def add_campus():
    if session.get("role") != "admin":
        return apology("Access denied", 403)

    if request.method == "POST":
        name = request.form.get("name").strip()
        latitudes = request.form.getlist("latitude")
        longitudes = request.form.getlist("longitude")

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

def point_in_polygon(lat, lon, polygon):
    """
    polygon = list of (lat, lon) points in order
    """
    num = len(polygon)
    j = num - 1
    inside = False
    for i in range(num):
        yi, xi = polygon[i]
        yj, xj = polygon[j]
        if ((xi > lon) != (xj > lon)) and (lat < (yj - yi) * (lon - xi) / (xj - xi + 1e-10) + yi):
            inside = not inside
        j = i
    return inside

@app.route("/update_rate_limit", methods=["POST"])
@login_required
def update_rate_limit():
    if session.get("role") != "admin":
        return redirect("/")

    num = request.form.get("limit_num")
    unit = request.form.get("limit_unit")

    # Combine them into your preferred format
    new_limit_string = f"{num} per {unit}"

    # Save to JSON
    config = get_config()
    config["login_limit"] = new_limit_string
    
    with open("config.json", "w") as f:
        json.dump(config, f, indent=4)

    flash(f"✅ Rate limit updated to: {new_limit_string}")
    return redirect(request.referrer or "/admin_dashboard")

@app.route("/verify_admin_page")
@login_required
def verify_admin_toggle():
    if session.get("role") != "admin":
        return redirect("/")
    
    # Generate a fresh 6-char CAPTCHA for this specific action
    session["toggle_captcha"] = ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))
    
    # Determine if we are turning it ON or OFF for the text
    config = get_config()
    target_state = "DISABLE" if config.get("admin_login_enabled") else "ENABLE"
    
    return render_template("verify_admin_page.html", target_state=target_state)

@app.route("/confirm_admin_toggle", methods=["POST"])
@login_required
def confirm_admin_toggle():
    if session.get("role") != "admin":
        return redirect("/")

    user_input = request.form.get("captcha_input", "").strip() # Strip user input too
    
    # 1. CAPTCHA Check
    if user_input != session.get("toggle_captcha"):
        flash("❌ Invalid Verification Code. Action cancelled.")
        return redirect("/admin_dashboard")

    # 2. Config Update (Pehle File Update Karo)
    try:
        config = get_config()
        # Toggle current state
        new_state = not config.get("admin_login_enabled", True)
        config["admin_login_enabled"] = new_state
        
        with open("config.json", "w") as f:
            json.dump(config, f, indent=4)
            
        flash(f"✅ Admin Login successfully {'Enabled' if new_state else 'Disabled'}.")
        
        # 3. Agar Disable kiya hai, toh current admin ko logout karna hai ya nahi?
        # Agar tum chahte ho admin logged in rahe par naya login na ho, toh session.clear() mat chalao.
        # Lekin security ke liye agar logout karna hai:
        if not new_state:
            session.clear()
            return redirect(url_for("login"))

    except Exception as e:
        flash(f"❌ Error updating config: {str(e)}")
        return redirect("/admin_dashboard")

    return redirect("/admin_dashboard")
@app.route("/ping", methods=["POST"])
@limiter.exempt 
@login_required
def ping():
    user_id = session.get("user_id")
    if not user_id:
        return "Unauthorized", 401
    data = request.json or {}
    page = data.get("page")
    print("PING DEBUG >>>", repr(page), type(page), repr(user_id), type(user_id))
    if page:
        db.execute(
            "UPDATE users SET last_active = CURRENT_TIMESTAMP, current_page = ? WHERE id = ?",
            str(page), user_id,
        )
    else:
        db.execute(
            "UPDATE users SET last_active = CURRENT_TIMESTAMP WHERE id = ?",
            user_id,
        )
    return "", 204
@app.route("/session-expired")
def session_expired():
    # We clear the session here just to be safe
    session.clear() 
    return render_template("expired.html")
# @app.route("/ping", methods=["POST"])
# @login_required
# def ping():
#     user_id = session.get("user_id")
#     if user_id:
#         # CS50 SQL expects parameters as a tuple
#         db.execute(
#             "UPDATE users SET last_active = CURRENT_TIMESTAMP WHERE id = ?", (user_id,)
#         )
#     return "", 204



# ---------- MAIN ----------
if __name__ == "__main__":
    init_db()
    app.run(host= '0.0.0.0', debug=True)
