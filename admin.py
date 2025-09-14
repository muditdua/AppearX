import sqlite3
from werkzeug.security import generate_password_hash
import uuid

DB_FILE = "database.db"

conn = sqlite3.connect(DB_FILE)
c = conn.cursor()

# Admin details
enrollment_number = "99999999999"
username = "admin"
email = "admin@example.com"
password = "admin"  # choose a strong password
role = "admin"
account_uuid = str(uuid.uuid4())

# Hash the password
hashed_pw = generate_password_hash(password)

# Insert admin into users table
c.execute("""
INSERT INTO users (enrollment_number, username, email, hash, role, account_uuid, face_registered)
VALUES (?, ?, ?, ?, ?, ?, 0)
""", (enrollment_number, username, email, hashed_pw, role, account_uuid))

conn.commit()
conn.close()

print(f"✅ Admin created! Username: {username}, Email: {email}, Password: {password}")
