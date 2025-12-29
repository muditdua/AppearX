import sqlite3
import uuid
from datetime import datetime
import pytz
from werkzeug.security import generate_password_hash

# Configuration
DB_NAME = 'database.db' # Ensure this matches your filename

def insert_test_user():
    # 1. Setup Data
    enrollment = '02229802024'
    username = 'ananya'
    email = 'bca_02229802024_ananya@vipstc.edu.in'
    password = 'abcd' # This will be hashed
    role = 'abcd'
    campus_id = 2
    account_uuid = str(uuid.uuid4())
    
    # Generate Hash
    hash_pw = generate_password_hash(password)
    
    # Timezone Setup
    ist = pytz.timezone('Asia/Kolkata')
    now = datetime.now(ist).strftime('%Y-%m-%d %H:%M:%S')

    # 2. Database Connection
    conn = sqlite3.connect(DB_NAME)
    db = conn.cursor()

    try:
        # Check if Campus ID 2 exists to avoid Foreign Key Error
        db.execute("SELECT id FROM campuses WHERE id = ?", (campus_id,))
        if not db.fetchone():
            print(f"❌ Error: Campus ID {campus_id} does not exist.")
            print("Please add the campus first or change campus_id to 1.")
            return

        # 3. Execute Insert
        db.execute("""
            INSERT INTO users (
                enrollment_number, username, email, hash, role, 
                campus_id, account_uuid, created_at, face_registered
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (enrollment, username, email, hash_pw, role, 
              campus_id, account_uuid, now, 0))

        conn.commit()
        print(f"✅ User '{username}' inserted successfully with hashed password!")

    except sqlite3.IntegrityError as e:
        print(f"❌ Integrity Error: {e}")
        print("Hint: Check if the enrollment number or email is already in the database.")
    except Exception as e:
        print(f"❌ Unexpected Error: {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    insert_test_user()