import os
import sqlite3
import hashlib
import binascii
from src.security.encryption import encrypt_data, decrypt_data
from src.security.policy import validate_password_strength, check_rate_limit, record_login_attempt

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "skillgraph.db")

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create Users Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        salt TEXT NOT NULL,
        full_name TEXT NOT NULL,
        email_encrypted TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'user',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    
    # Auto-migration safety check for users table
    cursor.execute("PRAGMA table_info(users)")
    u_cols = [c[1] for c in cursor.fetchall()]
    if "email" in u_cols and "email_encrypted" not in u_cols:
        cursor.execute("ALTER TABLE users RENAME COLUMN email TO email_encrypted")
        conn.commit()

    # Create Search & Match History Table (with AES-256 encryption on candidate name & job)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS match_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        candidate_name_enc TEXT,
        job_title_enc TEXT,
        match_score REAL,
        skills_matched TEXT,
        skills_missing TEXT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(user_id) REFERENCES users(id)
    )
    """)

    # Auto-migration safety check for match_history table
    cursor.execute("PRAGMA table_info(match_history)")
    m_cols = [c[1] for c in cursor.fetchall()]
    if "candidate_name" in m_cols:
        cursor.execute("ALTER TABLE match_history RENAME COLUMN candidate_name TO candidate_name_enc")
        cursor.execute("ALTER TABLE match_history RENAME COLUMN job_title TO job_title_enc")
        conn.commit()

    # Create Activity Audit Log Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS activity_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        role TEXT,
        action TEXT,
        details TEXT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    conn.commit()
    
    # Seed default Admin and Demo User if not exists
    cursor.execute("SELECT id FROM users WHERE username = 'admin'")
    if not cursor.fetchone():
        create_user("admin", "Admin@123", "System Administrator", "admin@skillgraph.ai", role="admin", skip_policy=True, conn=conn)
        
    cursor.execute("SELECT id FROM users WHERE username = 'candidate'")
    if not cursor.fetchone():
        create_user("candidate", "User@123", "Demo Candidate", "candidate@skillgraph.ai", role="user", skip_policy=True, conn=conn)

    conn.close()

def hash_password(password: str, salt: str = None) -> tuple:
    if salt is None:
        salt = binascii.hexlify(os.urandom(16)).decode()
    pwdhash = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("ascii"), 100000)
    return binascii.hexlify(pwdhash).decode("ascii"), salt

def create_user(username, password, full_name, email, role="user", skip_policy=False, conn=None):
    # Enforce password security policy
    if not skip_policy:
        valid_pwd, pwd_msg = validate_password_strength(password)
        if not valid_pwd:
            return False, pwd_msg

    should_close = False
    if conn is None:
        conn = sqlite3.connect(DB_PATH)
        should_close = True
        
    pwd_hash, salt = hash_password(password)
    email_encrypted = encrypt_data(email.strip().lower())
    
    try:
        cursor = conn.cursor()
        cursor.execute("""
        INSERT INTO users (username, password_hash, salt, full_name, email_encrypted, role)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (username.strip().lower(), pwd_hash, salt, full_name.strip(), email_encrypted, role))
        conn.commit()
        return True, "User registered securely with AES-256 encrypted profile!"
    except sqlite3.IntegrityError as e:
        if "username" in str(e):
            return False, "Username already exists."
        elif "email" in str(e):
            return False, "Email already registered."
        return False, "Integrity error during registration."
    finally:
        if should_close:
            conn.close()

def verify_user(username, password, required_role=None):
    u_norm = username.strip().lower()
    
    # 1. Check rate limit / brute-force lockout
    allowed, rate_msg = check_rate_limit(u_norm)
    if not allowed:
        return False, rate_msg

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
    SELECT id, username, password_hash, salt, full_name, email_encrypted, role 
    FROM users WHERE username = ?
    """, (u_norm,))
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        record_login_attempt(u_norm, success=False)
        return False, "Invalid username or credentials."
    
    user_id, uname, stored_hash, salt, full_name, email_enc, role = row
    test_hash, _ = hash_password(password, salt)
    if test_hash != stored_hash:
        record_login_attempt(u_norm, success=False)
        return False, "Incorrect password. Attempt logged for security."
        
    if required_role and role != required_role:
        record_login_attempt(u_norm, success=False)
        return False, f"Access denied. Account does not have '{required_role}' privileges."
        
    # Reset failed attempts upon successful verification
    record_login_attempt(u_norm, success=True)
    
    user_data = {
        "id": user_id,
        "username": uname,
        "full_name": full_name,
        "email": decrypt_data(email_enc),
        "role": role
    }
    log_activity(uname, role, "LOGIN", f"User {uname} logged in securely as {role}")
    return True, user_data

def log_activity(username, role, action, details):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
        INSERT INTO activity_logs (username, role, action, details)
        VALUES (?, ?, ?, ?)
        """, (username, role, action, details))
        conn.commit()
        conn.close()
    except Exception:
        pass

def save_match_history(user_id, candidate_name, job_title, match_score, skills_matched, skills_missing, *args, **kwargs):
    try:
        import json
        cand_enc = encrypt_data(candidate_name)
        job_enc = encrypt_data(job_title)
        
        # Safely extract components if passed as keyword or positional argument
        components = kwargs.get("components")
        if not components and len(args) > 0:
            components = args[0]
            
        comp_str = json.dumps(components) if components else "{}"
        
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # Ensure column components_json exists
        cursor.execute("PRAGMA table_info(match_history)")
        cols = [c[1] for c in cursor.fetchall()]
        if "components_json" not in cols:
            cursor.execute("ALTER TABLE match_history ADD COLUMN components_json TEXT")
            conn.commit()

        cursor.execute("""
        INSERT INTO match_history (user_id, candidate_name_enc, job_title_enc, match_score, skills_matched, skills_missing, components_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (user_id, cand_enc, job_enc, match_score, ",".join(skills_matched), ",".join(skills_missing), comp_str))
        conn.commit()
        conn.close()
    except Exception:
        pass

def get_recent_matches(limit=50):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Check if components_json exists
    cursor.execute("PRAGMA table_info(match_history)")
    cols = [c[1] for c in cursor.fetchall()]
    has_comp = "components_json" in cols
    
    if has_comp:
        cursor.execute("""
        SELECT id, candidate_name_enc, job_title_enc, match_score, skills_matched, skills_missing, timestamp, components_json
        FROM match_history ORDER BY id DESC LIMIT ?
        """, (limit,))
    else:
        cursor.execute("""
        SELECT id, candidate_name_enc, job_title_enc, match_score, skills_matched, skills_missing, timestamp, '{}'
        FROM match_history ORDER BY id DESC LIMIT ?
        """, (limit,))
        
    rows = cursor.fetchall()
    conn.close()
    
    # Decrypt AES-256 records for authorized admin view
    decrypted_rows = []
    for r in rows:
        row_id, cand_enc, job_enc, score, s_match, s_miss, ts, comp_str = r
        decrypted_rows.append((
            row_id,
            decrypt_data(cand_enc),
            decrypt_data(job_enc),
            score,
            s_match,
            s_miss,
            ts,
            comp_str or "{}"
        ))
    return decrypted_rows

def get_user_info_non_personal():
    """
    Returns aggregated non-personal user account statistics for Admin view:
    ID, Username, Role, Joined Date, Total Matches Analyzed, Average Compatibility Score.
    Excludes personal data (emails, contact numbers, passwords, personal addresses).
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
    SELECT u.id, u.username, u.role, u.created_at,
           COUNT(m.id) as total_evaluations,
           IFNULL(ROUND(AVG(m.match_score), 1), 0.0) as mean_score
    FROM users u
    LEFT JOIN match_history m ON u.id = m.user_id
    GROUP BY u.id
    ORDER BY u.id ASC
    """)
    rows = cursor.fetchall()
    conn.close()
    return rows

def get_system_stats():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM users WHERE role='user'")
    total_users = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM match_history")
    total_matches = cursor.fetchone()[0]
    cursor.execute("SELECT AVG(match_score) FROM match_history")
    avg_score = cursor.fetchone()[0] or 0.0
    conn.close()
    return {
        "total_users": total_users,
        "total_matches": total_matches,
        "avg_match_score": round(avg_score, 1)
    }
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM users WHERE role='user'")
    total_users = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM match_history")
    total_matches = cursor.fetchone()[0]
    cursor.execute("SELECT AVG(match_score) FROM match_history")
    avg_score = cursor.fetchone()[0] or 0.0
    conn.close()
    return {
        "total_users": total_users,
        "total_matches": total_matches,
        "avg_match_score": round(avg_score, 1)
    }

# Initialize database on module import
init_db()
