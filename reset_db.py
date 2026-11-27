import sqlite3
import os
from src.auth.auth_service import hash_password, DB_PATH
from src.security.encryption import encrypt_data

def reset_database():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS users")
    cur.execute("DROP TABLE IF EXISTS match_history")
    cur.execute("DROP TABLE IF EXISTS activity_logs")
    conn.commit()

    cur.execute("""
    CREATE TABLE users (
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

    cur.execute("""
    CREATE TABLE match_history (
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

    cur.execute("""
    CREATE TABLE activity_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        role TEXT,
        action TEXT,
        details TEXT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    conn.commit()

    # Seed default admin and candidate
    adm_hash, adm_salt = hash_password("Admin@123")
    cur.execute(
        "INSERT INTO users (username, password_hash, salt, full_name, email_encrypted, role) VALUES (?, ?, ?, ?, ?, ?)",
        ("admin", adm_hash, adm_salt, "System Administrator", encrypt_data("admin@skillgraph.ai"), "admin")
    )

    cand_hash, cand_salt = hash_password("User@123")
    cur.execute(
        "INSERT INTO users (username, password_hash, salt, full_name, email_encrypted, role) VALUES (?, ?, ?, ?, ?, ?)",
        ("candidate", cand_hash, cand_salt, "Demo Candidate", encrypt_data("candidate@skillgraph.ai"), "user")
    )

    conn.commit()
    cur.execute("SELECT id, username, full_name, role FROM users")
    users = cur.fetchall()
    conn.close()
    print("Database wiped fresh!")
    print("Clean users seeded:", users)

if __name__ == "__main__":
    reset_database()
