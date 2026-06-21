import sqlite3
import os
import hashlib
import hmac
from datetime import datetime

# Default Database Path Setup
DB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "db"))
DB_PATH = os.path.join(DB_DIR, "database.db")

def _connect(db_path=DB_PATH):
    """Returns a SQLite connection with 10s timeout and WAL mode enabled for concurrent access."""
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn

def init_db(db_path=DB_PATH):
    """Initializes the database schema if it doesn't already exist."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = _connect(db_path)
    c = conn.cursor()
    
    # 1. Users Table
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # 2. Sessions Table (Calibration scaler files are tracked per session)
    c.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            calibration_file TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            ended_at TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)
    
    # 3. Prediction Logs Table (Chronological arousal, valence, and emotion logs)
    c.execute("""
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            arousal REAL NOT NULL,
            valence REAL NOT NULL,
            emotion TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions (id)
        )
    """)
    
    conn.commit()
    conn.close()


def hash_password(password, salt=None):
    """Securely hashes a password using PBKDF2-HMAC-SHA256 with 100,000 iterations."""
    if salt is None:
        salt = os.urandom(16).hex()
    hashed = hashlib.pbkdf2_hmac(
        'sha256', 
        password.encode('utf-8'), 
        salt.encode('utf-8'), 
        100000
    ).hex()
    return hashed, salt


def register_user(username, password, db_path=DB_PATH):
    """Registers a new user. Returns user info dict or success status."""
    init_db(db_path)
    conn = _connect(db_path)
    c = conn.cursor()
    
    hashed_pw, salt = hash_password(password)
    try:
        c.execute(
            "INSERT INTO users (username, password_hash, salt) VALUES (?, ?, ?)",
            (username, hashed_pw, salt)
        )
        conn.commit()
        user_id = c.lastrowid
        return {"success": True, "user_id": user_id, "username": username}
    except sqlite3.IntegrityError:
        return {"success": False, "error": "Username already exists."}
    finally:
        conn.close()


def login_user(username, password, db_path=DB_PATH):
    """Validates user credentials against the SQLite database."""
    init_db(db_path)
    conn = _connect(db_path)
    c = conn.cursor()
    
    c.execute("SELECT id, password_hash, salt FROM users WHERE username = ?", (username,))
    row = c.fetchone()
    conn.close()
    
    if not row:
        return {"success": False, "error": "Invalid username or password."}
        
    user_id, correct_hash, salt = row
    check_hash, _ = hash_password(password, salt)
    
    if hmac.compare_digest(check_hash, correct_hash):
        return {"success": True, "user_id": user_id, "username": username}
    else:
        return {"success": False, "error": "Invalid username or password."}


def create_session(user_id, name, calibration_file=None, db_path=DB_PATH):
    """Creates a new inference session in the DB."""
    init_db(db_path)
    conn = _connect(db_path)
    c = conn.cursor()
    
    c.execute(
        "INSERT INTO sessions (user_id, name, calibration_file) VALUES (?, ?, ?)",
        (user_id, name, calibration_file)
    )
    conn.commit()
    session_id = c.lastrowid
    conn.close()
    return session_id


def end_session(session_id, db_path=DB_PATH):
    """Updates the ended_at timestamp for a session."""
    conn = _connect(db_path)
    c = conn.cursor()
    c.execute(
        "UPDATE sessions SET ended_at = ? WHERE id = ?",
        (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), session_id)
    )
    conn.commit()
    conn.close()


def log_prediction(session_id, arousal, valence, emotion, db_path=DB_PATH):
    """Saves a single classification log into SQLite."""
    conn = _connect(db_path)
    c = conn.cursor()
    c.execute(
        "INSERT INTO prediction_logs (session_id, arousal, valence, emotion) VALUES (?, ?, ?, ?)",
        (session_id, arousal, valence, emotion)
    )
    conn.commit()
    conn.close()


def get_user_history(user_id, db_path=DB_PATH):
    """Pulls session statistics and summaries for a specific user ID."""
    init_db(db_path)
    conn = _connect(db_path)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    c.execute("""
        SELECT 
            s.id, s.name, s.calibration_file, s.created_at, s.ended_at,
            COUNT(l.id) as log_count,
            AVG(l.arousal) as avg_arousal,
            AVG(l.valence) as avg_valence
        FROM sessions s
        LEFT JOIN prediction_logs l ON s.id = l.session_id
        WHERE s.user_id = ?
        GROUP BY s.id
        ORDER BY s.created_at DESC
    """, (user_id,))
    
    sessions = [dict(row) for row in c.fetchall()]
    conn.close()
    return sessions


def get_session_details(session_id, db_path=DB_PATH):
    """Gets detailed prediction arrays over time for session plots."""
    conn = _connect(db_path)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    c.execute("SELECT * FROM sessions WHERE id = ?", (session_id,))
    session = c.fetchone()
    if not session:
        conn.close()
        return None
        
    c.execute("""
        SELECT timestamp, arousal, valence, emotion 
        FROM prediction_logs 
        WHERE session_id = ? 
        ORDER BY timestamp ASC
    """, (session_id,))
    
    logs = [dict(row) for row in c.fetchall()]
    conn.close()
    
    return {
        "session": dict(session),
        "logs": logs
    }


def update_user(user_id, new_username=None, new_password=None, db_path=DB_PATH):
    """Updates user username or password (re-salts/hashes)."""
    conn = _connect(db_path)
    c = conn.cursor()
    try:
        if new_username:
            c.execute("UPDATE users SET username = ? WHERE id = ?", (new_username, user_id))
        if new_password:
            hashed_pw, salt = hash_password(new_password)
            c.execute("UPDATE users SET password_hash = ?, salt = ? WHERE id = ?", (hashed_pw, salt, user_id))
        conn.commit()
        return {"success": True}
    except sqlite3.IntegrityError:
        return {"success": False, "error": "Username already exists."}
    finally:
        conn.close()


def delete_user(user_id, db_path=DB_PATH):
    """Deletes a user and cascades deletion to sessions and logs."""
    conn = _connect(db_path)
    c = conn.cursor()
    try:
        # 1. Delete prediction logs for user's sessions
        c.execute("""
            DELETE FROM prediction_logs 
            WHERE session_id IN (SELECT id FROM sessions WHERE user_id = ?)
        """, (user_id,))
        
        # 2. Delete user's sessions
        c.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
        
        # 3. Delete user account
        c.execute("DELETE FROM users WHERE id = ?", (user_id,))
        
        conn.commit()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        conn.close()


def update_session(session_id, name, db_path=DB_PATH):
    """Renames an existing session."""
    conn = _connect(db_path)
    c = conn.cursor()
    try:
        c.execute("UPDATE sessions SET name = ? WHERE id = ?", (name, session_id))
        conn.commit()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        conn.close()


def delete_session(session_id, db_path=DB_PATH):
    """Deletes a session and its prediction logs."""
    conn = _connect(db_path)
    c = conn.cursor()
    try:
        # 1. Delete logs
        c.execute("DELETE FROM prediction_logs WHERE session_id = ?", (session_id,))
        
        # 2. Delete session
        c.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        
        conn.commit()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        conn.close()


def get_session_user_id(session_id, db_path=DB_PATH):
    """Retrieves the user_id associated with a session_id."""
    conn = _connect(db_path)
    c = conn.cursor()
    c.execute("SELECT user_id FROM sessions WHERE id = ?", (session_id,))
    row = c.fetchone()
    conn.close()
    return row[0] if row else None
