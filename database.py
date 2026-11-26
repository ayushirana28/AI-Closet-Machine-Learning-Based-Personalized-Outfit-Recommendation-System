import sqlite3
import os
from werkzeug.security import generate_password_hash, check_password_hash

DB_PATH = os.path.join(
    os.path.dirname(__file__),
    "instance",
    "ai_closet.db"
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    email       TEXT NOT NULL UNIQUE,
    password    TEXT NOT NULL,
    created_at  TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS clothes (
    cloth_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id             INTEGER NOT NULL,
    image_path          TEXT NOT NULL,
    category             TEXT NOT NULL,
    color                TEXT,
    pattern              TEXT,
    predicted_category   TEXT,
    confidence           REAL,
    model_source         TEXT,
    added_at             TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id)
        REFERENCES users(user_id)
        ON DELETE CASCADE
);
"""

def get_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    # Enable foreign-key constraints.
    conn.execute("PRAGMA foreign_keys = ON")
    return conn
def init_db():
    with get_db() as db:
        db.executescript(SCHEMA)

# USERS
def add_user(name, email, password):
    """Create a new user.

    Returns:
        user_id -> successful registration
        None    -> email already exists
    """

    name = name.strip()
    email = email.lower().strip()
    if not name or not email or not password:
        return None
    try:
        with get_db() as db:
            cur = db.execute(
                """
                INSERT INTO users (name, email, password)
                VALUES (?, ?, ?)
                """,
                (
                    name,
                    email,
                    generate_password_hash(password)
                )
            )
            return cur.lastrowid
    except sqlite3.IntegrityError:
        return None

def verify_user(email, password):
    """Verify login credentials."""

    email = email.lower().strip()
    with get_db() as db:
        row = db.execute(
            "SELECT * FROM users WHERE email=?",
            (email,)
        ).fetchone()
    if row and check_password_hash(row["password"], password):
        return row
    return None
def get_user(user_id):
    """Return user information for the given user_id."""

    with get_db() as db:
        return db.execute(
            "SELECT * FROM users WHERE user_id=?",
            (user_id,)
        ).fetchone()

# CLOTHING
def add_clothing(
    user_id,
    image_path,
    category,
    color,
    pattern,
    predicted_category=None,
    confidence=None,
    model_source=None
):
    """Add a clothing item to the user's wardrobe."""

    with get_db() as db:
        cur = db.execute(
            """
            INSERT INTO clothes (
                user_id,
                image_path,
                category,
                color,
                pattern,
                predicted_category,
                confidence,
                model_source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                image_path,
                category,
                color,
                pattern,
                predicted_category,
                confidence,
                model_source
            )
        )
        return cur.lastrowid
def get_wardrobe(user_id, category=None):
    """Return wardrobe items belonging only to this user."""

    sql = """
        SELECT *
        FROM clothes
        WHERE user_id=?
    """

    args = [user_id]
    if category and category != "All":
        sql += " AND category=?"
        args.append(category)
    sql += " ORDER BY cloth_id DESC"
    with get_db() as db:
        return db.execute(sql, args).fetchall()
def get_clothing(user_id, cloth_id):
    """Return one clothing item only if it belongs to the user."""
    with get_db() as db:
        return db.execute(
            """
            SELECT *
            FROM clothes
            WHERE cloth_id=?
            AND user_id=?
            """,
            (cloth_id, user_id)
        ).fetchone()
def update_clothing(
    user_id,
    cloth_id,
    category,
    color,
    pattern
):
    """Update clothing attributes belonging to this user."""

    with get_db() as db:
        cur = db.execute(
            """
            UPDATE clothes
            SET category=?,
                color=?,
                pattern=?
            WHERE cloth_id=?
            AND user_id=?
            """,
            (
                category,
                color,
                pattern,
                cloth_id,
                user_id
            )
        )
        return cur.rowcount > 0
def delete_clothing(user_id, cloth_id):
    """Delete clothing belonging to the user.

    Returns the image_path so Flask can remove the image file.
    """

    row = get_clothing(user_id, cloth_id)
    if not row:
        return None
    with get_db() as db:
        db.execute(
            """
            DELETE FROM clothes
            WHERE cloth_id=?
            AND user_id=?
            """,
            (cloth_id, user_id)
        )
    return row["image_path"]
def count_by_category(user_id):
    """Return clothing counts dynamically by category."""

    with get_db() as db:
        rows = db.execute(
            """
            SELECT category, COUNT(*) AS n
            FROM clothes
            WHERE user_id=?
            GROUP BY category
            ORDER BY category
            """,
            (user_id,)
        ).fetchall()
    return {
        row["category"]: row["n"]
        for row in rows
    }