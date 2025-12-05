import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "sentiments.db")


def get_conn(path: str = None):
    if not path:
        path = DB_PATH
    conn = sqlite3.connect(path, check_same_thread=False)
    return conn


def init_db(path: str = None):
    conn = get_conn(path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sentiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def insert_sentiment(text: str, sentiment: str, conn=None):
    if conn is None:
        conn = get_conn()
    cur = conn.cursor()
    ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute("INSERT INTO sentiments (text, sentiment, timestamp) VALUES (?, ?, ?)", (text, sentiment, ts))
    conn.commit()
    return cur.lastrowid


def get_recent(limit: int = 50, conn=None):
    if conn is None:
        conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT id, text, sentiment, timestamp FROM sentiments ORDER BY timestamp DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    return rows


if __name__ == "__main__":
    c = init_db()
    insert_sentiment("Hôm nay tôi rất vui", "POSITIVE", c)
    print(get_recent(5, c))
