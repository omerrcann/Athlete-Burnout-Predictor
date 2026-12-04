import sqlite3
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "processed" / "burnout_model.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS Users (
    user_id    TEXT PRIMARY KEY,
    gender     TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS Workouts (
    workout_id         TEXT PRIMARY KEY,
    user_id            TEXT,
    sport_type         TEXT,
    total_duration_sec INTEGER,
    FOREIGN KEY (user_id) REFERENCES Users (user_id)
);

CREATE TABLE IF NOT EXISTS Telemetry_Logs (
    log_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    workout_id    TEXT,
    timestamp_sec INTEGER,
    heart_rate    REAL,
    speed         REAL,
    altitude      REAL,
    FOREIGN KEY (workout_id) REFERENCES Workouts (workout_id)
);

CREATE INDEX IF NOT EXISTS idx_workout_time ON Telemetry_Logs (workout_id, timestamp_sec);
"""


def create_database(db_path: Path = DEFAULT_DB) -> None:
    print("Veritabanı bağlantısı kuruluyor...")
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA)

    print(f"Veritabanı ve tablolar başarıyla oluşturuldu: {db_path}")


if __name__ == "__main__":
    create_database()
