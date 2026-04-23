import sqlite3
import os


def create_database(db_path="../data/processed/burnout_model.db"):
    print("Veritabanı bağlantısı kuruluyor...")

    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('''
                   CREATE TABLE IF NOT EXISTS Users
                   (
                       user_id
                       TEXT
                       PRIMARY
                       KEY,
                       gender
                       TEXT,
                       created_at
                       TIMESTAMP
                       DEFAULT
                       CURRENT_TIMESTAMP
                   )
                   ''')

    cursor.execute('''
                   CREATE TABLE IF NOT EXISTS Workouts
                   (
                       workout_id
                       TEXT
                       PRIMARY
                       KEY,
                       user_id
                       TEXT,
                       sport_type
                       TEXT,
                       total_duration_sec
                       INTEGER,
                       FOREIGN
                       KEY
                   (
                       user_id
                   ) REFERENCES Users
                   (
                       user_id
                   )
                       )
                   ''')

    cursor.execute('''
                   CREATE TABLE IF NOT EXISTS Telemetry_Logs
                   (
                       log_id
                       INTEGER
                       PRIMARY
                       KEY
                       AUTOINCREMENT,
                       workout_id
                       TEXT,
                       timestamp_sec
                       INTEGER,
                       heart_rate
                       REAL,
                       speed
                       REAL,
                       altitude
                       REAL,
                       FOREIGN
                       KEY
                   (
                       workout_id
                   ) REFERENCES Workouts
                   (
                       workout_id
                   )
                       )
                   ''')

    cursor.execute('CREATE INDEX IF NOT EXISTS idx_workout_time ON Telemetry_Logs (workout_id, timestamp_sec)')

    conn.commit()
    conn.close()
    print(f"Veritabanı ve tablolar başarıyla oluşturuldu: {db_path}")

if __name__ == "__main__":
    create_database()