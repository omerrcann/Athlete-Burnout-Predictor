import pandas as pd
import sqlite3
import ast
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_etl_pipeline(json_path, db_path, max_workouts=1000):
    print(f"ETL Boru Hattı Başlatıldı...")
    print(f"Kaynak: {json_path}\nHedef: {db_path}\n")

    if not os.path.exists(json_path):
        print("HATA: JSON dosyası bulunamadı. Lütfen data/raw/ klasörünü kontrol et.")
        return

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    islenen_antrenman_sayisi = 0
    eklenen_telemetri_satiri = 0
    baslangic_zamani = time.time()

    with open(json_path, 'r', encoding='utf-8') as file:
        for i, line in enumerate(file):
            if islenen_antrenman_sayisi >= max_workouts:
                break

            try:
                workout = ast.literal_eval(line.strip())

                if 'heart_rate' not in workout or 'speed' not in workout:
                    continue

                w_id = workout.get('id', f"w_{i}")
                u_id = workout.get('userId', 'unknown')
                sport = workout.get('sport', 'unknown')

                zamanlar = workout['timestamp']
                nabizlar = workout['heart_rate']
                hizlar = workout['speed']
                rakimlar = workout.get('altitude', [0] * len(zamanlar))

                total_duration = zamanlar[-1] - zamanlar[0] if len(zamanlar) > 1 else 0

                cursor.execute('INSERT OR IGNORE INTO Users (user_id, gender) VALUES (?, ?)', (u_id, 'unknown'))

                cursor.execute('''
                    INSERT OR REPLACE INTO Workouts (workout_id, user_id, sport_type, total_duration_sec) 
                    VALUES (?, ?, ?, ?)
                ''', (w_id, u_id, sport, total_duration))

                telemetri_verileri = []
                for t, hr, sp, alt in zip(zamanlar, nabizlar, hizlar, rakimlar):
                    telemetri_verileri.append((w_id, t, hr, sp, alt))

                cursor.executemany('''
                                   INSERT INTO Telemetry_Logs (workout_id, timestamp_sec, heart_rate, speed, altitude)
                                   VALUES (?, ?, ?, ?, ?)
                                   ''', telemetri_verileri)

                islenen_antrenman_sayisi += 1
                eklenen_telemetri_satiri += len(telemetri_verileri)

                if islenen_antrenman_sayisi % 100 == 0:
                    conn.commit()
                    print(
                        f"Durum: {islenen_antrenman_sayisi} antrenman işlendi... ({eklenen_telemetri_satiri} satır telemetri yazıldı)")

            except (ValueError, SyntaxError, KeyError, TypeError):
                # Bozuk veya eksik satırları atla
                continue


    conn.commit()
    conn.close()

    gecen_sure = round(time.time() - baslangic_zamani, 2)
    print("\n" + "=" * 40)
    print(f"ETL İŞLEMİ TAMAMLANDI! ({gecen_sure} saniye)")
    print(f"Toplam İşlenen Antrenman: {islenen_antrenman_sayisi}")
    print(f"Veritabanına Yazılan Saniyelik Log Sayısı: {eklenen_telemetri_satiri}")
    print("=" * 40)


if __name__ == "__main__":
    JSON_DOSYASI = ROOT / "data" / "raw" / "endomondoHR_proper.json"
    DB_DOSYASI = ROOT / "data" / "processed" / "burnout_model.db"


    run_etl_pipeline(JSON_DOSYASI, DB_DOSYASI, max_workouts=1000)