import sqlite3
import pandas as pd
import os

DB_NAME = "database.db"
CSV_PATH = os.path.join("data", "data_skripsi.csv")

def init_database():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    # 1. Tabel Users (Untuk Card Login)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            nama TEXT NOT NULL,
            role TEXT NOT NULL -- 'mahasiswa' atau 'admin'
        )
    ''')
    
    # 2. Tabel Skripsi (Untuk CRUD Dosen)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS skripsi (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            judul TEXT NOT NULL,
            status TEXT NOT NULL,
            tahun INTEGER DEFAULT 2024
        )
    ''')
    
    # Insert User Default (Jika belum ada)
    cursor.execute("SELECT COUNT(*) FROM users")
    if cursor.fetchone()[0] == 0:
        cursor.executemany('''
            INSERT INTO users (username, password, nama, role) VALUES (?, ?, ?, ?)
        ''', [
            ('admin', 'admin123', 'Dosen Penguji / Kaprodi', 'admin'),
            ('mahasiswa', 'mhs123', 'Mahasiswa Informatika', 'mahasiswa')
        ])
        print("[INFO] Account Default Dibuat: Admin (admin/admin123) | Mahasiswa (mahasiswa/mhs123)")
        
    # Import Data CSV ke Database (Jika tabel skripsi kosong)
    cursor.execute("SELECT COUNT(*) FROM skripsi")
    if cursor.fetchone()[0] == 0 and os.path.exists(CSV_PATH):
        # MENGATASI UNICODEDECODEERROR: Coba baca dengan encoding latin-1
        try:
            df = pd.read_csv(CSV_PATH, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(CSV_PATH, encoding='latin-1')

        # Normalisasi nama kolom menjadi lowercase agar aman dari KeyError
        df.columns = [str(col).strip().lower() for col in df.columns]

        # Deteksi kolom 'judul', 'status', dan 'tahun' secara otomatis
        col_judul = next((col for col in df.columns if 'judul' in col), df.columns[-1])
        col_status = next((col for col in df.columns if 'status' in col), None)
        col_tahun = next((col for col in df.columns if 'tahun' in col), None)

        count = 0
        for _, row in df.iterrows():
            judul_val = str(row[col_judul]).strip() if pd.notna(row[col_judul]) else ""
            status_val = str(row[col_status]).strip() if col_status and pd.notna(row[col_status]) else "Diterima"
            
            try:
                tahun_val = int(row[col_tahun]) if col_tahun and pd.notna(row[col_tahun]) else 2024
            except ValueError:
                tahun_val = 2024

            if judul_val and judul_val.lower() != 'nan':
                cursor.execute(
                    "INSERT INTO skripsi (judul, status, tahun) VALUES (?, ?, ?)",
                    (judul_val, status_val, tahun_val)
                )
                count += 1
                
        print(f"[SUCCESS] Berhasil mengimpor {count} data skripsi dari CSV ke {DB_NAME}")
        
    conn.commit()
    conn.close()
    print("[SUCCESS] Inisialisasi Database Selesai!")

if __name__ == "__main__":
    init_database()