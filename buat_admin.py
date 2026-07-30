"""
Skrip untuk membuat akun ADMIN langsung dari backend.
Gunakan ini karena halaman register publik sekarang hanya bisa
membuat akun 'mahasiswa'.

Cara pakai:
    python buat_admin.py
"""

import sqlite3
import getpass

DB_NAME = "database.db"


def buat_admin():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    nama = input("Nama lengkap admin: ").strip()
    username = input("Username admin: ").strip()
    password = getpass.getpass("Password (min 6 karakter): ")

    if not nama or not username or len(password) < 6:
        print("[GAGAL] Nama/username wajib diisi dan password minimal 6 karakter.")
        conn.close()
        return

    existing = cursor.execute(
        "SELECT id FROM users WHERE username = ?", (username,)
    ).fetchone()

    if existing:
        print(f"[GAGAL] Username '{username}' sudah terdaftar.")
        conn.close()
        return

    cursor.execute(
        "INSERT INTO users (username, password, nama, role) VALUES (?, ?, ?, ?)",
        (username, password, nama, "admin"),
    )
    conn.commit()
    conn.close()
    print(f"[SUKSES] Akun admin '{username}' berhasil dibuat.")


if __name__ == "__main__":
    buat_admin()
