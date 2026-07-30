import os
import re
import sqlite3
import joblib
import gensim
import nltk
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, session, flash
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Import Modul Buatan
from validator import validate_input_title
from recommender import get_top_n_similar_titles, generate_recommendations

# Download Stopwords NLTK (diarahkan ke /tmp karena filesystem Vercel read-only)
nltk.data.path.append('/tmp/nltk_data')
nltk.download('stopwords', download_dir='/tmp/nltk_data', quiet=True)
stop_words = set(stopwords.words('indonesian'))

# Inisialisasi Stemmer Sastrawi
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# 1. Inisialisasi Aplikasi Flask
app = Flask(__name__)
app.secret_key = 'skripsi_nusa_putra_secret_key_2026'

# 2. Memuat Model Machine Learning & Word2Vec
print("[INFO] Sedang memuat model Random Forest dan Word2Vec...")
MODEL_DIR = 'models'
model_rf = joblib.load(os.path.join(MODEL_DIR, 'model_rf_terbaik.pkl'))
w2v_model = gensim.models.Word2Vec.load(os.path.join(MODEL_DIR, 'model_w2v_terbaik.bin'))
print("[INFO] Model berhasil dimuat ke dalam memori!")

# Fungsi Koneksi Database SQLite
def get_db_connection():
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row
    return conn

# 3. Preprocessing Teks (Sastrawi + NLTK Stopwords)
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = [word for word in text.split() if word not in stop_words]
    stemmed_text = stemmer.stem(' '.join(words))
    return stemmed_text.split()

# 4. Ekstraksi Fitur Multi-Agregasi (Mean, Max, Min = 300 Dimensi)
def get_advanced_word2vec(tokens, model):
    vectors = [model.wv[word] for word in tokens if word in model.wv]
    vector_size = model.vector_size 
    if len(vectors) == 0:
        return np.zeros(vector_size * 3)
    mean_vec = np.mean(vectors, axis=0)
    max_vec = np.max(vectors, axis=0)
    min_vec = np.min(vectors, axis=0)
    return np.concatenate([mean_vec, max_vec, min_vec])

# ==========================================
# OPTIMISASI PERFORMA: PERMANENT DISK CACHING
# ==========================================
DF_HISTORIS = None
HISTORICAL_VECS = None
CACHE_FILE_PATH = os.path.join(MODEL_DIR, 'historical_cache.pkl')

def reload_historical_cache(force_rebuild=False):
    global DF_HISTORIS, HISTORICAL_VECS
    conn = get_db_connection()
    DF_HISTORIS = pd.read_sql_query("SELECT * FROM skripsi", conn)
    conn.close()
    
    if DF_HISTORIS.empty:
        HISTORICAL_VECS = np.array([])
        print("[WARNING] Database skripsi historis masih kosong!")
        return

    # 1. Coba Muat dari File Cache Jika Sudah Ada (Super Cepat < 0.1 Detik)
    if os.path.exists(CACHE_FILE_PATH) and not force_rebuild:
        try:
            cache_data = joblib.load(CACHE_FILE_PATH)
            if len(cache_data['df']) == len(DF_HISTORIS):
                HISTORICAL_VECS = cache_data['vecs']
                print(f"[INFO] Cache dimuat dari Disk! Total {len(HISTORICAL_VECS)} data siap digunakan.")
                return
        except Exception:
            pass # Jika file cache error, lanjut ke hitung ulang

    # 2. Jika Belum Ada Cache / Data Berubah, Hitung Ulang (Hanya 1x Pertama)
    print(f"[INFO] Memproses stemming {len(DF_HISTORIS)} data historis (Mohon tunggu sebentar)...")
    vecs_list = []
    for j in DF_HISTORIS['judul']:
        tokens = preprocess_text(j)
        vecs_list.append(get_advanced_word2vec(tokens, w2v_model))
    
    HISTORICAL_VECS = np.array(vecs_list)
    
    # Simpan ke file agar run berikutnya instan
    joblib.dump({'df': DF_HISTORIS, 'vecs': HISTORICAL_VECS}, CACHE_FILE_PATH)
    print("[INFO] Vektor historis berhasil dihitung & disimpan ke disk!")

# Panggil sekali saat aplikasi pertama kali dinyalakan
reload_historical_cache()

# ==========================================
# ROUTES / HALAMAN APLIKASI WEB
# ==========================================

# ROUTE 1: Halaman Login (Card Login Multi-User)
@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ? AND password = ?', 
                            (username, password)).fetchone()
        conn.close()
        
        if user:
            session['logged_in'] = True
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['nama'] = user['nama']
            session['role'] = user['role']
            
            if user['role'] == 'admin':
                return redirect(url_for('dashboard_admin'))
            else:
                return redirect(url_for('dashboard_mahasiswa'))
        else:
            flash('Username atau Password salah!', 'danger')
            
    return render_template('login.html')

# ROUTE 1B: Halaman Registrasi Akun Baru
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        nama = request.form.get('nama', '').strip()
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        # Registrasi publik selalu membuat akun mahasiswa.
        # Akun admin dibuat langsung di backend (lihat init_db.py / buat_admin.py).
        role = 'mahasiswa'

        if not nama or not username or not password:
            flash('Semua kolom wajib diisi!', 'danger')
        elif password != confirm_password:
            flash('Konfirmasi password tidak cocok!', 'danger')
        elif len(password) < 6:
            flash('Password minimal 6 karakter!', 'danger')
        else:
            conn = get_db_connection()
            existing = conn.execute('SELECT id FROM users WHERE username = ?', (username,)).fetchone()

            if existing:
                conn.close()
                flash('Username sudah terdaftar, silakan gunakan username lain!', 'danger')
            else:
                conn.execute(
                    'INSERT INTO users (username, password, nama, role) VALUES (?, ?, ?, ?)',
                    (username, password, nama, role)
                )
                conn.commit()
                conn.close()
                flash('Registrasi berhasil! Silakan masuk dengan akun Anda.', 'success')
                return redirect(url_for('login'))

    return render_template('register.html')

# ROUTE 2: Dashboard Mahasiswa (Uji Judul, Random Forest, & Top-N Rekomendasi)
@app.route('/mahasiswa', methods=['GET', 'POST'])
def dashboard_mahasiswa():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
        
    hasil_rekomendasi = None
    error_msg = None
    
    if request.method == 'POST':
        input_judul = request.form.get('judul', '').strip()
        
        # Step A: Filter Input Gibberish / Teks Acak
        is_valid, msg = validate_input_title(input_judul, w2v_model)
        if not is_valid:
            error_msg = msg
        else:
            # Step B: Preprocessing & Ekstraksi Fitur Vektor
            tokens = preprocess_text(input_judul)
            fitur_vektor = get_advanced_word2vec(tokens, w2v_model)
            fitur_vektor_2d = fitur_vektor.reshape(1, -1)
            
            # Step C: Prediksi Probabilitas Random Forest
            probabilitas = model_rf.predict_proba(fitur_vektor_2d)[0]
            classes = list(model_rf.classes_)
            idx_ditolak = classes.index('Ditolak') if 'Ditolak' in classes else 1
            prob_ditolak = float(probabilitas[idx_ditolak])
            
            # Step D: Ambil Data dari RAM (SUPER FAST)
            global DF_HISTORIS, HISTORICAL_VECS
            if DF_HISTORIS is None or DF_HISTORIS.empty:
                reload_historical_cache()

            if DF_HISTORIS.empty:
                error_msg = "Database skripsi historis masih kosong. Silakan tambahkan data melalui akun Admin."
            else:
                # Step E: Hitung Top-3 Similarity & Buat Rekomendasi Instan
                max_sim, top_n_list = get_top_n_similar_titles(fitur_vektor, HISTORICAL_VECS, DF_HISTORIS, top_n=3)
                hasil_rekomendasi = generate_recommendations(input_judul, max_sim, top_n_list)
                
                # Tambahkan Informasi Hasil Prediksi Random Forest
                hasil_rekomendasi['input_judul'] = input_judul
                hasil_rekomendasi['prob_ditolak'] = round(prob_ditolak * 100, 2)

    return render_template('dashboard_mahasiswa.html', hasil=hasil_rekomendasi, error=error_msg)

# ROUTE 3: Dashboard Admin / Dosen (Tabel CRUD Data Skripsi)
@app.route('/admin')
def dashboard_admin():
    if not session.get('logged_in') or session.get('role') != 'admin':
        return redirect(url_for('login'))
        
    conn = get_db_connection()
    skripsi_list = conn.execute('SELECT * FROM skripsi ORDER BY id DESC').fetchall()
    conn.close()
    
    return render_template('dashboard_admin.html', skripsi_list=skripsi_list)

# ROUTE 4: CRUD Admin - Tambah Judul Skripsi Baru
@app.route('/admin/add', methods=['POST'])
def add_skripsi():
    if session.get('role') == 'admin':
        judul = request.form['judul']
        status = request.form['status']
        tahun = request.form['tahun']
        
        conn = get_db_connection()
        conn.execute('INSERT INTO skripsi (judul, status, tahun) VALUES (?, ?, ?)', (judul, status, tahun))
        conn.commit()
        conn.close()
        
        # Paksa rebuild cache karena ada data baru
        reload_historical_cache(force_rebuild=True)
        flash('Data judul berhasil ditambahkan ke database!', 'success')
    return redirect(url_for('dashboard_admin'))

# ROUTE 5: CRUD Admin - Hapus Judul Skripsi
@app.route('/admin/delete/<int:id>')
def delete_skripsi(id):
    if session.get('role') == 'admin':
        conn = get_db_connection()
        conn.execute('DELETE FROM skripsi WHERE id = ?', (id,))
        conn.commit()
        conn.close()
        
        # Paksa rebuild cache karena ada data dihapus
        reload_historical_cache(force_rebuild=True)
        flash('Data judul berhasil dihapus!', 'warning')
    return redirect(url_for('dashboard_admin'))

# ROUTE 6: Logout
@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

# 5. Jalankan Server Flask
if __name__ == '__main__':
    app.run(debug=True, port=5000)