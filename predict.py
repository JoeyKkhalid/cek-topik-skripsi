import sys
import pandas as pd
import numpy as np
import joblib
import nltk
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from gensim.models import Word2Vec

# 1. Download & Prep Resource NLTK & Sastrawi (diarahkan ke /tmp karena filesystem Vercel read-only)
nltk.data.path.append('/tmp/nltk_data')
try:
    stop_words = set(stopwords.words('indonesian'))
except:
    nltk.download('stopwords', download_dir='/tmp/nltk_data', quiet=True)
    stop_words = set(stopwords.words('indonesian'))

factory = StemmerFactory()
stemmer = factory.create_stemmer()

# 2. Load Model (.pkl & .bin)
try:
    model_rf = joblib.load('models/model_rf_terbaik.pkl')
    w2v_model = Word2Vec.load('models/model_w2v_terbaik.bin')
    print("Model .pkl dan .bin berhasil dimuat!")
except Exception as e:
    print(f"Error saat memuat model: {e}")
    sys.exit(1)

# 3. Fungsi Ekstraksi Fitur Multi-Agregasi (300D)
def get_advanced_word2vec(tokens, model, vector_size=100):
    vectors = [model.wv[word] for word in tokens if word in model.wv]
    if len(vectors) == 0:
        return np.zeros(vector_size * 3)
    mean_vec = np.mean(vectors, axis=0)
    max_vec = np.max(vectors, axis=0)
    min_vec = np.min(vectors, axis=0)
    return np.concatenate([mean_vec, max_vec, min_vec])

# 4. Fungsi Utama Prediksi
def prediksi_judul(judul_raw):
    # Preprocessing
    teks = judul_raw.lower()
    teks = pd.Series(teks).str.replace(r'[^a-z\s]', ' ', regex=True)[0]
    teks = pd.Series(teks).str.replace(r'\s+', ' ', regex=True).str.strip()[0]
    
    tokens = [word for word in teks.split() if word not in stop_words]
    tokens_stemmed = [stemmer.stem(w) for w in tokens]
    
    # Ekstraksi Fitur 300D
    fitur = get_advanced_word2vec(tokens_stemmed, w2v_model, 100).reshape(1, -1)
    
    # Prediksi
    prediksi = model_rf.predict(fitur)[0]
    probabilitas = model_rf.predict_proba(fitur)[0]
    classes = model_rf.classes_
    
    # Format Hasil
    prob_dict = {cls: round(prob * 100, 2) for cls, prob in zip(classes, probabilitas)}
    
    return {
        "judul_input": judul_raw,
        "preprocessed": ' '.join(tokens_stemmed),
        "status_prediksi": prediksi,
        "probabilitas": prob_dict
    }

# 5. Uji Coba Langsung di Terminal
if __name__ == "__main__":
    judul_sample = "Rancang Bangun Sistem Informasi Geografis Pemetaan UMKM Berbasis Web"
    hasil = prediksi_judul(judul_sample)
    
    print("\n" + "="*50)
    print(f"Judul Input       : {hasil['judul_input']}")
    print(f"Hasil Preprocess  : {hasil['preprocessed']}")
    print(f"Prediksi Status   : {hasil['status_prediksi']}")
    print("Probabilitas      :", hasil['probabilitas'])
    print("="*50 + "\n")