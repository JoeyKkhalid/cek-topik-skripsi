import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Map Kata Kunci Jenuh & Saran Alternatif
OVERUSED_KEYWORDS = {
    "yolov8": "Metode YOLOv8 sudah sangat sering digunakan. Pertimbangkan menggunakan YOLOv10, Vision Transformer (ViT), atau SAM.",
    "knn": "Algoritma KNN tergolong sangat dasar. Pertimbangkan menggunakan XGBoost, LightGBM, atau CatBoost.",
    "naive bayes": "Metode Naive Bayes sudah sangat umum. Cobalah mengeksplorasi IndoBERT untuk klasifikasi teks.",
    "cnn": "Jika menggunakan CNN standar, tambahkan arsitektur spesifik seperti EfficientNet atau mekanisme Attention."
}

def title_to_vector(text, w2v_model, vector_size=300):
    """
    Mengubah teks judul menjadi vektor 300 dimensi menggunakan Word2Vec (Mean Aggregation)
    """
    words = text.lower().split()
    word_vecs = [w2v_model.wv[w] for w in words if w in w2v_model.wv]
    
    if len(word_vecs) == 0:
        return np.zeros(vector_size)
    
    return np.mean(word_vecs, axis=0)

def get_top_n_similar_titles(input_vector, historical_vectors, df_historical, top_n=3):
    """
    Menghitung Cosine Similarity dan mengambil Top-N judul historis paling mirip
    """
    similarities = cosine_similarity(input_vector.reshape(1, -1), historical_vectors)[0]
    top_indices = np.argsort(similarities)[::-1][:top_n]
    
    results = []
    for idx in top_indices:
        sim_score = float(similarities[idx])
        row = df_historical.iloc[idx]
        results.append({
            "judul": row['judul'],
            "status_historis": row['status'],
            "tahun": row.get('tahun', '2024'),
            "similarity_score": round(sim_score * 100, 2)
        })
        
    max_similarity = round(float(similarities[top_indices[0]]) * 100, 2)
    return max_similarity, results

def generate_recommendations(input_title, max_similarity, top_similar_list, threshold=75.0):
    """
    Menghasilkan status kelayakan dan saran alternatif kata kunci
    """
    title_lower = input_title.lower()
    detected_warnings = []
    
    for kw, saran in OVERUSED_KEYWORDS.items():
        if kw in title_lower:
            detected_warnings.append({"keyword": kw.upper(), "saran": saran})
            
    if max_similarity >= threshold:
        status = "Berisiko Duplikasi / Ditolak"
        pesan = f"Judul memiliki kemiripan semantik tinggi ({max_similarity}%) dengan skripsi terdahulu."
    elif max_similarity >= 60.0:
        status = "Perlu Revisi"
        pesan = f"Judul memiliki indikasi kemiripan sedang ({max_similarity}%). Disarankan memperjelas objek riset."
    else:
        status = "Diterima / Layak Ditinjau"
        pesan = "Judul memiliki kebaruan semantik yang baik."

    return {
        "status": status,
        "max_similarity": max_similarity,
        "pesan": pesan,
        "warnings": detected_warnings,
        "top_similar": top_similar_list
    }