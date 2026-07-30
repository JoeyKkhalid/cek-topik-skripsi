import re
import numpy as np

def validate_input_title(text, w2v_model=None, min_words=4, max_oov_ratio=0.5):
    """
    Memvalidasi apakah input judul valid atau sekadar karakter acak (gibberish).
    """
    text_clean = text.strip()
    words = text_clean.split()
    
    # 1. Cek Jumlah Kata Minimal
    if len(words) < min_words:
        return False, f"Judul terlalu pendek. Minimal harus terdiri dari {min_words} kata."
    
    # 2. Cek Karakter Berulang Secara Ekstrem (misal: "kkkkkhgj...")
    if re.search(r'(.)\1{3,}', text_clean.lower()):
        return False, "Input terdeteksi mengandung karakter berulang acak (Gibberish)."
    
    # 3. Cek Rasio Huruf Vokal (Bahasa Indonesia pasti memiliki vokal)
    vowels = re.findall(r'[aeiouAEIOU]', text_clean)
    letters = re.findall(r'[a-zA-Z]', text_clean)
    if len(letters) == 0:
        return False, "Input harus berupa teks huruf yang valid."
        
    vowel_ratio = len(vowels) / len(letters)
    if vowel_ratio < 0.15:  # Jika vokal kurang dari 15%, hampir pasti gibberish
        return False, "Kombinasi huruf tidak terdeteksi sebagai kata dalam Bahasa Indonesia/Inggris."
        
    # 4. Cek Out-Of-Vocabulary (OOV) dengan Model Word2Vec (jika model dimuat)
    if w2v_model is not None:
        known_words = 0
        for w in words:
            w_lower = w.lower()
            if w_lower in w2v_model.wv:
                known_words += 1
        
        oov_ratio = 1.0 - (known_words / len(words))
        if oov_ratio > max_oov_ratio:
            return False, f"Sistem tidak mengenali kosakata pada judul Anda ({int(oov_ratio*100)}% kata tidak dikenal)."
            
    return True, "Valid"