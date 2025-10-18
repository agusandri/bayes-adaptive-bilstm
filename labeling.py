import pandas as pd
import re
import string
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ============================
# 1️⃣ BACA DATA TEKS
# ============================
# Pastikan file Excel kamu punya kolom bernama 'text'
data = pd.read_excel("Dataset PPN B. Indo.xlsx")

# Jika kolom teks bukan bernama 'text', ubah di sini:
text_column = data.columns[1]  # misal kolom ke-2 berisi teks
texts = data[text_column].astype(str)

# ============================
# 2️⃣ INISIALISASI STEMMER & STOPWORD
# ============================
stemmer = StemmerFactory().create_stemmer()
stop_factory = StopWordRemoverFactory()
stopwords = set(stop_factory.get_stop_words())

# ============================
# 3️⃣ DAFTAR KATA POSITIF & NEGATIF (bisa kamu tambah)
# ============================
positive_words = [
    "bagus", "baik", "mantap", "senang", "suka", "puas", "cepat", "murah", "hebat", "keren",
    "menyenangkan", "terbaik", "bagusnya", "bagus banget", "ramah", "lancar"
]

negative_words = [
    "buruk", "jelek", "lambat", "mahal", "kecewa", "parah", "mengecewakan", "benci",
    "tidak puas", "susah", "lemot", "error", "gagal", "bohong", "ngaco"
]

# ============================
# 4️⃣ FUNGSI PREPROCESSING TEKS
# ============================
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stopwords]
    return " ".join(words)

# ============================
# 5️⃣ FUNGSI PENENTU SENTIMEN
# ============================
def label_sentiment(text):
    pos_count = sum(1 for w in positive_words if w in text)
    neg_count = sum(1 for w in negative_words if w in text)

    if pos_count > neg_count:
        return "positif"
    elif neg_count > pos_count:
        return "negatif"
    else:
        return "netral"

# ============================
# 6️⃣ PROSES SEMUA TEKS
# ============================
print("🔄 Memproses teks dan menentukan sentimen...")
data["clean_text"] = texts.apply(preprocess_text)
data["sentiment"] = data["clean_text"].apply(label_sentiment)

# ============================
# 7️⃣ SIMPAN HASIL KE FILE BARU
# ============================
output_file = "sentimen_data_labeled.xlsx"
data.to_excel(output_file, index=False)
print(f"✅ Labeling selesai! Hasil disimpan di: {output_file}")
print(data[["clean_text", "sentiment"]].head())
