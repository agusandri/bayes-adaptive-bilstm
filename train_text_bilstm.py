import os
import re
import string
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =====================================
# 1️⃣ Membaca Dataset
# =====================================
data = pd.read_excel("sentimen_data_labeled.xlsx")
texts = data.iloc[:, 2].astype(str).tolist()   # kolom kedua: clean_text
labels = data.iloc[:, 3].astype(str).tolist()  # kolom pertama: sentiment

# Konversi label ke numerik
unique_labels = sorted(list(set(labels)))
label_to_int = {label: i for i, label in enumerate(unique_labels)}
y = np.array([label_to_int[label] for label in labels])

print(f"Jumlah data: {len(texts)}")
print(f"Jumlah kelas unik: {len(unique_labels)} -> {unique_labels}")

# =====================================
# 2️⃣ Preprocessing Teks Bahasa Indonesia
# =====================================
factory_stop = StopWordRemoverFactory()
stopwords = set(factory_stop.get_stop_words())

factory_stem = StemmerFactory()
stemmer = factory_stem.create_stemmer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)  # hapus URL
    text = re.sub(r"@\w+", "", text)     # hapus mention
    text = re.sub(r"#\w+", "", text)     # hapus hashtag
    text = text.translate(str.maketrans("", "", string.punctuation))  # hapus tanda baca
    text = re.sub(r"\d+", "", text)      # hapus angka
    tokens = text.split()
    tokens = [stemmer.stem(word) for word in tokens if word not in stopwords]
    return " ".join(tokens)

print("Melakukan preprocessing teks...")
texts_clean = [clean_text(t) for t in texts]

# =====================================
# 3️⃣ Tokenisasi dan Padding
# =====================================
MAX_WORDS = 10000
MAX_LEN = 100

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(texts_clean)
X = tokenizer.texts_to_sequences(texts_clean)
X = pad_sequences(X, maxlen=MAX_LEN, padding='post', truncating='post')

# =====================================
# 4️⃣ Direktori hasil visualisasi
# =====================================
os.makedirs("results", exist_ok=True)
os.makedirs("results/confusion_matrices", exist_ok=True)
os.makedirs("results/training_curves", exist_ok=True)

# =====================================
# 5️⃣ Fungsi Model BiLSTM
# =====================================
def create_bilstm_model(input_dim, input_length, num_classes):
    model = keras.Sequential([
        layers.Embedding(input_dim=input_dim, output_dim=128, input_length=input_length),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.Bidirectional(layers.LSTM(32)),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
    ])

    loss_fn = 'categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy'
    model.compile(optimizer='adam', loss=loss_fn, metrics=['accuracy'])
    return model

# =====================================
# 6️⃣ Training dengan Stratified K-Fold
# =====================================
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_no = 1
num_classes = len(unique_labels)
all_histories = []

for train_idx, test_idx in kf.split(X, y):
    print(f"\n===== Fold {fold_no} =====")

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    if num_classes > 2:
        y_train = keras.utils.to_categorical(y_train, num_classes)
        y_test = keras.utils.to_categorical(y_test, num_classes)

    model = create_bilstm_model(input_dim=MAX_WORDS, input_length=MAX_LEN, num_classes=num_classes)

    callbacks = [keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]

    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )

    all_histories.append(history)

    # Simpan kurva training
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title(f'Fold {fold_no} - Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title(f'Fold {fold_no} - Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(f"results/training_curves/fold_{fold_no}_curve.png")
    plt.close()

    # Evaluasi
    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1) if num_classes > 2 else (y_pred_prob > 0.5).astype("int32").flatten()
    y_true = np.argmax(y_test, axis=1) if num_classes > 2 else y_test

    acc = accuracy_score(y_true, y_pred)
    print(f"Fold {fold_no} Accuracy: {acc:.4f}")
    print(classification_report(y_true, y_pred, digits=4))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=unique_labels)
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    plt.title(f'Confusion Matrix - Fold {fold_no}')
    plt.savefig(f"results/confusion_matrices/fold_{fold_no}_cm.png")
    plt.close()

    fold_no += 1

print("\n===== Training Selesai! Semua hasil tersimpan di folder results/ =====")
