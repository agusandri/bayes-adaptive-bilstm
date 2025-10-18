import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# =====================================
# 1️⃣ Konfigurasi umum
# =====================================
n_samples = 571
n_positive = 457
n_negative = 114

# Dummy data (ganti dengan datamu sendiri)
X = np.random.rand(n_samples, 100, 10)   # contoh: 100 timestep, 10 fitur
y = np.array([1] * n_positive + [0] * n_negative)

# Shuffle data agar seimbang antar fold
indices = np.arange(n_samples)
np.random.shuffle(indices)
X, y = X[indices], y[indices]

# Direktori hasil visualisasi
os.makedirs("results", exist_ok=True)
os.makedirs("results/confusion_matrices", exist_ok=True)
os.makedirs("results/training_curves", exist_ok=True)

# =====================================
# 2️⃣ Fungsi model BiLSTM
# =====================================
def create_bilstm_model(input_shape):
    model = keras.Sequential([
        layers.Bidirectional(layers.LSTM(64, return_sequences=True), input_shape=input_shape),
        layers.Bidirectional(layers.LSTM(32)),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

# =====================================
# 3️⃣ Training dengan StratifiedKFold
# =====================================
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_no = 1
all_fold_histories = []

for train_index, test_index in kf.split(X, y):
    print(f"\n===== Fold {fold_no} =====")

    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    model = create_bilstm_model((X.shape[1], X.shape[2]))

    # Callback sederhana
    callbacks = [
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    ]

    # Train model
    history = model.fit(
        X_train, y_train,
        epochs=30,
        batch_size=32,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )

    all_fold_histories.append(history)

    # Simpan kurva training
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title(f'Fold {fold_no} - Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title(f'Fold {fold_no} - Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(f"results/training_curves/fold_{fold_no}_curve.png")
    plt.close()

    # Evaluasi
    y_pred = (model.predict(X_test) > 0.5).astype("int32").flatten()
    acc = accuracy_score(y_test, y_pred)
    print(f"Fold {fold_no} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    plt.title(f'Confusion Matrix - Fold {fold_no}')
    plt.savefig(f"results/confusion_matrices/fold_{fold_no}_cm.png")
    plt.close()

    fold_no += 1

# =====================================
# 4️⃣ Rata-rata performa antar fold
# =====================================
print("\n===== Training selesai! =====")
