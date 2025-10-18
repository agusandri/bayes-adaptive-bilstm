# model.py
from tensorflow import keras
from tensorflow.keras import layers

def build_bilstm(sequence_length, n_features, lstm_units_1=32, lstm_units_2=16, dropout_rate=0.2, dense_units=8, final_dropout=0.4):
    model = keras.Sequential([
        layers.Input(shape=(sequence_length, n_features)),
        layers.Bidirectional(layers.LSTM(lstm_units_1, return_sequences=True, dropout=dropout_rate)),
        layers.Bidirectional(layers.LSTM(lstm_units_2, dropout=dropout_rate)),
        layers.Dense(dense_units, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(final_dropout),
        layers.Dense(1, activation='sigmoid')
    ])
    return model
