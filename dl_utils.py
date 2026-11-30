import os
import time

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2") 

DL_NAMES = {"cnn": "CNN (dari nol)", "mobilenet": "MobileNetV2"}


def tf_available() -> bool:
    try:
        import tensorflow  
        return True
    except Exception:
        return False


def _build_cnn(n_classes: int, size: int):
    from tensorflow import keras
    L = keras.layers
    model = keras.Sequential([
        keras.Input(shape=(size, size, 1)),
        L.Rescaling(1.0 / 255),
        L.RandomTranslation(0.05, 0.05),  
        L.RandomZoom(0.1),
        L.Conv2D(32, 3, padding="same", use_bias=False), L.BatchNormalization(), L.ReLU(),
        L.MaxPooling2D(),
        L.Conv2D(64, 3, padding="same", use_bias=False), L.BatchNormalization(), L.ReLU(),
        L.MaxPooling2D(),
        L.Conv2D(128, 3, padding="same", use_bias=False), L.BatchNormalization(), L.ReLU(),
        L.MaxPooling2D(),
        L.GlobalAveragePooling2D(),
        L.Dropout(0.3),
        L.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def _build_head(n_features: int, n_classes: int):
    from tensorflow import keras
    L = keras.layers
    model = keras.Sequential([
        keras.Input(shape=(n_features,)),
        L.Dense(128, activation="relu"),
        L.Dropout(0.3),
        L.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


class DLClassifier:
    """Antarmuka mirip scikit-learn: fit(X, y) dan predict(X).
    kind='cnn'  -> X berupa gambar (N, 128, 128) uint8.
    kind='head' -> X berupa embedding MobileNetV2 (N, 1280)."""

    def __init__(self, kind: str, epochs: int = 15, batch_size: int = 32):
        self.kind, self.epochs, self.batch_size = kind, epochs, batch_size

    def _prep(self, X):
        if self.kind == "cnn":
            return np.asarray(X, dtype="float32")[..., None]
        return np.asarray(X, dtype="float32")

    def fit(self, X, y):
        from tensorflow import keras
        keras.backend.clear_session()
        keras.utils.set_random_seed(42)
        self.classes_, yi = np.unique(y, return_inverse=True)
        Xf = self._prep(X)
        if self.kind == "cnn":
            self.model = _build_cnn(len(self.classes_), Xf.shape[1])
        else:
            self.model = _build_head(Xf.shape[1], len(self.classes_))
        self.model.fit(Xf, yi, epochs=self.epochs, batch_size=self.batch_size, verbose=0)
        return self

    def predict(self, X):
        proba = self.model.predict(self._prep(X), batch_size=128, verbose=0)
        return self.classes_[np.argmax(proba, axis=1)]


def mobilenet_embeddings(images: np.ndarray, weights="imagenet", batch_size: int = 64):
    """Ekstraksi fitur 1280-dimensi dengan MobileNetV2 (dibekukan).
    Mengembalikan (embedding, rata-rata waktu per gambar dalam detik).
    weights='imagenet' mengunduh bobot (~10 MB) saat pertama kali; weights=None = acak (hanya uji)."""
    from tensorflow import keras
    size = images.shape[1]
    base = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False,
                                          weights=weights, pooling="avg")
    out = []
    t0 = time.perf_counter()
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size].astype("float32")
        batch = np.repeat(batch[..., None], 3, axis=-1)  
        batch = keras.applications.mobilenet_v2.preprocess_input(batch)  
        out.append(base(batch, training=False).numpy())
    elapsed = time.perf_counter() - t0
    return np.concatenate(out), elapsed / max(1, len(images))
