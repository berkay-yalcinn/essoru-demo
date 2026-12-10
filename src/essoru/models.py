"""Benzerlik sınıflandırıcıları. Yalnızca NumPy, geri yayılım elle."""

from __future__ import annotations

import numpy as np

from essoru.embedding import sigmoid


def pair_features(a: np.ndarray, b: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
    """İki sorunun vektörlerinden çift öznitelikleri: [a; b; |a - b|; a * b] (+ ek sütunlar).

    |a - b| farkı, a * b ortak yönleri yakalar (Conneau vd., 2017).
    """
    parts = [a, b, np.abs(a - b), a * b]
    if extra is not None:
        parts.append(extra)
    return np.concatenate(parts, axis=1)


def bce_loss(logits: np.ndarray, y: np.ndarray) -> float:
    """İkili çapraz entropi, ortalama. Sigmoid'den önceki değerlerle taşmasız: log(1 + e^z) - y z."""
    return float(np.mean(np.logaddexp(0, logits) - y * logits))


class Standardizer:
    """Her sütunu ortalaması 0, standart sapması 1 olacak şekilde ölçekler. Yalnızca fit verisinden öğrenir."""

    def fit(self, x: np.ndarray) -> Standardizer:
        self.mean = x.mean(axis=0)
        std = x.std(axis=0)
        # Sabit sütunlarda sıfıra bölme olmasın
        self.std = np.where(std > 0, std, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


class MLPClassifier:
    """Tek gizli katmanlı ağ: doğrusal -> ReLU -> doğrusal -> sigmoid. "Aynı" olasılığını verir.

    hidden=0 ise gizli katman yoktur (lojistik regresyon): özellikler arası etkileşim öğrenilemez (#82).
    """

    def __init__(self, input_dim: int, hidden: int = 64, seed: int = 0, weight_decay: float = 0.0) -> None:
        rng = np.random.default_rng(seed)
        if hidden == 0:
            self.params = {"W2": rng.normal(0, np.sqrt(1 / input_dim), (input_dim, 1)), "b2": np.zeros(1)}
        else:
            # He başlangıcı: ReLU katmanında sinyal ne söner ne patlar
            self.params = {
                "W1": rng.normal(0, np.sqrt(2 / input_dim), (input_dim, hidden)),
                "b1": np.zeros(hidden),
                "W2": rng.normal(0, np.sqrt(1 / hidden), (hidden, 1)),
                "b2": np.zeros(1),
            }
        self.weight_decay = weight_decay

    def _forward(self, x: np.ndarray):
        p = self.params
        if "W1" not in p:
            return None, x, (x @ p["W2"] + p["b2"]).ravel()
        pre = x @ p["W1"] + p["b1"]
        h = np.maximum(pre, 0)
        z = (h @ p["W2"] + p["b2"]).ravel()
        return pre, h, z

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return sigmoid(self._forward(x)[2])

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray, include_decay: bool = True):
        """Kayıp ve elle çıkarılmış türevler.

        Geri yayılım (n örnek, ortalama kayıp):
          dz  = (sigmoid(z) - y) / n
          dW2 = h^T dz,   db2 = toplam dz
          dh  = dz W2^T,  dpre = dh * [pre > 0]   (ReLU'nun türevi)
          dW1 = x^T dpre, db1 = toplam dpre
        weight_decay > 0 ise kayba 0.5 * wd * (|W1|^2 + |W2|^2), türevlere wd * W eklenir.
        Gizli katman yoksa h = x alınır ve yalnızca W2, b2 türevleri hesaplanır.
        """
        p, n = self.params, len(x)
        pre, h, z = self._forward(x)
        loss = bce_loss(z, y)
        wd = self.weight_decay if include_decay else 0.0
        loss += 0.5 * wd * sum(np.sum(p[k] ** 2) for k in ("W1", "W2") if k in p)

        dz = ((sigmoid(z) - y) / n)[:, None]
        grads = {"W2": h.T @ dz + wd * p["W2"], "b2": dz.sum(axis=0)}
        if "W1" in p:
            dpre = (dz @ p["W2"].T) * (pre > 0)
            grads["W1"] = x.T @ dpre + wd * p["W1"]
            grads["b1"] = dpre.sum(axis=0)
        return loss, grads

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, epochs: int = 100,
            lr: float = 1e-3, batch_size: int = 64, patience: int = 10, seed: int = 0) -> dict:
        """Adam ile mini-batch eğitim. Her epoch sonunda val kaybına bakılır; patience epoch boyunca
        iyileşme olmazsa durulur ve en iyi epoch'un parametreleri geri yüklenir."""
        rng = np.random.default_rng(seed)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(w) for k, w in self.params.items()}
        step = 0
        history = {"train_loss": [], "val_loss": [], "best_epoch": 0}
        best_loss, best_params = np.inf, None
        for epoch in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch_size):
                idx = order[start:start + batch_size]
                _, grads = self.loss_and_grads(x[idx], y[idx])
                step += 1
                for k, g in grads.items():
                    # Adam: türevin ve karesinin hareketli ortalamaları, başlangıç sapması düzeltilmiş
                    m[k] = beta1 * m[k] + (1 - beta1) * g
                    v[k] = beta2 * v[k] + (1 - beta2) * g * g
                    m_hat = m[k] / (1 - beta1 ** step)
                    v_hat = v[k] / (1 - beta2 ** step)
                    self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
            history["train_loss"].append(self.loss_and_grads(x, y, include_decay=False)[0])
            val_loss = self.loss_and_grads(x_val, y_val, include_decay=False)[0]
            history["val_loss"].append(val_loss)
            if val_loss < best_loss:
                best_loss, history["best_epoch"] = val_loss, epoch
                best_params = {k: w.copy() for k, w in self.params.items()}
            elif epoch - history["best_epoch"] >= patience:
                break
        self.params = best_params
        return history


class PairModel:
    """Soru çifti sınıflandırıcı: soru vektörleri (+ isteğe bağlı ek skorlar) -> MLP -> "aynı" olasılığı.

    extra_scorers: her biri çift listesinden bir skor dizisi döndüren fonksiyonlar (ör. TF-IDF kosinüsü).
    Bu skorlar simetrik olmalı. Eğitimde her çift iki yönüyle de kullanılır; tahmin iki yönün ortalaması,
    böylece (a, b) ile (b, a) aynı sonucu verir.
    """

    def __init__(self, encoder, extra_scorers=(), hidden: int = 64, weight_decay: float = 1e-4, seed: int = 0):
        self.encoder = encoder
        self.extra_scorers = list(extra_scorers)
        self.hidden, self.weight_decay, self.seed = hidden, weight_decay, seed
        self._cache: dict[str, np.ndarray] = {}

    def _vector(self, text: str) -> np.ndarray:
        if text not in self._cache:
            self._cache[text] = self.encoder.encode(text)
        return self._cache[text]

    def features(self, pairs: list[dict], swap: bool = False) -> np.ndarray:
        first, second = ("q2", "q1") if swap else ("q1", "q2")
        dim = len(self._vector(""))
        a = np.array([self._vector(p[first]) for p in pairs]).reshape(len(pairs), dim)
        b = np.array([self._vector(p[second]) for p in pairs]).reshape(len(pairs), dim)
        extra = np.column_stack([s(pairs) for s in self.extra_scorers]) if self.extra_scorers else None
        return pair_features(a, b, extra)

    def fit(self, train: list[dict], stop: list[dict], epochs: int = 200, lr: float = 1e-3,
            batch_size: int = 64, patience: int = 15) -> dict:
        """train ile eğitir; stop çiftleri yalnızca erken durma için."""
        if not train or not stop:
            raise ValueError("eğitim ve erken durma çiftleri boş olamaz")
        x = np.vstack([self.features(train), self.features(train, swap=True)])
        y = np.concatenate([[p["label"] for p in train]] * 2)
        self.scaler = Standardizer().fit(x)
        x_stop = self.scaler.transform(self.features(stop))
        y_stop = np.array([p["label"] for p in stop])
        self.mlp = MLPClassifier(x.shape[1], hidden=self.hidden, seed=self.seed, weight_decay=self.weight_decay)
        return self.mlp.fit(self.scaler.transform(x), y, x_stop, y_stop, epochs=epochs, lr=lr,
                            batch_size=batch_size, patience=patience, seed=self.seed)

    def predict_proba(self, pairs: list[dict]) -> np.ndarray:
        forward = self.mlp.predict_proba(self.scaler.transform(self.features(pairs)))
        backward = self.mlp.predict_proba(self.scaler.transform(self.features(pairs, swap=True)))
        return (forward + backward) / 2
