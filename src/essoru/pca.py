"""Temel bileşen analizi (PCA), kendi yazımımız: kovaryans + kuvvet yinelemesi."""

from __future__ import annotations

import numpy as np


class PCA:
    """Verinin en çok yayıldığı yönleri bulur.

    1. Her sütundan ortalama çıkarılır, kovaryans matrisi C = X^T X / (n - 1) hesaplanır.
    2. Kuvvet yinelemesi: rastgele bir v ile başlanır, v <- C v / |C v| tekrarlanır; v en büyük
       özdeğerin yönüne yakınsar. Özdeğer = v^T C v.
    3. Bulunan yön C'den çıkarılır (C <- C - lambda v v^T) ve bir sonraki bileşen aynı şekilde bulunur.
    İşaret belirsizliği için her bileşenin en büyük mutlak değerli öğesi pozitif yapılır.
    """

    def __init__(self, n_components: int = 2, seed: int = 0, max_iter: int = 1000, tol: float = 1e-12) -> None:
        self.n_components, self.seed, self.max_iter, self.tol = n_components, seed, max_iter, tol

    def fit(self, x: np.ndarray) -> PCA:
        x = np.asarray(x, dtype=np.float64)
        self.mean = x.mean(axis=0)
        centered = x - self.mean
        cov = centered.T @ centered / (len(x) - 1)
        total = np.trace(cov)
        rng = np.random.default_rng(self.seed)

        components, variances = [], []
        for _ in range(self.n_components):
            v = rng.normal(size=cov.shape[0])
            v /= np.linalg.norm(v)
            for _ in range(self.max_iter):
                w = cov @ v
                norm = np.linalg.norm(w)
                if norm == 0:
                    break
                w /= norm
                done = np.linalg.norm(w - v) < self.tol
                v = w
                if done:
                    break
            if v[np.argmax(np.abs(v))] < 0:
                v = -v
            value = float(v @ cov @ v)
            components.append(v)
            variances.append(value)
            cov = cov - value * np.outer(v, v)

        self.components = np.array(components)
        self.explained_variance = np.array(variances)
        self.explained_variance_ratio = self.explained_variance / total
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean) @ self.components.T
