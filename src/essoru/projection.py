"""Denetimli projeksiyon (#77): soru vektörlerini eş anlamlı çiftlerle yeniden şekillendiren d x d matris.

Kayıp, grup içi olumsuzlarla karşıtlık kaybıdır (InfoNCE): her soru kendi eş anlamlısını gruptaki
öbür soruların eş anlamlılarından ve (varsa) kendi zor negatifinden ayırmayı öğrenir. Türevler elle.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _normalize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm = np.where(norm > 0, norm, 1.0)
    return x / norm, norm


def _normalize_back(grad: np.ndarray, unit: np.ndarray, norm: np.ndarray) -> np.ndarray:
    """u = x / |x| ise dL/dx = (dL/du - u (u . dL/du)) / |x|."""
    return (grad - unit * np.sum(grad * unit, axis=1, keepdims=True)) / norm


class Projection:
    """x -> W x. W birim matrisle başlar, yani eğitimden önce soru vektörleri değişmez."""

    def __init__(self, dim: int, temperature: float = 0.05, seed: int = 0) -> None:
        self.W = np.eye(dim)
        self.temperature = temperature
        self.seed = seed

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x) @ self.W.T

    def pair_cosines(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ua, _ = _normalize(self.transform(a))
        ub, _ = _normalize(self.transform(b))
        return np.sum(ua * ub, axis=1)

    def loss_and_grad(self, a: np.ndarray, b: np.ndarray, h: np.ndarray, has_neg: np.ndarray):
        """Bir grup için kayıp ve dL/dW.

        u_i, v_j, g_i: W a_i, W b_j, W h_i'nin birim halleri. Satır i'nin skorları: u_i . v_j / t (her j)
        ve has_neg[i] ise u_i . g_i / t. Kayıp: ortalama (log toplam exp(skor) - u_i . v_i / t).
        Türev: skorlara göre (softmax - doğru sınıf) / n; sonra birim vektör ve W x adımlarından geri.
        """
        n, t = len(a), self.temperature
        u, nu = _normalize(self.transform(a))
        v, nv = _normalize(self.transform(b))
        g, ng = _normalize(self.transform(h))
        logits = np.empty((n, n + 1))
        logits[:, :n] = u @ v.T / t
        logits[:, n] = np.where(has_neg, np.sum(u * g, axis=1) / t, -np.inf)
        top = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - top)
        total = e.sum(axis=1, keepdims=True)
        loss = float(np.mean(np.log(total[:, 0]) + top[:, 0] - np.diag(logits[:, :n])))

        p = e / total
        d = p[:, :n].copy()
        d[np.arange(n), np.arange(n)] -= 1.0
        d /= n
        dn = p[:, n] / n
        du = (d @ v + dn[:, None] * g) / t
        dv = d.T @ u / t
        dg = dn[:, None] * u / t
        dx = _normalize_back(du, u, nu)
        dy = _normalize_back(dv, v, nv)
        dz = _normalize_back(dg, g, ng)
        grad = dx.T @ a + dy.T @ b + dz.T @ h
        return loss, grad

    def _mean_loss(self, a, b, h, has_neg, batch_size: int) -> float:
        losses = [self.loss_and_grad(a[i:i + batch_size], b[i:i + batch_size], h[i:i + batch_size],
                                     has_neg[i:i + batch_size])[0] for i in range(0, len(a), batch_size)]
        return float(np.mean(losses))

    def fit(self, a, b, h, has_neg, a_stop, b_stop, h_stop, has_neg_stop=None, epochs: int = 20,
            lr: float = 1e-3, batch_size: int = 256, patience: int = 3) -> dict:
        """Adam ile eğitir. Her epoch sonunda erken durma çiftlerinde kayba bakılır; en iyi W geri yüklenir."""
        if has_neg_stop is None:
            has_neg_stop = np.ones(len(a_stop), bool)
        rng = np.random.default_rng(self.seed)
        m, v = np.zeros_like(self.W), np.zeros_like(self.W)
        beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0
        best, best_w, best_epoch = self._mean_loss(a_stop, b_stop, h_stop, has_neg_stop, batch_size), self.W.copy(), -1
        history = {"stop_loss": [best], "best_epoch": -1}
        for epoch in range(epochs):
            order = rng.permutation(len(a))
            for i in range(0, len(a), batch_size):
                idx = order[i:i + batch_size]
                if len(idx) < 2:
                    continue
                _, grad = self.loss_and_grad(a[idx], b[idx], h[idx], has_neg[idx])
                step += 1
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * grad * grad
                self.W -= lr * (m / (1 - beta1 ** step)) / (np.sqrt(v / (1 - beta2 ** step)) + eps)
            loss = self._mean_loss(a_stop, b_stop, h_stop, has_neg_stop, batch_size)
            history["stop_loss"].append(loss)
            if loss < best:
                best, best_w, best_epoch = loss, self.W.copy(), epoch
            elif epoch - best_epoch >= patience:
                break
        self.W = best_w
        history["best_epoch"] = best_epoch
        return history

    def save(self, path: Path) -> None:
        np.savez(path, W=self.W, temperature=np.array(self.temperature))

    @classmethod
    def load(cls, path: Path) -> Projection:
        data = np.load(path)
        p = cls(data["W"].shape[0], temperature=float(data["temperature"]))
        p.W = data["W"]
        return p
