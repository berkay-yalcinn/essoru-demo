"""Değerlendirme metrikleri (kendi yazımımız). Etiket 1 = aynı anlam, 0 = farklı."""

from __future__ import annotations

import numpy as np


def _arrays(y_true, other) -> tuple[np.ndarray, np.ndarray]:
    y, o = np.asarray(y_true), np.asarray(other)
    if y.shape != o.shape:
        raise ValueError(f"uzunluklar farklı: {y.shape} ve {o.shape}")
    return y.astype(int), o


def confusion(y_true, y_pred) -> tuple[int, int, int, int]:
    """(tp, fp, fn, tn): doğru pozitif, yanlış pozitif, yanlış negatif, doğru negatif."""
    y, p = _arrays(y_true, y_pred)
    p = p.astype(int)
    tp = int(np.sum((y == 1) & (p == 1)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    tn = int(np.sum((y == 0) & (p == 0)))
    return tp, fp, fn, tn


def accuracy(y_true, y_pred) -> float:
    """Doğru tahminlerin oranı."""
    tp, fp, fn, tn = confusion(y_true, y_pred)
    return (tp + tn) / (tp + fp + fn + tn)


def precision(y_true, y_pred) -> float:
    """"Aynı" denenlerin ne kadarı gerçekten aynı: tp / (tp + fp). Hiç "aynı" denmediyse 0."""
    tp, fp, _, _ = confusion(y_true, y_pred)
    return tp / (tp + fp) if tp + fp else 0.0


def recall(y_true, y_pred) -> float:
    """Gerçekten aynı olanların ne kadarı bulundu: tp / (tp + fn). Hiç aynı çift yoksa 0."""
    tp, _, fn, _ = confusion(y_true, y_pred)
    return tp / (tp + fn) if tp + fn else 0.0


def f1(y_true, y_pred) -> float:
    """Precision ve recall'un harmonik ortalaması."""
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    return 2 * p * r / (p + r) if p + r else 0.0


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Küçükten büyüğe sıra numaraları (1'den başlar). Eşit değerler sıraların ortalamasını alır."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def roc_auc(y_true, scores) -> float:
    """ROC eğrisinin altındaki alan.

    Anlamı: rastgele seçilen bir "aynı" çiftin skoru, rastgele seçilen bir "farklı" çiftinkinden
    büyük olma olasılığı (eşitlik yarım sayılır). Sıra numaralarıyla hesaplanır (Mann-Whitney):
    AUC = (pozitiflerin sıra toplamı - n_pos (n_pos + 1) / 2) / (n_pos n_neg)
    """
    y, s = _arrays(y_true, scores)
    n_pos, n_neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC için iki sınıftan da örnek gerekli")
    ranks = _average_ranks(s.astype(float))
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def best_threshold(y_true, scores) -> tuple[float, float]:
    """F1'i en büyük yapan eşik ve o F1. Skor >= eşik ise "aynı" denir.

    Adaylar skorların kendisi. Eşitlikte küçük eşik seçilir.
    """
    y, s = _arrays(y_true, scores)
    best_t, best_f1 = float("nan"), -1.0
    for t in np.unique(s):
        score = f1(y, (s >= t).astype(int))
        if score > best_f1:
            best_t, best_f1 = float(t), score
    return best_t, best_f1


def evaluate(y_true, scores, threshold: float) -> dict[str, float]:
    """Verilen eşikle bütün metrikler."""
    y, s = _arrays(y_true, scores)
    pred = (s >= threshold).astype(int)
    return {
        "accuracy": accuracy(y, pred),
        "precision": precision(y, pred),
        "recall": recall(y, pred),
        "f1": f1(y, pred),
        "roc_auc": roc_auc(y, s),
    }


def roc_curve(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    """ROC eğrisinin noktaları (yanlış pozitif oranı, doğru pozitif oranı), (0, 0)'dan (1, 1)'e.

    Eşik en büyük skordan en küçüğe indirilir; her farklı skor bir nokta verir.
    Eşit skorlar birlikte geçer, böylece eğrinin altındaki alan roc_auc ile aynı olur.
    """
    y, s = _arrays(y_true, scores)
    n_pos, n_neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC eğrisi için iki sınıftan da örnek gerekli")
    fpr, tpr = [0.0], [0.0]
    for t in np.unique(s)[::-1]:
        pred = s >= t
        tpr.append(np.sum(pred & (y == 1)) / n_pos)
        fpr.append(np.sum(pred & (y == 0)) / n_neg)
    return np.array(fpr), np.array(tpr)


def bootstrap_auc_diff(y_true, scores_a, scores_b, n_boot: int = 1000, seed: int = 0,
                       alpha: float = 0.05) -> tuple[float, float, float]:
    """İki yöntemin ROC-AUC farkı (a - b) ve eşli bootstrap ile %95 güven aralığı.

    Çiftler yerine koyarak yeniden örneklenir; iki yöntem her seferinde aynı örneklerle ölçülür.
    Aralık sıfırı içermiyorsa fark bu veri büyüklüğünde tesadüf sayılmaz.
    """
    y, a = _arrays(y_true, scores_a)
    _, b = _arrays(y_true, scores_b)
    diff = roc_auc(y, a) - roc_auc(y, b)
    rng = np.random.default_rng(seed)
    diffs = []
    while len(diffs) < n_boot:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue  # tek sınıf kaldıysa AUC tanımsız, yeniden çek
        diffs.append(roc_auc(y[idx], a[idx]) - roc_auc(y[idx], b[idx]))
    low, high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(diff), float(low), float(high)


def accuracy_threshold(y_true, scores) -> tuple[float, float]:
    """Doğruluğu en büyük yapan eşik ve o doğruluk. Skor >= eşik ise "aynı" denir.

    F1'den farkı: doğru reddedilen "farklı" çiftleri de sayar. Adaylar skorların kendisi ve
    en büyük skorun üstü (hepsine "farklı"). Eşitlikte küçük eşik seçilir.
    """
    y, s = _arrays(y_true, scores)
    values = np.unique(s)
    candidates = np.append(values, np.nextafter(values[-1], np.inf))
    best_t, best_acc = float("nan"), -1.0
    for t in candidates:
        score = accuracy(y, (s >= t).astype(int))
        if score > best_acc:
            best_t, best_acc = float(t), score
    return best_t, best_acc


def stratified_auc(y_true, scores, groups) -> float:
    """Dilim içi ROC-AUC: yalnızca aynı dilimdeki "aynı" ve "farklı" çiftler karşılaştırılır.

    Dilimler kelime örtüşmesine göreyse, modelin örtüşmenin ötesinde ne bildiğini ölçer.
    Her dilimin ağırlığı içindeki (aynı, farklı) çift sayısıdır; tek sınıflı dilim atlanır.
    """
    y, s = _arrays(y_true, scores)
    g = np.asarray(groups)
    total, weight = 0.0, 0
    for value in np.unique(g):
        m = g == value
        n_pos, n_neg = int(np.sum(y[m] == 1)), int(np.sum(y[m] == 0))
        if n_pos and n_neg:
            total += roc_auc(y[m], s[m]) * n_pos * n_neg
            weight += n_pos * n_neg
    if weight == 0:
        raise ValueError("iki sınıfı birlikte içeren dilim yok")
    return total / weight


def bootstrap_ci(y_true, scores, metric, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """metric(y, skor) değeri ve yerine koyarak yeniden örneklemeyle %95 güven aralığı.

    Tanımsız kalan örneklemeler (ör. tek sınıf) atlanıp yeniden çekilir.
    """
    y, s = _arrays(y_true, scores)
    value = metric(y, s)
    rng = np.random.default_rng(seed)
    values, tries = [], 0
    while len(values) < n_boot and tries < 20 * n_boot:
        tries += 1
        idx = rng.integers(0, len(y), len(y))
        try:
            values.append(metric(y[idx], s[idx]))
        except ValueError:
            continue
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(value), float(low), float(high)


def platt_fit(scores, y_true, iters: int = 100) -> tuple[float, float]:
    """Platt ölçekleme: p = sigmoid(a * skor + b), ikili çapraz entropiyi en küçük yapan a, b.

    Hedefler Platt'ın yumuşatmasıyla: "aynı" için (n+ + 1) / (n+ + 2), "farklı" için 1 / (n- + 2);
    böylece skorlar tam ayrılsa bile a sonsuza kaçmaz.
    Newton yöntemi, iki parametre için türevler elle:
      g = [toplam (p - t) s, toplam (p - t)],  H = toplam p (1 - p) [[s^2, s], [s, 1]]
    """
    s = np.asarray(scores, dtype=float)
    y = platt_targets(y_true)
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * s + b)))
        r = p - y
        g = np.array([r @ s, r.sum()])
        w = p * (1 - p)
        h = np.array([[w @ (s * s), w @ s], [w @ s, w.sum()]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(h, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-12:
            break
    return float(a), float(b)


def platt_targets(y_true) -> np.ndarray:
    """Platt'ın yumuşatılmış hedefleri."""
    y = np.asarray(y_true)
    n_pos, n_neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    return np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))


def platt_apply(scores, a: float, b: float) -> np.ndarray:
    return 1 / (1 + np.exp(-(a * np.asarray(scores, dtype=float) + b)))


def cross_platt(scores, y_true, k: int = 5, seed: int = 0) -> np.ndarray:
    """Katlama dışı Platt olasılıkları: her katın olasılığı öbür katlarda öğrenilen a, b ile.

    Böylece kalibrasyon, öğrenildiği veride ölçülmüş olmaz.
    """
    s, y = np.asarray(scores, dtype=float), np.asarray(y_true)
    folds = np.random.default_rng(seed).permutation(len(s)) % k
    out = np.empty(len(s))
    for f in range(k):
        a, b = platt_fit(s[folds != f], y[folds != f])
        out[folds == f] = platt_apply(s[folds == f], a, b)
    return out


def reliability(y_true, probs, edges=(0, 0.2, 0.4, 0.6, 0.8, 1.0), z: float = 1.96) -> list[dict]:
    """Olasılık dilimleri: çift sayısı, ortalama olasılık, gerçek "aynı" oranı ve Wilson %95 aralığı.

    Son dilim 1'i de içerir. Boş dilim atlanır.
    """
    y, p = _arrays(y_true, probs)
    rows = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (p >= lo) & ((p <= hi) if i == len(edges) - 2 else (p < hi))
        n = int(m.sum())
        if not n:
            continue
        rate = float(y[m].mean())
        center = (rate + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        rows.append(dict(low_edge=lo, high_edge=hi, n=n, mean_p=float(p[m].mean()), rate=rate,
                         low=float(center - half), high=float(center + half)))
    return rows


def ece(y_true, probs, edges=(0, 0.2, 0.4, 0.6, 0.8, 1.0)) -> float:
    """Beklenen kalibrasyon hatası: dilimlerde |ortalama olasılık - gerçek oran|, çift sayısıyla ağırlıklı."""
    rows = reliability(y_true, probs, edges)
    n = sum(r["n"] for r in rows)
    return float(sum(r["n"] * abs(r["mean_p"] - r["rate"]) for r in rows) / n)
