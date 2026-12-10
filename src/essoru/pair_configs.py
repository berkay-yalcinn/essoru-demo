"""MLP benzerlik modelinin girdi ayarları ve kurulumu. train_mlp, evaluate ve demo aynı tanımları kullanır."""

from __future__ import annotations

import hashlib
import random

import numpy as np

from essoru.augment import hard_negatives, swap_question_phrase, unrelated_pairs
from essoru.data import clean
from essoru.features import ContentFeatures, DiffFeatures, MeaningFeatures, PieceAnalyzer, QuestionEncoder, TfIdf
from essoru.metrics import platt_apply, platt_fit
from essoru.models import PairModel
from essoru.projection import Projection

# Ayarlar val'de birkaç deneme sonucu seçildi (gizli katman, ağırlık cezası, öğrenme oranı)
_BASE = dict(vectors=False, scores=True, hidden=64, weight_decay=1e-4, lr=1e-3)
CONFIGS = {
    "soru vektörleri": dict(vectors=True, scores=False, hidden=64, weight_decay=1e-4, lr=1e-3),
    "iki skor": dict(_BASE),
    "soru vektörleri + iki skor": dict(vectors=True, scores=True, hidden=16, weight_decay=0.1, lr=1e-3),
    # #66: train'den öğrenilen soru türü çifti eğilimi eklendi (hizalama özellikleri val'de katkı vermedi)
    "iki skor + tür eğilimi": dict(_BASE, meaning=[4]),
    # #76: fark kelimeleri özellikleri ve soru türü çatışması; zor negatifler yalnızca eğitim çiftlerine eklenir
    "iki skor + tür + fark": dict(_BASE, meaning=[2, 4], diff=True),
}
for _ratio in (0.25, 0.5, 1.0):
    CONFIGS[f"iki skor + tür eğilimi, zor negatif {_ratio:g}"] = dict(_BASE, meaning=[4], neg_ratio=_ratio)
    CONFIGS[f"iki skor + tür + fark, zor negatif {_ratio:g}"] = dict(_BASE, meaning=[2, 4], diff=True, neg_ratio=_ratio)

# #77: denetimli projeksiyonla soru vektörleri kosinüsü ek skor olarak
for _ratio in (0.0, 0.25, 0.5, 1.0):
    _name = "iki skor + tür + fark + projeksiyon" + (f", zor negatif {_ratio:g}" if _ratio else "")
    CONFIGS[_name] = dict(_BASE, meaning=[2, 4], diff=True, projection=True, neg_ratio=_ratio)

# #82: aynı özelliklerle doğrusal model; zor negatiflerin yüksek örtüşmesine bağlı etkileşim öğrenilemez
for _ratio in (0.0, 0.25, 0.5, 1.0):
    _name = "iki skor + tür + fark" + (f", zor negatif {_ratio:g}" if _ratio else "") + ", doğrusal"
    CONFIGS[_name] = dict(_BASE, meaning=[2, 4], diff=True, neg_ratio=_ratio, hidden=0, lr=1e-2)

# #88: içerik sütunları; tür eğilimi yalnızca içerik hizalamasıyla çarpılmış olarak girer (kaplanmamış eğilim yok)
for _ratio in (0.0, 0.25, 0.5, 1.0):
    _name = "iki skor + tür + fark + içerik" + (f", zor negatif {_ratio:g}" if _ratio else "")
    CONFIGS[_name + ", doğrusal"] = dict(_BASE, meaning=[2], diff=True, content=True, neg_ratio=_ratio, hidden=0, lr=1e-2)
    CONFIGS[_name] = dict(_BASE, meaning=[2], diff=True, content=True, neg_ratio=_ratio)

# #88: zor negatiflerin yanına aynı sayıda ilgisiz negatif (tür aynı, konu farklı gerçek train soruları)
for _ratio in (0.25, 0.5, 1.0):
    _name = f"iki skor + tür + fark, zor negatif {_ratio:g} + ilgisiz {_ratio:g}"
    CONFIGS[_name + ", doğrusal"] = dict(_BASE, meaning=[2, 4], diff=True, neg_ratio=_ratio, easy_ratio=_ratio,
                                         hidden=0, lr=1e-2)
    CONFIGS[_name] = dict(_BASE, meaning=[2, 4], diff=True, neg_ratio=_ratio, easy_ratio=_ratio)

# #88: VE birleşimi; #82'nin doğrusal modeli soru türü değişimini, MLP ilgisiz çiftleri yakalar
_LINEAR = "iki skor + tür + fark, zor negatif 0.25, doğrusal"
_VE_PARTNERS = ("iki skor + tür + fark, zor negatif 0.25", "iki skor + tür + fark, zor negatif 0.5",
                "iki skor + tür + fark, zor negatif 1", "iki skor + tür + fark, zor negatif 0.25 + ilgisiz 0.25",
                "iki skor + tür + fark, zor negatif 0.5 + ilgisiz 0.5", "iki skor + tür + fark, zor negatif 1 + ilgisiz 1")
for _mlp in _VE_PARTNERS:
    CONFIGS[f"VE: doğrusal zor negatif 0.25 ile {_mlp.removeprefix('iki skor + tür + fark, ')}"] = dict(
        _BASE, combine=[_LINEAR, _mlp])

# #92: MLP'nin eğitimine "soru = kendisi" pozitifleri; zor negatifler yüzünden birebir aynı çift düşük puan alıyordu
for _mlp in list(_VE_PARTNERS):
    CONFIGS[f"{_mlp} + kendisi 0.25"] = dict(CONFIGS[_mlp], self_ratio=0.25)
    CONFIGS[f"VE: doğrusal zor negatif 0.25 ile {_mlp.removeprefix('iki skor + tür + fark, ')} + kendisi 0.25"] = dict(
        _BASE, combine=[_LINEAR, f"{_mlp} + kendisi 0.25"])

# train_mlp'de seçim kuralıyla seçilen ayar (reports/mlp.md); evaluate ve demo bunu kullanır
SELECTED_CONFIG = "iki skor + tür + fark, zor negatif 0.25 + ilgisiz 0.25 + kendisi 0.25"
# #82'de seçilen doğrusal ayar; ilgisiz çiftlerde "aynı" dediği için #88'de bırakıldı, raporlarda kıyas için tutulur
PREVIOUS_CONFIG = "iki skor + tür + fark, zor negatif 0.25, doğrusal"


class _TfIdfScorer:
    """Çiftlerin TF-IDF kosinüsü; lambda yerine sınıf, böylece model kaydedilebilir (#96)."""

    def __init__(self, tfidf: TfIdf, analyzer) -> None:
        self.tfidf, self.analyzer = tfidf, analyzer

    def __call__(self, pairs: list[dict]) -> np.ndarray:
        return self.tfidf.pair_scores(pairs, self.analyzer)


class _Columns:
    """Bir özellik üreticisinin seçilen sütunları."""

    def __init__(self, scorer, columns: list[int]) -> None:
        self.scorer, self.columns = scorer, columns

    def __call__(self, pairs: list[dict]) -> np.ndarray:
        return self.scorer(pairs)[:, self.columns]


class _NoVector:
    """Soru vektörü kullanmayan model için boş vektör."""

    def encode(self, text: str) -> np.ndarray:
        return np.zeros(0)


_PROJECTIONS: dict = {}


def train_projection(encoder: QuestionEncoder, paraphrases: list[tuple[str, str]], seed: int = 0) -> Projection:
    """Eş anlamlı çiftlerle (iki yönüyle) projeksiyon eğitir. Zor negatif: ilk sorunun soru ifadesi değişmiş hali.

    Çiftlerin %10'u yalnızca erken durma için ayrılır. Aynı kodlayıcı ve çiftler için sonuç bellekte tutulur.
    """
    digest = hashlib.sha1(encoder.vectors.tobytes())
    if encoder.common_direction is not None:
        digest.update(encoder.common_direction.tobytes())
    key = (digest.hexdigest(), id(encoder.tok), hash(tuple(paraphrases)), seed)
    if key in _PROJECTIONS:
        return _PROJECTIONS[key]
    rng = np.random.default_rng(seed)
    pairs = [(a, b) for a, b in paraphrases] + [(b, a) for a, b in paraphrases]
    pairs = [pairs[i] for i in rng.permutation(len(pairs))]
    cache: dict[str, np.ndarray] = {}

    def enc(text: str) -> np.ndarray:
        if text not in cache:
            cache[text] = encoder.encode(text)
        return cache[text]

    swaps = [swap_question_phrase(a, rng) for a, _ in pairs]
    a = np.array([enc(x) for x, _ in pairs])
    b = np.array([enc(y) for _, y in pairs])
    h = np.array([enc(s) if s else enc(x) for s, (x, _) in zip(swaps, pairs)])
    has_neg = np.array([s is not None for s in swaps])
    cut = max(1, len(pairs) // 10)
    proj = Projection(a.shape[1], temperature=0.05, seed=seed)
    proj.fit(a[cut:], b[cut:], h[cut:], has_neg[cut:], a[:cut], b[:cut], h[:cut], has_neg[:cut],
             epochs=20, lr=1e-3, batch_size=256, patience=3)
    _PROJECTIONS[key] = proj
    return proj


class projection_scorer:
    """Projeksiyonlu soru vektörleri arasındaki kosinüs (kaydedilebilsin diye sınıf, #96)."""

    def __init__(self, encoder: QuestionEncoder, proj: Projection) -> None:
        self.encoder, self.proj = encoder, proj

    def __call__(self, pairs: list[dict]) -> np.ndarray:
        a = np.array([self.encoder.encode(p["q1"]) for p in pairs]).reshape(len(pairs), -1)
        b = np.array([self.encoder.encode(p["q2"]) for p in pairs]).reshape(len(pairs), -1)
        return self.proj.pair_cosines(a, b)


class CombinedModel:
    """Modellerin VE birleşimi (#88): her bileşenin olasılığı erken durma çiftlerinde Platt ile kalibre edilir,
    en küçüğü alınır. Skor ancak bütün bileşenler "aynı" derse yüksek olur."""

    def __init__(self, parts: dict[str, PairModel], exclude=frozenset()) -> None:
        self.parts, self.exclude, self.lr = parts, exclude, None
        self.platt: dict[str, tuple[float, float]] = {}

    def fit(self, train: list[dict], stop: list[dict], epochs: int = 200, lr=None, batch_size: int = 64,
            patience: int = 15) -> dict:
        """Her bileşen kendi ayarının eğitim çiftleriyle (zor ve ilgisiz negatifler dahil) eğitilir."""
        labels = np.array([p["label"] for p in stop])
        epochs_used = []
        for name, model in self.parts.items():
            history = model.fit(training_pairs(name, train, self.exclude), stop, epochs=epochs, lr=model.lr,
                                batch_size=batch_size, patience=patience)
            epochs_used.append(history["best_epoch"])
            self.platt[name] = platt_fit(model.predict_proba(stop), labels)
        return {"best_epoch": max(epochs_used)}

    def component_probas(self, pairs: list[dict]) -> np.ndarray:
        return np.array([platt_apply(m.predict_proba(pairs), *self.platt[n]) for n, m in self.parts.items()])

    def predict_proba(self, pairs: list[dict]) -> np.ndarray:
        return np.min(self.component_probas(pairs), axis=0)


def build_model(name: str, train: list[dict], corpus: list[str], tok, emb,
                paraphrases: list[tuple[str, str]] | None = None, exclude=frozenset()):
    """Ayar adına göre modeli kurar. TF-IDF ve tür eğilimi train'den, soru vektörü ortak yönü korpustan öğrenilir.

    Birleşik ayarda (#88) CombinedModel döner; exclude bileşenlerin eğitim çiftlerine geçer.
    Projeksiyonlu ayarda paraphrases (eş anlamlı çiftler) kullanılır; verilmezse train'deki "aynı" çiftler.
    """
    cfg = CONFIGS[name]
    if cfg.get("combine"):
        # exclude: bileşenlerin zor negatiflerinde üretilmeyecek sorular (val/test)
        return CombinedModel({n: build_model(n, train, corpus, tok, emb, paraphrases) for n in cfg["combine"]}, exclude)
    encoder = QuestionEncoder(emb, tok, weighting="mean", center=True, remove_pc=True).fit(corpus)
    scorers = []
    if cfg["scores"]:
        analyzer = PieceAnalyzer(tok)
        scorers = [_TfIdfScorer(TfIdf.fit_pairs(train, analyzer), analyzer), encoder.pair_scores]
    if cfg.get("meaning"):
        # Anlam özelliklerinden seçilen sütunlar (MeaningFeatures sırası)
        scorers.append(_Columns(MeaningFeatures.build(emb, tok, train), cfg["meaning"]))
    if cfg.get("diff"):
        scorers.append(DiffFeatures.build(emb, tok))
    if cfg.get("content"):
        scorers.append(ContentFeatures.build(emb, tok, train))
    if cfg.get("projection"):
        if paraphrases is None:
            paraphrases = [(clean(p["q1"]), clean(p["q2"])) for p in train if p["label"] == 1]
        scorers.append(projection_scorer(encoder, train_projection(encoder, paraphrases)))
    model = PairModel(encoder if cfg["vectors"] else _NoVector(), scorers, hidden=cfg["hidden"],
                      weight_decay=cfg["weight_decay"], seed=0)
    model.lr = cfg["lr"]
    return model


def training_pairs(name: str, fit_pairs: list[dict], exclude=frozenset()) -> list[dict]:
    """Eğitim çiftleri; ayarda zor ya da ilgisiz negatif, kendisiyle pozitif (#92) varsa eklenir.

    Erken durma çiftlerine hiçbir şey eklenmez.
    """
    cfg = CONFIGS[name]
    easy = unrelated_pairs(fit_pairs, n=int(round(cfg.get("easy_ratio", 0.0) * len(fit_pairs))), seed=1)
    questions = sorted({p[k] for p in fit_pairs for k in ("q1", "q2")})
    n_self = min(len(questions), int(round(cfg.get("self_ratio", 0.0) * len(fit_pairs))))
    same = [{"q1": q, "q2": q, "label": 1} for q in random.Random(2).sample(questions, n_self)]
    return list(fit_pairs) + hard_negatives(fit_pairs, cfg.get("neg_ratio", 0.0), exclude, seed=0) + easy + same
