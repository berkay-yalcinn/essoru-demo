"""Soru öznitelikleri: TF-IDF (kendi yazımımız) ve benzerlik.

TF-IDF, embedding'in "bir şey öğrendiğini" göstermek için kıyas yöntemi: yalnızca hangi terimlerin
ortak geçtiğine bakar, anlam bilmez.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable

import numpy as np

from essoru.data import clean
from essoru.embedding import cosine
from essoru.tokenizer import PAD, UNK

SparseVector = dict[int, float]


def ngram_terms(tokens: list[str], ngram_range: tuple[int, int]) -> list[str]:
    """Yan yana n terimi boşlukla birleştirir. Örnek: [a, b, c], (1, 2) -> a, b, c, "a b", "b c"."""
    low, high = ngram_range
    terms = []
    for n in range(low, high + 1):
        for i in range(len(tokens) - n + 1):
            terms.append(" ".join(tokens[i:i + n]))
    return terms


def word_terms(text: str, ngram_range: tuple[int, int] = (1, 1)) -> list[str]:
    """Temizlenmiş metnin kelime n-gramları."""
    return ngram_terms(clean(text).split(), ngram_range)


class PieceAnalyzer:
    """Metni BPE parça terimlerine çevirir; lambda yerine sınıf, böylece model kaydedilebilir (#96)."""

    def __init__(self, tokenizer, ngram_range: tuple[int, int] = (1, 1)) -> None:
        self.tokenizer, self.ngram_range = tokenizer, ngram_range

    def __call__(self, text: str) -> list[str]:
        return piece_terms(text, self.tokenizer, self.ngram_range)


def piece_terms(text: str, tokenizer, ngram_range: tuple[int, int] = (1, 1)) -> list[str]:
    """Temizlenmiş metnin BPE parça n-gramları."""
    return ngram_terms(tokenizer.tokenize(clean(text)), ngram_range)


def word_overlap(a: str, b: str) -> float:
    """İki sorunun temizlenmiş kelime kümelerinin örtüşmesi (Jaccard): ortak / birleşim."""
    wa, wb = set(clean(a).split()), set(clean(b).split())
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def sparse_cosine(a: SparseVector, b: SparseVector) -> float:
    """İki seyrek vektörün kosinüsü. Vektörler birim uzunlukta olduğu için yalnızca iç çarpım."""
    if len(a) > len(b):
        a, b = b, a
    return float(sum(x * b[k] for k, x in a.items() if k in b))


class TfIdf:
    """Terim sıklığı x ters belge sıklığı.

    idf(t) = log((N + 1) / (df(t) + 1)) + 1
      N: belge sayısı, df(t): t'nin geçtiği belge sayısı.
      Her yerde geçen terimin ağırlığı düşük, az belgede geçen terimin ağırlığı yüksek olur.
    Bir belgenin vektörü: her terim için (belgede kaç kez geçtiği) x idf, sonra birim uzunluğa getirilir.
    """

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf = np.zeros(0)
        self.num_docs = 0

    def fit(self, docs: list[list[str]]) -> TfIdf:
        """IDF'i verilen belgelerden öğrenir (yalnızca train)."""
        df = Counter(term for doc in docs for term in set(doc))
        self.vocab = {term: i for i, term in enumerate(sorted(df))}
        self.num_docs = len(docs)
        self.idf = np.array([math.log((self.num_docs + 1) / (df[t] + 1)) + 1 for t in self.vocab])
        return self

    @classmethod
    def fit_pairs(cls, pairs: list[dict], analyzer: Callable[[str], list[str]]) -> TfIdf:
        """Çiftlerdeki farklı sorulardan öğrenir. Aynı soru birçok çiftte geçse de bir kez sayılır."""
        questions = sorted({clean(p[k]) for p in pairs for k in ("q1", "q2")})
        return cls().fit([analyzer(q) for q in questions])

    def transform(self, terms: list[str]) -> SparseVector:
        """Terim listesini birim uzunlukta seyrek vektöre çevirir. Sözlükte olmayan terimler atlanır."""
        counts = Counter(self.vocab[t] for t in terms if t in self.vocab)
        weights = {i: n * self.idf[i] for i, n in counts.items()}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        return {i: w / norm for i, w in weights.items()} if norm > 0 else {}

    def pair_scores(self, pairs: list[dict], analyzer: Callable[[str], list[str]]) -> np.ndarray:
        """Her çiftin iki sorusu arasındaki TF-IDF kosinüs benzerliği."""
        return np.array([sparse_cosine(self.transform(analyzer(p["q1"])), self.transform(analyzer(p["q2"])))
                         for p in pairs])



class QuestionEncoder:
    """Embedding'den soru vektörü üretir.

    weighting="mean": parça vektörlerinin düz ortalaması.
    weighting="sif":  ağırlıklı ortalama, ağırlık a / (a + p(parça)); sık parçalar az etkili olur
                      (Arora vd., 2017). p, fit() ile verilen korpustan sayılır.
    center=True:      önce bütün parça vektörlerinden ortak ortalama çıkarılır.
    remove_pc=True:   fit() metinlerinin vektörlerindeki ortak yön (ilk temel bileşen) her vektörden çıkarılır.
    "sif" ya da remove_pc kullanılıyorsa encode'dan önce fit() çağrılmalı.
    """

    def __init__(self, emb, tokenizer, weighting: str = "mean", a: float = 1e-3,
                 center: bool = True, remove_pc: bool = False) -> None:
        if weighting not in ("mean", "sif"):
            raise ValueError(f"bilinmeyen ağırlıklandırma: {weighting}")
        self.tok = tokenizer
        self.weighting, self.a, self.remove_pc = weighting, a, remove_pc
        self.special = {tokenizer.vocab[PAD], tokenizer.vocab[UNK]}
        vectors = np.asarray(emb.vectors, dtype=np.float64)
        if center:
            rows = [i for i in range(len(vectors)) if i not in self.special]
            vectors = vectors - vectors[rows].mean(axis=0)
        self.vectors = vectors
        self.weights = np.ones(len(vectors)) if weighting == "mean" else None
        self.common_direction = None

    def fit(self, corpus: list[str]) -> QuestionEncoder:
        """Parça sıklıklarını ve ortak yönü verilen (train tarafı) metinlerden öğrenir."""
        if self.weighting == "sif":
            ids = [i for line in corpus for i in self._ids(line)]
            counts = np.bincount(np.array(ids, dtype=np.int64), minlength=len(self.vectors)).astype(np.float64)
            self.weights = self.a / (self.a + counts / counts.sum())
        if self.remove_pc:
            matrix = np.array([self._weighted_mean(line) for line in corpus])
            # İlk sağ tekil vektör: vektörlerin en çok toplandığı ortak yön
            self.common_direction = np.linalg.svd(matrix, full_matrices=False)[2][0]
        return self

    def _ids(self, text: str) -> list[int]:
        return [i for i in self.tok.encode(clean(text)) if i not in self.special]

    def _weighted_mean(self, text: str) -> np.ndarray:
        ids = self._ids(text)
        if not ids:
            return np.zeros(self.vectors.shape[1])
        return (self.vectors[ids] * self.weights[ids][:, None]).sum(axis=0) / len(ids)

    def encode(self, text: str) -> np.ndarray:
        """Sorunun vektörü. Parçası olmayan soru için sıfır vektör."""
        if self.weights is None or (self.remove_pc and self.common_direction is None):
            raise ValueError("önce fit() çağrılmalı")
        v = self._weighted_mean(text)
        if self.common_direction is not None:
            v = v - (v @ self.common_direction) * self.common_direction
        return v

    def pair_scores(self, pairs: list[dict]) -> np.ndarray:
        """Her çiftin iki sorusunun vektörleri arasındaki kosinüs."""
        return np.array([cosine(self.encode(p["q1"]), self.encode(p["q2"])) for p in pairs])


# Soru türleri: önce çok kelimeli kalıplar, sonra tek kelimeler aranır
_TYPE_PHRASES = [
    ("zaman", ("ne zaman", "hangi tarih", "hangi gün", "saat kaç", "ne vakit")),
    ("miktar", ("ne kadar",)),
    ("tanım", ("ne demek", "ne anlama")),
]
_TYPE_WORDS = {
    "yer": lambda w: w.startswith("nere") or w == "nerde",
    "zaman": lambda w: w.startswith("kaçta"),
    "yöntem": lambda w: w == "nasıl",
    "miktar": lambda w: w == "kaç",
    "sebep": lambda w: w in ("neden", "niçin", "niye"),
    # "kim" ve ekli biçimleri (kimlere, kimlerin, kimdir); "kimlik" soru kelimesi değil
    "kişi": lambda w: re.fullmatch(r"kim(ler)?(e|i|in|den|le|dir)?", w) is not None,
    "tanım": lambda w: w == "nedir",
}
_YES_NO = ("mı", "mi", "mu", "mü")


def question_types(text: str) -> set[str]:
    """Sorunun ne sorduğu: zaman, yer, yöntem, miktar, sebep, kişi, tanım; hiçbiri yoksa evet-hayır ya da boş.

    Örnek: "Kargom ne zaman gelecek?" -> {"zaman"}, "Staj zorunlu mu?" -> {"evet-hayır"}
    """
    cleaned = clean(text)
    words = cleaned.split()
    padded = f" {cleaned} "
    types = {t for t, phrases in _TYPE_PHRASES if any(f" {p}" in padded for p in phrases)}
    types |= {t for t, test in _TYPE_WORDS.items() if any(test(w) for w in words)}
    if not types and any(w.startswith(_YES_NO) and len(w) <= 5 for w in words):
        types.add("evet-hayır")
    return types


def type_features(a: str, b: str) -> tuple[float, float]:
    """(çatışma, benzerlik). İki soru da türlüyse ve ortak türleri yoksa çatışma 1. Benzerlik: Jaccard."""
    ta, tb = question_types(a), question_types(b)
    if not ta or not tb:
        return 0.0, 0.0
    common = len(ta & tb)
    return (0.0 if common else 1.0), common / len(ta | tb)


class WordAligner:
    """İki sorunun kelimelerini embedding benzerliğine göre eşleştirir.

    Her kelime için öbür sorudaki en benzer kelime bulunur (aynı kelime 1 sayılır). İki değer döner:
    - hizalama skoru: bu en yüksek benzerliklerin önem (idf) ağırlıklı ortalaması
    - eşleşmeyen pay: benzerliği threshold altında kalan kelimelerin önem ağırlıklı payı
    İki yönün ortalaması alınır, böylece sonuç simetrik olur.
    """

    def __init__(self, vector_fn, idf_fn, threshold: float = 0.5) -> None:
        self.vector_fn, self.idf_fn, self.threshold = vector_fn, idf_fn, threshold
        self._cache: dict[str, np.ndarray] = {}

    def _vector(self, word: str) -> np.ndarray:
        if word not in self._cache:
            self._cache[word] = self.vector_fn(word)
        return self._cache[word]

    def _one_way(self, src: list[str], dst: list[str]) -> tuple[float, float]:
        weights = np.array([self.idf_fn(w) for w in src])
        best = np.array([max(1.0 if w == v else cosine(self._vector(w), self._vector(v)) for v in dst)
                         for w in src])
        total = weights.sum()
        return float(weights @ best / total), float(weights @ (best < self.threshold) / total)

    def align(self, a: str, b: str) -> tuple[float, float]:
        wa, wb = clean(a).split(), clean(b).split()
        if not wa or not wb:
            return 0.0, 1.0
        s1, u1 = self._one_way(wa, wb)
        s2, u2 = self._one_way(wb, wa)
        return (s1 + s2) / 2, (u1 + u2) / 2


class TypePairPrior:
    """Soru türü çiftlerinin train'deki "aynı" olma eğilimi, yumuşatılmış log-odds olarak.

    Hangi tür farkının anlamı değiştirdiğini veriden öğrenir: bu veride "alabilir miyim?" ile
    "nereden alabilirim?" çoğu zaman aynı istektir, "ne zaman" ile "nerede" çoğu zaman değildir.
    oran = (aynı sayısı + alpha * genel oran) / (çift sayısı + alpha); türü olmayan soru "yok" sayılır.
    """

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = alpha

    @staticmethod
    def _keys(a: str, b: str) -> list[tuple[str, str]]:
        ta, tb = question_types(a) or {"yok"}, question_types(b) or {"yok"}
        return [tuple(sorted((x, y))) for x in sorted(ta) for y in sorted(tb)]

    def fit(self, pairs: list[dict]) -> TypePairPrior:
        self.prior = float(np.mean([p["label"] for p in pairs]))
        counts: dict[tuple[str, str], list[int]] = {}
        for p in pairs:
            for key in self._keys(p["q1"], p["q2"]):
                counts.setdefault(key, [0, 0])
                counts[key][0] += p["label"]
                counts[key][1] += 1
        self.rates = {k: (same + self.alpha * self.prior) / (n + self.alpha) for k, (same, n) in counts.items()}
        return self

    def score(self, a: str, b: str) -> float:
        """Birden çok tür varsa çiftlerin ortalaması; görülmemiş çift için genel oran."""
        rates = [self.rates.get(k, self.prior) for k in self._keys(a, b)]
        return float(np.mean([np.log(r / (1 - r)) for r in rates]))


class IdfLookup:
    """Kelimenin train'deki idf değeri; görülmemiş kelime en yüksek idf'i alır. Kaydedilebilsin diye sınıf (#96)."""

    def __init__(self, tfidf: TfIdf) -> None:
        self.tfidf = tfidf
        self.unseen = float(tfidf.idf.max()) if len(tfidf.idf) else 1.0

    def __call__(self, word: str) -> float:
        i = self.tfidf.vocab.get(word)
        return float(self.tfidf.idf[i]) if i is not None else self.unseen


class MeaningFeatures:
    """Çift başına sütunlar: hizalama skoru, eşleşmeyen pay, soru türü çatışması, soru türü benzerliği
    ve (verilmişse) train'den öğrenilen tür çifti eğilimi."""

    def __init__(self, aligner: WordAligner, type_prior: TypePairPrior | None = None) -> None:
        self.aligner, self.type_prior = aligner, type_prior

    def __call__(self, pairs: list[dict]) -> np.ndarray:
        rows = []
        for p in pairs:
            row = self.aligner.align(p["q1"], p["q2"]) + type_features(p["q1"], p["q2"])
            if self.type_prior is not None:
                row += (self.type_prior.score(p["q1"], p["q2"]),)
            rows.append(row)
        width = 5 if self.type_prior is not None else 4
        return np.array(rows, dtype=np.float64).reshape(len(pairs), width)

    @classmethod
    def build(cls, emb, tokenizer, train: list[dict], threshold: float = 0.5) -> MeaningFeatures:
        """Kelime vektörü: parçalarının ortalaması (ortak ortalama çıkarılmış). Önem (idf) ve tür eğilimi train'den."""
        words = QuestionEncoder(emb, tokenizer, weighting="mean", center=True)
        idf = IdfLookup(TfIdf.fit_pairs(train, lambda t: word_terms(t, (1, 1))))
        return cls(WordAligner(words.encode, idf, threshold), TypePairPrior().fit(train))


# Sayı ve sıra bildiren kelimeler ("bir" çok sık ve çoğu zaman sayı değil, alınmaz)
_NUMBER_WORDS = {"iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "on", "yüz", "bin", "ilk", "son",
                 "birinci", "ikinci", "üçüncü", "dördüncü", "beşinci", "sonuncu", "yarım", "çeyrek"}
# Olumsuzluk: "değil", "yok" ya da kelime içinde -mez/-maz, -meden/-madan, -memek/-mamak, -miyor ekleri
_NEGATION = re.compile(r"\w(m[ae]z|m[ae]d[ae]n|m[ae]m[ae]k|m[ıiuü]yor)")


def same_root(a: str, b: str) -> bool:
    """İki kelime yalnızca ekleriyle mi ayrılıyor: kısa olan en az 4 harf ve ortak önek en az min(5, kısa uzunluk).

    Örnek: "bursum" / "burs", "verilecek" / "verilir" -> True; "başlıyor" / "bitiyor" -> False.
    """
    short = min(len(a), len(b))
    if short < 4:
        return False
    common = 0
    while common < short and a[common] == b[common]:
        common += 1
    return common >= min(5, short)


# Selamlama ve nezaket kelimeleri (#90): anlamı değiştirmez, fark sayılmaz
_DISCOURSE = {"merhaba", "merhabalar", "selam", "selamlar", "günaydın", "teşekkürler", "teşekkür", "ederim",
              "lütfen", "acaba"}
_DISCOURSE_PHRASES = (("iyi", "günler"), ("iyi", "akşamlar"))


def _without_discourse(words: list[str]) -> list[str]:
    """Söylem kelimeleri ve "iyi günler" gibi kalıplar atılmış kelimeler."""
    drop = set()
    for i in range(len(words) - 1):
        if (words[i], words[i + 1]) in _DISCOURSE_PHRASES:
            drop.update((i, i + 1))
    return [w for i, w in enumerate(words) if i not in drop and w not in _DISCOURSE]


def _differing(wa: list[str], wb: list[str]) -> tuple[list[str], list[str]]:
    """İki sorunun farklı kelimeleri: önce aynı kelimeler, sonra aynı kökten kelimeler birer kez eşleşip düşülür."""
    ca, cb = Counter(wa), Counter(wb)
    da, db = list((ca - cb).elements()), list((cb - ca).elements())
    rest = []
    for w in da:
        match = next((v for v in db if same_root(w, v)), None)
        if match is None:
            rest.append(w)
        else:
            db.remove(match)
    return rest, db


def _numbers(words: list[str]) -> set[str]:
    return {w for w in words if w.isdigit() or w in _NUMBER_WORDS}


def _negated(words: list[str]) -> bool:
    return any(w in ("değil", "yok") or _NEGATION.search(w) for w in words)


def difference_details(a: str, b: str) -> dict:
    """DiffFeatures'ın baktığı farklar, okunur biçimde (demo için, #94).

    Örnek: "Ders ne zaman başlar?" / "Ders nerede?" -> diff1 ["ne", "zaman", "başlar"], diff2 ["nerede"].
    """
    wa, wb = _without_discourse(clean(a).split()), _without_discourse(clean(b).split())
    da, db = _differing(wa, wb)
    return {"diff1": da, "diff2": db, "numbers1": sorted(_numbers(wa)), "numbers2": sorted(_numbers(wb)),
            "number_mismatch": _numbers(wa) != _numbers(wb), "negation_mismatch": _negated(wa) != _negated(wb)}


class DiffFeatures:
    """İki soruda ortak olmayan kelimelere bakan sütunlar (#76):
    fark payı, farklı kelimelerin hizalama skoru, sayı uyuşmazlığı, olumsuzluk uyuşmazlığı, tek taraflı fark (#90).

    Selamlama ve nezaket kelimeleri ("Merhaba, ...", "... acaba?") hiç sayılmaz. Yalnız bir tarafta içerik
    eklenmişse ("burs" / "burs başvurusu nereye yapılır") hizalama 0 ve tek taraflı sütun 1 olur.

    Örnek: "kargom ne zaman gelecek" / "kargom nereye gelecek" -> farklı kelimeler {ne, zaman} ve {nereye}.
    Yalnız ekleriyle ayrılan kelimeler ("bursum" / "burs") farklı sayılmaz (#82).
    """

    def __init__(self, vector_fn) -> None:
        self.vector_fn = vector_fn
        self._cache: dict[str, np.ndarray] = {}

    def _vector(self, word: str) -> np.ndarray:
        if word not in self._cache:
            self._cache[word] = self.vector_fn(word)
        return self._cache[word]

    def _align(self, src: list[str], dst: list[str]) -> float:
        """Her farklı kelimenin öbür taraftaki farklı kelimelere en yüksek kosinüsü, ortalama."""
        return float(np.mean([max(cosine(self._vector(w), self._vector(v)) for v in dst) for w in src]))

    def row(self, a: str, b: str) -> tuple[float, float, float, float, float]:
        wa, wb = _without_discourse(clean(a).split()), _without_discourse(clean(b).split())
        da, db = _differing(wa, wb)
        share = (len(da) + len(db)) / max(len(wa) + len(wb), 1)
        one_sided = bool(da) != bool(db)
        if not da and not db:
            align = 1.0
        elif one_sided:
            align = 0.0
        else:
            align = (self._align(da, db) + self._align(db, da)) / 2
        return (share, align, float(_numbers(wa) != _numbers(wb)), float(_negated(wa) != _negated(wb)),
                float(one_sided))

    def __call__(self, pairs: list[dict]) -> np.ndarray:
        return np.array([self.row(p["q1"], p["q2"]) for p in pairs], dtype=np.float64).reshape(len(pairs), 5)

    @classmethod
    def build(cls, emb, tokenizer) -> DiffFeatures:
        """Kelime vektörü: parçalarının ortalaması (ortak ortalama çıkarılmış)."""
        return cls(QuestionEncoder(emb, tokenizer, weighting="mean", center=True).encode)


# Soru eki ("mı", "misiniz") ve içerik taşımayan kısa kelimeler ("var mı" kalıbı dahil, #90); içerik kelimesi sayılmaz
_PARTICLE = re.compile(r"(mı|mi|mu|mü)(yım|yim|yum|yüm|sın|sin|sun|sün|dır|dir|dur|dür|yız|yiz|yuz|yüz|sınız|siniz|"
                       r"sunuz|sünüz)?")
_FILLER = re.compile(r"ne(dir|ler|lerdir|yi|den|ye)?|hangi|ve|ile|bir|için|bu|şu|da|de|ki|ya|veya|var|yok")


def content_words(text: str) -> list[str]:
    """Soru kelimeleri, soru eki ve dolgu kelimeleri atıldıktan sonra kalan kelimeler.

    Örnek: "Burs başvurusu ne zaman yapılır?" -> ["burs", "başvurusu", "yapılır"]
    """
    words = clean(text).split()
    drop = set()
    for _, phrases in _TYPE_PHRASES:
        for phrase in phrases:
            parts = phrase.split()
            for i in range(len(words) - len(parts) + 1):
                if words[i:i + len(parts)] == parts:
                    drop.update(range(i, i + len(parts)))
    return [w for i, w in enumerate(words) if i not in drop and not any(test(w) for test in _TYPE_WORDS.values())
            and not _PARTICLE.fullmatch(w) and not _FILLER.fullmatch(w)]


class ContentFeatures:
    """Soru kelimeleri dışındaki içerik kelimelerine bakan sütunlar (#88):
    içerik hizalaması, en kötü eşleşen içerik kelimesinin benzerliği, içerik hizalamasıyla çarpılmış tür eğilimi.

    Tür eğilimi tek başına "türü aynıysa aynı" kısayolunu öğretiyordu; konu benzemiyorsa çarpım sıfıra iner.
    Örnek: "burs ne zaman" / "erasmus ne zaman" -> "burs" ile "erasmus" eşleşmez, en kötü eşleşme düşük.
    """

    def __init__(self, vector_fn, type_prior) -> None:
        self.vector_fn, self.type_prior = vector_fn, type_prior
        self._cache: dict[str, np.ndarray] = {}

    def _vector(self, word: str) -> np.ndarray:
        if word not in self._cache:
            self._cache[word] = self.vector_fn(word)
        return self._cache[word]

    def _best(self, word: str, other: list[str]) -> float:
        if any(word == v or same_root(word, v) for v in other):
            return 1.0
        return max(cosine(self._vector(word), self._vector(v)) for v in other)

    def row(self, a: str, b: str) -> tuple[float, float, float]:
        ca, cb = content_words(a), content_words(b)
        if not ca or not cb:
            align = miss = 1.0 if not ca and not cb else 0.0
        else:
            ba, bb = [self._best(w, cb) for w in ca], [self._best(w, ca) for w in cb]
            align = (float(np.mean(ba)) + float(np.mean(bb))) / 2
            miss = min(min(ba), min(bb))
        return align, miss, self.type_prior.score(a, b) * max(align, 0.0)

    def __call__(self, pairs: list[dict]) -> np.ndarray:
        return np.array([self.row(p["q1"], p["q2"]) for p in pairs], dtype=np.float64).reshape(len(pairs), 3)

    @classmethod
    def build(cls, emb, tokenizer, train: list[dict]) -> ContentFeatures:
        """Kelime vektörü: parçalarının ortalaması (ortak ortalama çıkarılmış). Tür eğilimi train'den."""
        return cls(QuestionEncoder(emb, tokenizer, weighting="mean", center=True).encode, TypePairPrior().fit(train))


def hard_subsets(pairs: list[dict], low_q: float = 33, high_q: float = 67):
    """Zor çiftlerin sıra numaraları: (zor aynı, zor farklı, alt eşik, üst eşik).

    Zor aynı: kelime örtüşmesi "aynı" çiftlerin alt %low_q'sunda olanlar (aynı anlam, farklı kelime).
    Zor farklı: örtüşmesi "farklı" çiftlerin üst %(100 - high_q)'sunda olanlar (farklı anlam, benzer kelime).
    Eşikler verilen çiftlerin kendi dağılımından hesaplanır.
    """
    overlap = np.array([word_overlap(p["q1"], p["q2"]) for p in pairs])
    labels = np.array([p["label"] for p in pairs])
    low = float(np.percentile(overlap[labels == 1], low_q))
    high = float(np.percentile(overlap[labels == 0], high_q))
    pos = [i for i in range(len(pairs)) if labels[i] == 1 and overlap[i] <= low]
    neg = [i for i in range(len(pairs)) if labels[i] == 0 and overlap[i] >= high]
    return pos, neg, low, high
