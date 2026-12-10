"""Embedding modeli: skip-gram + negative sampling + harf n-gramları (FastText mantığı).

Mikolov vd., 2013; Bojanowski vd., 2017. Yalnızca NumPy, türevler elle.
Bu dosya parça parça yazılıyor: eğitim çiftleri (#11), negative sampling (#12), kayıp ve eğitim (#13),
harf n-gramları (#14).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from essoru.tokenizer import END, SPECIAL_TOKENS


def make_pairs(ids: list[int], window: int, skip_ids: set[int] | frozenset[int] = frozenset()) -> list[tuple[int, int]]:
    """Bir cümleden (merkez, bağlam) çiftleri çıkarır.

    Her parça merkez olur; ondan en fazla window uzaklıktaki parçalar bağlamıdır.
    skip_ids içindeki parçalar ([UNK] gibi) önce cümleden çıkarılır.
    Örnek: [1, 2, 3], window=1 -> (1,2), (2,1), (2,3), (3,2)
    """
    if window < 1:
        raise ValueError(f"window en az 1 olmalı: {window}")
    ids = [i for i in ids if i not in skip_ids]
    pairs = []
    for pos, center in enumerate(ids):
        start, end = max(0, pos - window), min(len(ids), pos + window + 1)
        for ctx_pos in range(start, end):
            if ctx_pos != pos:
                pairs.append((center, ids[ctx_pos]))
    return pairs


def corpus_pairs(sentences: list[list[int]], window: int,
                 skip_ids: set[int] | frozenset[int] = frozenset(), dtype=np.int64) -> np.ndarray:
    """Bütün cümlelerin çiftlerini (N, 2) boyutlu bir dizide toplar. Çiftler cümle sınırını aşmaz.

    Sonuç make_pairs'in cümle cümle verdiği sırayla aynıdır; büyük korpusta bellek için NumPy ile kurulur.
    """
    if window < 1:
        raise ValueError(f"window en az 1 olmalı: {window}")
    ids = np.fromiter((i for s in sentences for i in s), dtype=np.int64)
    sent = np.repeat(np.arange(len(sentences)), [len(s) for s in sentences])
    if skip_ids:
        keep = ~np.isin(ids, list(skip_ids))
        ids, sent = ids[keep], sent[keep]
    centers, contexts = [], []
    for offset in range(-window, window + 1):
        if offset == 0:
            continue
        pos = np.arange(max(0, -offset), max(0, len(ids) - max(0, offset)))
        ok = sent[pos] == sent[pos + offset]
        centers.append(pos[ok])
        contexts.append(pos[ok] + offset)
    center_pos = np.concatenate(centers) if centers else np.zeros(0, dtype=np.int64)
    context_pos = np.concatenate(contexts) if contexts else np.zeros(0, dtype=np.int64)
    # Önce merkez konumuna, sonra bağlam konumuna göre sırala: make_pairs'in sırası
    order = np.lexsort((context_pos, center_pos))
    out = np.empty((len(order), 2), dtype=dtype)
    out[:, 0] = ids[center_pos[order]]
    out[:, 1] = ids[context_pos[order]]
    return out


def paraphrase_pairs(question_pairs: list[tuple[list[int], list[int]]],
                     skip_ids: set[int] | frozenset[int] = frozenset(), dtype=np.int64) -> np.ndarray:
    """Eş anlamlı iki sorudan (merkez, bağlam) çiftleri: birinin her parçası diğerinin her parçasının bağlamıdır.

    İki yönde de üretilir; aynı parça kendisiyle eşlenmez. Örnek: ([1, 2], [3]) -> (1,3), (2,3), (3,1), (3,2)
    """
    rows = []
    for a, b in question_pairs:
        a = [i for i in a if i not in skip_ids]
        b = [i for i in b if i not in skip_ids]
        for x, y in ((a, b), (b, a)):
            rows.extend((c, o) for c in x for o in y if c != o)
    return np.array(rows, dtype=dtype).reshape(-1, 2)


def mix_pairs(base: np.ndarray, extra: np.ndarray, ratio: float, seed: int = 0) -> np.ndarray:
    """base'e, base'in ratio katı kadar extra'dan (yerine koyarak) seçilmiş çift ekler. Eğitim sırayı karıştırır."""
    count = int(round(len(base) * ratio))
    if count == 0:
        return base
    if len(extra) == 0:
        raise ValueError("karıştırma oranı sıfırdan büyük ama eklenecek çift yok")
    picked = extra[np.random.default_rng(seed).integers(0, len(extra), count)]
    return np.concatenate([base, picked.astype(base.dtype)])


def count_tokens(sentences: list[list[int]], vocab_size: int,
                 skip_ids: set[int] | frozenset[int] = frozenset()) -> np.ndarray:
    """Her parçanın korpusta kaç kez geçtiğini sayar. Sonuç vocab_size uzunluğunda."""
    ids = [i for ids in sentences for i in ids if i not in skip_ids]
    return np.bincount(np.array(ids, dtype=np.int64), minlength=vocab_size)


def subsample(sentences: list[list[int]], counts: np.ndarray, t: float = 1e-4, seed: int = 0) -> list[list[int]]:
    """Çok sık parçaların bir kısmını atar (Mikolov vd., 2013).

    Göreli sıklığı f olan parçanın her geçişi min(1, sqrt(t / f) + t / f) olasılıkla tutulur;
    f <= t olan parçalar hep tutulur. Böylece "ne", "mı" gibi parçalar daha az eğitim çifti üretir.
    """
    freq = counts / counts.sum()
    with np.errstate(divide="ignore"):
        keep = np.where(freq > 0, np.minimum(1.0, np.sqrt(t / freq) + t / freq), 1.0)
    rng = np.random.default_rng(seed)
    return [[i for i, r in zip(ids, rng.random(len(ids))) if r < keep[i]] for ids in sentences]


def noise_distribution(counts: np.ndarray, power: float = 0.75) -> np.ndarray:
    """Olumsuz örneklerin seçileceği dağılım: sayı ** power, toplamı 1 olacak şekilde.

    0.75 kuvveti, çok sık parçaların payını azaltıp seyrek parçalara biraz daha şans verir.
    Hiç geçmeyen parçalar ([PAD] gibi) hiç seçilmez.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if not (counts > 0).any():
        raise ValueError("en az bir parçanın sayısı sıfırdan büyük olmalı")
    # 0 ** 0 = 1 olduğu için sıfır sayılar ayrıca sıfırda tutulur
    weights = np.where(counts > 0, counts ** power, 0.0)
    return weights / weights.sum()


class NegativeSampler:
    """Verilen dağılımdan rastgele parça numaraları seçer. Aynı seed aynı diziyi verir."""

    def __init__(self, probs: np.ndarray, seed: int = 0) -> None:
        # Birikimli dağılım: 0 ile 1 arasında rastgele bir sayının düştüğü aralık, seçilen parçadır
        self._cdf = np.cumsum(probs)
        self._cdf[-1] = 1.0
        self._rng = np.random.default_rng(seed)

    def sample(self, n: int, k: int) -> np.ndarray:
        """(n, k) boyutlu dizi: n doğru çiftin her biri için k olumsuz parça."""
        u = self._rng.random((n, k))
        ids = np.searchsorted(self._cdf, u, side="right")
        return np.minimum(ids, len(self._cdf) - 1).astype(np.int64)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """1 / (1 + e^-x). Büyük |x| değerlerinde taşma olmasın diye e^-|x| üzerinden hesaplanır."""
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + e), e / (1 + e))


def log_sigmoid(x: np.ndarray) -> np.ndarray:
    """log(sigmoid(x)) = -log(1 + e^-x), taşmasız."""
    return -np.logaddexp(0, -x)


def sgns_loss(w_in: np.ndarray, w_out: np.ndarray, centers: np.ndarray, contexts: np.ndarray,
              negatives: np.ndarray) -> float:
    """Skip-gram + negative sampling kaybı, örnek başına ortalama.

    Bir örnek için: L = -log s(u_o . v_c) - toplam_j log s(-u_nj . v_c)
    v_c: merkez parçanın vektörü (w_in), u_o: bağlam parçanın vektörü (w_out),
    u_nj: olumsuz parçaların vektörleri (w_out). s: sigmoid.
    """
    return loss_from_vectors(w_in[centers], w_out, contexts, negatives)


def loss_from_vectors(v: np.ndarray, w_out: np.ndarray, contexts: np.ndarray, negatives: np.ndarray) -> float:
    """sgns_loss ile aynı, merkez vektörleri v hazır verilir."""
    pos = np.sum(w_out[contexts] * v, axis=1)
    neg = np.einsum("bkd,bd->bk", w_out[negatives], v)
    return float(-(log_sigmoid(pos) + log_sigmoid(-neg).sum(axis=1)).mean())


def sgns_grads(w_in: np.ndarray, w_out: np.ndarray, centers: np.ndarray, contexts: np.ndarray,
               negatives: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Kaybı ve elle çıkarılmış türevlerini döndürür: (kayıp, d_merkez, d_bağlam, d_olumsuz).

    Türevler (bir örnek için, s(-x) = 1 - s(x) kullanılarak):
      dL/dv_c  = (s(u_o . v_c) - 1) u_o + toplam_j s(u_nj . v_c) u_nj
      dL/du_o  = (s(u_o . v_c) - 1) v_c
      dL/du_nj = s(u_nj . v_c) v_c
    Kayıp ortalama olduğu için hepsi örnek sayısına bölünür.
    Satırlar sırasıyla centers, contexts ve negatives numaralarına aittir.
    """
    return grads_from_vectors(w_in[centers], w_out, contexts, negatives)


def grads_from_vectors(v: np.ndarray, w_out: np.ndarray, contexts: np.ndarray,
                       negatives: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """sgns_grads ile aynı, merkez vektörleri v hazır verilir."""
    n = len(v)
    u_pos = w_out[contexts]
    u_neg = w_out[negatives]
    pos = np.sum(u_pos * v, axis=1)
    neg = np.einsum("bkd,bd->bk", u_neg, v)
    loss = float(-(log_sigmoid(pos) + log_sigmoid(-neg).sum(axis=1)).mean())

    g_pos = (sigmoid(pos) - 1) / n
    g_neg = sigmoid(neg) / n
    d_center = g_pos[:, None] * u_pos + np.einsum("bk,bkd->bd", g_neg, u_neg)
    d_context = g_pos[:, None] * v
    d_negative = g_neg[:, :, None] * v[:, None, :]
    return loss, d_center, d_context, d_negative


def char_ngrams(token: str, min_n: int = 3, max_n: int = 5) -> list[str]:
    """Bir BPE parçasının harf n-gramları (FastText).

    Parçanın başına "<", kelime sonu parçasıysa sonuna ">" eklenir: "ev</w>" -> "<ev>".
    Bütün parçanın kendisi n-gram sayılmaz (onun ayrı vektörü var). Her n-gram bir kez alınır.
    Örnek: char_ngrams("ev</w>", 3, 5) -> ["<ev", "ev>"]
    """
    if token in SPECIAL_TOKENS:
        return []
    text = "<" + token[: -len(END)] + ">" if token.endswith(END) else "<" + token
    grams = []
    for n in range(min_n, max_n + 1):
        for i in range(len(text) - n + 1):
            gram = text[i:i + n]
            if gram != text and gram not in grams:
                grams.append(gram)
    return grams


class Subwords:
    """Sözlükteki her parçanın n-gram numaraları. Aynı n-gram bütün parçalarda aynı numarayı alır."""

    def __init__(self, ngram_to_id: dict[str, int], token_ngrams: list[list[int]]) -> None:
        self.ngram_to_id = ngram_to_id
        self.id_to_ngram = list(ngram_to_id)
        self.token_ngrams = token_ngrams

    @classmethod
    def build(cls, tokens: list[str], min_n: int = 3, max_n: int = 5) -> Subwords:
        """tokens: numara sırasıyla parçalar (tokenizer.id_to_token). N-gram numaraları ilk görülme sırasıyla."""
        ngram_to_id: dict[str, int] = {}
        token_ngrams = []
        for token in tokens:
            ids = []
            for gram in char_ngrams(token, min_n, max_n):
                ids.append(ngram_to_id.setdefault(gram, len(ngram_to_id)))
            token_ngrams.append(ids)
        return cls(ngram_to_id, token_ngrams)

    @property
    def num_ngrams(self) -> int:
        return len(self.ngram_to_id)

    def padded_index(self, pad: int) -> np.ndarray:
        """(parça sayısı, en uzun liste) boyutlu tablo; boş yerler pad ile doldurulur."""
        width = max((len(ids) for ids in self.token_ngrams), default=0)
        table = np.full((len(self.token_ngrams), width), pad, dtype=np.int64)
        for t, ids in enumerate(self.token_ngrams):
            table[t, :len(ids)] = ids
        return table


class SkipGramModel:
    """Skip-gram + negative sampling, isteğe bağlı harf n-gramlarıyla (FastText).

    w_in: parça vektörleri, w_out: bağlam vektörleri, w_ngram: n-gram vektörleri.
    Bir parçanın merkez vektörü = w_in[parça] + n-gramlarının w_ngram satırlarının toplamı.
    subwords verilmezse düz skip-gram.
    """

    def __init__(self, vocab_size: int, dim: int, seed: int = 0, subwords: Subwords | None = None,
                 dtype=np.float64) -> None:
        rng = np.random.default_rng(seed)
        # word2vec'teki gibi: merkez vektörleri küçük rastgele, bağlam vektörleri sıfır.
        # float32 belleği yarıya indirir ve eğitimi hızlandırır; testler float64 ile yapılır.
        self.w_in = rng.uniform(-0.5 / dim, 0.5 / dim, (vocab_size, dim)).astype(dtype)
        self.w_out = np.zeros((vocab_size, dim), dtype=dtype)

        self.subwords = subwords
        m = subwords.num_ngrams if subwords is not None else 0
        # N-gram vektörleri ayrı bir rastgele akıştan gelir; parça vektörlerinin başlangıcı değişmez.
        # Son satır boş yerler için hep sıfır tutulur.
        self._ngram_rows = np.zeros((m + 1, dim), dtype=dtype)
        self._ngram_rows[:m] = np.random.default_rng([seed, 1]).uniform(-0.5 / dim, 0.5 / dim, (m, dim))
        if subwords is not None:
            self._ngram_index = subwords.padded_index(pad=m)
        else:
            self._ngram_index = np.zeros((vocab_size, 0), dtype=np.int64)

    @property
    def w_ngram(self) -> np.ndarray:
        return self._ngram_rows[:-1]

    def center_vectors(self, ids: np.ndarray) -> np.ndarray:
        """Parçaların merkez vektörleri: kendi vektörü + n-gram vektörlerinin toplamı.

        Bir parça birden çok kez istenebilir; n-gram toplamı her farklı parça için bir kez hesaplanır.
        """
        if not self._ngram_index.shape[1]:
            return self.w_in[ids]
        unique, inverse = np.unique(ids, return_inverse=True)
        vectors = self.w_in[unique] + self._ngram_rows[self._ngram_index[unique]].sum(axis=1)
        return vectors[inverse]

    def _apply_update(self, centers, contexts, neg, d_c, d_o, d_n, step_lr: float) -> None:
        """Türevleri vektörlere uygular. Aynı parçanın türevleri önce toplanır, sonra bir kez eklenir."""
        unique, inverse = np.unique(centers, return_inverse=True)
        per_center = np.zeros((len(unique), d_c.shape[1]), dtype=d_c.dtype)
        scatter_add(per_center, inverse, d_c)
        self.w_in[unique] -= step_lr * per_center
        if self._ngram_index.shape[1]:
            # Bir parçanın türevi n-gramlarının her birine aynen uygulanır; boş yerler (son satır) atlanır
            index = self._ngram_index[unique]
            rows, cols = np.nonzero(index != len(self._ngram_rows) - 1)
            scatter_add(self._ngram_rows, index[rows, cols], -step_lr * per_center[rows])
        out_ids = np.concatenate([contexts, neg.ravel()])
        out_grads = np.concatenate([d_o, d_n.reshape(-1, d_n.shape[-1])])
        scatter_add(self.w_out, out_ids, -step_lr * out_grads)

    @property
    def vectors(self) -> np.ndarray:
        """Bütün parçaların sonuç vektörleri, tokenizer sözlüğüyle aynı sırada."""
        return self.center_vectors(np.arange(len(self.w_in)))

    def loss(self, pairs: np.ndarray, negatives: np.ndarray, chunk: int = 8192) -> float:
        """Ortalama kayıp. Bellek taşmasın diye parça parça hesaplanır."""
        total = 0.0
        for start in range(0, len(pairs), chunk):
            p, neg = pairs[start:start + chunk], negatives[start:start + chunk]
            total += loss_from_vectors(self.center_vectors(p[:, 0]), self.w_out, p[:, 1], neg) * len(p)
        return total / len(pairs)

    def gradients(self, pairs: np.ndarray, negatives: np.ndarray):
        """Kayıp ve tam boyutlu türev matrisleri: (kayıp, d_w_in, d_w_ngram, d_w_out). Denetim için."""
        centers, contexts = pairs[:, 0], pairs[:, 1]
        loss, d_c, d_o, d_n = grads_from_vectors(self.center_vectors(centers), self.w_out, contexts, negatives)
        d_in, d_out = np.zeros_like(self.w_in), np.zeros_like(self.w_out)
        d_rows = np.zeros_like(self._ngram_rows)
        np.add.at(d_in, centers, d_c)
        np.add.at(d_rows, self._ngram_index[centers], d_c[:, None, :])
        np.add.at(d_out, contexts, d_o)
        np.add.at(d_out, negatives, d_n)
        return loss, d_in, d_rows[:-1], d_out

    def train(self, pairs: np.ndarray, sampler: NegativeSampler, epochs: int, lr: float = 0.025,
              batch_size: int = 256, negatives: int = 5, seed: int = 0, checkpoint=None,
              stop_after: int | None = None) -> list[float]:
        """Mini-batch SGD ile eğitir, her epoch'un ortalama kaybını döndürür.

        Öğrenme oranı word2vec'teki gibi eğitim boyunca lr'den neredeyse sıfıra doğrusal azalır.
        Merkez vektörü bir toplam olduğu için aynı türev parçanın kendisine ve her n-gramına uygulanır.
        checkpoint: her epoch sonunda durum bu dosyaya yazılır; dosya varsa eğitim kaldığı yerden sürer.
        stop_after: bu kadar epoch tamamlanınca dur (kesintiyi denemek için).
        """
        rng = np.random.default_rng(seed)
        n = len(pairs)
        total_steps = epochs * -(-n // batch_size)
        step = 0
        history: list[float] = []
        signature = dict(pairs=int(n), epochs=epochs, lr=lr, batch_size=batch_size, negatives=negatives,
                         seed=seed, shape=list(self.w_in.shape), ngrams=int(len(self._ngram_rows)))
        if checkpoint is not None and Path(checkpoint).exists():
            step, history = self._load_checkpoint(Path(checkpoint), signature, rng, sampler)
        for epoch in range(len(history), epochs):
            if stop_after is not None and epoch >= stop_after:
                break
            order = rng.permutation(n)
            total = 0.0
            for start in range(0, n, batch_size):
                batch = pairs[order[start:start + batch_size]]
                centers, contexts = batch[:, 0], batch[:, 1]
                neg = sampler.sample(len(batch), negatives)
                loss, d_c, d_o, d_n = grads_from_vectors(self.center_vectors(centers), self.w_out, contexts, neg)

                # Türevler ortalama kayba ait; örnek sayısıyla çarpınca her örnek lr kadar etki eder
                step_lr = lr * max(1e-4, 1 - step / total_steps) * len(batch)
                self._apply_update(centers, contexts, neg, d_c, d_o, d_n, step_lr)

                total += loss * len(batch)
                step += 1
            history.append(total / n)
            if checkpoint is not None:
                self._save_checkpoint(Path(checkpoint), signature, step, history, rng, sampler)
        return history

    def _save_checkpoint(self, path: Path, signature: dict, step: int, history: list[float], rng, sampler) -> None:
        """Ağırlıklar, adım, kayıplar ve rastgele sayı üreticilerinin durumu. Önce geçici dosyaya yazılır."""
        state = dict(signature=signature, step=step, history=history, rng=rng.bit_generator.state,
                     sampler=sampler._rng.bit_generator.state)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, w_in=self.w_in, w_out=self.w_out, ngram_rows=self._ngram_rows,
                 state=np.array(json.dumps(state)))
        tmp.replace(path)

    def _load_checkpoint(self, path: Path, signature: dict, rng, sampler) -> tuple[int, list[float]]:
        with np.load(path, allow_pickle=False) as data:
            state = json.loads(str(data["state"]))
            if state["signature"] != signature:
                raise ValueError(f"{path}: checkpoint başka bir eğitime ait (ayarlar farklı)")
            self.w_in[:] = data["w_in"]
            self.w_out[:] = data["w_out"]
            self._ngram_rows[:] = data["ngram_rows"]
        rng.bit_generator.state = state["rng"]
        sampler._rng.bit_generator.state = state["sampler"]
        return state["step"], state["history"]


def scatter_add(target: np.ndarray, idx: np.ndarray, values: np.ndarray) -> None:
    """target[idx[i]] += values[i], tekrar eden numaralar toplanarak. np.add.at ile aynı sonuç, çok daha hızlı.

    Numaralar sıralanır, aynı numaralı satırlar np.add.reduceat ile tek seferde toplanır.
    """
    if len(idx) == 0:
        return
    order = np.argsort(idx, kind="stable")
    sorted_idx = idx[order]
    starts = np.flatnonzero(np.r_[True, sorted_idx[1:] != sorted_idx[:-1]])
    target[sorted_idx[starts]] += np.add.reduceat(values[order], starts, axis=0)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """İki vektörün kosinüs benzerliği: a . b / (|a| |b|). Sıfır vektör için 0."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


EMBEDDINGS_VERSION = 1


class Embeddings:
    """Eğitilmiş parça vektörleri. vectors[i], tokens[i] parçasının vektörü (tokenizer sırası)."""

    def __init__(self, tokens: list[str], vectors: np.ndarray) -> None:
        if len(tokens) != len(vectors):
            raise ValueError(f"parça sayısı ({len(tokens)}) ile vektör sayısı ({len(vectors)}) farklı")
        self.tokens = list(tokens)
        self.vectors = np.asarray(vectors, dtype=np.float64)
        self.token_to_id = {t: i for i, t in enumerate(self.tokens)}
        # Kosinüs için birim uzunluğa getirilmiş vektörler; sıfır vektör sıfır kalır
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self._unit = np.divide(self.vectors, norms, out=np.zeros_like(self.vectors), where=norms > 0)

    @classmethod
    def from_model(cls, model: SkipGramModel, tokenizer) -> Embeddings:
        """Modelin vektörlerini tokenizer'ın parça sırasıyla eşleştirir."""
        vectors = model.vectors
        if len(vectors) != len(tokenizer.id_to_token):
            raise ValueError("model ile tokenizer'ın sözlük boyutu farklı")
        return cls(tokenizer.id_to_token, vectors)

    @property
    def dim(self) -> int:
        return self.vectors.shape[1]

    def vector(self, token: str) -> np.ndarray:
        if token not in self.token_to_id:
            raise KeyError(f"sözlükte yok: {token}")
        return self.vectors[self.token_to_id[token]]

    def similarity(self, a: str, b: str) -> float:
        return cosine(self.vector(a), self.vector(b))

    def most_similar(self, query: str | np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        """Sorguya en yakın k parça ve kosinüs benzerlikleri, büyükten küçüğe.

        Sorgu bir parça ya da bir vektör olabilir. Sorgu parçasının kendisi ve özel parçalar sonuçta yer almaz.
        """
        if isinstance(query, str):
            q = self.vector(query)
            skip = {self.token_to_id[query]}
        else:
            q, skip = np.asarray(query, dtype=np.float64), set()
        skip |= {self.token_to_id[t] for t in SPECIAL_TOKENS if t in self.token_to_id}

        norm = np.linalg.norm(q)
        scores = self._unit @ (q / norm) if norm > 0 else np.zeros(len(self.tokens))
        # Eşit skorlarda küçük numara önce gelsin diye kararlı sıralama
        order = np.argsort(-scores, kind="stable")
        result = []
        for i in order:
            if i in skip:
                continue
            result.append((self.tokens[i], float(scores[i])))
            if len(result) == k:
                break
        return result

    def save(self, path) -> None:
        """NumPy .npz dosyasına yazar (pickle kullanılmaz)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, version=np.array(EMBEDDINGS_VERSION), tokens=np.array(self.tokens), vectors=self.vectors)

    @classmethod
    def load(cls, path) -> Embeddings:
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != EMBEDDINGS_VERSION:
                raise ValueError(f"{path}: desteklenmeyen embedding dosyası")
            return cls([str(t) for t in data["tokens"]], data["vectors"])
