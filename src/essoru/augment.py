"""Zor negatif üretimi (#76): train sorusunun soru ifadesi başka türle değiştirilir, çift "farklı" etiketlenir.

Neden: train'de benzer kelimeli "farklı" çift çok az; model "ortak kelime = aynı" kısayolunu öğreniyor.
"Kargom ne zaman gelecek?" -> "kargom nereye gelecek" gibi çiftler bu kısayolu kırar. Yalnızca train'e eklenir.
"""

from __future__ import annotations

import random

import numpy as np

from essoru.data import clean
from essoru.features import content_words, question_types, same_root

# Soru ifadeleri türlerine göre; değiştirilen ifade başka türden biriyle yer değiştirir
QUESTION_PHRASES = {
    "zaman": ("ne zaman",),
    "yer": ("nerede", "nereye", "nereden"),
    "yöntem": ("nasıl",),
    "miktar": ("ne kadar", "kaç"),
    "sebep": ("neden",),
    "kişi": ("kim",),
}


def _find(words: list[str]) -> tuple[int, int, str] | None:
    """İlk soru ifadesinin (başlangıç, uzunluk, tür) bilgisi. Çok kelimeli ifadeler önce denenir."""
    phrases = sorted(((p.split(), t) for t, ps in QUESTION_PHRASES.items() for p in ps), key=lambda x: -len(x[0]))
    for i in range(len(words)):
        for parts, kind in phrases:
            if words[i:i + len(parts)] == parts:
                return i, len(parts), kind
    return None


def swap_question_phrase(text: str, rng: np.random.Generator) -> str | None:
    """Temizlenmiş sorunun ilk soru ifadesini başka türden rastgele bir ifadeyle değiştirir; ifade yoksa None."""
    words = clean(text).split()
    found = _find(words)
    if found is None:
        return None
    start, length, kind = found
    others = [p for t, ps in QUESTION_PHRASES.items() if t != kind for p in ps]
    new = others[rng.integers(len(others))].split()
    return " ".join(words[:start] + new + words[start + length:])


def hard_negatives(pairs: list[dict], ratio: float, exclude=frozenset(), seed: int = 0) -> list[dict]:
    """En fazla round(ratio * len(pairs)) zor negatif: (train sorusu, soru ifadesi değişmiş hali, 0).

    Sorular turlar halinde dolaşılır; her turda her soru başka bir varyant dener, böylece bir sorudan
    birden çok tür üretilebilir. Yeni varyant çıkmayan tur olursa durulur.
    exclude: üretilmemesi gereken sorular (val/test soruları, temizlenmiş). Train'de zaten olan sorular da üretilmez.
    """
    count = int(round(ratio * len(pairs)))
    if count == 0:
        return []
    questions = sorted({clean(p[k]) for p in pairs for k in ("q1", "q2")})
    rng = np.random.default_rng(seed)
    out, seen = [], set(questions) | set(exclude)
    while len(out) < count:
        added = 0
        for i in rng.permutation(len(questions)):
            # Aynı soruda birkaç deneme: daha önce üretilen varyant tekrar çıkabilir
            for _ in range(5):
                new = swap_question_phrase(questions[i], rng)
                if new is None or new not in seen:
                    break
            if new is None or new in seen:
                continue
            seen.add(new)
            out.append({"q1": questions[i], "q2": new, "label": 0})
            added += 1
            if len(out) == count:
                return out
        if added == 0:
            break
    return out


def unrelated_pairs(pairs: list[dict], n: int = 300, seed: int = 0) -> list[dict]:
    """Sorulardan rastgele "ilgisiz" çiftler (#88): soru türü ortak, ortak içerik kelimesi yok.

    "Aynı" etiketli çiftlerle birbirine bağlanan sorular eşleştirilmez; hepsi "farklı" (0) etiketlenir.
    train_mlp'de val'de ölçü, pair_configs'te train'de eğitim negatifi olarak kullanılır.
    """
    parent: dict[str, str] = {}

    def root(q: str) -> str:
        while parent.setdefault(q, q) != q:
            q = parent[q]
        return q

    for p in pairs:
        root(p["q1"]), root(p["q2"])
        if p["label"] == 1:
            parent[root(p["q1"])] = root(p["q2"])
    questions = sorted(parent)
    words = {q: content_words(q) for q in questions}
    types = {q: question_types(q) for q in questions}
    rng, out, seen = random.Random(seed), [], set()
    for _ in range(200 * n):
        if len(out) >= n or len(questions) < 2:
            break
        a, b = rng.sample(questions, 2)
        key = frozenset((a, b))
        if key in seen or root(a) == root(b) or not types[a] & types[b]:
            continue
        if any(v == w or same_root(v, w) for v in words[a] for w in words[b]):
            continue
        seen.add(key)
        out.append({"q1": a, "q2": b, "label": 0})
    return out
