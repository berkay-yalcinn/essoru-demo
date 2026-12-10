"""Veri yükleme, temizleme ve ayırma."""

from __future__ import annotations

import csv
import json
import random
import re
import unicodedata
from pathlib import Path

SPLIT_NAMES = ("train", "val", "test")

# lower() Türkçe I ve İ harflerini yanlış çevirir, bu yüzden önce elle çeviriyoruz.
_TURKCE_BUYUK = str.maketrans({"I": "ı", "İ": "i"})

# Şapkalı harfleri düz harfe çevir: "kâğıt" -> "kağıt"
_SAPKALI = str.maketrans({"â": "a", "î": "i", "û": "u"})

# Kesme işaretleri bitişik silinir: "Bilgi'nin" -> "bilginin"
_KESME = re.compile(r"['’‘`´]")

# Harf ve rakam dışındaki her şey boşluğa çevrilir.
_HARF_RAKAM_DISI = re.compile(r"[\W_]+")

_BOSLUK = re.compile(r"\s+")


def clean(text: str) -> str:
    """Metni küçük harfe çevirir, noktalamayı ve fazla boşlukları temizler."""
    # Ayrı yazılmış harfleri birleştir ("s" + çengel -> "ş")
    text = unicodedata.normalize("NFC", text)
    # Birleşemeyen işaretleri at ("i" + nokta gibi), yoksa kelime ikiye bölünür
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.translate(_TURKCE_BUYUK).lower()
    text = text.translate(_SAPKALI)
    text = _KESME.sub("", text)
    text = _HARF_RAKAM_DISI.sub(" ", text)
    return _BOSLUK.sub(" ", text).strip()


def question_groups(pairs: list[dict]) -> list[list[int]]:
    """Çiftlerle birbirine bağlı soruları gruplar, her grup için çift sıra numaralarını döndürür.

    a-b ve b-c çiftleri varsa a, b ve c aynı gruptadır. Sorular temizlenmiş
    halleriyle karşılaştırılır: "Şifre?" ile "şifre" aynı soru.
    Gruplar her seferinde aynı sırada döner.
    """
    # parent[x]: x sorusunun grubundaki bir üst soru. Kökü kendisini gösterir.
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # sonraki aramalar kısalsın
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Alfabetik olarak küçük olan kök olsun, böylece sonuç girdi sırasına bağlı olmaz
            if rb < ra:
                ra, rb = rb, ra
            parent[rb] = ra

    keys = [(clean(p["q1"]), clean(p["q2"])) for p in pairs]
    for k1, k2 in keys:
        union(k1, k2)

    groups: dict[str, list[int]] = {}
    for i, (k1, _) in enumerate(keys):
        groups.setdefault(find(k1), []).append(i)
    return [groups[root] for root in sorted(groups)]


def split(
    pairs: list[dict],
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Çiftleri train, val ve test olarak ayırır.

    Aynı soru iki farklı bölümde yer almaz. Çiftlerle birbirine bağlı sorular
    (a-b ve b-c gibi) bir grup oluşturur ve grup bütün olarak tek bir bölüme gider.
    Aynı seed her zaman aynı sonucu verir.
    """
    if len(ratios) != 3 or any(r < 0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"ratios üç negatif olmayan sayı olmalı ve toplamı 1 etmeli: {ratios}")

    # Grupları karıştır, sonra büyükten küçüğe sırala.
    # Aynı boydaki gruplar karışık sırada kalır.
    order = question_groups(pairs)
    random.Random(seed).shuffle(order)
    order.sort(key=len, reverse=True)

    total = len(pairs)
    targets = [r * total for r in ratios]
    counts = [0, 0, 0]
    assigned: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    active = [i for i, r in enumerate(ratios) if r > 0]
    for group in order:
        # Grubu, hedefine ulaşmaktan en uzak olan bölüme koy
        best = max(active, key=lambda i: (targets[i] - counts[i], ratios[i]))
        assigned[SPLIT_NAMES[best]].extend(group)
        counts[best] += len(group)

    # Çıktı sırası sabit olsun diye her bölümü sırala
    def sort_key(p: dict) -> tuple:
        return (p["q1"], p["q2"], p["label"])

    return {name: sorted((pairs[i] for i in idx), key=sort_key) for name, idx in assigned.items()}


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    """Her satıra bir JSON nesnesi yazar. Türkçe harfler olduğu gibi kalır."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    """JSONL dosyasını okur, boş satırları atlar."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_turkqp(path: str | Path) -> list[dict]:
    """Ana veriyi (TurkQP.csv: q1, q2, duplicate) okur. Metinlere dokunmaz."""
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != ["q1", "q2", "duplicate"]:
            raise ValueError(f"{path}: başlık 'q1,q2,duplicate' olmalı")
        for row in reader:
            if len(row) != 3 or not row[0].strip() or not row[1].strip() or row[2].strip() not in ("0", "1"):
                raise ValueError(f"{path}: satır {reader.line_num} bozuk: {row}")
            rows.append({"q1": row[0], "q2": row[1], "label": int(row[2])})
    return rows


def load_tqp(path: str | Path) -> list[dict]:
    """TQP dosyasını (input, target) okur. Bütün çiftler eş anlamlı olduğu için etiket 1."""
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != ["input", "target"]:
            raise ValueError(f"{path}: başlık 'input,target' olmalı")
        for row in reader:
            if len(row) != 2 or not row[0].strip() or not row[1].strip():
                raise ValueError(f"{path}: satır {reader.line_num} bozuk: {row}")
            rows.append({"q1": row[0], "q2": row[1], "label": 1})
    return rows


def dedupe(pairs: list[dict]) -> list[dict]:
    """Sorunlu çiftleri atar, kalanların sırasını korur.

    Atılanlar: bir soruyu kendisiyle eşleyen çiftler, tekrar eden çiftler (ilki kalır)
    ve aynı çiftin hem 0 hem 1 etiketiyle geçtiği durumlar (hepsi atılır).
    Karşılaştırma temizlenmiş metinle yapılır, (a, b) ile (b, a) aynı çifttir.
    """
    keys = [frozenset((clean(p["q1"]), clean(p["q2"]))) for p in pairs]

    labels: dict[frozenset, set] = {}
    for key, p in zip(keys, pairs):
        labels.setdefault(key, set()).add(p["label"])

    kept, seen = [], set()
    for key, p in zip(keys, pairs):
        if len(key) == 1 or len(labels[key]) > 1 or key in seen:
            continue
        seen.add(key)
        kept.append(p)
    return kept


def build_corpus(train_pairs: list[dict], extra_pairs: list[dict], exclude: list[dict]) -> list[str]:
    """Tokenizer ve embedding için cümle listesi hazırlar.

    Train ve ek (TQP) çiftlerindeki sorular temizlenip her biri bir kez alınır.
    exclude içindeki (val/test) sorular korpusa girmez, böylece veri sızmaz.
    Sıra sabittir: önce train soruları, sonra ek sorular, ilk görüldükleri sırayla.
    """
    banned = {clean(p[k]) for p in exclude for k in ("q1", "q2")}
    corpus, seen = [], set()
    for p in train_pairs + extra_pairs:
        for k in ("q1", "q2"):
            text = clean(p[k])
            if text and text not in banned and text not in seen:
                seen.add(text)
                corpus.append(text)
    return corpus


# Nokta, soru ya da ünlem işaretinden sonra büyük harf, rakam ya da tırnakla başlayan yer cümle sınırıdır.
_CUMLE_SONU = re.compile(r"(?<=[.!?…])\s+(?=[A-ZÇĞİÖŞÜ0-9\"“'‘(])")


def split_sentences(text: str) -> list[str]:
    """Metni cümlelere böler. "3. kat" gibi küçük harfle devam eden yerlerde bölmez."""
    return [s.strip() for s in _CUMLE_SONU.split(text) if s.strip()]


def read_leipzig(path: str | Path) -> list[str]:
    """Leipzig derlemi arşivinden (*.tar.gz) cümleleri okur. Dosyada her satır 'no<TAB>cümle' biçimindedir."""
    import tarfile

    with tarfile.open(path) as tar:
        member = next(m for m in tar.getmembers() if m.isfile() and m.name.endswith("-sentences.txt"))
        text = tar.extractfile(member).read().decode("utf-8")
    return [line.split("\t", 1)[1] for line in text.splitlines() if "\t" in line]


def clean_extra(texts: list[str], min_words: int = 3, max_words: int = 50) -> list[str]:
    """Ek ham metni cümlelere böler, temizler; kısa, uzun, çoğu sayı olan ve tekrar eden cümleleri atar."""
    kept, seen = [], set()
    for text in texts:
        for sentence in split_sentences(text):
            words = clean(sentence).split()
            if not min_words <= len(words) <= max_words:
                continue
            # Kelimelerin yarısından çoğu sayıysa (tablo, tarih listesi) dil öğretmez
            if sum(w.isdigit() for w in words) * 2 > len(words):
                continue
            line = " ".join(words)
            if line not in seen:
                seen.add(line)
                kept.append(line)
    return kept


def remove_leaks(sentences: list[str], questions, min_words: int = 4) -> tuple[list[str], int]:
    """Val/test sorusunu içeren cümleleri atar; (kalanlar, atılan sayısı) döndürür.

    Cümle soruyla birebir aynıysa her zaman atılır. En az min_words kelimelik bir soru
    cümlenin içinde ardışık kelimeler olarak geçiyorsa da atılır.
    """
    exact = set(questions)
    # Uzun soruları ilk kelimelerine göre dizinle; her cümlede yalnızca o kelimeyle başlayan yerlere bakılır
    by_first: dict[str, list[tuple[str, ...]]] = {}
    for q in exact:
        words = tuple(q.split())
        if len(words) >= min_words:
            by_first.setdefault(words[0], []).append(words)
    kept, removed = [], 0
    for sentence in sentences:
        words = sentence.split()
        leak = sentence in exact or any(
            tuple(words[i:i + len(q)]) == q for i, w in enumerate(words) for q in by_first.get(w, ()))
        if leak:
            removed += 1
        else:
            kept.append(sentence)
    return kept, removed


def weighted_corpus(domain: list[str], extra: list[str], domain_weight: int) -> list[str]:
    """Alan cümlelerini (soru korpusu) domain_weight kez, ek metni bir kez içeren korpus."""
    if domain_weight < 1:
        raise ValueError("domain_weight en az 1 olmalı")
    return list(domain) * domain_weight + list(extra)
