"""BPE (Byte Pair Encoding) tokenizer. Sennrich vd., 2016.

Fikir: Her kelime önce harflerine bölünür. Korpusta yan yana en sık geçen iki parça
tek parçada birleştirilir. Bu, sözlük istenen boyuta ulaşana kadar tekrarlanır.
Sık kelimeler tek parça olur, seyrek kelimeler kök ve eklerine benzer parçalara ayrılır.
"""

from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

PAD = "[PAD]"
UNK = "[UNK]"
END = "</w>"  # kelime sonu işareti: "ev</w>" kelimenin sonunda, "ev" kelimenin içinde

SPECIAL_TOKENS = (PAD, UNK)

FORMAT_VERSION = 1

Word = tuple[str, ...]


class BPETokenizer:
    def __init__(self) -> None:
        # Öğrenilen birleştirmeler, öğrenilme sırasıyla
        self.merges: list[tuple[str, str]] = []
        # Parça -> numara
        self.vocab: dict[str, int] = {}
        self._reset_cache()

    def train(self, corpus: list[str], vocab_size: int, min_frequency: int = 2) -> BPETokenizer:
        """Korpustan birleştirmeleri öğrenir.

        corpus: temizlenmiş cümleler, kelimeler boşlukla ayrılmış.
        vocab_size: özel parçalar dahil hedef sözlük boyutu.
        min_frequency: bundan az geçen çiftler birleştirilmez; sözlük hedefin altında kalabilir.
        """
        # Her farklı kelime bir kez tutulur, kaç kez geçtiği yanında saklanır
        word_counts = Counter(w for line in corpus for w in line.split())
        words: dict[Word, int] = {tuple(w) + (END,): n for w, n in word_counts.items()}

        # Başlangıç sözlüğü: özel parçalar, sonra harfler ve kelime sonu (alfabetik)
        symbols = sorted({s for word in words for s in word})
        if vocab_size < len(SPECIAL_TOKENS) + len(symbols):
            raise ValueError(
                f"vocab_size en az {len(SPECIAL_TOKENS) + len(symbols)} olmalı (özel parçalar + harfler)"
            )
        self.vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS + tuple(symbols))}
        self.merges = []

        # Çift sayıları baştan bir kez hesaplanır, sonra yalnızca değişen kelimeler için güncellenir.
        # pair_words: her çiftin geçtiği kelimelerin sıra numaraları.
        word_list = list(words)
        freqs = [words[w] for w in word_list]
        pair_counts: Counter = Counter()
        pair_words: dict[tuple[str, str], set[int]] = defaultdict(set)
        for i, word in enumerate(word_list):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freqs[i]
                pair_words[pair].add(i)

        # En sık çifti hızlı bulmak için yığın. Eşitlikte alfabetik olarak küçük çift önce çıkar.
        # Sayısı değişen çift yığına yeniden eklenir; eski kayıtlar çıkınca atlanır.
        heap = [(-n, pair) for pair, n in pair_counts.items()]
        heapq.heapify(heap)

        while len(self.vocab) < vocab_size:
            best = None
            while heap:
                neg, pair = heapq.heappop(heap)
                if pair_counts.get(pair) == -neg:
                    best = pair
                    break
            if best is None or pair_counts[best] < min_frequency:
                break

            changed = set()
            for i in pair_words.pop(best):
                old = word_list[i]
                new = merge_in_word(old, best)
                if new == old:
                    continue
                # Kelimenin eski çiftlerini düş, yenilerini ekle
                for pair in zip(old, old[1:]):
                    pair_counts[pair] -= freqs[i]
                    changed.add(pair)
                for pair in zip(new, new[1:]):
                    pair_counts[pair] += freqs[i]
                    pair_words[pair].add(i)
                    changed.add(pair)
                word_list[i] = new
            for pair in changed:
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
                else:
                    heapq.heappush(heap, (-pair_counts[pair], pair))

            self.merges.append(best)
            self.vocab[best[0] + best[1]] = len(self.vocab)
        self._reset_cache()
        return self

    def save(self, path: str | Path) -> None:
        """Tokenizer'ı JSON dosyasına yazar.

        tokens: numara sırasıyla bütün parçalar. merges: birleştirmeler, öğrenilme sırasıyla.
        """
        data = {
            "version": FORMAT_VERSION,
            "end": END,
            "tokens": self.id_to_token,
            "merges": [list(pair) for pair in self.merges],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        """save ile yazılmış dosyayı okur. Dosya tutarsızsa ValueError verir."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != FORMAT_VERSION or data.get("end") != END:
            raise ValueError(f"{path}: desteklenmeyen tokenizer dosyası")

        tokens = data["tokens"]
        merges = [tuple(pair) for pair in data["merges"]]
        if tuple(tokens[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError(f"{path}: özel parçalar başta ve sırasıyla olmalı: {SPECIAL_TOKENS}")
        if len(set(tokens)) != len(tokens):
            raise ValueError(f"{path}: aynı parça iki kez geçiyor")
        # Sözlüğün son parçaları birleştirmelerden, aynı sırayla oluşmuş olmalı
        if merges and tokens[-len(merges):] != [a + b for a, b in merges]:
            raise ValueError(f"{path}: birleştirmeler sözlükle uyuşmuyor")

        tok = cls()
        tok.merges = merges
        tok.vocab = {t: i for i, t in enumerate(tokens)}
        tok._reset_cache()
        return tok

    def _reset_cache(self) -> None:
        # Birleştirmenin önceliği: ne kadar erken öğrenildiyse o kadar önce uygulanır
        self._ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.id_to_token = [tok for tok, _ in sorted(self.vocab.items(), key=lambda item: item[1])]
        self._word_cache: dict[str, list[str]] = {}

    def tokenize_word(self, word: str) -> list[str]:
        """Tek bir kelimeyi parçalara böler."""
        if word in self._word_cache:
            return self._word_cache[word]
        parts = list(word) + [END]
        while len(parts) > 1:
            # Yan yana çiftler içinde en erken öğrenilmiş olanı bul
            pairs = [(self._ranks.get((a, b)), i) for i, (a, b) in enumerate(zip(parts, parts[1:]))]
            pairs = [(rank, i) for rank, i in pairs if rank is not None]
            if not pairs:
                break
            best = self.merges[min(pairs)[0]]
            parts = list(merge_in_word(tuple(parts), best))
        self._word_cache[word] = parts
        return parts

    def merge_steps(self, word: str) -> list[list[str]]:
        """Kelimenin harflerinden son parçalarına kadar her birleştirmeden sonraki hâli (demo için, #94).

        Örnek: "ev" -> [["e", "v", "</w>"], ["ev", "</w>"], ["ev</w>"]] (bu birleştirmeler öğrenildiyse)
        """
        parts = list(word) + [END]
        steps = [parts]
        while len(parts) > 1:
            pairs = [(self._ranks.get((a, b)), i) for i, (a, b) in enumerate(zip(parts, parts[1:]))]
            pairs = [(rank, i) for rank, i in pairs if rank is not None]
            if not pairs:
                break
            parts = list(merge_in_word(tuple(parts), self.merges[min(pairs)[0]]))
            steps.append(parts)
        return steps

    def tokenize(self, text: str) -> list[str]:
        """Metni parçalara böler. Metnin önceden temizlenmiş olması beklenir (data.clean)."""
        return [part for word in text.split() for part in self.tokenize_word(word)]

    def encode(self, text: str) -> list[int]:
        """Metni parça numaralarına çevirir. Sözlükte olmayan parça [UNK] olur."""
        unk = self.vocab[UNK]
        return [self.vocab.get(part, unk) for part in self.tokenize(text)]

    def decode(self, ids: list[int]) -> str:
        """Numaraları metne geri çevirir. [PAD] atlanır, kelime sonları boşluk olur."""
        pad = self.vocab[PAD]
        text = "".join(self.id_to_token[i] for i in ids if i != pad)
        return text.replace(END, " ").strip()


def count_pairs(words: dict[Word, int]) -> Counter:
    """Her kelimedeki yan yana parça çiftlerini, kelimenin geçme sayısıyla ağırlıklı sayar.

    train() bunu yalnızca başta bir kez yapar; testler bu fonksiyonla basit bir başvuru sürümü kurar.
    """
    pairs: Counter = Counter()
    for word, n in words.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += n
    return pairs


def merge_pair(words: dict[Word, int], pair: tuple[str, str]) -> dict[Word, int]:
    """Bütün kelimelerde pair çiftinin geçtiği yerleri tek parçaya birleştirir."""
    return {merge_in_word(word, pair): n for word, n in words.items()}


def merge_in_word(word: Word, pair: tuple[str, str]) -> Word:
    """Bir kelimede pair çiftinin geçtiği her yeri soldan sağa tek parçaya birleştirir."""
    a, b = pair
    out = []
    i = 0
    while i < len(word):
        if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class WordTokenizer:
    """Kelime düzeyi tokenizer: her kelime tek parça (kelime + </w>). BPE ile kıyas için.

    Eğitimde görülmeyen kelime [UNK] olur. Parçalar BPE'deki kelime sonu parçalarıyla aynı biçimde
    olduğu için embedding kodu ikisinde de aynen çalışır.
    """

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.id_to_token: list[str] = []

    def train(self, corpus: list[str], min_count: int = 1) -> WordTokenizer:
        """Korpusta en az min_count kez geçen kelimeleri sözlüğe alır (alfabetik)."""
        counts = Counter(w for line in corpus for w in line.split())
        words = sorted(w + END for w, n in counts.items() if n >= min_count)
        self.id_to_token = list(SPECIAL_TOKENS) + words
        self.vocab = {t: i for i, t in enumerate(self.id_to_token)}
        return self

    def tokenize(self, text: str) -> list[str]:
        return [w + END for w in text.split()]

    def encode(self, text: str) -> list[int]:
        unk = self.vocab[UNK]
        return [self.vocab.get(t, unk) for t in self.tokenize(text)]

    def decode(self, ids: list[int]) -> str:
        pad = self.vocab[PAD]
        return "".join(self.id_to_token[i] for i in ids if i != pad).replace(END, " ").strip()

    def save(self, path: str | Path) -> None:
        data = {"version": FORMAT_VERSION, "kind": "word", "end": END, "tokens": self.id_to_token}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> WordTokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("kind") != "word" or data.get("version") != FORMAT_VERSION:
            raise ValueError(f"{path}: kelime tokenizer dosyası değil")
        tok = cls()
        tok.id_to_token = data["tokens"]
        tok.vocab = {t: i for i, t in enumerate(tok.id_to_token)}
        return tok


def load_tokenizer(path: str | Path):
    """Dosyanın türüne göre BPE ya da kelime tokenizer'ı yükler."""
    kind = json.loads(Path(path).read_text(encoding="utf-8")).get("kind", "bpe")
    return WordTokenizer.load(path) if kind == "word" else BPETokenizer.load(path)
