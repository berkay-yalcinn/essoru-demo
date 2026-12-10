"""Değerlendirme, MLP, embedding analizi ve demonun kullandığı tokenizer ve embedding dosyaları.

Seçilen model değişince yalnızca burası güncellenir (#68). Dosyalar artifacts/ altındadır.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Raporlardaki satır adlarında görünen kısa ad
# #68: yalnız soru korpusu, hızlı eğitim ayarları (scripts/big_embedding.py --selected ile üretilir)
MODEL_NAME = "bpe_4000 (#68)"
MODEL_TOKENIZER = ROOT / "artifacts" / "bpe_4000.json"
MODEL_EMBEDDING = ROOT / "artifacts" / "emb_bpe_4000_soru_es0.npz"


def load_model():
    """Seçilen tokenizer ve embedding'i yükler: (tok, emb)."""
    from essoru.embedding import Embeddings
    from essoru.tokenizer import BPETokenizer

    return BPETokenizer.load(MODEL_TOKENIZER), Embeddings.load(MODEL_EMBEDDING)
