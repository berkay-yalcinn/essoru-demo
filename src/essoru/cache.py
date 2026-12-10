"""İçeriğe göre önbellek: bir dosyanın adı, onu üreten girdilerin özetinden oluşur.

Aynı girdilerle yeniden çalışınca üretim atlanır; girdi değişince eski dosya kullanılmaz.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable


def cache_key(**parts) -> str:
    """Girdilerin 16 karakterlik özeti. Sözlük anahtarlarının sırası önemsizdir."""
    text = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cached(cache_dir: Path, prefix: str, key: str, suffix: str, produce: Callable[[Path], None]) -> Path:
    """cache_dir/prefix_key+suffix dosyası yoksa produce(yol) ile üretir; yolu döndürür."""
    path = Path(cache_dir) / f"{prefix}_{key}{suffix}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        produce(path)
    return path
