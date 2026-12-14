"""SSS'de arama: TurkQP sorularında en benzer sorular ve her biri için modelin kararı."""

from pathlib import Path

import pytest

from essoru.data import clean
from essoru.demo import FAQ_FILE, FaqSearch, load_engine, load_faq, render_faq_html

MODEL = Path(__file__).resolve().parents[1] / "model" / "demo_engine.pkl.gz"


@pytest.fixture(scope="module")
def arama():
    return FaqSearch(load_engine(MODEL), load_faq())


def test_sss_dosyasi_tekrarsiz():
    sorular = load_faq()
    assert FAQ_FILE.exists() and len(sorular) > 1000
    anahtarlar = [clean(q) for q in sorular]
    assert len(set(anahtarlar)) == len(anahtarlar) and all(anahtarlar)


def test_arama_siralı_ve_kendisini_ilk_bulur(arama):
    soru = arama.questions[10]
    sonuc = arama.search(soru, k=5)
    assert len(sonuc) == 5 and sonuc[0]["question"] == soru
    puanlar = [r["score"] for r in sonuc]
    assert puanlar == sorted(puanlar, reverse=True)
    for r in sonuc:
        assert r["question"] in arama.questions
        assert 0 <= r["probability"] <= 1 and isinstance(r["same"], bool)


def test_bos_sorgu(arama):
    assert arama.search("   ?! ") == []


def test_sonuc_sayfasi(arama):
    sayfa = render_faq_html("Burs <b>ne</b> zaman?", arama.search("Burs ne zaman yatırılır?", k=5))
    assert "&lt;b&gt;" in sayfa and "<b>ne</b>" not in sayfa
    assert sayfa.count('class="sss-satir"') == 5
    assert "Aynı soru" not in sayfa and "Farklı soru" not in sayfa
    assert "SSS'de" in render_faq_html("x", [])
