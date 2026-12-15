"""Soru eşleştirme demosu. Cevap gösterilmez, yalnızca sorular eşleştirilir.

Kullanım:  python -m essoru.demo [--model artifacts/demo_engine.pkl.gz] [--share]
           (gradio gerekir: pip install -e ".[demo]")

DemoEngine ve render_html arayüzden bağımsızdır ve test edilir; Gradio yalnızca create_app ve launch içinde yüklenir.
Eğitilmiş motor save() ile tek dosyaya yazılır, --model ile eğitim yapmadan açılır (#96, Colab).
Ekran iki soruyu adım adım gösterir (#94): BPE birleştirme adımları, kelime ve soru vektörleri, ortak parça ve
kelime anlamı benzerliği, son olarak seçilen modelin (essoru.pair_configs) anlam benzerliği yüzdesi ve gerekçeleri. Eşik val'de
doğruluğa göre seçilir (#75), olasılık val'de Platt ölçeklemeyle kalibre edilir (#84).
SSS'de arama (#74 ile kaldırılmıştı, geri eklendi): TurkQP'deki 1342 soru BPE parçalı TF-IDF ile sıralanır (val'de en iyi
sonucu veren yöntem: recall@1 0,651, recall@5 0,915); ilk sonuçların her biri için seçilen modelin kararı da gösterilir.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import pickle
import re
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np

from essoru.data import clean, read_jsonl, split
from essoru.embedding import Embeddings
from essoru.features import (DiffFeatures, PieceAnalyzer, QuestionEncoder, TfIdf, content_words, difference_details,
                             question_types, same_root, sparse_cosine)
from essoru.metrics import accuracy_threshold, platt_apply, platt_fit
from essoru.pair_configs import SELECTED_CONFIG, build_model, training_pairs
from essoru.tokenizer import END, BPETokenizer
from essoru.model_files import MODEL_EMBEDDING, MODEL_TOKENIZER

ROOT = Path(__file__).resolve().parents[2]
ENGINE_FILE = ROOT / "artifacts" / "demo_engine.pkl.gz"
ENGINE_FORMAT = "essoru-demo-1"
LOGO_FILE = Path(__file__).resolve().parent / "assets" / "logo.webp"
# SSS listesi: TurkQP'deki bütün farklı sorular (temizlenmiş hali aynı olanlardan biri); cevaplar veride yok
FAQ_FILE = Path(__file__).resolve().parent / "assets" / "sss.txt"

# Logodaki iki renk (#98)
NAVY, BLUE = "#0a3296", "#009edf"

# SSS konuları: (ad, temizlenmiş soruda aranan kalıp, örnek soru). Sıra önemli: soru ilk eşleşen konuya girer.
# Kalıplar SSS'deki sorulara bakılarak elle yazıldı; konular kullanıcıya hangi konularda sorabileceğini göstermek içindir.
TOPICS = [
    ("Askerlik", r"\basker|\btecil|bakaya", "Askerlik tecil işlemleri nasıl yapılır?"),
    ("Erasmus ve uluslararası öğrenciler", r"erasmus|uluslar ?arası|yurt ?dışı|değişim programı|exchange|ikamet",
     "Erasmus ile ilgili nereden bilgi alabilirim?"),
    ("Burs ve ödüller", r"\bburs|ödül", "Başarı bursu hazırlıkta geçerli mi?"),
    ("Ücret ve ödemeler", r"ücret|ödeme|\bharç|taksit|indirim|fiyat|kredi kart|\bpara\b",
     "Eğitim ücretini nasıl ödeyebilirim?"),
    ("Hazırlık ve İngilizce", r"hazırlık|ingilizce|yabancı dil|muafiyet|\bdil\b|\bbilet|\bkur\b|kurda|repeat",
     "Bilet sınavı geçme notu kaç?"),
    ("Yatay geçiş, çift anadal, yandal", r"yatay|anadal|ana dal|yandal|yan dal|bölüm değiştir",
     "Dış yatay geçiş şartları nelerdir?"),
    ("Staj, kariyer ve çalışma", r"\bstaj|kariyer|talent|çalışan öğrenci|iş olanak|çalışmak|görevli öğrenci"
     r"|çalışma imkan|mentor|\biş ilan|\bişe\b|\biş bul|\bcv\b|özgeçmiş", "CV hazırlamak için nereden yardım alabilirim?"),
    ("Mezuniyet ve diploma", r"mezun|diploma", "Diplomamı kaybettim yeni diploma alabilir miyim?"),
    ("Sınavlar ve notlar", r"sınav|\bnot\b|notla|notu|ortalama|bütünleme|\bvize\b|final|başarısız|transkript"
     r"|mazeret|başarı sıra", "Başarı sıramı nasıl öğrenebilirim?"),
    ("Ders kaydı ve dersler", r"\bders|kayıt yenile|akademik takvim|dönem|add drop|ön koşul|akademik yıl|kredi",
     "Başka bir üniversiteden ders almam mümkün mü?"),
    ("Kayıt, belgeler ve öğrenci kartı", r"kayıt|kayd|dondur|belge|evrak|öğrenci kart|kimli|şifre|paso|mail|adres"
     r"|dilekçe|dekanlık", "Kayıt dondurma şartları nelerdir?"),
    ("Kampüs, birimler ve iletişim", r"kütüphane|\byurt|kampüs|kuştepe|santral|dolapdere|servis|ulaş|yemek|otopark"
     r"|kafeterya|\\bnerede\\b|giderim|gidebilirim|binada|iletişim|fotokopi|kuaför|ofis|birim|fakülte|çalışma saat|kitap"
     r"|yayın|cafe|kafe|banka|müze", "Bilgi Enerji müzesi nerede?"),
    ("Kulüpler, spor, etkinlikler ve konsey", r"\bspor|kulü[pb]|etkinlik|konser|atölye|salon|festival|tiyatro|sanat"
     r"|konsey|temsilci|seçim", "Kulüp kurma şartları nelerdir?"),
    ("Araştırma ve projeler", r"araştırma|proje|ar ge|\berc\b|akademik çalışan|akademik personel",
     "Öğrenci projelerini nereden öğrenebilirim?"),
    ("Danışmanlık, sağlık ve destek", r"danışman|psikolo|engelli|sağlık|revir|destek|ilk yardım|koçluk",
     "Psikolojik danışmandan nasıl randevu alınır?"),
    ("Lisansüstü, sertifika ve aday öğrenci", r"yüksek lisans|doktora|enstitü|sertifika|aday|özel yetenek|tercih"
     r"|lisansüstü|dikey geçiş|ikinci öğ|yabancı öğrenci|bölümleri|bölümler|ek yerleştirme|kontenjan|misafir öğrenci",
     "Dikey geçiş nasıl yapılabilir?"),
]
_TOPIC_PATTERNS = [(name, re.compile(pattern)) for name, pattern, _ in TOPICS]

# SSS sekmesindeki hazır sorgular: her konudan bir soru
FAQ_EXAMPLES = [example for _, _, example in TOPICS]

# Hazır örnekler (#98): veri setindeki üniversite sorularına benzer, farklı tarzlarda; seçilen model hepsinde
# doğru tarafta ve eşikten belirgin uzakta puan veriyor (ilk beşi aynı, son beşi farklı anlamda)
EXAMPLES = [
    ["Burs için nereye başvurmalıyım?", "Burs başvurusu nereye yapılır?"],
    ["Ders kaydımı yapamadım ne yapmalıyım?", "Belirlenen tarihlerde ders kaydı yapamadım, ne yapmam gerekiyor?"],
    ["Staj sigortası hakkında bilgi alabilir miyim?", "Staj sigortası ile ilgili bilgi almak istiyorum"],
    ["Kütüphane hafta sonu açık mı?", "Kütüphane cumartesi ve pazar günleri açık mı?"],
    ["Erasmus başvuruları ne zaman başlıyor?", "Erasmus için başvuru tarihleri ne zaman?"],
    ["Burs başvurusu nereye yapılır?", "Burs başvurusu ne zaman yapılır?"],
    ["Aldığım burs kaç yıl geçerli?", "Hangi durumlarda bursum kesilir?"],
    ["Staj zorunlu mu?", "Staj kaç gün sürüyor?"],
    ["Mezuniyet töreni ne zaman yapılacak?", "Mezun olmak için kaç kredi gerekiyor?"],
    ["Yurt ücretleri ne kadar?", "Kütüphane saat kaçta kapanıyor?"],
    # Veri setinde olmayan, diğer SSS konularından çiftler (ilk beşi aynı, son beşi farklı anlamda)
    ["Psikolojik danışmanlıktan nasıl randevu alabilirim?", "Psikolojik danışma birimiyle görüşmek için randevu nasıl alınır?"],
    ["Bütünleme sınavları ne zaman yapılacak?", "Bütünleme sınav tarihleri ne zaman açıklanır?"],
    ["Kayıt dondurmak için nereye başvurmalıyım?", "Kaydımı dondurmak için hangi birime başvuruyorum?"],
    ["Okul taksitlerini kredi kartıyla ödeyebilir miyim?", "Eğitim ücretini kredi kartıyla ödemek mümkün mü?"],
    ["Yeni bir öğrenci kulübü nasıl kurulur?", "Öğrenci kulübü kurmak için ne yapmalıyım?"],
    ["Askerlik tecili için hangi belgeler gerekli?", "Spor salonu saat kaçta açılıyor?"],
    ["Psikolojik danışmanlık ücretli mi?", "Revir hangi binada?"],
    ["Kampüste otopark var mı?", "Öğrenci belgesini e-devletten alabilir miyim?"],
    ["Eğitim ücreti kaç taksitle ödenebilir?", "Eğitim ücretinin iadesi nasıl yapılır?"],
    ["Çift anadal yapan öğrenciler burs alabilir mi?", "Çift anadal başvuruları ne zaman başlıyor?"],
]


def logo_data_uri() -> str:
    """Logoyu sayfaya gömmek için base64 veri adresi; Colab'da da ayrı dosya sunmak gerekmez."""
    return "data:image/webp;base64," + base64.b64encode(LOGO_FILE.read_bytes()).decode("ascii")


# Yorumda konu olarak gösterilmeyecek fiil çekimleri: başvurmalıyım, yapılır, yapamadım, başlayacak...
_VERBAL = re.compile(r"(yor\w{0,4}|[ae]c[ae]k\w{0,3}|m[ae]l[ıi]\w{0,4}|[ae]bil\w{0,6}|[ıiuü]l[ıiuü]r|[ıiuü]n[ıiuü]r"
                     r"|[ae]m[ae]d[ıi]\w{0,3}|d[ıiuü]m|t[ıiuü]m|m[ae]k|m[ıiuü]ş\w{0,3})$")


def shared_topics(q1: str, q2: str) -> list[str]:
    """İki soruda ortak geçen konu kelimeleri (aynı kökten olanlar dahil, fiiller hariç), 1. sorudaki biçimiyle."""
    other = content_words(q2)
    return [w for w in content_words(q1) if any(w == v or same_root(w, v) for v in other) and not _VERBAL.search(w)]


def _content_only(words: list[str], question: str) -> list[str]:
    """Farklı kelimelerden soru kelimeleri ve dolgu kelimeleri atılmış olanlar; hepsi atılırsa olduğu gibi."""
    keep = set(content_words(question))
    return [w for w in words if w in keep] or words


def to_score(x: float) -> int:
    """Benzerliği 0-100 arası tam sayıya çevirir: 1 -> 100, 0 ve altı -> 0."""
    return int(round(min(max(x, 0.0), 1.0) * 100))


class DemoEngine:
    """Demonun bütün hesapları: iki soruyu karşılaştırma ve adım adım açıklama."""

    def __init__(self, tok, emb: Embeddings, train: list[dict], val: list[dict], corpus: list[str],
                 seed: int = 0, config: str = SELECTED_CONFIG, extra_paraphrases=()) -> None:
        self.tok, self.config = tok, config
        self.analyzer = PieceAnalyzer(tok)
        self.tfidf = TfIdf.fit_pairs(train, self.analyzer)
        self.encoder = QuestionEncoder(emb, tok, weighting="mean", center=True, remove_pc=True).fit(corpus)
        self.word_encoder = QuestionEncoder(emb, tok, weighting="mean", center=True)
        self.diff = DiffFeatures(self.word_encoder.encode)

        # Seçilen ayar (essoru.pair_configs); erken durma train'den ayrılan çiftlerle, eşik val'de
        parts = split(train, ratios=(0.85, 0.15, 0.0), seed=seed)
        paraphrases = [(clean(p["q1"]), clean(p["q2"])) for p in parts["train"] if p["label"] == 1]
        heldout = {clean(p[k]) for p in val for k in ("q1", "q2")}
        self.model = build_model(config, train, corpus, tok, emb, paraphrases=paraphrases + list(extra_paraphrases),
                                 exclude=heldout)
        self.model.fit(training_pairs(config, parts["train"], heldout), parts["val"], epochs=300, lr=self.model.lr,
                       batch_size=64, patience=20)
        labels = np.array([p["label"] for p in val])
        raw = self.model.predict_proba(val)
        self.raw_threshold, _ = accuracy_threshold(labels, raw)
        # Gösterilen olasılık val'de Platt ile kalibre edilir (#84); eşik de aynı dönüşümle çevrilir
        self.platt = platt_fit(raw, labels)
        self.threshold = float(platt_apply(self.raw_threshold, *self.platt))

    def save(self, path: str | Path) -> None:
        """Eğitilmiş motorun tamamını tek dosyaya yazar; Colab'da eğitim yapmadan açılır (#96)."""
        with gzip.open(path, "wb") as f:
            pickle.dump({"format": ENGINE_FORMAT, "config": self.config, "engine": self}, f,
                        protocol=pickle.HIGHEST_PROTOCOL)

    def pieces(self, text: str) -> list[str]:
        return self.tok.tokenize(clean(text))

    def compare(self, q1: str, q2: str) -> dict:
        pair = [{"q1": q1, "q2": q2}]
        raw = float(self.model.predict_proba(pair)[0])
        return {
            "probability": float(platt_apply(raw, *self.platt)),
            "raw": raw,
            "threshold": self.threshold,
            "same": raw >= self.raw_threshold,
            # Model kısaltılmış soruyu tam sorudan ayıramıyor (#90); tek kelimelik girişte uyarı gösterilir
            "short": min(len(clean(q1).split()), len(clean(q2).split())) < 2,
            "tfidf": float(self.tfidf.pair_scores(pair, self.analyzer)[0]),
            "embedding": float(self.encoder.pair_scores(pair)[0]),
            "pieces1": self.pieces(q1),
            "pieces2": self.pieces(q2),
        }

    def _steps(self, word: str) -> list[list[str]]:
        """Harflerden son parçalara birleştirme adımları; kelime sonu işareti gösterilmez, aynı görünen adım atlanır."""
        out = []
        for step in self.tok.merge_steps(word):
            shown = [p.removesuffix(END) for p in step if p != END]
            if not out or shown != out[-1]:
                out.append(shown)
        return out

    def _words(self, text: str) -> list[dict]:
        """Her kelime için parçalar, birleştirme adımları ve kelime vektörünün ilk dört sayısı."""
        return [{"word": w, "pieces": [p.removesuffix(END) for p in self.tok.tokenize_word(w)],
                 "steps": self._steps(w), "vector": self.word_encoder.encode(w)[:4].tolist()}
                for w in clean(text).split()]

    def explain(self, q1: str, q2: str) -> dict:
        """Ekranda gösterilen her şey: parçalar, vektörler, 0-100 puanlar ve kararın gerekçeleri (#94)."""
        r = self.compare(q1, q2)
        details = difference_details(q1, q2)
        _, align, *_ = self.diff.row(q1, q2)
        return {
            **details,
            "q1": q1, "q2": q2,
            "words1": self._words(q1), "words2": self._words(q2),
            "vector1": self.encoder.encode(q1).tolist(), "vector2": self.encoder.encode(q2).tolist(),
            "piece_score": to_score(r["tfidf"]),
            "vector_score": to_score(r["embedding"]),
            "align_score": to_score(align),
            "meaning_score": to_score(r["probability"]),
            "threshold_score": to_score(r["threshold"]),
            "same": bool(r["same"]),
            "short": r["short"],
            "types1": sorted(question_types(q1)), "types2": sorted(question_types(q2)),
            "shared": shared_topics(q1, q2),
        }


TYPE_NAMES = {"zaman": "ne zaman", "yer": "nerede / nereye", "yöntem": "nasıl", "miktar": "ne kadar / kaç",
              "sebep": "neden", "kişi": "kim", "tanım": "ne / nedir", "evet-hayır": "evet-hayır (… mı?)"}

CSS = """
footer, .show-api, .built-with {display: none !important;}
.gradio-container {max-width: 980px !important; margin: 0 auto !important;}
#baslik {text-align: center; padding: 24px 0 8px;}
#baslik img {width: 96px; height: 96px; display: block; margin: 0 auto 10px;}
#baslik h1 {font-size: 2.5rem; font-weight: 800; letter-spacing: -.5px; margin: 0;
  background: linear-gradient(90deg, #0a3296, #009edf);
  -webkit-background-clip: text; background-clip: text; color: transparent;}
#baslik p {margin: 6px auto 0; opacity: .75; font-size: 1.05rem; max-width: 640px;}
.es {font-size: 15px; line-height: 1.55;}
.es .kart {border: 1px solid var(--border-color-primary); border-radius: 16px; padding: 18px 20px; margin: 14px 0;
  background: var(--block-background-fill); box-shadow: 0 1px 3px rgba(0,0,0,.06);}
.es .adim {display: flex; align-items: center; gap: 10px; margin-bottom: 4px;}
.es .no {width: 28px; height: 28px; border-radius: 50%; background: linear-gradient(135deg, #0a3296, #009edf);
  color: #fff; font-weight: 700; display: flex; align-items: center; justify-content: center; flex: none;}
.es h3 {margin: 0; font-size: 1.1rem;}
.es .aciklama {opacity: .72; margin: 2px 0 12px;}
.es .soru {font-weight: 600; margin: 14px 0 8px; opacity: .85;}
.es .merdivenler {display: flex; flex-wrap: wrap; gap: 10px;}
.es .merdiven {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 8px 10px;
  background: rgba(127,127,127,.04);}
.es .basamak {display: flex; flex-wrap: nowrap; gap: 3px; margin: 3px 0;}
.es .basamak.son .parca {background: #0a3296; color: #fff;}
.es .parca {display: inline-block; padding: 1px 6px; border-radius: 5px; font-family: var(--font-mono); font-size: 13.5px;
  background: rgba(0,158,223,.15);}
.es .ok {font-size: 11px; opacity: .45; text-align: center; line-height: 1;}
.es table.vektor {border-collapse: collapse; width: 100%; font-size: 14px;}
.es table.vektor th, .es table.vektor td {padding: 6px 8px; border-bottom: 1px solid var(--border-color-primary);
  text-align: right; white-space: nowrap;}
.es table.vektor th:first-child, .es table.vektor td:first-child,
.es table.vektor th:nth-child(2), .es table.vektor td:nth-child(2) {text-align: left;}
.es table.vektor td.sayi {font-family: var(--font-mono);}
.es table.vektor tr.toplam td {font-weight: 700; border-bottom: 0; background: rgba(0,158,223,.10);}
.es .olcumler {display: grid; grid-template-columns: 1fr 1fr; gap: 14px;}
.es .olcum {border-radius: 12px; padding: 14px; background: rgba(127,127,127,.06);}
.es .olcum .ad {font-weight: 600;}
.es .olcum .deger {font-size: 1.9rem; font-weight: 700;}
.es .cubuk {height: 8px; border-radius: 4px; background: rgba(127,127,127,.18); overflow: hidden; margin: 4px 0 8px;}
.es .cubuk i {display: block; height: 100%; background: linear-gradient(90deg, #0a3296, #009edf);}
.es .yorum {border-left: 4px solid #009edf; background: rgba(0,158,223,.08); padding: 12px 14px; border-radius: 10px;
  margin: 0;}
.es .olcum p {margin: 0; font-size: 13.5px; opacity: .75;}
.es .sonuc {display: flex; align-items: center; gap: 22px; flex-wrap: wrap;}
.es .halka {width: 140px; height: 140px; border-radius: 50%; display: flex; align-items: center;
  justify-content: center; flex: none;}
.es .halka div {width: 112px; height: 112px; border-radius: 50%; background: var(--block-background-fill);
  display: flex; align-items: center; justify-content: center; font-size: 2rem; font-weight: 800;}
.es .uyari {border-left: 4px solid #f59e0b; background: rgba(245,158,11,.12); padding: 10px 12px;
  border-radius: 8px; margin: 12px 0 0;}
.es ul.nedenler {list-style: none; padding: 0; margin: 10px 0 0;}
.es ul.nedenler li {display: flex; gap: 10px; padding: 8px 0; border-top: 1px solid var(--border-color-primary);}
.es ul.nedenler li:first-child {border-top: 0;}
.es .ikon {width: 22px; height: 22px; border-radius: 50%; flex: none; display: flex; align-items: center;
  justify-content: center; font-size: 13px; font-weight: 700; color: #fff;}
.es .ikon.iyi {background: #16a34a;} .es .ikon.kotu {background: #dc2626;} .es .ikon.bilgi {background: #64748b;}
.es .not {font-size: 13.5px; opacity: .7; margin-top: 12px;}
.es .sss-satir {display: flex; gap: 12px; align-items: flex-start; padding: 10px 0;
  border-top: 1px solid var(--border-color-primary);}
.es .sss-satir:first-of-type {border-top: 0;}
.es .sira {width: 26px; height: 26px; border-radius: 50%; background: rgba(0,158,223,.15); font-weight: 700;
  display: flex; align-items: center; justify-content: center; flex: none;}
.es .sss-soru {flex: 1; font-weight: 600;}
.es .sss-olcu {display: flex; flex-direction: column; align-items: flex-end; gap: 2px; font-size: 13px; flex: none;}
.es .sss-olcu span {opacity: .75;}
.es .etiket {opacity: 1 !important; color: #fff; font-weight: 700; padding: 1px 8px; border-radius: 999px;}
.es .etiket.iyi {background: #16a34a;} .es .etiket.kotu {background: #dc2626;}
.es .konular {margin-top: 4px;}
.es .konu-listesi {display: flex; flex-wrap: wrap; gap: 8px;}
.es .konu {display: inline-flex; align-items: center; gap: 6px; padding: 4px 6px 4px 12px; border-radius: 999px;
  background: rgba(0,158,223,.12); border: 1px solid rgba(0,158,223,.35); font-size: 13.5px; cursor: default;}
.es .konu b {background: linear-gradient(135deg, #0a3296, #009edf); color: #fff; border-radius: 999px;
  padding: 0 8px; font-size: 12px;}
@media (max-width: 640px) {.es .olcumler {grid-template-columns: 1fr;}}
"""


def _types(types: list[str]) -> str:
    return " ve ".join(f"<b>{TYPE_NAMES.get(t, t)}</b>" for t in types)


def _words(words: list[str]) -> str:
    return ", ".join(f"<b>{escape(w)}</b>" for w in words)


def _number(x: float) -> str:
    """Sayıyı Türkçe ondalık virgülle ve işaretiyle yazar: 0.123 -> +0,12."""
    return f"{x:+.2f}".replace(".", ",").replace("-", "−")


def _reasons(r: dict) -> list[tuple[str, str]]:
    """Puanı etkileyen işaretler: (iyi | kotu | bilgi, metin)."""
    out = []
    t1, t2 = r["types1"], r["types2"]
    if t1 and t2 and set(t1) & set(t2):
        out.append(("iyi", f"Soru türü aynı: ikisi de {_types(sorted(set(t1) & set(t2)))} diye soruyor."))
    elif t1 and t2:
        out.append(("kotu", f"Soru türü farklı: 1. soru {_types(t1)}, 2. soru {_types(t2)} diye soruyor."))
    elif t1 or t2:
        which, types = ("2", t1) if t1 else ("1", t2)
        out.append(("bilgi", f"Soru türü karşılaştırılamadı: {which}. sorunun türü belirlenemedi "
                             f"(öbürü {_types(types)} diye soruyor)."))
    else:
        out.append(("bilgi", "Soru türü (ne zaman, nerede, nasıl…) iki soruda da belirlenemedi."))

    d1, d2 = r["diff1"], r["diff2"]
    if not d1 and not d2:
        out.append(("iyi", "Ekler ve selamlama dışında iki soru aynı kelimeleri kullanıyor."))
    elif not d1 or not d2:
        out.append(("kotu", f"Yalnız bir soruda fazladan içerik var: {_words(d1 or d2)}."))
    elif r["align_score"] >= 50:
        out.append(("iyi", f"Farklı kelimeler birbirine yakın: {_words(d1)} ↔ {_words(d2)} "
                           f"(yakınlık %{r['align_score']})."))
    else:
        out.append(("kotu", f"Farklı kelimeler birbirinden uzak: {_words(d1)} ↔ {_words(d2)} "
                            f"(yakınlık %{r['align_score']})."))

    if r["number_mismatch"]:
        out.append(("kotu", f"Sayılar farklı: {_words(r['numbers1']) or 'yok'} ↔ {_words(r['numbers2']) or 'yok'}."))
    if r["negation_mismatch"]:
        out.append(("kotu", "Sorulardan yalnız biri olumsuz (değil, yok, -me / -ma)."))
    out.append(("bilgi", f"Ortak parça benzerliği %{r['piece_score']}, kelime anlamı yakınlığı %{r['vector_score']}."))
    return out


def _ladder(word: dict) -> str:
    """Bir kelimenin harflerden son parçalara birleşme adımları; son satır vurgulanır."""
    rows = []
    for i, step in enumerate(word["steps"]):
        last = " son" if i == len(word["steps"]) - 1 else ""
        chips = "".join(f'<span class="parca">{escape(p)}</span>' for p in step)
        rows.append(f'<div class="basamak{last}">{chips}</div>')
    return '<div class="merdiven">' + '<div class="ok">↓</div>'.join(rows) + "</div>"


def _vector_table(words: list[dict], question: list[float]) -> str:
    """Kelime vektörlerinin ve soru vektörünün ilk dört sayısı."""
    head = "<tr><th>Kelime</th><th>Parçalar</th>" + "".join(f"<th>{i}. sayı</th>" for i in range(1, 5)) + "<th></th></tr>"
    rows = [f"<tr><td>{escape(w['word'])}</td><td>{escape(' + '.join(w['pieces']))}</td>"
            + "".join(f'<td class="sayi">{_number(x)}</td>' for x in w["vector"]) + "<td>…</td></tr>" for w in words]
    total = ('<tr class="toplam"><td>Soru</td><td>bütün parçaların ortalaması</td>'
             + "".join(f'<td class="sayi">{_number(x)}</td>' for x in question[:4]) + "<td>…</td></tr>")
    return f'<table class="vektor">{head}{"".join(rows)}{total}</table>'


def _measure(name: str, score: int, text: str) -> str:
    return (f'<div class="olcum"><div class="ad">{name}</div><div class="deger">%{score}</div>'
            f'<div class="cubuk"><i style="width:{score}%"></i></div><p>{text}</p></div>')


def _card(no: int, title: str, text: str, body: str) -> str:
    return (f'<div class="kart"><div class="adim"><span class="no">{no}</span><h3>{title}</h3></div>'
            f'<p class="aciklama">{text}</p>{body}</div>')


def render_html(r: dict) -> str:
    """explain() sonucunu dört adımlık bir sayfa olarak çizer. Kullanıcı girdisi kaçışlanır."""
    ladders = "".join(f'<div class="soru">{n}. soru</div><div class="merdivenler">'
                      + "".join(_ladder(w) for w in r[f"words{n}"]) + "</div>" for n in (1, 2))
    step1 = _card(1, "Parçalara ayırma (BPE)",
                  "Her kelime önce harflerine ayrılır. Sonra, soru metinlerinde en sık yan yana gelen ikililer "
                  "adım adım birleştirilir. Sistem bu birleştirmeleri soru metinlerinden kendisi öğrendi. Sık "
                  "kelimeler tek parçaya kadar birleşir; seyrek kelimeler kök ve eklere benzer parçalarda kalır. "
                  "En alttaki satır kelimenin son hâli.", ladders)
    tables = "".join(f'<div class="soru">{n}. soru</div>' + _vector_table(r[f"words{n}"], r[f"vector{n}"])
                     for n in (1, 2))
    step2 = _card(2, "Sayılara çevirme (embedding)",
                  "Her parçanın 100 sayıdan oluşan bir vektörü var; tabloda ilk dördü görünüyor. Bu sayılar, "
                  "parçaların hangi kelimelerle birlikte geçtiğinden öğrenildi: benzer yerlerde kullanılan "
                  "kelimelerin sayıları birbirine benzer. Kelimenin vektörü parçalarının ortalamasıdır; sorunun "
                  "vektörü de bütün parçaların ortalaması (her soruda ortak olan kısım çıkarılarak).", tables)
    step3 = _card(3, "Benzerlik ölçümleri", "İki basit ölçü: %100 tamamen aynı, %0 hiç benzerlik yok.",
                  '<div class="olcumler">'
                  + _measure("Ortak parça benzerliği", r["piece_score"],
                             "İki soru aynı parçaları ne kadar paylaşıyor? Nadir parçalar daha çok sayılır.")
                  + _measure("Kelime anlamı yakınlığı", r["vector_score"],
                             "İki sorunun vektörü ne kadar aynı yöne bakıyor? Farklı ama yakın anlamlı kelimeler "
                             "de benzer sayılır.")
                  + "</div>")
    ring = (f'<div class="halka" style="background:conic-gradient({NAVY}, {BLUE} {r["meaning_score"]}%, '
            f'rgba(127,127,127,.18) 0)"><div>%{r["meaning_score"]}</div></div>')
    warning = ('<div class="uyari">Sorulardan biri tek kelime. Sistem kısaltılmış bir soruyu tam sorudan iyi '
               'ayıramıyor; bu sonuca güvenmeyin.</div>') if r["short"] else ""
    reasons = "".join(f'<li><span class="ikon {k}">{"✓" if k == "iyi" else "✗" if k == "kotu" else "i"}</span>'
                      f"<span>{t}</span></li>" for k, t in _reasons(r))
    step4 = _card(4, "Anlam benzerliği",
                  "İki sorunun aynı şeyi sorma olasılığı. Model yukarıdaki ölçümleri ve aşağıdaki işaretleri "
                  "birlikte değerlendirir.",
                  f'<div class="sonuc">{ring}</div>{warning}'
                  f'<h3 style="margin-top:16px">Neye göre puanlandı?</h3><ul class="nedenler">{reasons}</ul>')
    step5 = _card(5, "Yorum", "Üç ölçünün birlikte söylediği.", f'<p class="yorum">{commentary(r)}</p>')
    return f'<div class="es">{step1}{step2}{step3}{step4}{step5}</div>'


def commentary(r: dict) -> str:
    """Ortak parça, kelime anlamı ve anlam benzerliğini birlikte yorumlayan kısa metin (#98)."""
    p, v, m, t = r["piece_score"], r["vector_score"], r["meaning_score"], r["threshold_score"]
    topic = (f"İki soru da {_words(r['shared'][:1])} ile ilgili. " if r["shared"]
             else "Sorular ortak bir konu kelimesi paylaşmıyor. ")
    similar = f"kelimeler benzese de (%{p} / %{v}) " if p >= 40 or v >= 60 else ""
    t1, t2 = r["types1"], r["types2"]
    if r["same"]:
        if p >= 50:
            body = (f"Kelimelerin çoğu ortak (%{p}) ve anlamları da yakın (%{v}); model iki sorunun aynı bilgiyi "
                    f"istediğini düşünüyor (%{m}).")
        else:
            body = (f"Sorular farklı kelimelerle yazılmış (ortak parça %{p}), ama kelimelerin anlamı yakın (%{v}); "
                    f"model ikisinin aynı bilgiyi istediği sonucuna varıyor (%{m}).")
    elif not r["shared"] and p < 30 and v < 50:
        body = f"Hem kelimeler (%{p}) hem anlamlar (%{v}) birbirinden uzak; model bunları farklı sorular sayıyor (%{m})."
    elif t1 and t2 and not set(t1) & set(t2):
        body = (f"Ama 1. soru {_types(t1)}, 2. soru {_types(t2)} diye soruyor; {similar}"
                f"model farklı bilgiler istendiğini düşünüyor (%{m}).")
    elif r["diff1"] and r["diff2"] and r["align_score"] < 50:
        d1, d2 = _content_only(r["diff1"], r["q1"]), _content_only(r["diff2"], r["q2"])
        body = (f"Ama {_words(d1[:3])} ile {_words(d2[:3])} birbirinden uzak; model sorunun "
                f"konusunun ya da istenen bilginin değiştiğini düşünüyor (%{m}).")
    elif bool(r["diff1"]) != bool(r["diff2"]):
        body = (f"Ama bir soruda fazladan {_words((r['diff1'] or r['diff2'])[:3])} var; model bunun soruyu "
                f"değiştirdiğini düşünüyor (%{m}).")
    else:
        body = (f"Ortak kelimeler olsa da (%{p} / %{v}) model iki sorunun farklı şeyler sorduğunu "
                f"düşünüyor (%{m}).")
    edge = " Ancak puan sınıra yakın; bu sonuç kesin değil." if abs(m - t) < 8 else ""
    if r.get("short"):
        edge += " Sorulardan biri tek kelime olduğu için bu yoruma güvenmeyin."
    return topic + body + edge


def build_engine() -> DemoEngine:
    data = ROOT / "data" / "processed"
    train, val = (read_jsonl(data / f"{name}.jsonl") for name in ("train", "val"))
    corpus = (data / "corpus.txt").read_text(encoding="utf-8").splitlines()
    tok = BPETokenizer.load(MODEL_TOKENIZER)
    emb = Embeddings.load(MODEL_EMBEDDING)
    tqp = [(clean(p["q1"]), clean(p["q2"])) for p in read_jsonl(data / "tqp.jsonl") if p["label"] == 1]
    return DemoEngine(tok, emb, train, val, corpus, extra_paraphrases=tqp)


def load_engine(path: str | Path = ENGINE_FILE) -> DemoEngine:
    """save() ile yazılmış motoru yükler. Dosya yalnızca güvenilen kaynaktan (bu projeden) alınmalı: pickle."""
    with gzip.open(path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict) or data.get("format") != ENGINE_FORMAT:
        raise ValueError(f"bu dosya EşSoru demo motoru değil: {path}")
    return data["engine"]


def topic_of(question: str) -> str | None:
    """Sorunun SSS konusu; hiçbir konuya girmiyorsa None."""
    text = clean(question)
    return next((name for name, pattern in _TOPIC_PATTERNS if pattern.search(text)), None)


def faq_topics(questions: list[str]) -> list[dict]:
    """Her konudaki SSS sorusu sayısı ve örnek soru, çoktan aza."""
    counts = Counter(topic_of(q) for q in questions)
    topics = [{"name": name, "count": counts[name], "example": example} for name, _, example in TOPICS]
    return sorted(topics, key=lambda t: -t["count"])


def render_topics_html(topics: list[dict], total: int | None = None) -> str:
    """Demonun hangi konularda iyi çalıştığını anlatan bölüm. total: SSS'deki bütün soruların sayısı."""
    covered = sum(t["count"] for t in topics)
    total = covered if total is None else total
    chips = "".join(f'<span class="konu" title="Örnek: {escape(t["example"])}">{escape(t["name"])}'
                    f'<b>{t["count"]}</b></span>' for t in topics)
    return ('<div class="es"><div class="kart konular">'
            '<div class="adim"><div class="no">i</div><h3>Hangi konularda soru sorabilirim?</h3></div>'
            '<p class="aciklama">Model yalnızca bir üniversitenin öğrenci sorularıyla (TurkQP) eğitildi. En iyi sonucu '
            "aşağıdaki konulardaki sorularda verir.</p>"
            f'<div class="konu-listesi">{chips}</div>'
            f'<p class="not">Sayılar her konudaki SSS sorusu sayısı; {total} sorunun {covered} tanesi bu konulara giriyor. Bir konunun üstüne gelince örnek bir soru '
            "görünür; \"SSS'de ara\" sekmesindeki hazır sorularda her konudan bir soru var.</p></div></div>")


def load_faq(path: str | Path = FAQ_FILE) -> list[str]:
    """SSS sorularını satır satır okur."""
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


class FaqSearch:
    """SSS'de arama: sorular TF-IDF ile sıralanır, ilk sonuçlar için modelin "aynı" olasılığı hesaplanır."""

    def __init__(self, engine: DemoEngine, questions: list[str]) -> None:
        self.engine, self.questions = engine, list(questions)
        self._vectors = [engine.tfidf.transform(engine.analyzer(q)) for q in self.questions]

    def search(self, query: str, k: int = 5) -> list[dict]:
        """En benzer k soru, ortak parça benzerliğine göre büyükten küçüğe."""
        if not clean(query):
            return []
        q = self.engine.tfidf.transform(self.engine.analyzer(query))
        scores = np.array([sparse_cosine(q, v) for v in self._vectors])
        order = np.argsort(-scores, kind="stable")[:k]
        found = [self.questions[i] for i in order]
        raw = self.engine.model.predict_proba([{"q1": query, "q2": c} for c in found])
        return [{"question": c, "score": float(scores[i]),
                 "probability": float(platt_apply(float(r), *self.engine.platt)),
                 "same": bool(r >= self.engine.raw_threshold)}
                for c, i, r in zip(found, order, raw)]


def render_faq_html(query: str, results: list[dict]) -> str:
    """SSS arama sonuçlarını kart olarak çizer."""
    head = ('<div class="adim"><div class="no">?</div><h3>SSS\'de en benzer sorular</h3></div>'
            f'<p class="aciklama">Aranan: <b>{escape(query)}</b>. Sorular ortak parça benzerliğine göre sıralanır; '
            "her biri için modelin anlam benzerliği de gösterilir. Veride cevaplar olmadığı için yalnızca sorular listelenir.</p>")
    note = ('<p class="not">Sıralama ortak parça benzerliğiyle yapılır; doğrulama kümesinde en iyi sonucu bu yöntem verdi '
            "(ilk sonuç %65, ilk 5 sonuç %92 oranında doğru). Anlam benzerliği yalnızca bilgi içindir. Sorunuz yukarıdaki "
            "konuların dışındaysa listelenen sorular yalnızca yazımca en yakın olanlardır.</p>")
    if not results:
        return f'<div class="es"><div class="kart">{head}<p>Sonuç bulunamadı.</p></div></div>'
    rows = []
    for i, r in enumerate(results, 1):
        rows.append(f'<div class="sss-satir"><div class="sira">{i}</div><div class="sss-soru">{escape(r["question"])}</div>'
                    f'<div class="sss-olcu"><span>Ortak parça %{to_score(r["score"])}</span>'
                    f'<span>Anlam benzerliği %{to_score(r["probability"])}</span></div></div>')
    return f'<div class="es"><div class="kart">{head}{"".join(rows)}{note}</div></div>'


def create_app(engine: DemoEngine, faq_questions: list[str] | None = None):
    """Gradio arayüzü; launch(app) ile açılır. SSS listesi verilmezse paketteki sss.txt kullanılır."""
    import gradio as gr

    searcher = FaqSearch(engine, load_faq() if faq_questions is None else faq_questions)

    def compare(q1: str, q2: str) -> str:
        if not clean(q1) or not clean(q2):
            return '<div class="es"><div class="kart">İki soruyu da yazın.</div></div>'
        return render_html(engine.explain(q1, q2))

    def faq(query: str) -> str:
        if not clean(query):
            return '<div class="es"><div class="kart">Bir soru yazın.</div></div>'
        return render_faq_html(query, searcher.search(query, k=5))

    with gr.Blocks(title="EşSoru") as app:
        gr.HTML(f'<div id="baslik"><img src="{logo_data_uri()}" alt="EşSoru logosu"><h1>EşSoru</h1>'
                "<p>İki sorunun ne kadar benzediğini ve sistemin bu sonuca nasıl vardığını adım adım görün ya da "
                "bir soruyu SSS'de arayın.</p></div>")
        gr.HTML(render_topics_html(faq_topics(searcher.questions), len(searcher.questions)))
        with gr.Tab("İki soruyu karşılaştır"):
            with gr.Row(equal_height=True):
                q1 = gr.Textbox(label="1. soru", placeholder="Örnek: Bursum ne zaman başlayacak?")
                q2 = gr.Textbox(label="2. soru", placeholder="Örnek: Burs ödemeleri ne zaman başlıyor?")
            button = gr.Button("Karşılaştır", variant="primary", size="lg")
            with gr.Accordion(f"Hazır örnekler ({len(EXAMPLES)} soru çifti)", open=False):
                gr.Examples(EXAMPLES, [q1, q2], label="Bir çifte tıklayın, sonra Karşılaştır'a basın",
                            examples_per_page=len(EXAMPLES))
            out = gr.HTML()
            button.click(compare, [q1, q2], out)
            q1.submit(compare, [q1, q2], out)
            q2.submit(compare, [q1, q2], out)
        with gr.Tab("SSS'de ara"):
            query = gr.Textbox(label="Soru", placeholder="Örnek: Burs ödemeleri ne zaman yatırılır?")
            search_button = gr.Button("Ara", variant="primary", size="lg")
            with gr.Accordion(f"Hazır sorular (her konudan bir soru, {len(FAQ_EXAMPLES)})", open=False):
                gr.Examples([[q] for q in FAQ_EXAMPLES], [query], label="Bir soruya tıklayın, sonra Ara'ya basın",
                            examples_per_page=len(FAQ_EXAMPLES))
            faq_out = gr.HTML()
            search_button.click(faq, query, faq_out)
            query.submit(faq, query, faq_out)
    return app


def launch(app, share: bool = False, server_name: str | None = "127.0.0.1") -> None:
    """Arayüzü açar. share=True herkese açık geçici bir Gradio linki verir (Colab için)."""
    import gradio as gr

    # Inter ve JetBrains Mono Türkçe harflerin hepsini (ı, ğ, ş, İ) düzgün çizer (#98)
    theme = gr.themes.Soft(primary_hue="blue", secondary_hue="sky",
                           font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
                           font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"]).set(
        button_primary_background_fill=f"linear-gradient(90deg, {NAVY}, {BLUE})",
        button_primary_background_fill_hover=f"linear-gradient(90deg, {BLUE}, {NAVY})",
        button_primary_text_color="#ffffff")
    app.launch(server_name=server_name, share=share, theme=theme, css=CSS)


def main() -> None:
    parser = argparse.ArgumentParser(description="EşSoru demosu")
    parser.add_argument("--model", type=Path, help="kayıtlı motor dosyası (eğitim yapılmaz)")
    parser.add_argument("--share", action="store_true", help="herkese açık geçici Gradio linki")
    args = parser.parse_args()
    engine = load_engine(args.model) if args.model else build_engine()
    launch(create_app(engine), share=args.share, server_name=None if args.share else "127.0.0.1")


if __name__ == "__main__":
    main()
