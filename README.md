# EşSoru demo

İki Türkçe sorunun ne kadar benzediğini ölçen bir model. BPE tokenizer'ı, embedding'i (skip-gram, negative sampling,
harf n-gramları) ve sınıflandırıcısı hazır kütüphane kullanılmadan, yalnızca NumPy ile yazıldı. Veri: TurkQP
(İstanbul Bilgi Üniversitesi soruları).

Demoda iki sekme var:
- **İki soruyu karşılaştır:** İki sorunun benzerliğini adım adım gösterir: BPE parçaları, vektörler, benzerlik ölçüleri, karar ve gerekçeler.
- **SSS'de ara:** Yazılan soruya en benzer 5 soruyu TurkQP'deki 1342 soru içinden bulur ve her biri için modelin kararını gösterir. Veride cevaplar olmadığı için yalnızca sorular listelenir.

Model yalnızca bir üniversitenin öğrenci sorularıyla eğitildiği için demonun başında **"Hangi konularda soru sorabilirim?"** bölümü var. Bu bölüm SSS'deki soruları 16 konuya ayırıp her konudaki soru sayısını gösterir: burs, ders kaydı, hazırlık, staj, askerlik ve benzeri. Bu konuların dışındaki sorularda (kargo, banka, hava durumu gibi) sonuçlar güvenilir değildir.

Bu depoda yalnızca demonun çalışması için gerekenler var:
- paket kodu,
- önceden eğitilmiş model (`model/demo_engine.pkl.gz`),
- Colab defteri.

## Colab'da çalıştırma

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/berkay-yalcinn/essoru-demo/blob/main/essoru_demo.ipynb)

Defteri açın, *Çalışma zamanı → Tümünü çalıştır* deyin. Yaklaşık bir dakika sonra demo açılır; çıkan `gradio.live`
linkiyle yeni sekmede de kullanabilirsiniz. Colab'da eğitim yapılmaz.

## Kendi bilgisayarınızda

```bash
pip install . "gradio>=6"
python -m essoru.demo --model model/demo_engine.pkl.gz
```

Ekip: Berkay Yalçın · Hasan Özpınar · Ahmet Can Fidan · Ali Savcıoğlu
