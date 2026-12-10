# EşSoru demo

İki Türkçe sorunun ne kadar benzediğini ölçen bir model. BPE tokenizer'ı, embedding'i (skip-gram, negative sampling,
harf n-gramları) ve sınıflandırıcısı hazır kütüphane kullanılmadan, yalnızca NumPy ile yazıldı. Veri: TurkQP
(İstanbul Bilgi Üniversitesi soruları).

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
