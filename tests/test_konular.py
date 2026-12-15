"""SSS konuları: kullanıcıya hangi konularda soru sorabileceğini gösteren bölüm."""

from essoru.demo import FAQ_EXAMPLES, TOPICS, faq_topics, load_faq, render_topics_html, topic_of


def test_sorularin_cogu_bir_konuya_giriyor():
    sorular = load_faq()
    konular = faq_topics(sorular)
    assert len(konular) == len(TOPICS) >= 12
    assert all(k["count"] > 0 for k in konular)
    assert sum(k["count"] for k in konular) >= 0.85 * len(sorular)
    sayilar = [k["count"] for k in konular]
    assert sayilar == sorted(sayilar, reverse=True)


def test_konu_bulma():
    assert topic_of("Askerliğimi nasıl ertelerim?") == "Askerlik"
    assert topic_of("Bir kulübe nasıl üye olabilirim?") == "Kulüpler, spor, etkinlikler ve konsey"
    assert topic_of("Bilet sınavı geçme notu kaç?") == "Hazırlık ve İngilizce"
    assert topic_of("Kargom ne zaman gelir?") is None


def test_her_konunun_ornegi_kendi_konusunda():
    for ad, _, ornek in TOPICS:
        assert topic_of(ornek) == ad
    assert FAQ_EXAMPLES == [ornek for _, _, ornek in TOPICS]


def test_konu_bolumu():
    konular = faq_topics(load_faq())
    sayfa = render_topics_html(konular)
    for k in konular:
        assert k["name"] in sayfa and f"{k['count']}" in sayfa
    assert "kargo" not in sayfa and sayfa.count('class="konu"') == len(konular)
