from sinemart.sctv import social


def test_handle_from_link():
    assert social("https://www.instagram.com/ulfaa.iaa?obrf=x", "", "instagram") == "ulfaa.iaa"
    assert social("tiktok.com/@cdelahh", "", "tiktok") == "cdelahh"


def test_username_field_and_bare_handle():
    assert social("https://vm.tiktok.com/ZS9fG/", "@Mahendra_66", "tiktok") == "Mahendra_66"
    assert social("zel_zelya", "", "instagram") == "zel_zelya"


def test_short_link_kept_and_junk_dropped():
    assert social("https://vt.tiktok.com/ZSabc/", "", "tiktok") == "https://vt.tiktok.com/ZSabc/"
    for junk in ("-", "Tidak dikunci", "Private", "ya", "https://www.instagram.com/reel/abc"):
        assert social(junk, "", "instagram") == ""


def test_video_link():
    from sinemart.sctv import video
    assert video("https://drive.google.com/open?id=1AbCdEfGhIjKlMnOpQrStUvWx") == "https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrStUvWx/view"
    assert video("-") == ""
