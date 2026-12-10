from gameqc.wordlist import Dictionary, load_dictionary, looks_like_ocr_error

D = Dictionary(
    frozenset(
        {
            "stack",
            "deploy",
            "heal",
            "stop",
            "run",
            "do",
            "must",
            "it",
            "exploration",
            "enemy",
            "ability",
            "progress",
            "whirlwind",
        }
    )
)


def test_inflections_and_contractions():
    for w in ("stacks", "deployed", "healing", "stopped", "running", "abilities", "Deploy"):
        assert D.is_word(w), w
    for w in ("don't", "must've", "it's", "can't", "Don’t"):
        assert D.is_word(w), w
    assert not D.is_word("depioy")
    assert not D.is_word("")
    assert "stack" in D


def test_completions_and_near_misses():
    assert D.completions("Exploratio") == ["exploration"]
    assert D.completions("departure") == []
    assert D.near_misses("enemi") == ["enemy"]
    assert D.near_misses("progess") == ["progress"]
    assert D.near_misses("zzzz") == []


def test_ocr_confusion_pairs():
    assert looks_like_ocr_error("Progvess", "progress")
    assert looks_like_ocr_error("Vhirlwind", "whirlwind")
    assert not looks_like_ocr_error("Progess", "progress")  # 长度不同：少字母不是认混
    assert not looks_like_ocr_error("Prozress", "progress")  # z/g 不是常见认混


def test_with_words_and_load(tmp_path):
    assert D.with_words(["S.O.N.I.C", "Blaze"]).is_word("blaze")
    words = tmp_path / "words"
    words.write_text("Hello\nworld\n", encoding="utf-8")
    d = load_dictionary(words, extra=["Gotham"])
    assert d.is_word("hello") and d.is_word("Gotham") and d.is_word("cooldown")
    missing = load_dictionary(tmp_path / "none")  # 没有系统词表（Windows）：用包里带的韦氏词表
    assert missing.is_word("upgrade") and missing.is_word("hello") and not missing.is_word("cooldwn")
