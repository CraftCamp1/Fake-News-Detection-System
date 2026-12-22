from __future__ import annotations

from fnd.text_utils import (
    FALLBACK_STOPWORDS,
    legacy_preprocess,
    normalize_whitespace,
    similarity,
    truncate_sentences,
)


def test_normalize_whitespace_collapses_and_trims():
    assert normalize_whitespace("  hello \n\n world\t") == "hello world"


def test_normalize_whitespace_removes_control_characters():
    assert normalize_whitespace("a\x00b\x1fc") == "a b c"


def test_similarity_is_one_for_same_text():
    assert similarity("Breaking news today", "breaking news today") == 1.0


def test_similarity_is_zero_for_empty_input():
    assert similarity("", "text") == 0.0


def test_truncate_keeps_short_text_unchanged():
    assert truncate_sentences("Short text.", 50) == "Short text."


def test_truncate_cuts_on_sentence_boundary():
    text = "First sentence is here. Second sentence follows. Third one is long."
    result = truncate_sentences(text, 45)
    assert result.endswith(".")
    assert len(result) <= 45
    assert "First sentence is here." in result


def test_truncate_falls_back_to_a_word_boundary():
    text = "word " * 40
    result = truncate_sentences(text, 25)
    assert len(result) <= 25
    assert not result.endswith("wor")


def test_legacy_preprocess_lowercases_and_drops_punctuation():
    assert "!" not in legacy_preprocess("Breaking news!!!")
    assert legacy_preprocess("Breaking news!!!").islower()


def test_legacy_preprocess_removes_stopwords():
    cleaned = legacy_preprocess("the government of the country")
    for word in ("the", "of"):
        assert word not in cleaned.split()


def test_fallback_stopwords_are_useful():
    assert {"the", "and", "of"} <= FALLBACK_STOPWORDS


def _missing_corpora_nltk(monkeypatch):
    """Install a fake ``nltk`` whose corpora are missing; return the download calls."""
    import sys
    import types

    from fnd import text_utils

    downloads: list[str] = []

    def missing(*_args, **_kwargs):
        raise LookupError("corpus not installed")

    class Lemmatizer:
        lemmatize = staticmethod(missing)

    nltk = types.ModuleType("nltk")
    nltk.download = lambda name, quiet=False: downloads.append(name)
    corpus = types.ModuleType("nltk.corpus")
    corpus.stopwords = types.SimpleNamespace(words=missing)
    stem = types.ModuleType("nltk.stem")
    stem.WordNetLemmatizer = Lemmatizer
    nltk.corpus, nltk.stem = corpus, stem
    monkeypatch.setitem(sys.modules, "nltk", nltk)
    monkeypatch.setitem(sys.modules, "nltk.corpus", corpus)
    monkeypatch.setitem(sys.modules, "nltk.stem", stem)
    monkeypatch.setattr(text_utils, "_stopwords", None)
    monkeypatch.setattr(text_utils, "_lemmatizer", None)
    return downloads


def test_legacy_preprocess_without_download_uses_builtin_stopwords(monkeypatch):
    downloads = _missing_corpora_nltk(monkeypatch)

    cleaned = legacy_preprocess("the government of the country", allow_download=False)

    assert downloads == []
    assert cleaned.split() == [word for word in ("government", "country") if word not in FALLBACK_STOPWORDS]


def test_offline_detector_never_downloads_nltk_corpora(monkeypatch, tmp_path):
    from dataclasses import replace

    from fnd.config import Settings
    from fnd.detector import Detector

    downloads = _missing_corpora_nltk(monkeypatch)
    settings = replace(Settings(), offline=True, enable_legacy=True)
    legacy = Detector.from_settings(settings, base_dir=tmp_path).legacy
    legacy._vector = type("Vector", (), {"transform": staticmethod(lambda texts: texts)})()
    legacy._model = type("Model", (), {"predict": staticmethod(lambda features: [1])})()

    legacy.predict("the government of the country")

    assert downloads == []
