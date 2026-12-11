import pytest

from aiw_engine.tokenizers import BPETokenizer, CharTokenizer, load_tokenizer

TEXT = "To be, or not to be, that is the question.\n" * 50


@pytest.mark.parametrize(
    "make", [lambda: CharTokenizer.train(TEXT), lambda: BPETokenizer.train(TEXT, vocab_size=300)]
)
def test_roundtrip_and_save_load(make, tmp_path):
    tok = make()
    assert tok.decode(tok.encode(TEXT)) == TEXT
    tok.save(tmp_path / "tok.json")
    tok2 = load_tokenizer(tmp_path / "tok.json")
    assert tok2.kind == tok.kind and tok2.encode("to be") == tok.encode("to be")
    assert tok2.vocab_size == tok.vocab_size


def test_bpe_compresses_better_than_char():
    assert len(BPETokenizer.train(TEXT, 300).encode(TEXT)) < len(CharTokenizer.train(TEXT).encode(TEXT)) / 2


def test_char_unknown_character_does_not_crash():
    tok = CharTokenizer.train("abc")
    assert tok.decode(tok.encode("abz")).startswith("ab")


@pytest.mark.parametrize(
    "make", [lambda: CharTokenizer.train(TEXT), lambda: BPETokenizer.train(TEXT, vocab_size=300)]
)
def test_tokens_shows_pieces(make):
    assert "".join(make().tokens("to be")) == "to be"
