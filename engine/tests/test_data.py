import pytest
import torch

from aiw_engine.data import DataError, get_batch, load_text, prepare
from aiw_engine.tokenizers import CharTokenizer


def test_builtin_shakespeare_loads():
    assert "ROMEO" in load_text("shakespeare")


def test_folder_of_txt_files_is_joined(tmp_path):
    (tmp_path / "a.txt").write_text("hello ")
    (tmp_path / "b.txt").write_text("world")
    text = load_text(str(tmp_path))
    assert "hello" in text and "world" in text


@pytest.mark.parametrize("content,needle", [(b"", "empty"), (b"\xff\xfe\x00bad", "UTF-8")])
def test_bad_files_give_clear_error(tmp_path, content, needle):
    p = tmp_path / "x.txt"
    p.write_bytes(content)
    with pytest.raises(DataError, match=needle):
        load_text(str(p))


def test_folder_without_txt_files_is_error(tmp_path):
    with pytest.raises(DataError, match="no .txt files"):
        load_text(str(tmp_path))


def test_missing_source_gives_clear_error():
    with pytest.raises(DataError, match="not found"):
        load_text("/nope/missing.txt")


def test_text_too_short_for_block_size():
    tok = CharTokenizer.train("abc")
    with pytest.raises(DataError, match="too short"):
        prepare("abc" * 10, tok, block_size=128)


def test_prepare_and_batch_shapes():
    text = load_text("shakespeare")
    tok = CharTokenizer.train(text)
    train, val = prepare(text, tok, block_size=64)
    assert len(val) == pytest.approx(0.1 * (len(train) + len(val)), rel=0.01)
    x, y = get_batch(train, 64, 4, "cpu")
    assert x.shape == (4, 64) and x.dtype == torch.long and torch.equal(x[:, 1:], y[:, :-1])
