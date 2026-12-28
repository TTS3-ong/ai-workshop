import pytest
import torch

from aiw_engine.data import BUILTIN_DATASETS, CleanOptions, DataError, clean_text, get_batch, list_datasets, load_text, prepare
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


def test_clean_all_options():
    text = "Héllo   World\n\n\n\nBye\t\tnow "
    assert clean_text(text, CleanOptions(True, True, True)) == "hello world\n\nbye now"


def test_clean_each_option_alone():
    text = "Héllo  World"
    assert clean_text(text, CleanOptions(lowercase=True)) == "héllo  world"
    assert clean_text(text, CleanOptions(ascii_only=True)) == "Hello  World"
    assert clean_text(text, CleanOptions(collapse_whitespace=True)) == "Héllo World"
    assert clean_text(text, CleanOptions()) == text


def test_clean_to_nothing_is_an_error():
    with pytest.raises(DataError, match="Cleaning left no text"):
        clean_text("日本語", CleanOptions(ascii_only=True))


def test_builtin_arithmetic_datasets_load():
    assert load_text("arithmetic").startswith("864+394=1258\n")
    assert "Answer" in load_text("arithmetic-steps").splitlines()[0]


def test_builtin_texts_are_listed_shakespeare_first_and_arithmetic_last(tmp_path):
    items = list_datasets(tmp_path)
    assert [d["key"] for d in items] == [
        "shakespeare", "alice", "parents-assistant", "father-brown", "austen", "moby-dick", "leaves-of-grass",
        "arithmetic", "arithmetic-steps",
    ]
    assert [d["name"] for d in items[-2:]] == ["Arithmetic (addition)", "Arithmetic with worked steps"]
    assert all(d["builtin"] and d["source"] == d["key"] and d["name"] != d["key"] for d in items)
    assert all(d["size_bytes"] == len(load_text(d["key"]).encode()) for d in items)


@pytest.mark.parametrize("key", [k for k in BUILTIN_DATASETS if k != "shakespeare"])
def test_builtin_books_are_plain_text_without_licence_pages(key):
    text = load_text(key)
    assert len(text) > 100_000 and text.isascii()
    assert "\r" not in text and "gutenberg" not in text.lower()


def test_every_text_gives_its_end_to_validation():
    texts = ["a" * 1000, "b" * 3000]
    tok = CharTokenizer.train("".join(texts))
    train, val = prepare(texts, tok, block_size=16)
    assert tok.decode(train.tolist()) == "a" * 900 + "b" * 2700
    assert tok.decode(val.tolist()) == "a" * 100 + "b" * 300


def test_short_texts_count_together():
    tok = CharTokenizer.train("abc")
    train, val = prepare(["abc" * 20] * 20, tok, block_size=64)
    assert len(train) == 1080 and len(val) == 120


def test_list_datasets_includes_downloads_not_parts(tmp_path):
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets" / "a.txt").write_text("hello")
    (tmp_path / "datasets" / "b.txt.part").write_text("half")
    items = list_datasets(tmp_path)
    assert items[0]["key"] == "shakespeare" and items[0]["builtin"] is True
    downloaded = [d for d in items if not d["builtin"]]
    assert downloaded == [
        {"key": "a", "name": "a", "source": str(tmp_path / "datasets" / "a.txt"), "size_bytes": 5, "builtin": False}
    ]


def _fake_gpu(monkeypatch, hip, platform):
    """get_batch on a pretend 'cuda' device: records whether the copy was pinned."""
    pinned = []
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr("aiw_engine.data.sys.platform", platform)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: (pinned.append(True), self)[1])
    real_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda self, device, **kw: real_to(self, "cpu"))
    return pinned


def test_pinned_copies_on_nvidia(monkeypatch):
    import numpy as np

    pinned = _fake_gpu(monkeypatch, None, "win32")
    get_batch(np.arange(1000), 16, 2, "cuda")
    assert pinned == [True, True]


def test_plain_copies_on_amd_windows(monkeypatch):
    # Pinned copies made training hang on an RX 9070 (ROCm on Windows); plain copies did not.
    import numpy as np

    pinned = _fake_gpu(monkeypatch, "7.17.26434", "win32")
    x, y = get_batch(np.arange(1000), 16, 2, "cuda")
    assert pinned == []
    assert torch.equal(y[:, :-1], x[:, 1:])


def test_listed_arithmetic_sizes_match_the_text(tmp_path):
    from aiw_engine.arithmetic import ARITHMETIC_DATASETS, dataset_text

    listed = {d["key"]: d["size_bytes"] for d in list_datasets(tmp_path)}
    for key, steps in ARITHMETIC_DATASETS.items():
        assert listed[key] == len(dataset_text(steps).encode("utf-8"))


def test_encoding_a_whole_text_gives_the_tokenizers_ids():
    from aiw_engine.data import encode_array
    from aiw_engine.tokenizers import BPETokenizer

    text = "Héllo wörld 🙂\n" * 50
    known = CharTokenizer.train("Hello wörld\n")  # é and 🙂 are unknown
    for tok in (known, CharTokenizer.train(text), BPETokenizer.train(text, 300)):
        assert encode_array(text, tok).tolist() == tok.encode(text)
