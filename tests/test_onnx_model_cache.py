"""ONNX model cache: quantized directories, revisions, and loading without a Hub request."""

import gc
import json
import sys
import types
import weakref
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.conftest import TEST_NER_MODELS, TEST_NER_REVISIONS


# --- the quantized cache is keyed by the resolved commit, not the branch name ---
def test_quantized_cache_follows_the_moving_branch(monkeypatch, tmp_path):
    import sct.utils.onnx_pipeline as op

    current = {"commit": "a" * 40}

    def fake_download(repo, filename, **kwargs):
        if filename == "model.onnx_data":
            raise FileNotFoundError(filename)
        path = tmp_path / "snapshots" / current["commit"] / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if filename == "config.json":
            path.write_text(json.dumps({"id2label": {"0": "O"}}))
        elif filename == "tokenizer_config.json":
            path.write_text("{}")
        else:
            path.write_text("weights-" + current["commit"][0])
        return str(path)

    class Session:
        def __init__(self, path, **kwargs):
            self.path = path

        def get_providers(self):
            return ["CPUExecutionProvider"]

    quant = types.ModuleType("onnxruntime.quantization")
    quant.QuantType = types.SimpleNamespace(QInt8=1)
    quant.quantize_dynamic = lambda src, dst, weight_type=None: Path(dst).write_text(
        "quantized-from:" + Path(src).read_text())
    monkeypatch.setitem(sys.modules, "onnxruntime.quantization", quant)
    monkeypatch.setattr(op, "hf_hub_download", fake_download)
    monkeypatch.setattr(op, "Tokenizer", types.SimpleNamespace(
        from_file=lambda p: types.SimpleNamespace(token_to_id=lambda t: 0)))
    monkeypatch.setattr(op, "TokenizerWrapper", lambda tok, model_max_length: Mock(_tokenizer=tok))
    monkeypatch.setattr(op.ort, "InferenceSession", Session)
    monkeypatch.setattr(op, "ONNXNERPipeline", lambda s, w, i, pad_id: types.SimpleNamespace(session=s))

    for commit in ("a" * 40, "b" * 40):
        current["commit"] = commit
        pipe, _ = op.load_onnx_ner_model("org/m", revision="main", quantize=True,
                                         cache_dir=str(tmp_path / "qc"))
        assert Path(pipe.session.path).read_text() == "quantized-from:weights-" + commit[0]


def test_quantize_without_the_onnx_package_names_the_extra(monkeypatch, tmp_path):
    import sct.utils.onnx_pipeline as op

    def fake_download(repo, filename, **kwargs):
        if filename == "model.onnx_data":
            raise FileNotFoundError(filename)
        path = tmp_path / filename
        path.write_text(json.dumps({"id2label": {"0": "O"}}) if filename == "config.json" else "{}")
        return str(path)

    monkeypatch.setitem(sys.modules, "onnxruntime.quantization", None)  # import raises ImportError
    monkeypatch.setattr(op, "hf_hub_download", fake_download)
    monkeypatch.setattr(op, "Tokenizer", types.SimpleNamespace(from_file=lambda p: None))
    monkeypatch.setattr(op, "TokenizerWrapper", lambda tok, model_max_length: Mock(_tokenizer=tok))
    with pytest.raises(ImportError, match=r"squeakycleantext\[quantize\]"):
        op.load_onnx_ner_model("org/m", revision="main", quantize=True)


# --- models with the same tokenizer.json share one parsed tokenizer ---
def test_models_with_equal_tokenizer_files_share_one_wrapper(monkeypatch, tmp_path):
    from tokenizers import Tokenizer, models

    import sct.utils.onnx_pipeline as op

    for repo, vocab, max_length in (
        ("dutch", {"[PAD]": 7}, 512), ("german", {"[PAD]": 7}, 512),
        ("short", {"[PAD]": 7}, 128), ("other", {"[PAD]": 3}, 512),
    ):
        (tmp_path / repo).mkdir()
        Tokenizer(models.WordLevel(vocab)).save(str(tmp_path / repo / "tokenizer.json"))
        (tmp_path / repo / "tokenizer_config.json").write_text(json.dumps({"model_max_length": max_length}))
        (tmp_path / repo / "config.json").write_text(json.dumps({"id2label": {"0": "O"}}))

    def fake_download(repo, filename, **kwargs):
        if filename == "model.onnx_data":
            raise FileNotFoundError(filename)
        return str(tmp_path / repo / filename)

    session = Mock(**{"get_inputs.return_value": [], "get_providers.return_value": ["CPUExecutionProvider"]})
    monkeypatch.setattr(op, "hf_hub_download", fake_download)
    monkeypatch.setattr(op.ort, "InferenceSession", lambda path, **kwargs: session)

    loaded = {repo: op.load_onnx_ner_model(repo) for repo in ("dutch", "german", "short", "other")}
    wrappers = {repo: wrapper for repo, (_, wrapper) in loaded.items()}
    assert wrappers["german"] is wrappers["dutch"]
    assert wrappers["short"] is not wrappers["dutch"]
    assert wrappers["short"].max_len_single_sentence == 126
    assert wrappers["other"] is not wrappers["dutch"]
    assert [loaded[repo][0]._pad_id for repo in ("dutch", "german", "other")] == [7, 7, 3]
    shared = weakref.ref(wrappers["dutch"])
    del loaded, wrappers
    gc.collect()
    assert shared() is None  # freed with the last model that uses it


# --- a worker rebuilding the cleaner makes no Hub request from a warm cache ---
def test_onnx_load_from_warm_cache_makes_no_hub_request(monkeypatch):
    import huggingface_hub.file_download as fd
    from sct.utils.onnx_pipeline import load_onnx_ner_model

    model = TEST_NER_MODELS["ENGLISH"]
    # warms the cache, records the missing model.onnx_data
    pipe, _ = load_onnx_ner_model(model, revision=TEST_NER_REVISIONS["ENGLISH"])
    calls = []
    monkeypatch.setattr(fd, "get_hf_file_metadata", lambda *a, **k: calls.append(a) or 1 / 0)
    load_onnx_ner_model(model, revision=pipe.revision)
    assert calls == []


# --- onnx_allow_spinning reaches the session; the default leaves ONNX Runtime's own setting ---
@pytest.mark.parametrize("overrides, entries", [
    ({}, []),
    ({"onnx_allow_spinning": False}, [("session.intra_op.allow_spinning", "0")]),
])
def test_allow_spinning_reaches_the_onnx_session(monkeypatch, overrides, entries):
    import sct.utils.onnx_pipeline as op
    from sct import TextCleanerConfig
    from sct.utils.ner import GeneralNER

    added = []

    class Options(op.ort.SessionOptions):
        def add_session_config_entry(self, key, value):
            added.append((key, value))
            super().add_session_config_entry(key, value)

    monkeypatch.setattr(op.ort, "SessionOptions", Options)
    GeneralNER(TextCleanerConfig(ner_models=TEST_NER_MODELS, ner_model_revisions=TEST_NER_REVISIONS, **overrides))
    assert added == entries


def test_quantized_cache_dirs_do_not_collide():
    from sct.utils.onnx_pipeline import _quantized_dir

    assert _quantized_dir("org/model", None) == "org__model"  # 0.7.1 layout kept
    assert _quantized_dir("org/model", "abc123").startswith("org__model@")
    assert _quantized_dir("o/m", "release/v1") != _quantized_dir("o/m", "release__v1")
    assert _quantized_dir("a/b__c", None) != _quantized_dir("a__b/c", None)
    assert _quantized_dir("a__b", None) != _quantized_dir("a/b", None)


def test_revision_cache_dirs_differ_ignoring_case():
    from sct.utils.onnx_pipeline import _quantized_dir

    assert _quantized_dir("o/m", "Release").lower() != _quantized_dir("o/m", "release").lower()
    assert _quantized_dir("o/m", None) == "o__m"  # 0.7.1 layout kept
