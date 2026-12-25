"""Live cleaners share one loaded ONNX model per commit and session settings."""

import gc
import os
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest

from sct.config import TextCleanerConfig
from sct.utils import ner as ner_module
from sct.utils.ner import GeneralNER, ModelLoadError

COMMIT = "a" * 40


class _FakeTok:
    max_len_single_sentence = 510


class _FakePipe:
    def __init__(self):
        self._session = object()


@pytest.fixture
def loads(monkeypatch):
    """Settings of every model load, with a fake loader."""
    calls = []

    def fake_load(model_name, **options):
        calls.append(options)
        time.sleep(0.02)  # lets a second thread arrive while this one loads
        return _FakePipe(), _FakeTok()

    monkeypatch.setattr("sct.utils.onnx_pipeline.load_onnx_ner_model", fake_load)
    monkeypatch.setattr(ner_module, "_SHARED_MODELS", weakref.WeakValueDictionary())
    monkeypatch.setattr(ner_module, "_SHARED_LOCKS", {})
    return calls


def _ner(revision=COMMIT, **settings):
    keys = ("ENGLISH", "MULTILINGUAL")
    return GeneralNER(TextCleanerConfig(**{
        "ner_models": dict.fromkeys(keys, "org/m"),
        "ner_model_revisions": dict.fromkeys(keys, revision) if revision else None,
        "ner_device": "cpu", **settings}))


def _pipe(ner):
    return ner._loaded_models["ENGLISH"].pipeline


def test_shared_model_outlives_one_cleaner_and_goes_with_the_last(loads):
    first, second = _ner(), _ner()
    assert len(loads) == 1
    assert _pipe(first) is _pipe(second)
    del first
    gc.collect()
    assert _pipe(second)._session is not None  # dropping one cleaner must not break the other
    model = weakref.ref(_pipe(second))
    del second
    gc.collect()
    assert model() is None
    third = _ner()
    assert len(loads) == 2 and _pipe(third) is not None


@pytest.mark.parametrize("settings", [
    {"revision": "b" * 40},
    {"onnx_intra_op_threads": 1},
    {"onnx_inter_op_threads": 1},
    {"onnx_allow_spinning": False},
    {"ner_device": "cuda"},
    {"cuda_device_id": 1},
    {"onnx_cuda_provider_options": {"gpu_mem_limit": 1}},
    {"onnx_share_models": False},
])
def test_other_settings_load_their_own_model(loads, settings):
    first, second = _ner(), _ner(**settings)
    assert len(loads) == 2
    assert _pipe(first) is not _pipe(second)


@pytest.mark.parametrize("revision", [None, "main", "v1.0", "a" * 7])
def test_revision_that_can_move_is_not_shared(loads, revision):
    first, second = _ner(revision), _ner(revision)
    assert len(loads) == 2
    assert _pipe(first) is not _pipe(second)


def test_threads_building_cleaners_load_once(loads):
    with ThreadPoolExecutor(max_workers=4) as pool:
        cleaners = list(pool.map(lambda _: _ner(), range(4)))
    assert len(loads) == 1
    assert len({id(_pipe(ner)) for ner in cleaners}) == 1


def test_failed_load_is_retried(loads, monkeypatch):
    with monkeypatch.context() as patch:
        def broken(*args, **kwargs):
            raise OSError("no network")
        patch.setattr("sct.utils.onnx_pipeline.load_onnx_ner_model", broken)
        with pytest.raises(ModelLoadError):
            _ner()
    ner = _ner()
    assert len(loads) == 1 and _pipe(ner) is not None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_forked_child_loads_its_own_model(loads):
    ner = _ner()
    lock, = ner_module._SHARED_LOCKS.values()
    with lock:  # another thread is loading at fork time
        pid = os.fork()
        if pid == 0:  # pragma: no cover - child
            free = not any(held.locked() for held in ner_module._SHARED_LOCKS.values())
            own = free and _pipe(_ner()) is not _pipe(ner)
            os._exit(0 if own and any(pinned is ner for pinned in ner_module._FORK_PINNED) else 1)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0


def test_sharing_is_not_part_of_the_run_digest():
    states = [TextCleanerConfig(onnx_share_models=share)._plain_state(omit_defaults_for_digest=True)
              for share in (True, False)]
    assert states[0] == states[1]
