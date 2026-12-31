"""Shared test constants and fixtures."""

import gc

import pytest

from sct.config import DEFAULT_TORCH_NER_MODELS, LANG_KEYS
from sct.utils.ner import _LIVE_NER, _SHARED_MODELS

# Lightweight ONNX test model shared by all NER tests (never production 7GB models)
TEST_NER_MODELS = {k: "protectai/bert-base-NER-onnx" for k in LANG_KEYS}
TEST_NER_REVISIONS = {k: "84d28ab2bc28401b4353b26033eb043c8c8a0739" for k in LANG_KEYS}
TEST_TORCH_NER_MODELS = {k: "dslim/bert-base-NER" for k in DEFAULT_TORCH_NER_MODELS}  # small torch twin


def pytest_collection_modifyitems(items):
    # shortcut: marks whole modules, so -m "not needs_model" skips some weight-free tests; mark per test if that subset matters
    for item in items:
        module = getattr(item, "module", None)
        if hasattr(module, "TEST_NER_MODELS") or hasattr(module, "TEST_TORCH_NER_MODELS"):
            item.add_marker("needs_model")


def pytest_collection_finish():
    """Leave the imported modules out of later collections: every dropped GeneralNER, also a fake one, runs one."""
    gc.collect()
    gc.freeze()


@pytest.fixture(scope="module")
def _kept_models():
    return []


@pytest.fixture
def keep_shared_models(_kept_models):
    """Keep the ONNX models a test loaded until its module ends, so the next cleaner shares them like in one process.

    Not for modules that replace the model loader: a later test would get the kept model instead of its fake."""
    yield
    _kept_models[:] = _SHARED_MODELS.values()


@pytest.fixture(autouse=True)
def _free_dropped_models():
    """Collect a test's models right after it: cleaners sit in reference cycles, and each holds about 500 MB."""
    before = len(_LIVE_NER)
    yield
    if len(_LIVE_NER) > before:
        gc.collect()
