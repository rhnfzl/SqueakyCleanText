"""Shared test constants and fixtures."""

import gc

import pytest

from sct.config import DEFAULT_TORCH_NER_MODELS, LANG_KEYS
from sct.utils import ner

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
def keep_shared_models():
    """Hold the ONNX models that cleaners share until the module ends, not only while one cleaner lives: each
    load takes about half a second. Not for modules that replace the loader, as a fake would be shared too."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ner, "_SHARED_MODELS", {})
        yield


@pytest.fixture(autouse=True)
def _free_dropped_models():
    """Collect a test's models right after it: cleaners sit in reference cycles, and each holds about 500 MB."""
    before = len(ner._LIVE_NER)
    yield
    if len(ner._LIVE_NER) > before:
        gc.collect()
