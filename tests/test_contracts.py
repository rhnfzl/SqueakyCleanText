import threading
import time

import pytest

from tests.helpers import bare_ner, set_cfg, set_policy
from sct import EntityRule, PrivacyPolicy, TextCleaner, TextCleanerConfig
from sct.sct import _KEY
from sct.utils.ner import GeneralNER, ModelLoadError


def test_process_batch_uses_max_workers_as_concurrency_limit():
    lock = threading.Lock()
    active = 0
    max_active = 0

    def observe_concurrency(text):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.01)
        with lock:
            active -= 1
        return text

    cleaner = TextCleaner(cfg=TextCleanerConfig(
        check_ner_process=False,
        check_detect_language=False,
        check_statistical_model_processing=False,
        custom_pipeline_steps=(observe_concurrency,),
    ))

    results = cleaner.process_batch(["one", "two", "three"], max_workers=1)

    assert [result.lm_text for result in results] == ["one", "two", "three"]
    assert max_active == 1


def test_presidio_backend_uses_detected_language():
    calls = []

    class FakeAnalyzer:
        def analyze(self, *, text, language):
            calls.append((text, language))
            return []

    ner = bare_ner()
    set_cfg(ner, ner_backend="presidio_gliner")
    ner._analyzer = FakeAnalyzer()
    policy = PrivacyPolicy(
        name="strict",
        version="1",
        rules={"PERSON": EntityRule()},
    )

    set_policy(ner, policy)
    ner.ner_process_detailed(
        "Piet woont hier.",
        positional_tags=("PER",),
        language="DUTCH",
    )

    assert calls == [("Piet woont hier.", "nl")]

    # A detected language the analyzer has no NLP engine for falls back to English.
    FakeAnalyzer.supported_languages = ["en", "nl"]
    ner.ner_process_detailed(
        "Namaste.", positional_tags=("PER",), language="HINDI",
    )
    assert calls[-1] == ("Namaste.", "en")


def test_gliclass_onnx_rejects_unsupported_configuration():
    with pytest.raises(ValueError, match="GLiClass ONNX is not supported"):
        TextCleanerConfig(gliclass_onnx=True)


def test_default_onnx_models_have_pinned_revisions():
    revisions = TextCleanerConfig().ner_model_revisions

    assert set(revisions) >= {
        "ENGLISH", "DUTCH", "GERMAN", "SPANISH", "MULTILINGUAL"
    }
    assert all(len(revision) == 40 for revision in revisions.values())


def test_explicit_default_gliclass_model_keeps_pinned_revision():
    config = TextCleanerConfig(
        gliclass_model="knowledgator/gliclass-edge-v3.0",
    )

    assert config.gliclass_revision == (
        "df03993a2ed98e5e4a0d2dd7efbbd105abe874cf"
    )


def test_reversible_mode_rejects_unmapped_fuzzy_date_replacement():
    with pytest.raises(ValueError, match="fuzzy date replacement"):
        TextCleanerConfig(
            replacement_mode="reversible",
            check_fuzzy_replace_dates=True,
        )


def _no_ner_cleaner():
    return TextCleaner(cfg=TextCleanerConfig(
        check_ner_process=False,
        check_detect_language=False,
        check_statistical_model_processing=False,
    ))


def test_process_batch_rejects_plain_str_but_keeps_empty():
    cleaner = _no_ner_cleaner()

    with pytest.raises(ValueError, match="list of strings"):
        cleaner.process_batch("text")
    assert cleaner.process_batch("") == []


def test_blank_input_has_classes_key_when_classifying():
    cleaner = _no_ner_cleaner()
    assert "classes" not in cleaner.process("  ").metadata

    cleaner._gliclass = object()
    assert cleaner.process("  ").metadata["classes"] == []


@pytest.mark.parametrize("backend, target", [
    ("gliner", "sct.utils.gliner_adapter.GLiNERAdapter"),
    ("presidio_gliner", "sct.utils.ner.GeneralNER._init_presidio_gliner"),
])
@pytest.mark.parametrize("raised, expected", [(OSError, ModelLoadError), (ImportError, ImportError)])
def test_gliner_and_presidio_construction_errors(monkeypatch, backend, target, raised, expected):
    def fail(*_args, **_kwargs):
        raise raised("no weights")
    monkeypatch.setattr(target, fail)
    with pytest.raises(expected, match="no weights"):
        GeneralNER(TextCleanerConfig(ner_backend=backend, gliner_model="x/y"))


def test_protected_key_pattern_stays_the_same():
    assert _KEY.pattern == "\U00100000[\U000F0000-\U0010FFFF]\U00100001"


def _plain_cleaner():
    return TextCleaner(cfg=TextCleanerConfig(
        check_ner_process=False,
        check_detect_language=False,
        check_statistical_model_processing=False,
    ))


def test_process_batch_rejects_nonpositive_worker_limit():
    cleaner = _plain_cleaner()
    with pytest.raises(ValueError, match="max_workers"):
        cleaner.process_batch(["one"], max_workers=0)
