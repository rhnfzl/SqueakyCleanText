import json
from dataclasses import replace
from types import MappingProxyType

import pytest

from sct import TextCleaner, TextCleanerConfig
from sct.adapters import (
    RAGChunk,
    StructuredResult,
    process_dataframe,
    process_json,
    process_rag_chunks,
)
from sct.privacy import DetectedEntity, EntityFinding, NERProcessingResult
from sct.signals import PUBLIC_VIEW_KEYS
from sct.utils.process_result import ProcessResult


def _regex_cleaner():
    return TextCleaner(cfg=TextCleanerConfig(
        check_ner_process=False,
        check_detect_language=False,
        check_statistical_model_processing=False,
    ))


def test_process_json_preserves_structure_and_non_text_values():
    source = {
        "user": {
            "email": "maria@example.com",
            "age": 42,
        },
        "messages": ["Call +1-202-555-0147", None],
    }

    result = process_json(_regex_cleaner(), source)

    assert result.value == {
        "user": {"email": "<EMAIL>", "age": 42},
        "messages": ["Call <PHONE>", None],
    }
    assert source["user"]["email"] == "maria@example.com"


def test_process_json_masks_tuples_and_mappings():
    source = MappingProxyType({
        "pair": ("maria@example.com", ("Call +1-202-555-0147", 1)),
        "nested": MappingProxyType({"maria@example.com": "maria@example.com"}),
    })

    result = process_json(_regex_cleaner(), source)

    assert result.value == {
        "pair": ["<EMAIL>", ["Call <PHONE>", 1]],
        "nested": {"<EMAIL>": "<EMAIL>"},
    }
    assert type(result.value) is dict and type(result.value["nested"]) is dict
    assert result.signals["pii_types"] == {"EMAIL": 3, "PHONE": 1} and result.sensitive
    json.dumps(result.value)


def test_process_json_masks_strings_in_tuple_keys():
    source = {("maria@example.com", 1, ("Call +1-202-555-0147",)): "plain", (1, 2): 3}

    result = process_json(_regex_cleaner(), source)

    assert result.value[("<EMAIL>", 1, ("Call <PHONE>",))]
    assert result.value[(1, 2)] == 3
    assert result.signals["pii_types"] == {"EMAIL": 1, "PHONE": 1} and result.sensitive


def test_process_json_tuple_keys_follow_key_mode_and_uniqueness():
    source = {("maria@example.com", 1): 1}
    off = TextCleaner(cfg=replace(_regex_cleaner().cfg, json_key_cleaning="off"))
    assert process_json(off, source).value == source

    with pytest.raises(ValueError, match="duplicate key"):
        process_json(_regex_cleaner(), {("a@example.com",): 1, ("b@example.com",): 2})


def test_process_rag_chunks_masks_tuple_metadata_keys():
    chunk = RAGChunk(id="1", text="plain text", metadata={("maria@example.com",): 1})
    processed = process_rag_chunks(_regex_cleaner(), [chunk])[0]
    assert processed.metadata[("<EMAIL>",)] == 1 and processed.sensitive


def test_process_rag_chunks_masks_tuple_metadata():
    chunk = RAGChunk(id="1", text="plain text", metadata={"authors": ("maria@example.com",)})
    processed = process_rag_chunks(_regex_cleaner(), [chunk])[0]
    assert processed.metadata["authors"] == ["<EMAIL>"] and processed.sensitive


def test_process_json_cleans_string_keys():
    result = process_json(
        _regex_cleaner(),
        {"maria@example.com": "owner"},
    )

    assert result.value == {"<EMAIL>": "owner"}


def test_structured_adapters_reject_reversible_mode_without_map_contract():
    cleaner = TextCleaner(cfg=TextCleanerConfig(
        replacement_mode="reversible",
        check_ner_process=False,
    ))

    with pytest.raises(ValueError, match="do not support reversible mode"):
        process_json(cleaner, {"email": "maria@example.com"})


def test_process_rag_chunks_adds_sensitivity_metadata():
    chunks = [
        RAGChunk(id="one", text="Email maria@example.com", metadata={"source": "a"}),
        RAGChunk(id="two", text="No contacts here", metadata={"source": "b"}),
        RAGChunk(id="three", text="Café", metadata={"source": "c"}),
    ]

    results = process_rag_chunks(_regex_cleaner(), chunks)

    assert results[0].text == "Email <EMAIL>"
    assert results[0].metadata["sensitive"] is True
    assert results[0].metadata["source"] == "a"
    assert results[1].metadata["sensitive"] is False
    assert results[2].metadata["sensitive"] is False


def test_process_dataframe_copies_and_processes_selected_columns():
    pd = pytest.importorskip("pandas")
    source = pd.DataFrame({"body": ["Email a@example.com"], "label": ["keep@example.com"]})

    result = process_dataframe(_regex_cleaner(), source, columns=("body",))

    assert result.frame.at[0, "body"] == "Email <EMAIL>"
    assert result.frame.at[0, "label"] == "keep@example.com"
    assert source.at[0, "body"] == "Email a@example.com"


def test_process_dataframe_cleans_duplicate_row_and_column_labels():
    pd = pytest.importorskip("pandas")
    rows = pd.DataFrame({"text": ["a@example.com", "b@example.com"]}, index=[0, 0])
    cols = pd.DataFrame([["a@example.com", "b@example.com"]], columns=["text", "text"])

    assert list(process_dataframe(_regex_cleaner(), rows, columns=("text",)).frame["text"]) == [
        "<EMAIL>", "<EMAIL>"]
    assert process_dataframe(_regex_cleaner(), cols, columns=("text",)).frame.values.tolist() == [
        ["<EMAIL>", "<EMAIL>"]]


def test_sensitive_counts_markers_already_in_source():
    from sct.adapters import is_sensitive_result

    cleaner = TextCleaner(cfg=TextCleanerConfig(
        check_replace_html=False,
        check_ner_process=False,
        check_detect_language=False,
        check_statistical_model_processing=False,
    ))
    source = "<EMAIL> alice@example.com"

    result = cleaner.process(source)

    assert result.lm_text == "<EMAIL> <EMAIL>"
    assert is_sensitive_result(result) is True
    assert is_sensitive_result(cleaner.process("<EMAIL> only")) is False


def test_sensitive_from_entity_counts_not_markers():
    from types import SimpleNamespace

    from sct.adapters import is_sensitive_result

    # NER output as observed with ONNX models; no model download here.
    found = SimpleNamespace(
        language=None,
        lm_text="<PERSON>",
        metadata={"regex_counts": {}, "entity_counts": {"PERSON": {"count": 1, "chars": 5}}},
    )
    assert is_sensitive_result(found) is True
    assert is_sensitive_result(SimpleNamespace(language=None, lm_text="<PERSON>", metadata=None)) is False


def test_process_json_keys_get_pii_steps_only_by_default():
    # The library default drops isolated letters and ASCII-folds; that used to
    # turn {"b": 1, "c": 2} into two "" keys (duplicate-key error) and fold keys.
    source = {"b": 1, "c": 2, "München 日本語": "x", "to maria@example.com": "k"}

    result = process_json(_regex_cleaner(), source)

    assert list(result.value) == ["b", "c", "München 日本語", "to <EMAIL>"]
    assert result.signals["regex_counts"]["EMAIL"]["count"] == 1


def test_process_json_key_cleaning_full_and_off():
    def cleaner(mode):
        return TextCleaner(cfg=TextCleanerConfig(
            check_ner_process=False,
            check_detect_language=False,
            check_statistical_model_processing=False,
            json_key_cleaning=mode,
        ))

    with pytest.raises(ValueError, match="duplicate key"):
        process_json(cleaner("full"), {"b": 1, "c": 2})
    off = process_json(cleaner("off"), {"to maria@example.com": "k"})
    assert off.value == {"to maria@example.com": ""}
    with pytest.raises(ValueError, match="json_key_cleaning"):
        TextCleanerConfig(json_key_cleaning="raw")


class _StubNerCleaner:
    """Reports *backend* for values; its key view has NER off, as the real cleaner's does."""

    cfg = TextCleanerConfig(check_ner_process=False)

    def __init__(self, backend):
        self.backend = backend

    def _with_config(self, cfg):
        return _StubNerCleaner(None)

    def process(self, text):
        return ProcessResult(text, None, None, metadata={
            "source_chars": len(text), "provenance": {"backend": self.backend},
        })


def test_process_json_key_view_does_not_report_ner_off():
    on = process_json(_StubNerCleaner("onnx"), {"k": "some text"})
    assert "ner_off" not in on.signals["warnings"]

    off = process_json(_StubNerCleaner(None), {"k": "some text"})
    assert "ner_off" in off.signals["warnings"]


def test_structured_result_default_signals_has_every_key():
    signals = StructuredResult(1, (), False).signals

    assert signals["sensitive"] is False
    assert tuple(signals) == PUBLIC_VIEW_KEYS


def _record_batches(monkeypatch):
    """The texts of every process_batch call; process() makes one call per text."""
    calls = []
    process_batch = TextCleaner.process_batch

    def recorded(self, texts, *args, **kwargs):
        calls.append(list(texts))
        return process_batch(self, texts, *args, **kwargs)

    monkeypatch.setattr(TextCleaner, "process_batch", recorded)
    return calls


# Each returns (cleaned texts, [(position, finding)]) for the strings in *values*.
def _json_texts(cleaner, values):
    result = process_json(cleaner, values)
    return result.value, [(f.path[0], f.finding) for f in result.findings]


def _rag_texts(cleaner, values):
    chunks = process_rag_chunks(cleaner, (RAGChunk(str(i), value, {}) for i, value in enumerate(values)))
    return [c.text for c in chunks], [(i, f) for i, c in enumerate(chunks) for f in c.findings]


def _frame_texts(cleaner, values):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"text": pd.Series(values, dtype=object)})
    result = process_dataframe(cleaner, frame, columns="text")
    return list(result.frame["text"]), [(f.path[0], f.finding) for f in result.findings]


ADAPTERS = pytest.mark.parametrize("run", [_json_texts, _rag_texts, _frame_texts])


@ADAPTERS
def test_adapters_clean_distinct_texts_in_batches(monkeypatch, run):
    monkeypatch.setattr("sct.adapters._BATCH_TEXTS", 2)
    values = ["a@example.com", "Call +1-202-555-0147", "", "Call +1-202-555-0147", "plain"]
    calls = _record_batches(monkeypatch)

    texts, _ = run(_regex_cleaner(), values)

    assert texts == ["<EMAIL>", "Call <PHONE>", "", "Call <PHONE>", "plain"]
    assert max(map(len, calls)) == 2  # never more than one slice at a time


@ADAPTERS
def test_adapters_clean_a_long_text_alone(monkeypatch, run):
    long = "word " * 200
    calls = _record_batches(monkeypatch)

    run(_regex_cleaner(), ["short", long, "plain", long])

    assert [call for call in calls if call != [""]] == [["short", "plain"], [long]]


class _OneNameNer:
    """Finds "John" without a model and records how many texts each call gets."""

    device = "cpu"

    def __init__(self):
        self.calls = []

    def uses_fallback_models(self, language):
        return False

    def models_for(self, language):
        return []

    def ner_process_batch_detailed(self, texts, languages, **kwargs):
        self.calls.append(len(texts))
        finding = EntityFinding(DetectedEntity("PERSON", 0.9, "John", 0, 4), "placeholder", "policy-rule")
        return [NERProcessingResult(text.replace("John", "<PERSON>"), (finding,) if "John" in text else ())
                for text in texts]


@ADAPTERS
def test_adapters_run_ner_once_and_report_findings_per_occurrence(run):
    cleaner = TextCleaner(_regex_cleaner().cfg, include_entities=True)
    cleaner.GeneralNER = _OneNameNer()

    texts, findings = run(cleaner, ["John called", "plain", "John called"])

    assert texts == ["<PERSON> called", "plain", "<PERSON> called"]
    assert [(i, f.entity.text) for i, f in findings] == [(0, "John"), (2, "John")]
    assert max(cleaner.GeneralNER.calls) == 2 and sum(cleaner.GeneralNER.calls) == 2


@pytest.mark.parametrize("run", [_json_texts, _frame_texts])
def test_adapters_skip_missing_and_non_string_values(monkeypatch, run):
    calls = _record_batches(monkeypatch)

    texts, _ = run(_regex_cleaner(), ["a@example.com", None, 7, "a@example.com", True])

    assert texts == ["<EMAIL>", None, 7, "<EMAIL>", True]
    assert calls == [["a@example.com"]]


@ADAPTERS
@pytest.mark.parametrize("per_document", [True, False])
def test_adapters_keep_the_fakes_of_a_process_loop(run, per_document):
    pytest.importorskip("faker")
    cfg = replace(_regex_cleaner().cfg, replacement_mode="synthetic", synthetic_per_document=per_document)
    values = ["b@example.com", "a@example.com", "b@example.com"]
    loop = TextCleaner(cfg)

    texts, _ = run(TextCleaner(cfg), values)

    assert texts == [loop.process(value).lm_text for value in values]
    assert (texts[0] == texts[2]) is per_document


@ADAPTERS
def test_adapters_call_user_code_once_per_text(run):
    values = ["a@example.com", "plain", "a@example.com"]
    metrics, steps = [], []

    run(TextCleaner(_regex_cleaner().cfg, metrics_callback=metrics.append), values)
    run(TextCleaner(replace(_regex_cleaner().cfg, custom_pipeline_steps=(
        lambda text: steps.append(text) or text,))), values)

    assert len(metrics) == 3
    assert steps == ["<EMAIL>", "plain", "<EMAIL>"]


@ADAPTERS
def test_adapters_keep_an_overridden_process_batch(run):
    calls = []

    class Recording(TextCleaner):
        def process_batch(self, texts):
            calls.append(texts)
            return super().process_batch(texts)

    texts, _ = run(Recording(_regex_cleaner().cfg), ["a@example.com", "plain", "a@example.com"])

    assert texts == ["<EMAIL>", "plain", "<EMAIL>"]
    assert [call for call in calls if call != [""]] == [["a@example.com"], ["plain"], ["a@example.com"]]


@pytest.mark.parametrize("mode", ["legacy", "unified"])
def test_process_json_cleans_each_distinct_key_once(monkeypatch, mode):
    cleaner = TextCleaner(replace(_regex_cleaner().cfg, pii_processing=mode))
    calls = _record_batches(monkeypatch)

    result = process_json(cleaner, [{"to maria@example.com": i} for i in range(3)])

    assert result.value == [{"to <EMAIL>": i} for i in range(3)]
    assert calls == [["to maria@example.com"]]
    assert result.signals["pii_types"] == {"EMAIL": 3}
    if mode == "unified":  # each key keeps findings of its own
        first, second, _ = (f.finding for f in result.findings_v2)
        assert first == second and first["source_ranges"][0] is not second["source_ranges"][0]


def test_process_json_keys_keep_their_order_dependent_fakes_and_metrics():
    pytest.importorskip("faker")
    cfg = _regex_cleaner().cfg
    source = [{"maria@example.com": 1}, {"maria@example.com": 2}]
    metrics = []

    process_json(TextCleaner(cfg, metrics_callback=metrics.append), source)
    fakes = process_json(TextCleaner(replace(
        cfg, replacement_mode="synthetic", synthetic_per_document=False)), source).value

    assert len(metrics) == 2
    assert list(fakes[0]) != list(fakes[1])
