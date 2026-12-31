"""ner_batch_size batches model calls; batched output equals unbatched output."""

import math
from dataclasses import replace

import pytest

from tests.helpers import FakeRunDetector, gliner_ner, set_cfg, windows_for, word_tokenizer
from sct.config import TextCleanerConfig
from sct.sct import TextCleaner
from sct.utils.anonymization_map import AnonymizationMap
from sct.utils.gliner_adapter import GLiNERAdapter
from sct.utils.ner import GeneralNER, ModelLoadError, _LoadedTokenModel
from tests.conftest import TEST_NER_MODELS, TEST_NER_REVISIONS
from types import SimpleNamespace

pytestmark = pytest.mark.usefixtures("keep_shared_models")
TAGS = ('PER', 'LOC', 'ORG', 'MISC')

DOCS = [
    "John Smith met Angela Merkel in Berlin to talk about Siemens.",
    "Jan de Vries woont in Amsterdam en werkt bij Philips in Eindhoven.",
    "Hans Müller wohnt in München und arbeitet für die Deutsche Bank.",
    "Marie Curie worked in Paris. " * 120,  # chunked into several windows
    "Barack Obama visited London.",
    "Pieter Jansen reist morgen met de trein van Utrecht naar Rotterdam. " * 40,
]


class _CountingSession:
    def __init__(self, session):
        self._session = session
        self.runs = 0

    def run(self, *args, **kwargs):
        self.runs += 1
        return self._session.run(*args, **kwargs)


@pytest.fixture(scope="module")
def onnx_ner():
    try:
        return GeneralNER(TextCleanerConfig(ner_models=TEST_NER_MODELS, ner_model_revisions=TEST_NER_REVISIONS,
                                            onnx_intra_op_threads=1))  # parallel test workers already fill the CPUs
    except ModelLoadError as e:
        if not isinstance(e.__cause__, OSError):  # download or network failure; anything else is a bug
            raise
        pytest.skip(f"NER models unavailable: {e}")


def test_onnx_batch_runs_once_per_slice(onnx_ner, monkeypatch):
    pipe = onnx_ner._loaded_models['ENGLISH'].pipeline
    counter = _CountingSession(pipe._session)
    monkeypatch.setattr(pipe, '_session', counter)
    monkeypatch.setattr(onnx_ner, 'cfg', replace(onnx_ner.cfg, ner_batch_size=4))
    monkeypatch.setattr(onnx_ner, 'min_token_length', 130)  # the shortest window that still gets the default overlap
    text = "Marie Curie worked in Paris. " * 50
    chunks = windows_for(onnx_ner, text)
    assert len(chunks) >= 5
    keys = onnx_ner._get_ensemble_keys('ENGLISH')
    batched = onnx_ner.ner_process_detailed(text, TAGS, 0.85, 'ENGLISH')
    # Both keys share one loaded model, so its slices run once, not once per key.
    assert len(keys) == 2
    assert counter.runs == math.ceil(len(chunks) / 4)
    # The windows give the same entities alone and in a batch.
    monkeypatch.setattr(onnx_ner, 'cfg', replace(onnx_ner.cfg, ner_batch_size=1))
    single = onnx_ner.ner_process_detailed(text, TAGS, 0.85, 'ENGLISH')
    assert batched.text == single.text != text
    assert [(f.entity.entity_type, f.entity.start, f.entity.end) for f in batched.findings] == \
           [(f.entity.entity_type, f.entity.start, f.entity.end) for f in single.findings]


@pytest.mark.parametrize("backend", ["onnx", "torch"])
def test_keys_on_one_pipeline_share_a_run_over_the_same_windows(backend):
    class Pipeline(FakeRunDetector):
        def __init__(self):
            super().__init__()
            self.calls = []

        def __call__(self, texts, batch_size=1, **_):
            self.calls.append(list(texts))
            return super().__call__(texts)

    def detect(english, multilingual, chunks, languages):
        ner = gliner_ner()
        set_cfg(ner, ner_backend=backend)
        ner._model_names = {}
        ner._ensemble_models = {"ENGLISH": ("ENGLISH", "MULTILINGUAL"), "DUTCH": ("MULTILINGUAL",)}
        ner._loaded_models = {"ENGLISH": _LoadedTokenModel(english, word_tokenizer),
                              "MULTILINGUAL": _LoadedTokenModel(multilingual, word_tokenizer)}
        return [[(item["word"], item["model"]) for item in found]
                for found in ner._detect(chunks, languages, ("PER",))]

    both_keys = [("Ann", "ENGLISH"), ("Ann", "MULTILINGUAL")]
    one, english, multilingual = Pipeline(), Pipeline(), Pipeline()
    assert detect(one, one, ["Ann"], ["ENGLISH"]) == [both_keys]
    assert detect(english, multilingual, ["Ann"], ["ENGLISH"]) == [both_keys]
    assert one.calls == english.calls == multilingual.calls == [["Ann"]]
    # Languages on different routes give the keys different windows: no shared run.
    mixed = Pipeline()
    assert detect(mixed, mixed, ["Bob", "Ann"], ["DUTCH", "ENGLISH"]) == [[("Bob", "MULTILINGUAL")], both_keys]
    assert mixed.calls == [["Bob", "Ann"], ["Ann"]]


def test_onnx_padded_batch_matches_unbatched(onnx_ner):
    pipe = onnx_ner._loaded_models['ENGLISH'].pipeline
    texts = [d[:200] for d in DOCS] + ["", "Berlin", "Angela Merkel and John Smith."]
    single = pipe(texts, batch_size=1)
    batched = pipe(texts, batch_size=8)
    assert len(batched) == len(texts)
    assert pipe(texts, batch_size=2, max_workers=4) == pipe(texts, batch_size=2)
    for one, many in zip(single, batched):
        assert [(e['entity_group'], e['start'], e['end'], e['word']) for e in one] == \
               [(e['entity_group'], e['start'], e['end'], e['word']) for e in many]
        for a, b in zip(one, many):
            assert abs(a['score'] - b['score']) <= 1e-5


def _cleaner(**overrides):
    cfg = TextCleanerConfig(
        check_statistical_model_processing=True,
        ner_models=TEST_NER_MODELS, ner_model_revisions=TEST_NER_REVISIONS,
        onnx_intra_op_threads=1,
        **overrides,
    )
    return TextCleaner(cfg, include_entities=True)


def _summary(result):
    findings = result.metadata['findings']
    return (
        result.lm_text, result.stat_text, result.language,
        [(f.entity.entity_type, f.entity.start, f.entity.end, f.entity.text) for f in findings],
    )


def test_process_batch_same_output_for_any_ner_batch_size(monkeypatch):
    people = ["John Smith", "Angela Merkel", "Barack Obama", "Marie Curie", "Pieter Jansen"]
    pairs = [(person, place) for person in people for place in ("Berlin", "Utrecht")]
    docs = [DOCS[0]] + [doc for doc in DOCS if len(doc) < 100] + [  # the first document repeats
        " ".join(f"{person} worked in {place} for many years." for person, place in pairs),
        " ".join(f"{person} reist morgen met de trein naar {place}." for person, place in pairs),
    ]

    def cleaner_for(size):
        # Propagation would fill in names from another window and hide one that got lost.
        cleaner = _cleaner(ner_batch_size=size, ner_propagate_masked=False)
        # Short windows: the long documents split into many, at a fraction of the tokens of full ones.
        cleaner.GeneralNER.min_token_length = 20
        pipe = cleaner.GeneralNER._loaded_models['ENGLISH'].pipeline
        counter = _CountingSession(pipe._session)
        monkeypatch.setattr(pipe, '_session', counter)
        return cleaner, counter

    expected = [_summary(r) for r in cleaner_for(1)[0].process_batch(docs)]
    assert all(row[3] for row in expected)  # the test model finds entities in every document
    runs = {}
    for size in (8, 32):
        cleaner, counter = cleaner_for(size)
        assert [_summary(r) for r in cleaner.process_batch(docs)] == expected
        runs[size] = counter.runs
        assert [_summary(r) for r in cleaner.process_batch(docs, max_workers=1)] == expected
        assert [_summary(cleaner.process(d)) for d in docs] == expected
    assert runs[8] > runs[32]  # distinct windows fill several batches of 8


def test_reversible_maps_stay_per_document_under_batching():
    docs = ["John Smith met Angela Merkel in Berlin.", "Barack Obama visited London."]
    results = _cleaner(ner_batch_size=8, replacement_mode='reversible').process_batch(docs)
    unbatched = _cleaner(ner_batch_size=1, replacement_mode='reversible').process_batch(docs)
    for result, single, doc in zip(results, unbatched, docs):
        anon_map = result.metadata['anon_map']
        assert result.lm_text == single.lm_text
        assert all(entry.original in doc for entry in anon_map.entries)
        assert anon_map.deanonymize(result.lm_text) == doc


def test_synthetic_is_consistent_within_each_document():
    docs = ["John Smith called. Later John Smith left.", "Angela Merkel met Angela Merkel."]
    results = _cleaner(ner_batch_size=8, replacement_mode='synthetic').process_batch(docs)
    first, second = (r.lm_text for r in results)
    assert "John Smith" not in first and "Angela Merkel" not in second
    left, right = first.split(" called. Later ")
    assert right == left + " left."


def test_gliner_gets_one_batched_call_under_its_lock():
    calls = []

    class FakeGLiNER:
        max_context_length = 512
        labels = ["person"]
        label_map = {"person": "PER"}

        def __call__(self, texts, batch_size=1):
            calls.append((list(texts), batch_size, ner._get_lock('gliner').locked()))
            return [[] for _ in texts]

    ner = gliner_ner(detector=FakeGLiNER())
    set_cfg(ner, ner_batch_size=16)
    ner.tokenizer = None
    results = ner.ner_process_batch_detailed(["Ann here.", "Bob there.", "Cy."], [None] * 3, TAGS)
    assert [r.text for r in results] == ["Ann here.", "Bob there.", "Cy."]
    assert calls == [(["Ann here.", "Bob there.", "Cy."], 16, True)]


class _FakeGLiNERModel:
    def __init__(self, bi_encoder):
        self.calls = []
        if bi_encoder:
            self.encode_labels = lambda labels, batch_size=8: "emb"

    def _hits(self, text):
        return [{'label': 'person', 'score': 0.9, 'text': text[:3], 'start': 0, 'end': 3}]

    def inference(self, texts, labels, threshold=0.5, batch_size=8):
        self.calls.append(('inference', len(texts), batch_size))
        return [self._hits(t) for t in texts]

    def predict_entities(self, text, labels, threshold=0.5):
        self.calls.append(('predict_entities', 1, None))
        return self._hits(text)

    def batch_predict_with_embeds(self, texts, embeds, labels, threshold=0.5, batch_size=8):
        self.calls.append(('with_embeds', len(texts), batch_size))
        return [self._hits(t) for t in texts]


@pytest.mark.parametrize("bi_encoder", [False, True])
def test_gliner_adapter_batches_only_when_asked(bi_encoder):
    adapter = object.__new__(GLiNERAdapter)
    adapter.model = _FakeGLiNERModel(bi_encoder)
    adapter.model_id = 'fake'
    adapter.variant = 'gliner'
    adapter.labels = ['person']
    adapter.label_map = {'person': 'PER'}
    adapter.label_descriptions = None
    adapter.threshold = 0.4
    adapter._is_bi_encoder = bi_encoder
    adapter._label_embeddings = None
    adapter._cached_labels_key = None
    texts = ["Ann one", "Bob two", "Cyd three"]

    batched = adapter(texts, batch_size=8)
    batched_calls, adapter.model.calls = adapter.model.calls, []
    single = adapter(texts)

    assert batched == single
    assert [r[0]['word'] for r in batched] == ["Ann", "Bob", "Cyd"]
    name = 'with_embeds' if bi_encoder else 'inference'
    assert batched_calls == [(name, 3, 8)]
    assert len(adapter.model.calls) == 3  # batch_size=1 keeps one call per text


def test_fixed_batch_one_model_runs_one_row_per_call():
    from sct.utils.onnx_pipeline import ONNXNERPipeline, TokenizerWrapper
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "John": 1, "Smith": 2}, unk_token="[UNK]"))  # noqa: S106
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    rows = []

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name=n, shape=[1, "sequence"])
                    for n in ("input_ids", "attention_mask")]

        def run(self, _, feeds):
            rows.append(feeds["input_ids"].shape[0])
            assert feeds["input_ids"].shape[0] == 1, "fixed batch dimension"
            import numpy as np
            return [np.zeros((1, feeds["input_ids"].shape[1], 2), dtype=np.float32)]

    pipe = ONNXNERPipeline(Session(), TokenizerWrapper(tok, 512), {0: "O", 1: "B-PER"})
    assert pipe(["John", "Smith", "John Smith"], batch_size=8) == [[], [], []]
    assert rows == [1, 1, 1]


def test_synthetic_value_shared_between_regex_and_ner_stages(monkeypatch):

    text = "Call 2025550147 or _2025550147_."
    outputs = []
    for size in (1, 8):
        cleaner = _cleaner(ner_batch_size=size, replacement_mode="synthetic")

        def detect(chunks, *args, **kwargs):
            return [
                [{"entity_group": "PHONE_NUMBER", "score": 0.99, "word": "2025550147",
                  "start": i, "end": i + 10, "key": f"{i}:{i + 10}"}]
                if (i := chunk.find("2025550147")) != -1 else []
                for chunk in chunks
            ]

        monkeypatch.setattr(cleaner.GeneralNER, "_detect", detect)
        outputs.append(cleaner.process(text).lm_text)
    assert "2025550147" not in outputs[1]
    assert outputs[1] == outputs[0]


def _spy_windows(ner, monkeypatch):
    """Record the windows of each model call that *ner* makes."""
    calls, detect = [], ner._detect

    def spy(chunks, *args, **kwargs):
        calls.append(list(chunks))
        return detect(chunks, *args, **kwargs)
    monkeypatch.setattr(ner, "_detect", spy)
    return calls


def test_repeated_windows_reach_the_models_once(monkeypatch):
    ner = gliner_ner()
    calls = _spy_windows(ner, monkeypatch)
    texts = ["王小明 called", "nothing here", "王小明 called", "王小明 called"]
    results = ner.ner_process_batch_detailed(texts, ["ENGLISH"] * 4)
    assert calls == [["王小明 called", "nothing here"]]
    assert [r.text for r in results] == ["<PERSON> called", "nothing here", "<PERSON> called", "<PERSON> called"]


def test_repeated_windows_keep_one_call_per_model_route(monkeypatch):
    ner = gliner_ner()
    monkeypatch.setattr(ner, "_window_keys", {"DUTCH": ["DUTCH"], "POLISH": ["ENGLISH"], "CZECH": ["ENGLISH"]}.get)
    calls = _spy_windows(ner, monkeypatch)
    ner.ner_process_batch_detailed(["王小明"] * 3, ["DUTCH", "POLISH", "CZECH"])
    assert calls == [["王小明", "王小明"]]  # the two languages on one route share their window


def test_repeated_rows_keep_their_own_reversible_map():
    ner = gliner_ner(mode="reversible")
    maps = [AnonymizationMap() for _ in range(3)]
    results = ner.ner_process_batch_detailed(["王小明 called"] * 3, ["ENGLISH"] * 3, anon_maps=maps)
    assert [m.deanonymize(r.text) for m, r in zip(maps, results)] == ["王小明 called"] * 3
    assert [len(m.entries) for m in maps] == [1, 1, 1]
