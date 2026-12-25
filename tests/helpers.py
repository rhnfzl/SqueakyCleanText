"""Helpers shared by test modules: fake NER detectors and tokenizers, and a GeneralNER built without models."""

import asyncio
import re
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

from presidio_anonymizer import AnonymizerEngine

from sct.config import GLINER_BACKENDS, TextCleanerConfig
from sct.utils.ner import GeneralNER, _LoadedTokenModel


def assert_near_linear(run, make, n, factor=8, repeats=3):
    """Fail when ``run(make(n))`` grows faster than linear from size ``n // factor`` to ``n``.

    Compares CPU times, so waiting for a core on a loaded runner does not count. Noise only adds time, so the
    first run within the limit is enough; a failure needs *repeats* runs, compared best of each. The large size
    runs first, so one-time set-up never makes the small one look slow.
    The limit is three times the linear ratio, well below the quadratic ``factor ** 2``; tiny runs
    count as 5 ms against timer noise.
    """
    def cpu(data):
        start = time.process_time()
        run(data)
        return time.process_time() - start

    small_data, large_data = make(n // factor), make(n)
    small = large = float("inf")
    for _ in range(repeats):
        large, small = min(large, cpu(large_data)), min(small, cpu(small_data))
        if large < 3 * factor * max(small, 0.005):
            return
    raise AssertionError(f"{small=:.4f}s {large=:.4f}s for sizes {n // factor}, {n}")


def bare_ner():
    """GeneralNER skipping __init__, with a default config and no collaborators."""
    ner = object.__new__(GeneralNER)
    ner.cfg = TextCleanerConfig()
    ner._allow_regex = None
    ner._synthetic_replacer = None
    ner._regex_markers = ()
    ner._privacy_policy = None
    ner._engine = None
    ner._loaded_models = {}
    return ner


def set_cfg(ner, **fields):
    """Change config fields of *ner*; a GLiNER backend gets the model name the config requires."""
    if fields.get("ner_backend") in GLINER_BACKENDS:
        fields.setdefault("gliner_model", "fake/gliner")
    ner.cfg = replace(ner.cfg, **fields)


class FakeGLiNER:
    """Finds every occurrence of NAMES in a chunk, like a perfect detector."""

    max_context_length = 100  # -> 90 tokens -> 180-char chunks
    labels = ["person"]
    label_map = {"person": "PER"}
    names = ("王小明", "राहुल", "ரவி")

    def __call__(self, texts, batch_size=1):
        out = []
        for text in texts:
            found = []
            for name in self.names:
                start = text.find(name)
                while start != -1:
                    found.append({"entity_group": "PER", "score": 0.99, "word": name,
                                  "start": start, "end": start + len(name)})
                    start = text.find(name, start + 1)
            out.append(found)
        return out


def gliner_ner(mode="placeholder", detector=None):
    """GeneralNER on the GLiNER path with a fake *detector* and no models."""
    ner = bare_ner()
    set_cfg(ner, ner_backend="gliner")
    ner._gliner_pipe = detector or FakeGLiNER()
    set_cfg(ner, replacement_mode=mode)
    ner._synthetic_replacer = None
    ner._inference_locks = {}
    ner._locks_lock = threading.Lock()
    ner._ensemble_models = {}
    ner._ensemble_default_keys = ()
    ner.tokenizer = None
    return ner


def word_tokenizer(text, **kwargs):
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    return SimpleNamespace(input_ids=spans, offset_mapping=spans)


class FakeRunDetector(FakeGLiNER):
    """Tags capitalised words as PER; with min_words=2 only runs of two or more."""

    def __init__(self, min_words=1):
        self.pattern = re.compile(rf"[A-Z][a-z]+(?: [A-Z][a-z]+){{{min_words - 1},}}")

    def __call__(self, texts, batch_size=1):
        return [
            [{"entity_group": "PER", "score": 0.99, "word": m.group(),
              "start": m.start(), "end": m.end()} for m in self.pattern.finditer(text)]
            for text in texts
        ]


def word_ner(overlap, detector, budget=12, mode="placeholder"):
    ner = gliner_ner(mode, detector)
    ner.tokenizer = word_tokenizer
    ner.min_token_length = budget
    set_cfg(ner, ner_chunk_overlap=overlap)
    ner._engine = AnonymizerEngine()
    return ner


def route_models(ner, tokenizers, ensemble=None, pipeline=None):
    """Give *ner* these per-model tokenizers and, optionally, per-language ensemble routes."""
    ner._loaded_models = {key: _LoadedTokenModel(pipeline or ner._gliner_pipe, tokenizer)
                          for key, tokenizer in tokenizers.items()}
    if ensemble is not None:
        ner._ensemble_models = ensemble


def set_policy(ner, policy):
    ner._privacy_policy = policy


def windows_for(ner, text, language=None):
    """The windows *ner* plans for *text*, sized for one language's models or for every loaded one."""
    return ner._plan_windows(text, ner._get_ensemble_keys(language)) if language else ner._plan_windows(text)


def finalized_text(ner, text, windows, results, anon_map=None):
    return ner._finalize(text, windows, results, 0.85, anon_map).text


def numbered_words(n, names):
    words = [f"w{i}" for i in range(n)]
    for index, name in names.items():
        words[index] = name
    return " ".join(words)


class WordCountTokenizer:
    """Word tokenizer counting *per_word* tokens per word, like a heavier vocabulary."""

    max_len_single_sentence = 1000

    def __init__(self, per_word):
        self.per_word = per_word

    def __call__(self, text, **kwargs):
        spans = word_tokenizer(text).input_ids
        return SimpleNamespace(input_ids=spans * self.per_word, offset_mapping=spans)


def both_paths(ner, text, privacy_policy=None, **kwargs):
    """Run *text* through the single and the batch path; one result per path run."""
    kwargs = {"positional_tags": ("PER", "LOC"), "ner_confidence_threshold": 0.85, **kwargs}
    set_policy(ner, privacy_policy)
    single = ner.ner_process_detailed(text, **kwargs)
    batch = ner.ner_process_batch_detailed([text, text], [None, None], **kwargs)
    return [single] + batch


def finalize_spans(text, spans, **attrs):
    # One window over the whole text; spans are (start, end, group, score) from one model.

    ner = bare_ner()
    set_cfg(ner, replacement_mode=attrs.pop('mode', 'placeholder'), **attrs)
    items = [{'entity_group': g, 'score': s, 'start': a, 'end': b, 'model': 'm'} for a, b, g, s in spans]
    windows = [(text, 0, list(range(len(text) + 1)), 0, len(text))]
    return ner, windows, [items]


def client_call(server, coro):
    from fastmcp import Client

    async def run():
        async with Client(server) as client:
            return await coro(client)

    return asyncio.run(run())
