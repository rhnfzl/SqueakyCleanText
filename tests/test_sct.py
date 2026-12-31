import gc
import unittest
import string
from types import MappingProxyType
from hypothesis import example, given, settings, strategies as st
from hypothesis.strategies import text, from_regex
from faker import Faker
from tests.helpers import assert_near_linear
from sct.utils.ner_chunking import split_text, token_count
from sct.config import (
    TextCleanerConfig,
    PII_LABELS, PII_LABEL_MAP, PII_DEFAULT_MODEL, PII_DEFAULT_THRESHOLD,
)
from sct.utils import contact, datetime, special, normtext, stopwords, constants, resources
from sct.utils.stopwords import ProcessStopwords
from sct.utils.ner import GeneralNER, ModelLoadError
from unittest.mock import patch, MagicMock
from functools import wraps
from sct.sct import TextCleaner
from tests.conftest import TEST_NER_MODELS, TEST_NER_REVISIONS


def requires_ner(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        if not hasattr(self, 'ner') or self.ner is None:
            self.skipTest("NER models not loaded")
        if 'ENGLISH' not in self.ner.provenance:
            self.skipTest("NER models not properly loaded")
        return func(self, *args, **kwargs)
    return wrapper


# Test text constant exercising all pipeline steps
TEST_TEXT = """
Here's $50 for you! Check my blog at https://example.com/blog?id=123
or email me at john.doe@example.com. Call me at +1-234-567-8900.
Meet Dr. John Smith from Microsoft Corp. at 5th Avenue, New York on Jan 2024.
<div class="test">Some HTML content with special chars: &amp; © ®</div>
This text has some   extra   spaces and isolated l e t t e r s.
"""


PLAIN = st.sampled_from("abzAZ019")
# Any script, with the characters that glue scripts together or join letters inside a word.
WIDE = st.characters(categories=("L", "M", "N")) | st.sampled_from("abz09\u0e01\u4e2d\u30a2\u00e9\u0915\u200c\u200d\u00b7")


def _emails(letter):
    """Addresses built from parts, kept when EMAIL_REGEX matches them whole. Hypothesis needs about 30 times the
    CPU to draw from EMAIL_REGEX itself, because it lists the 100,000 characters of each label class."""
    run = st.text(letter, min_size=1, max_size=6)
    local = (st.text(letter | st.sampled_from("!#$%&'*+-._"), min_size=1, max_size=12)
             | st.text(st.sampled_from("ab-+_"), min_size=64, max_size=70))
    separator = st.sampled_from(["@", "@", "(at)", "[AT]", "<at>", "{At}", "[at)"])
    label = st.lists(run, min_size=1, max_size=3).map("-".join)
    host = st.lists(label, min_size=1, max_size=5).map(".".join)
    tld = st.text(letter.filter(str.isalpha), min_size=2, max_size=6)
    punycode = st.text(st.sampled_from("abz019-"), max_size=6).map("xn--{}a".format)
    return st.builds("{}{}{}.{}".format, local, separator, host, tld | punycode).filter(constants.EMAIL_REGEX.fullmatch)


class TextCleanerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Initialize processing classes (no NER needed for these)
        cls.ProcessContacts = contact.ProcessContacts()
        cls.ProcessDateTime = datetime.ProcessDateTime()
        cls.ProcessSpecialSymbols = special.ProcessSpecialSymbols()
        cls.NormaliseText = normtext.NormaliseText()
        cls.ProcessStopwords = stopwords.ProcessStopwords()
        cls.fake = Faker()

        # Always use lightweight ONNX test model — never download production models
        cls.ner = None
        try:
            cls.ner = GeneralNER(TextCleanerConfig(ner_device='cpu', ner_models=TEST_NER_MODELS,
                                                   ner_model_revisions=TEST_NER_REVISIONS,
                                                   onnx_intra_op_threads=1))  # parallel test workers already fill the CPUs
            cls.ner.ner_process(
                "Test sentence.",
                positional_tags=['PER', 'ORG', 'LOC'],
                ner_confidence_threshold=0.85,
            )
            print("NER test models loaded successfully!")
        except ModelLoadError as e:
            if not isinstance(e.__cause__, OSError):  # download or network failure; anything else is a bug
                raise
            print(f"NER models unavailable: {e}")
            cls.ner = None

    def setUp(self):
        """Set up test fixtures before each test method."""
        self.ProcessContacts = self.__class__.ProcessContacts
        self.ProcessDateTime = self.__class__.ProcessDateTime
        self.ProcessSpecialSymbols = self.__class__.ProcessSpecialSymbols
        self.NormaliseText = self.__class__.NormaliseText
        self.ProcessStopwords = self.__class__.ProcessStopwords
        self.fake = self.__class__.fake
        self.ner = self.__class__.ner

    # --- Regex tests (non-NER, always run) ---

    @settings(deadline=None, derandomize=True)
    @given(_emails(PLAIN) | _emails(WIDE))
    # Sizes the generator does not reach: longer local parts, many labels, a long host.
    @example("a" * 40 + "@example.com")
    @example("a" * 100 + "@example.com")
    @example("a@" + "b." * 7 + "com")
    @example("a@" + "b" * 334 + ".com")
    def test_email_regex(self, rx):
        self.assertIsNotNone(constants.EMAIL_REGEX.fullmatch(rx))
        self.assertEqual("", self.ProcessContacts.replace_emails_with_fn(rx, lambda _: ""))

    # The alternation is leftmost-first, so an earlier alternative may take only
    # part of a string a later one matches whole ("+000000000(0)" leaves "(0)").
    # Assert that no digit run survives; derandomized so the gate is stable.
    @settings(deadline=None, derandomize=True)
    @given(from_regex(constants.PHONE_REGEX, fullmatch=True))
    def test_phone_regex(self, rx):
        self.assertNotRegex(self.ProcessContacts.replace_phone_numbers_with_fn(rx, lambda _: ""), r"\d{3}")

    @settings(deadline=None)
    @given(from_regex(constants.NUMBERS_REGEX, fullmatch=True))
    def test_number_regex(self, rx):
        self.assertEqual("", contact.numbers_regex().sub("", rx))

    @settings(deadline=None)
    @given(from_regex(constants.YEAR_REGEX, fullmatch=True))
    def test_year_regex(self, rx):
        self.assertEqual("", self.ProcessDateTime.replace_years(rx, ""))

    # --- Faker tests (non-NER) ---

    @settings(deadline=None)
    @given(text(alphabet=string.ascii_letters + string.digits, min_size=0, max_size=4))
    def test_faker_phone_number(self, fkw):
        """Check if generated phone numbers are replaced correctly."""
        phonenum = self.fake.phone_number()
        clean_phonenum = self.ProcessContacts.replace_phone_numbers_with_fn(phonenum, lambda _: fkw)
        self.assertEqual(clean_phonenum, fkw)

    @settings(deadline=None)
    @given(text(alphabet=string.ascii_letters + string.digits, min_size=0, max_size=4))
    def test_faker_url(self, fkw):
        """Check if generated URLs are replaced correctly."""
        url = self.fake.url()
        clean_url = constants.URL_REGEX.sub(fkw, url)
        self.assertEqual(clean_url, fkw)

    # --- Config dataclass tests ---

    def test_config_list_to_tuple_coercion(self):
        """Test that list args are coerced to tuples in frozen dataclass."""
        cfg = TextCleanerConfig(positional_tags=['PER', 'LOC'])
        self.assertIsInstance(cfg.positional_tags, tuple)

    # --- NER model config dict tests ---

    def test_ner_models_dict_acceptance(self):
        """Custom model dictionaries fill missing routes."""
        models = {
            'ENGLISH': 'test/english-onnx',
            'MULTILINGUAL': 'test/multi-onnx',
        }
        cfg = TextCleanerConfig(ner_models=models)
        self.assertEqual(cfg.ner_models['ENGLISH'], 'test/english-onnx')
        self.assertEqual(cfg.ner_models['MULTILINGUAL'], 'test/multi-onnx')
        # Missing keys filled from defaults
        self.assertIn('DUTCH', cfg.ner_models)
        self.assertIn('GERMAN', cfg.ner_models)
        self.assertIn('SPANISH', cfg.ner_models)

    def test_ner_models_required_keys_validation(self):
        """Test that missing ENGLISH or MULTILINGUAL raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            TextCleanerConfig(ner_models={'DUTCH': 'test/dutch-onnx'})
        self.assertIn('ENGLISH', str(ctx.exception))
        self.assertIn('MULTILINGUAL', str(ctx.exception))


    # --- Special symbols tests ---

    def test_bracket_removal_configurable(self):
        """Test bracket/brace content removal is configurable."""
        text = "Hello [citation needed] world {template var}"
        # With removal
        result = self.ProcessSpecialSymbols.remove_isolated_special_symbols(
            text, remove_brackets=True, remove_braces=True
        )
        self.assertNotIn("citation", result)
        self.assertNotIn("template", result)
        # Without removal
        result = self.ProcessSpecialSymbols.remove_isolated_special_symbols(
            text, remove_brackets=False, remove_braces=False
        )
        self.assertIn("citation", result)
        self.assertIn("template", result)

    def test_punctuation_removed(self):
        """Punctuation is removed and words are kept."""
        result = self.ProcessSpecialSymbols.remove_punctuation("Hello, world!")
        self.assertEqual(result, "Hello world")

    # --- ACRONYM_REGEX ReDoS safety test ---

    def test_acronym_regex_no_redos(self):
        """Test that ACRONYM_REGEX doesn't catastrophically backtrack."""
        # Adversarial input that would cause ReDoS with nested quantifiers
        assert_near_linear(constants.ACRONYM_REGEX.findall, lambda n: "A." * n, 100)

    def test_host_regex_no_redos(self):
        """A dotted host with no TLD fails fast (each label used to split every way: ~5 s / 10 s here)."""
        def host(labels):
            return ".".join(["1" * 20] * labels) + " "

        assert_near_linear(constants.EMAIL_REGEX.search, lambda n: "a@" + host(n), 5, factor=5)
        assert_near_linear(constants.URL_REGEX.search, lambda n: "http://" + host(n), 5, factor=5)

    # --- Consistent return type tests ---

    def test_process_batch_empty(self):
        """Test batch processing with empty inputs."""
        cfg = TextCleanerConfig(check_ner_process=False)
        cleaner = TextCleaner(cfg=cfg)
        self.assertEqual(cleaner.process_batch([]), [])
        results = cleaner.process_batch([""])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0], ("", "", None))

    def test_process_batch_invalid_type(self):
        """Test batch processing rejects non-string input."""
        cfg = TextCleanerConfig(check_ner_process=False)
        cleaner = TextCleaner(cfg=cfg)
        with self.assertRaises(ValueError):
            cleaner.process_batch([123])

    # --- NER tests (skip if models not loaded) ---

    @requires_ner
    def test_ner_process_basic(self):
        """Test basic NER processing with known entities."""
        text = "John Smith works at Microsoft in New York."
        processed = self.ner.ner_process(
            text,
            positional_tags=['PER', 'ORG', 'LOC'],
            ner_confidence_threshold=0.85,
        )
        self.assertNotIn("John Smith", processed)
        self.assertNotIn("Microsoft", processed)
        self.assertNotIn("New York", processed)

    @requires_ner
    def test_ner_process_empty(self):
        """Test NER processing with no positional tags raises."""
        with self.assertRaises(ValueError):
            self.ner.ner_process("test", positional_tags=[])

    @requires_ner
    def test_ner_entity_key_no_collision(self):
        """Test that entity keys use separator to avoid collision."""
        # ner_data should produce keys like "1:23" not "123"
        mock_data = [
            {'entity_group': 'PER', 'score': 0.95, 'word': 'John',
             'start': 1, 'end': 23},
            {'entity_group': 'PER', 'score': 0.90, 'word': 'Smith',
             'start': 12, 'end': 3},
        ]
        results = self.ner.entities_with_position_key(mock_data, ['PER'])
        keys = [r['key'] for r in results]
        self.assertEqual(keys[0], "1:23")
        self.assertEqual(keys[1], "12:3")
        self.assertNotEqual(keys[0], keys[1])

    @requires_ner
    def test_ner_batch_processing(self):
        """Test batch processing of multiple texts."""
        texts = [
            "John works at Microsoft.",
            "Sarah lives in London.",
            "The quick brown fox.",
        ]
        results = self.ner.ner_process_batch(
            texts,
            ['PER', 'ORG', 'LOC'],
            batch_size=2,
            ner_confidence_threshold=0.85,
        )
        self.assertEqual(len(results), len(texts))

    @requires_ner
    def test_ner_ensemble_key_selection(self):
        """Ensemble key routing: EN/NL/DE/ES get correct keys; others fall back to default."""
        from sct.config import NER_ENSEMBLE_DEFAULT_KEYS
        self.assertEqual(self.ner._get_ensemble_keys('ENGLISH'),
                         ('ENGLISH', 'MULTILINGUAL'))
        self.assertEqual(self.ner._get_ensemble_keys('DUTCH'),
                         ('DUTCH', 'ENGLISH', 'MULTILINGUAL'))
        self.assertEqual(self.ner._get_ensemble_keys('GERMAN'),
                         ('GERMAN', 'ENGLISH', 'MULTILINGUAL'))
        self.assertEqual(self.ner._get_ensemble_keys('SPANISH'),
                         ('SPANISH', 'ENGLISH', 'MULTILINGUAL'))
        self.assertEqual(self.ner._get_ensemble_keys('FRENCH'),    NER_ENSEMBLE_DEFAULT_KEYS)
        self.assertEqual(self.ner._get_ensemble_keys('PORTUGUESE'), NER_ENSEMBLE_DEFAULT_KEYS)
        self.assertEqual(self.ner._get_ensemble_keys('ITALIAN'),   NER_ENSEMBLE_DEFAULT_KEYS)

    @requires_ner
    def test_ner_ensemble_custom_default_keys(self):
        """Custom ner_ensemble_default_keys overrides the module-level fallback."""
        cfg = TextCleanerConfig(
            check_ner_process=True,
            ner_models=TEST_NER_MODELS, ner_model_revisions=TEST_NER_REVISIONS,
            onnx_intra_op_threads=1,
            ner_ensemble_default_keys=('MULTILINGUAL',),
        )
        sx = TextCleaner(cfg=cfg)
        # FRENCH not in DEFAULT_NER_ENSEMBLE — should use the custom fallback
        self.assertEqual(sx.GeneralNER._get_ensemble_keys('FRENCH'), ('MULTILINGUAL',))
        # EN/NL still routed by DEFAULT_NER_ENSEMBLE (not overridden)
        self.assertEqual(sx.GeneralNER._get_ensemble_keys('ENGLISH'), ('ENGLISH', 'MULTILINGUAL'))

    @requires_ner
    def test_end_to_end_text_cleaning(self):
        """Test end-to-end text cleaning following the pipeline."""
        cfg = TextCleanerConfig(
            check_ner_process=True,
            ner_models=TEST_NER_MODELS, ner_model_revisions=TEST_NER_REVISIONS,
            onnx_intra_op_threads=1,
        )
        sx = TextCleaner(cfg=cfg)
        lm_text, stat_text, lang = sx.process(TEST_TEXT)

        # Language detection
        self.assertEqual(lang, "ENGLISH")

        # Basic replacements
        self.assertNotIn("<div", lm_text)
        self.assertIn("<URL>", lm_text)
        self.assertIn("<EMAIL>", lm_text)
        self.assertIn("<PHONE>", lm_text)
        self.assertNotIn("$", lm_text)

        # NER
        self.assertNotIn("John Smith", lm_text)

        # Whitespace
        self.assertNotIn("  ", lm_text)

        # Statistical processing
        self.assertIsNotNone(stat_text)
        self.assertTrue(stat_text.islower())

    # --- split_text() unit tests (chunking only, no NER inference) ---

    @requires_ner
    def test_split_text_paragraph_boundaries(self):
        """Text with paragraph breaks splits at \\n\\n first."""
        para1 = "The quick brown fox jumps over the lazy dog. " * 5
        para2 = "Pack my box with five dozen liquor jugs. " * 5
        para3 = "How vexingly quick daft zebras jump. " * 5
        text = f"{para1.strip()}\n\n{para2.strip()}\n\n{para3.strip()}"

        # Set max_tokens so that each paragraph fits but two don't
        tokens_per_para = token_count(para1.strip(), self.ner.tokenizer)
        max_tokens = int(tokens_per_para * 1.5)

        chunks = split_text(text, max_tokens, self.ner.tokenizer)
        self.assertGreaterEqual(len(chunks), 2)
        # Chunks are exact source slices (original breaks kept) ending at a boundary
        for chunk in chunks:
            self.assertIn(chunk, text)
            self.assertTrue(chunk.endswith('.'))

    @requires_ner
    def test_split_text_word_boundaries(self):
        """Long text without punctuation splits at word boundaries."""
        text = " ".join(["word"] * 200)

        total_tokens = token_count(text, self.ner.tokenizer)
        max_tokens = total_tokens // 4

        chunks = split_text(text, max_tokens, self.ner.tokenizer)
        self.assertGreater(len(chunks), 1)
        # No chunk should start or end with whitespace
        for chunk in chunks:
            self.assertEqual(chunk, chunk.strip())

    @requires_ner
    def test_split_text_no_content_loss(self):
        """All non-whitespace content is preserved across chunks."""
        import re as _re
        text = "Hello world. This is a test. With multiple sentences.\n\nAnd paragraphs too."
        max_tokens = 15

        chunks = split_text(text, max_tokens, self.ner.tokenizer)

        # Normalize whitespace in original and joined chunks for comparison
        original_normalized = _re.sub(r'\s+', ' ', text).strip()
        joined_normalized = _re.sub(r'\s+', ' ', ' '.join(chunks)).strip()
        self.assertEqual(original_normalized, joined_normalized)

    # --- Chunking + NER integration tests ---

    def test_sentence_boundary_no_false_split_on_abbreviation(self):
        """SENTENCE_BOUNDARY_PATTERN must not split abbreviation-dot + space."""
        from sct.utils.constants import SENTENCE_BOUNDARY_PATTERN
        for abbrev_text in ["Dr. Smith visited Berlin.",
                            "Mr. Jones called Mrs. Smith.",
                            "The U.S. Army Base is here."]:
            pieces = SENTENCE_BOUNDARY_PATTERN.split(abbrev_text)
            self.assertEqual(len(pieces), 1,
                             f"Should not split abbreviation in: {abbrev_text!r}")

    def test_sentence_boundary_splits_real_sentence(self):
        """SENTENCE_BOUNDARY_PATTERN should split genuine sentence boundaries."""
        from sct.utils.constants import SENTENCE_BOUNDARY_PATTERN
        text = "This is the first sentence. And this is the second one."
        pieces = SENTENCE_BOUNDARY_PATTERN.split(text)
        self.assertGreater(len(pieces), 1)

    # --- smart_casefold() unit tests (no NER needed) ---

    def test_smart_casefold_preserves_camelcase(self):
        """Tokens with lowercase-to-uppercase transitions preserved."""
        text = "Use McDonald eBay iPhone"
        result = self.NormaliseText.smart_casefold(text)
        for term in ("McDonald", "eBay", "iPhone"):
            self.assertIn(term, result.split())

    def test_smart_casefold_mixed_text(self):
        """Combined scenario: abbreviations + stopwords + regular words."""
        en_stops = self.ProcessStopwords.get_stop_words("ENGLISH")
        text = "CEO Quarterly AND iPhone Report"
        result = self.NormaliseText.smart_casefold(text, stop_words=en_stops)
        self.assertEqual(result, "CEO quarterly and iPhone report")

    def test_smart_casefold_empty_and_edge_cases(self):
        """Edge cases: empty string, numbers only, single chars."""
        self.assertEqual(self.NormaliseText.smart_casefold(""), "")
        self.assertEqual(self.NormaliseText.smart_casefold("123 456"), "123 456")
        # Single uppercase letter passes isupper() -> preserved without stopwords
        self.assertEqual(self.NormaliseText.smart_casefold("A"), "A")
        self.assertEqual(self.NormaliseText.smart_casefold("I"), "I")
        # With stopwords, single-char stopwords get lowered
        en_stops = self.ProcessStopwords.get_stop_words("ENGLISH")
        self.assertEqual(self.NormaliseText.smart_casefold("A", stop_words=en_stops), "a")

    def test_statistical_pipeline_smart_casefold(self):
        """Integration: statistical pipeline uses smart_casefold when configured."""
        cfg = TextCleanerConfig(
            check_ner_process=False,
            check_statistical_model_processing=True,
            check_smart_casefold=True,
            check_casefold=True,  # Should be overridden by smart_casefold
        )
        cleaner = TextCleaner(cfg=cfg)
        lm_text, stat_text, lang = cleaner.process("UNESCO Heritage AND iPhone Quarterly")
        self.assertIsNotNone(stat_text)
        # Abbreviations and camelCase preserved
        self.assertIn("UNESCO", stat_text)
        self.assertIn("iPhone", stat_text)
        # Regular words lowered
        self.assertNotIn("Heritage", stat_text)
        self.assertNotIn("Quarterly", stat_text)

    # --- Multilingual date regex tests ---

    def test_date_regex_german(self):
        """Test German date formats with extended multilingual regex."""
        dt = datetime.ProcessDateTime()
        cases = [
            ("Treffen am 15. Januar 2024 in Berlin", "15. Januar 2024"),
            ("Am 3. März 2023 begann das Projekt", "3. März 2023"),
            ("Dezember 25, 2024 ist Weihnachten", "Dezember 25, 2024"),
        ]
        for input_text, date_str in cases:
            result = dt.replace_dates(input_text, "<DATE>")
            self.assertIn("<DATE>", result, f"Failed to detect German date: {date_str}")
            self.assertNotIn(date_str, result)

    def test_date_regex_dutch(self):
        """Test Dutch date formats with extended multilingual regex."""
        dt = datetime.ProcessDateTime()
        cases = [
            ("Vergadering op 15 januari 2024", "15 januari 2024"),
            ("Op 3 maart 2023 begon het project", "3 maart 2023"),
            ("Oktober 10, 2024 is de deadline", "Oktober 10, 2024"),
        ]
        for input_text, date_str in cases:
            result = dt.replace_dates(input_text, "<DATE>")
            self.assertIn("<DATE>", result, f"Failed to detect Dutch date: {date_str}")

    def test_date_regex_spanish(self):
        """Test Spanish date formats with extended multilingual regex."""
        dt = datetime.ProcessDateTime()
        cases = [
            ("Reunión el 15 de enero de 2024", "15 de enero de 2024"),
            ("El 3 de marzo de 2023 comenzó el proyecto", "3 de marzo de 2023"),
            ("Diciembre 25, 2024 es Navidad", "Diciembre 25, 2024"),
        ]
        for input_text, date_str in cases:
            result = dt.replace_dates(input_text, "<DATE>")
            self.assertIn("<DATE>", result, f"Failed to detect Spanish date: {date_str}")

    # --- Fuzzy date detection tests ---

    def test_fuzzy_replace_dates_misspelled_english(self):
        """Test fuzzy detection of misspelled English month names."""
        dt = datetime.ProcessDateTime()
        cases = [
            "Meeting on Janury 15, 2024",
            "Born on Feburary 3, 2023",
            "Due by Septmber 30, 2024",
            "Starting Novmber 1, 2025",
        ]
        for input_text in cases:
            result = dt.fuzzy_replace_dates(input_text, "<DATE>", score_cutoff=85)
            self.assertIn("<DATE>", result, f"Fuzzy failed for: {input_text}")

    def test_fuzzy_replace_dates_no_false_positive(self):
        """Test that fuzzy detection doesn't replace non-date patterns."""
        dt = datetime.ProcessDateTime()
        # These should NOT be replaced — no date-like pattern context
        texts = [
            "The market is strong today",
            "Meeting with the major at noon",
            "This is a jungle out there",
        ]
        for input_text in texts:
            result = dt.fuzzy_replace_dates(input_text, "<DATE>", score_cutoff=85)
            self.assertEqual(input_text, result, f"False positive for: {input_text}")

    def test_fuzzy_replace_dates_after_exact_regex(self):
        """Test fuzzy pass only catches what regex missed."""
        dt = datetime.ProcessDateTime()
        text = "Events on January 15, 2024 and Janury 20, 2024"
        # First: exact regex catches "January 15, 2024"
        step1 = dt.replace_dates(text, "<DATE>")
        self.assertIn("<DATE>", step1)
        self.assertIn("Janury", step1)  # regex missed misspelling
        # Second: fuzzy catches "Janury 20, 2024"
        step2 = dt.fuzzy_replace_dates(step1, "<DATE>", score_cutoff=85)
        self.assertNotIn("Janury", step2)
        self.assertEqual(step2.count("<DATE>"), 2)

    def test_fuzzy_replace_dates_configurable_cutoff(self):
        """Test that score_cutoff parameter controls match sensitivity."""
        dt = datetime.ProcessDateTime()
        text = "Due by Agusto 15, 2024"  # score ~83.3 against "agosto"
        # High cutoff: should NOT match
        result_strict = dt.fuzzy_replace_dates(text, "<DATE>", score_cutoff=90)
        self.assertNotIn("<DATE>", result_strict)
        # Low cutoff: should match
        result_loose = dt.fuzzy_replace_dates(text, "<DATE>", score_cutoff=80)
        self.assertIn("<DATE>", result_loose)

    def test_fuzzy_replace_dates_import_error(self):
        """Test that missing rapidfuzz raises clear ImportError."""
        dt = datetime.ProcessDateTime()
        with patch.dict('sys.modules', {'rapidfuzz': None, 'rapidfuzz.fuzz': None, 'rapidfuzz.process': None}):
            with self.assertRaises(ImportError) as ctx:
                dt.fuzzy_replace_dates("Janury 15, 2024", "<DATE>")
            self.assertIn("rapidfuzz", str(ctx.exception))

    def test_fuzzy_replace_dates_language_aware(self):
        """Test that language-aware fuzzy matching narrows vocabulary."""
        dt = datetime.ProcessDateTime()
        # German misspelling "Janur" (should match "januar" when lang=GERMAN)
        text = "15 Janur 2024"
        result_de = dt.fuzzy_replace_dates(text, "<DATE>", score_cutoff=80, language="GERMAN")
        self.assertIn("<DATE>", result_de)
        # Spanish misspelling should still match when language=None (all langs)
        text_es = "15 de enro de 2024"
        result_all = dt.fuzzy_replace_dates(text_es, "<DATE>", score_cutoff=80, language=None)
        self.assertIn("<DATE>", result_all)

    def test_fuzzy_replace_dates_language_includes_english_fallback(self):
        """Test that non-English language still checks English month names."""
        dt = datetime.ProcessDateTime()
        # English misspelling should be caught even when language is GERMAN
        text = "Feburary 15, 2024"
        result = dt.fuzzy_replace_dates(text, "<DATE>", score_cutoff=85, language="GERMAN")
        self.assertIn("<DATE>", result)

    def test_get_stop_words_accessor(self):
        """Test get_stop_words returns correct set for each language."""
        en = self.ProcessStopwords.get_stop_words("ENGLISH")
        nl = self.ProcessStopwords.get_stop_words("DUTCH")
        self.assertIsInstance(en, set)
        self.assertIn("the", en)
        self.assertIn("de", nl)
        # Unknown language falls back to English
        fallback = self.ProcessStopwords.get_stop_words("KLINGON")
        self.assertEqual(fallback, en)

    # --- Language extensibility tests ---

    def test_extra_languages_invalid(self):
        """KLINGON is not a valid Lingua language."""
        with self.assertRaises(ValueError) as ctx:
            TextCleanerConfig(check_ner_process=False, extra_languages=('KLINGON',))
        self.assertIn("Unknown language", str(ctx.exception))

    def test_supported_languages_union(self):
        """supported_languages is union of defaults + extra + ner_models + custom keys."""
        cfg = TextCleanerConfig(
            check_ner_process=False,
            extra_languages=('POLISH',),
            ner_models={'ENGLISH': 'x', 'MULTILINGUAL': 'y', 'FRENCH': 'z'},
            custom_stopwords={'ITALIAN': frozenset({'di', 'il'})},
        )
        expected = {'ENGLISH', 'DUTCH', 'GERMAN', 'SPANISH', 'POLISH', 'FRENCH', 'ITALIAN'}
        self.assertTrue(expected.issubset(cfg.supported_languages))
        # MULTILINGUAL is a model, not a spoken language
        self.assertNotIn('MULTILINGUAL', cfg.supported_languages)

    def test_language_pin_validation(self):
        """Any Lingua language is a valid pin; unknown names still raise."""
        with self.assertRaises(ValueError):
            TextCleanerConfig(check_ner_process=False, language='KLINGON')
        cfg = TextCleanerConfig(check_ner_process=False, language='POLISH')
        self.assertEqual(cfg.language, 'POLISH')
        cfg = TextCleanerConfig(
            check_ner_process=False, language='POLISH', extra_languages=('POLISH',)
        )
        self.assertEqual(cfg.language, 'POLISH')

    # --- ISO code / tuple language tests ---

    def test_resolve_language_lowercase(self):
        """resolve_language('english') → 'ENGLISH'."""
        self.assertEqual(resources.resolve_language('english'), 'ENGLISH')

    def test_resolve_language_iso1_uppercase(self):
        """resolve_language('EN') → 'ENGLISH'."""
        self.assertEqual(resources.resolve_language('EN'), 'ENGLISH')

    def test_resolve_language_multilingual_passthrough(self):
        """resolve_language('MULTILINGUAL') → 'MULTILINGUAL' (special case)."""
        self.assertEqual(resources.resolve_language('MULTILINGUAL'), 'MULTILINGUAL')

    def test_config_language_iso3_code(self):
        """TextCleanerConfig(language='nld') resolves to 'DUTCH'."""
        cfg = TextCleanerConfig(check_ner_process=False, language='nld')
        self.assertEqual(cfg.language, 'DUTCH')

    def test_config_language_tuple_iso_mix(self):
        """TextCleanerConfig(language=('ENGLISH', 'nl')) → ('ENGLISH', 'DUTCH')."""
        cfg = TextCleanerConfig(check_ner_process=False, language=('ENGLISH', 'nl'))
        self.assertEqual(cfg.language, ('ENGLISH', 'DUTCH'))

    def test_config_language_tuple_in_supported(self):
        """Tuple languages are added to supported_languages."""
        cfg = TextCleanerConfig(check_ner_process=False, language=('en', 'nl', 'fr'))
        self.assertIn('FRENCH', cfg.supported_languages)
        self.assertIn('ENGLISH', cfg.supported_languages)
        self.assertIn('DUTCH', cfg.supported_languages)

    def test_config_extra_languages_iso(self):
        """extra_languages=('fr',) resolves to ('FRENCH',)."""
        cfg = TextCleanerConfig(check_ner_process=False, extra_languages=('fr',))
        self.assertIn('FRENCH', cfg.supported_languages)

    def test_detect_language_pinned_iso(self):
        """language='de' pins to GERMAN (no detection)."""
        cfg = TextCleanerConfig(check_ner_process=False, language='de')
        cleaner = TextCleaner(cfg=cfg)
        _, _, lang = cleaner.process("This is English text")
        self.assertEqual(lang, 'GERMAN')

    def test_default_backward_compat(self):
        """Default TextCleanerConfig() has same supported_languages as before."""
        cfg = TextCleanerConfig(check_ner_process=False)
        self.assertEqual(
            cfg.supported_languages,
            frozenset({'ENGLISH', 'DUTCH', 'GERMAN', 'SPANISH'}),
        )

    def test_custom_stopwords_toggle(self):
        """check_remove_stext_custom_stop_words=False keeps the built-in lists."""
        text = "the zebra sings"
        for toggle, expected in ((True, "the sings"), (False, "zebra sings")):
            cfg = TextCleanerConfig(
                check_ner_process=False, language='ENGLISH',
                custom_stopwords={'ENGLISH': frozenset({'zebra'})},
                check_remove_stext_custom_stop_words=toggle,
            )
            self.assertEqual(TextCleaner(cfg=cfg).process(text).stat_text, expected)

    def test_auto_stopwords_via_iso(self):
        """Polish stopwords auto-load from stop-words package."""
        sw = ProcessStopwords(supported_languages=frozenset({'ENGLISH', 'POLISH'}))
        polish_sw = sw.get_stop_words('POLISH')
        self.assertGreater(len(polish_sw), 0)  # stop-words has Polish

    # --- NER backend config validation (no model loading) ---

    def test_ner_batch_size_zero_raises(self):
        with self.assertRaises(ValueError, msg="batch_size=0 must raise"):
            TextCleanerConfig(ner_batch_size=0)

    def test_ner_batch_size_negative_raises(self):
        with self.assertRaises(ValueError, msg="batch_size=-1 must raise"):
            TextCleanerConfig(ner_batch_size=-1)

    def test_ner_backend_torch_valid(self):
        cfg = TextCleanerConfig(check_ner_process=False, ner_backend='torch')
        self.assertEqual(cfg.ner_backend, 'torch')
        self.assertIsNotNone(cfg.torch_ner_models)  # defaults filled

    def test_ner_backend_gliner_requires_model(self):
        with self.assertRaises(ValueError):
            TextCleanerConfig(check_ner_process=False, ner_backend='gliner')

    def test_ner_backend_gliner_variant_invalid(self):
        with self.assertRaises(ValueError):
            TextCleanerConfig(
                check_ner_process=False,
                ner_backend='gliner', gliner_model='x', gliner_variant='v3',
            )

    def test_ner_backend_ensemble_onnx_requires_gliner(self):
        with self.assertRaises(ValueError):
            TextCleanerConfig(check_ner_process=False, ner_backend='ensemble_onnx')

    def test_torch_ner_models_requires_english_multilingual(self):
        with self.assertRaises(ValueError):
            TextCleanerConfig(
                check_ner_process=False,
                ner_backend='torch',
                torch_ner_models={'ENGLISH': 'x'},  # Missing MULTILINGUAL
            )

    def test_torch_ner_models_fills_defaults(self):
        cfg = TextCleanerConfig(
            check_ner_process=False,
            ner_backend='torch',
            torch_ner_models={'ENGLISH': 'custom-en', 'MULTILINGUAL': 'custom-ml'},
        )
        self.assertEqual(cfg.torch_ner_models['ENGLISH'], 'custom-en')
        self.assertIn('DUTCH', cfg.torch_ner_models)  # filled from defaults

    # --- anonymize_text custom label tests ---

    @requires_ner
    def test_anonymize_mixed_labels(self):
        """Mix of standard and custom labels uses direct replacement for all."""
        filtered = [
            {'entity_group': 'PER', 'score': 0.9, 'word': 'John',
             'key': '0:4', 'start': 0, 'end': 4},
            {'entity_group': 'PRODUCT', 'score': 0.8, 'word': 'iPad',
             'key': '15:19', 'start': 15, 'end': 19},
        ]
        text = "John bought an iPad today"
        result = self.ner.anonymize_text(text, filtered)
        self.assertIn('<PERSON>', result)
        self.assertIn('<PRODUCT>', result)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, 'ner') and cls.ner is not None:
            del cls.ner
        gc.collect()

    def test_process_returns_3tuple(self):
        """Test that process() always returns a 3-tuple regardless of config."""
        cfg = TextCleanerConfig(
            check_ner_process=False,
            check_statistical_model_processing=False,
            check_detect_language=False,
        )
        cleaner = TextCleaner(cfg=cfg)
        result = cleaner.process("Hello world")
        self.assertEqual(len(result), 3)
        lm_text, stat_text, lang = result
        self.assertIsInstance(lm_text, str)


class PIIModeConfigTest(unittest.TestCase):
    """Test PII mode auto-configuration (config-level only, no model downloads)."""

    def test_pii_mode_auto_configures_gliner(self):
        """PII mode should auto-switch to gliner backend with PII defaults."""
        cfg = TextCleanerConfig(
            check_ner_process=False,
            ner_mode='pii',
        )
        self.assertEqual(cfg.ner_backend, 'gliner')
        self.assertEqual(cfg.gliner_model, PII_DEFAULT_MODEL)
        self.assertEqual(cfg.gliner_labels, PII_LABELS)
        self.assertEqual(cfg.effective_gliner_threshold, PII_DEFAULT_THRESHOLD)
        self.assertIsNotNone(cfg.gliner_label_map)

    def test_pii_mode_preserves_user_model(self):
        """User-provided gliner_model should not be overridden by PII mode."""
        cfg = TextCleanerConfig(
            check_ner_process=False,
            ner_mode='pii',
            gliner_model='my-custom/pii-model',
        )
        self.assertEqual(cfg.gliner_model, 'my-custom/pii-model')

    def test_pii_mode_preserves_user_labels(self):
        """User-provided gliner_labels should not be overridden by PII mode."""
        custom_labels = ('person', 'email', 'phone')
        cfg = TextCleanerConfig(
            check_ner_process=False,
            ner_mode='pii',
            gliner_model='knowledgator/gliner-pii-base-v1.0',
            gliner_labels=custom_labels,
        )
        self.assertEqual(cfg.gliner_labels, custom_labels)

    def test_pii_mode_expands_positional_tags(self):
        """PII mode should add PII-specific tags to positional_tags."""
        cfg = TextCleanerConfig(
            check_ner_process=False,
            ner_mode='pii',
        )
        tags = set(cfg.positional_tags)
        # Standard tags should still be present
        self.assertIn('PER', tags)
        self.assertIn('LOC', tags)
        self.assertIn('ORG', tags)
        # PII-specific tags should be added (uppercased label names)
        self.assertIn('EMAIL', tags)
        self.assertIn('PHONE', tags)
        self.assertIn('IP', tags)
        self.assertIn('CREDIT_CARD_NUMBER', tags)

    def test_pii_mode_invalid_value(self):
        """Invalid ner_mode should raise ValueError."""
        with self.assertRaises(ValueError) as ctx:
            TextCleanerConfig(
                check_ner_process=False,
                ner_mode='invalid',
            )
        self.assertIn('ner_mode', str(ctx.exception))

    def test_replacement_mode_config_validation(self):
        """replacement_mode should accept valid values and reject invalid ones."""
        # Valid values
        for mode in ('placeholder', 'synthetic'):
            cfg = TextCleanerConfig(check_ner_process=False, replacement_mode=mode)
            self.assertEqual(cfg.replacement_mode, mode)

        # Invalid value
        with self.assertRaises(ValueError) as ctx:
            TextCleanerConfig(check_ner_process=False, replacement_mode='invalid')
        self.assertIn('replacement_mode', str(ctx.exception))

    def test_pii_labels_are_not_truncated(self):
        """The PII label list is not truncated."""
        self.assertGreater(len(PII_LABELS), 50)

    def test_pii_label_map_coverage(self):
        """PII_LABEL_MAP keys map to standard NER tags or a regex step's type name."""
        valid_tags = {'PER', 'LOC', 'ORG', 'PHONE', 'IP'}
        for label, tag in PII_LABEL_MAP.items():
            self.assertIn(tag, valid_tags, f"Label '{label}' maps to unexpected tag '{tag}'")


class GLiNEROnnxConfigTest(unittest.TestCase):
    """Test gliner_onnx config field and PII mode auto-set behaviour."""

    def test_pii_mode_gliner_backend_no_auto_onnx(self):
        """PII mode with ner_backend='gliner' should NOT auto-set gliner_onnx."""
        cfg = TextCleanerConfig(
            check_ner_process=False,
            ner_mode='pii',
            ner_backend='gliner',
        )
        self.assertFalse(cfg.gliner_onnx)


class BiEncoderAdapterTest(unittest.TestCase):
    """Test GLiNERAdapter bi-encoder detection and label caching (mock-based)."""

    def _make_mock_model(self, is_bi_encoder=False, max_pos=None):
        """Create a mock GLiNER model."""
        model = MagicMock()
        if is_bi_encoder:
            model.encode_labels = MagicMock(return_value='mock_embeddings')
            model.batch_predict_with_embeds = MagicMock(return_value=[[]])
        else:
            # Remove encode_labels so hasattr returns False
            del model.encode_labels
            model.predict_entities = MagicMock(return_value=[])

        if max_pos is not None:
            model.config = MagicMock()
            model.config.max_position_embeddings = max_pos
        else:
            del model.config
        return model

    @patch('sct.utils.gliner_adapter.GLiNERAdapter.__init__', return_value=None)
    def test_gliner_adapter_label_cache_invalidation(self, mock_init):
        """invalidate_label_cache() should clear cached embeddings."""
        from sct.utils.gliner_adapter import GLiNERAdapter
        adapter = GLiNERAdapter.__new__(GLiNERAdapter)
        adapter._label_embeddings = 'some_embeddings'
        adapter._cached_labels_key = ('person', 'location')

        adapter.invalidate_label_cache()
        self.assertIsNone(adapter._label_embeddings)
        self.assertIsNone(adapter._cached_labels_key)

    @patch('sct.utils.gliner_adapter.GLiNERAdapter.__init__', return_value=None)
    def test_gliner_adapter_max_context_from_model_config(self, mock_init):
        """max_context_length should derive from model.config.max_position_embeddings."""
        from sct.utils.gliner_adapter import GLiNERAdapter
        adapter = GLiNERAdapter.__new__(GLiNERAdapter)
        adapter.variant = 'gliner'
        adapter.model = self._make_mock_model(max_pos=2048)

        self.assertEqual(adapter.max_context_length, 2048)

    @patch('sct.utils.gliner_adapter.GLiNERAdapter.__init__', return_value=None)
    def test_gliner_adapter_max_context_fallback(self, mock_init):
        """max_context_length should fallback to 512 when no model config."""
        from sct.utils.gliner_adapter import GLiNERAdapter
        adapter = GLiNERAdapter.__new__(GLiNERAdapter)
        adapter.variant = 'gliner'
        adapter.model = self._make_mock_model()  # no config

        self.assertEqual(adapter.max_context_length, 512)

    @patch('sct.utils.gliner_adapter.GLiNERAdapter.__init__', return_value=None)
    def test_gliner_adapter_gliner2_context_fallback(self, mock_init):
        """max_context_length for gliner2 variant should fallback to 2048."""
        from sct.utils.gliner_adapter import GLiNERAdapter
        adapter = GLiNERAdapter.__new__(GLiNERAdapter)
        adapter.variant = 'gliner2'
        adapter.model = self._make_mock_model()  # no config

        self.assertEqual(adapter.max_context_length, 2048)


class EntityDescriptionTest(unittest.TestCase):
    """Test entity description (ZERONER-style) label support."""

    def test_label_descriptions_frozen(self):
        """gliner_label_descriptions should be frozen after __post_init__."""
        descriptions = {'person': "a person's full legal name"}
        cfg = TextCleanerConfig(
            check_ner_process=False,
            gliner_label_descriptions=descriptions,
        )
        self.assertIsInstance(cfg.gliner_label_descriptions, MappingProxyType)
        self.assertEqual(cfg.gliner_label_descriptions['person'], "a person's full legal name")

    @patch('sct.utils.gliner_adapter.GLiNERAdapter.__init__', return_value=None)
    def test_label_descriptions_inference_labels(self, mock_init):
        """_get_inference_labels should return descriptions when available."""
        from sct.utils.gliner_adapter import GLiNERAdapter
        adapter = GLiNERAdapter.__new__(GLiNERAdapter)
        adapter.labels = ['person', 'location']
        adapter.label_descriptions = {
            'person': "a person's full name",
            'location': "a geographical place",
        }

        result = adapter._get_inference_labels()
        self.assertEqual(result, ["a person's full name", "a geographical place"])

    @patch('sct.utils.gliner_adapter.GLiNERAdapter.__init__', return_value=None)
    def test_label_descriptions_fallback_to_names(self, mock_init):
        """_get_inference_labels should fall back to label names without descriptions."""
        from sct.utils.gliner_adapter import GLiNERAdapter
        adapter = GLiNERAdapter.__new__(GLiNERAdapter)
        adapter.labels = ['person', 'location']
        adapter.label_descriptions = {}

        result = adapter._get_inference_labels()
        self.assertEqual(result, ['person', 'location'])


class PresidioGLiNERBackendTest(unittest.TestCase):
    """Test presidio_gliner backend configuration."""

    def test_presidio_gliner_requires_model(self):
        """presidio_gliner backend should require gliner_model."""
        with self.assertRaises(ValueError):
            TextCleanerConfig(
                check_ner_process=False,
                ner_backend='presidio_gliner',
            )


class ContactSyntheticMethodTest(unittest.TestCase):
    """Test callable-based replacement methods in contact.py."""

    def test_replace_emails_with_fn(self):
        """replace_emails_with_fn should call the provided function."""
        pc = contact.ProcessContacts()
        replacements = []

        def track_fn(matched):
            replacements.append(matched)
            return 'REPLACED'

        result = pc.replace_emails_with_fn("Email me at test@example.com please", track_fn)
        self.assertIn('REPLACED', result)
        self.assertEqual(len(replacements), 1)
        self.assertEqual(replacements[0], 'test@example.com')

class ModernBERTConfigTest(unittest.TestCase):
    """Test ModernBERT model constants."""

    def test_pii_exports_from_init(self):
        """PII_LABELS and PII_LABEL_MAP should be importable from sct package."""
        from sct import PII_LABELS, PII_LABEL_MAP
        self.assertIsInstance(PII_LABELS, tuple)
        self.assertIsInstance(PII_LABEL_MAP, dict)


class ReversibleAnonymizationTest(unittest.TestCase):
    """Test reversible anonymization: AnonymizationMap + indexed placeholders."""

    def test_reversible_map_entries(self):
        """Map entries should have correct placeholder format and preserve originals."""
        from sct.utils.anonymization_map import AnonymizationMap
        amap = AnonymizationMap()

        p1 = amap.next_placeholder('PERSON')
        self.assertEqual(p1, '<PERSON_0>')
        p2 = amap.next_placeholder('PERSON')
        self.assertEqual(p2, '<PERSON_1>')
        p3 = amap.next_placeholder('LOCATION')
        self.assertEqual(p3, '<LOCATION_0>')

    def test_reversible_map_serialization(self):
        """to_dict/from_dict should round-trip correctly."""
        from sct.utils.anonymization_map import AnonymizationMap
        amap = AnonymizationMap()
        amap.add('<PERSON_0>', 'Alice', 'PERSON', 0, 5)
        amap.add('<LOCATION_0>', 'Berlin', 'LOCATION', 15, 21)

        data = amap.to_dict()
        restored = AnonymizationMap.from_dict(data)

        self.assertEqual(restored.session_id, amap.session_id)
        self.assertEqual(len(restored.entries), 2)
        self.assertEqual(restored.entries[0].placeholder, '<PERSON_0>')
        self.assertEqual(restored.entries[0].original, 'Alice')
        self.assertEqual(restored.entries[1].placeholder, '<LOCATION_0>')

class GLiClassConfigTest(unittest.TestCase):
    """Test GLiClass document classification config fields."""

    def test_gliclass_config_fields_exist(self):
        """GLiClass config fields should exist with defaults."""
        cfg = TextCleanerConfig(check_ner_process=False)
        self.assertFalse(cfg.check_classify_document)
        self.assertIsNone(cfg.gliclass_model)
        self.assertEqual(cfg.gliclass_labels, ())
        self.assertEqual(cfg.gliclass_threshold, 0.5)
        self.assertEqual(cfg.gliclass_classification_type, 'single-label')
        self.assertFalse(cfg.gliclass_onnx)

    def test_gliclass_classify_returns_list_mock(self):
        """classify() should return list of {label, score} dicts."""
        from sct.utils.gliclass_adapter import GLiClassAdapter
        adapter = GLiClassAdapter.__new__(GLiClassAdapter)
        adapter.labels = ['email', 'code']
        adapter.threshold = 0.5
        adapter._pipeline = MagicMock(return_value=[
            [{'label': 'email', 'score': 0.9}, {'label': 'code', 'score': 0.3}],
        ])
        results = adapter.classify("Dear Sir, please find attached...")
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 1)  # only email above threshold
        self.assertEqual(results[0]['label'], 'email')
        self.assertGreaterEqual(results[0]['score'], 0.5)


class ProcessResultTest(unittest.TestCase):
    """Test ProcessResult backward-compatible tuple wrapper."""

    def test_process_result_len(self):
        """len(ProcessResult) should be 3."""
        from sct.utils.process_result import ProcessResult
        r = ProcessResult('a', 'b', 'c')
        self.assertEqual(len(r), 3)

    def test_process_result_getitem(self):
        """ProcessResult[idx] should work like a tuple."""
        from sct.utils.process_result import ProcessResult
        r = ProcessResult('a', 'b', 'c')
        self.assertEqual(r[0], 'a')
        self.assertEqual(r[1], 'b')
        self.assertEqual(r[2], 'c')

    def test_process_result_metadata_empty_by_default(self):
        """metadata is an empty dict (never None) when none is given."""
        from sct.utils.process_result import ProcessResult
        r = ProcessResult('a', None, None)
        self.assertEqual(r.metadata, {})

    def test_process_result_equality_with_tuple(self):
        """ProcessResult should compare equal to a matching 3-tuple."""
        from sct.utils.process_result import ProcessResult
        r = ProcessResult('a', 'b', 'c')
        self.assertEqual(r, ('a', 'b', 'c'))

    def test_process_reversible_returns_metadata(self):
        """process() with replacement_mode='reversible' should set metadata."""
        from sct.utils.process_result import ProcessResult
        cfg = TextCleanerConfig(
            check_ner_process=False,
            replacement_mode='reversible',
        )
        cleaner = TextCleaner(cfg)
        result = cleaner.process("Hello world")
        self.assertIsInstance(result, ProcessResult)
        # Even without NER entities, metadata should have anon_map
        self.assertIsNotNone(result.metadata)
        self.assertIn('anon_map', result.metadata)

    def test_exports_from_init(self):
        """AnonymizationMap, MapEntry, ProcessResult should be importable from sct."""
        from sct import AnonymizationMap, MapEntry, ProcessResult
        self.assertIsNotNone(AnonymizationMap)
        self.assertIsNotNone(MapEntry)
        self.assertIsNotNone(ProcessResult)


if __name__ == "__main__":
    unittest.main(verbosity=2)
