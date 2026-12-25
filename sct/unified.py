"""Collect findings on one text stage, then protect their resolved spans once."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import asdict, dataclass, field, replace
import os
import re
import threading
import time
from typing import TYPE_CHECKING

from sct.coordinates import Projection, SourceMap
from sct.detector_windows import detect_with_chunking
from sct.detectors import Detector, DetectorCapabilities, DetectorSpec, DetectorUnavailable
from sct.detectors_builtin import BuiltinNERDetector, BuiltinRegexDetector
from sct.findings import Detection, DetectionContext
from sct.html_fragment import fragment_edits
from sct.policy_v2 import FindingDecision, UnifiedPrivacyPolicy
from sct.privacy import ProcessingMetrics
from sct.routing import DetectorRun, RoutingContext, RoutingPolicy
from sct.utils import constants, normtext
from sct.utils.anonymization_map import AnonymizationMap
from sct.utils.markers import PLACEHOLDER_TOKEN
from sct.utils.process_result import ProcessMetadata, ProcessResult
from sct.utils.synthetic import FAKER_GENERATORS
from sct.utils.ner_spans import drop_allowed

if TYPE_CHECKING:
    from sct.sct import TextCleaner


@dataclass(frozen=True)
class RenderedEdit:
    """Private value-free association between one rendered edit and its source cover."""
    start: int
    end: int
    source_projection: Projection
    action: str
    source_isolated: bool = False


@dataclass(frozen=True)
class UnifiedDocument:
    """Private document handoff: output map projects to the original input string."""
    result: ProcessResult = field(repr=False)
    source_map: SourceMap = field(repr=False)
    rendered_edits: tuple[RenderedEdit, ...] = field(default=(), repr=False)


_LINE_CONTENT = re.compile(r"[^\r\n]+")


def _whole_edit(mapping, transform, *, preserve_lines=False):
    if preserve_lines:
        return _sub(mapping, _LINE_CONTENT, lambda match: transform(match[0]))
    before = mapping._text
    after = transform(before)
    if after == before:
        return mapping
    return mapping.replace(0, len(before), after)


def _sub(mapping, pattern, replacement):
    matches = list(pattern.finditer(mapping._text))
    for match in reversed(matches):
        value = replacement(match) if callable(replacement) else replacement
        mapping = mapping.replace(match.start(), match.end(), value)
    return mapping


def _canonical(cleaner: TextCleaner, text: str) -> SourceMap:
    cfg = cleaner.cfg
    mapping = SourceMap.identity(text)
    edits = fragment_edits(text) if cfg.html_fragment_adapter else ()
    preserve_lines = bool(edits)
    for start, end, replacement in reversed(edits):
        mapping = mapping.replace(start, end, replacement)
    if cfg.check_fix_bad_unicode:
        # Whole-stage repair has a proven cover, but no claimed character alignment.
        mapping = _whole_edit(mapping, cleaner._fix_bad_unicode, preserve_lines=preserve_lines)
    if cfg.check_to_ascii_unicode:
        transform = cleaner._text_normaliser.to_ascii_unicode
        parts = [transform(char) for char in mapping._text]
        if ''.join(parts) == transform(mapping._text):
            for i in reversed(range(len(parts))):
                mapping = mapping.replace(i, i + 1, parts[i])
        else:
            mapping = _whole_edit(mapping, transform, preserve_lines=preserve_lines)
    if cfg.check_remove_emoji:
        mapping = _whole_edit(mapping, cleaner._text_normaliser.remove_emoji, preserve_lines=preserve_lines)
    # A parsed fragment already has its HTML boundaries. Decode escaped brackets after removal.
    if cfg.check_replace_html and not preserve_lines:
        mapping = _sub(mapping, cleaner._html_regex, cfg.replace_with_html)
    if cfg.check_fix_bad_unicode:
        mapping = _sub(mapping, normtext._MARKUP_OR_ENTITY, lambda m: normtext.unescape_markup(m.group()))
    if cfg.check_remove_isolated_letters:
        # The letter pattern consumes its leading whitespace.
        letter_replacement = (lambda match: match[0][0] if match[0][0] in '\r\n' else '') if preserve_lines else ''
        mapping = _sub(mapping, constants.ISOLATED_LETTERS_REGEX, letter_replacement)
    if cfg.check_remove_isolated_special_symbols:
        mapping = _whole_edit(mapping, cleaner._remove_isolated_special_symbols, preserve_lines=preserve_lines)
    if cfg.check_normalize_whitespace and not preserve_lines:
        mapping = _sub(mapping, re.compile(r'\s+'), ' ')
        mapping = _sub(mapping, re.compile(r'^ +| +$'), '')
    for callback in cfg.custom_pipeline_steps:
        if cfg.source_mapping == 'require_source':
            raise ValueError('Strict source mapping does not support opaque custom transforms')
        try:
            mapping = mapping.transform(callback)
        except Exception:
            raise ValueError('Custom transform failed in unified processing') from None
    return mapping


def _resolve(decisions: tuple[FindingDecision, ...],
             schema_hits: tuple[Detection, ...] = ()) -> list[tuple[int, int, FindingDecision]]:
    protected = sorted((d for d in decisions if d.action != 'keep'),
                       key=lambda d: (d.detection.start, d.detection.end, d.detection.detector_id, d.detection.entity_type))
    groups: list[list[FindingDecision]] = []
    ends: list[int] = []
    for decision in protected:
        hit = decision.detection
        if groups and hit.start < ends[-1]:
            groups[-1].append(decision)
            ends[-1] = max(ends[-1], hit.end)
        else:
            groups.append([decision])
            ends.append(hit.end)
    resolved = []
    for group, end in zip(groups, ends, strict=True):
        winner = min(group, key=lambda d: (
            d.action != 'redact', -(d.detection.end - d.detection.start),
            d.detection.start, not any(d.detection is hit for hit in schema_hits),
            d.detection.detector_id, d.detection.entity_type))
        resolved.append((group[0].detection.start, end, winner))
    return resolved


class UnifiedProcessor:
    """Keep provider instances on the process and thread that created them; threads share the built-in NER models."""

    def __init__(self, cleaner: TextCleaner):
        # Not the cleaner itself: a reference back would keep a dropped cleaner's models in memory.
        self._registry, self._cfg = cleaner._detector_registry, cleaner.cfg
        self._local = threading.local()
        # Keyed by process id: a forked child loads its own models and never waits for a load of its parent.
        self._ner: dict[int, Future[Detector]] = {}
        self.policy = cleaner._unified_policy or UnifiedPrivacyPolicy('default', '1', {})
        self.routing = RoutingPolicy(cleaner.cfg, unified_policy=self.policy)
        self.specs = (cleaner.cfg.routing_fast_specs + cleaner.cfg.routing_full_specs) or cleaner.cfg.detector_specs or (
            (DetectorSpec('builtin_regex'), DetectorSpec('builtin_ner')) if cleaner.cfg.check_ner_process
            else (DetectorSpec('builtin_regex'),))

    def share_ner(self, other: UnifiedProcessor) -> None:
        """Use the NER models of *other*, whose config has the same NER fields."""
        self._ner = other._ner

    def _create(self, spec: DetectorSpec) -> Detector:
        registry, cfg = self._registry, self._cfg
        if spec.name != 'builtin_ner' or spec.options:  # create() rejects NER options
            return registry.create(spec, cfg)
        pid, own = os.getpid(), Future[Detector]()
        shared = self._ner.setdefault(pid, own)
        if shared is own:
            try:
                own.set_result(registry.create(spec, cfg))
            except BaseException as error:
                del self._ner[pid]  # threads already waiting get this error; a later call tries again
                # A signal such as Ctrl-C is meant for this thread only.
                own.set_exception(error if isinstance(error, Exception) else DetectorUnavailable('NER load interrupted'))
                raise
        return shared.result()

    def _detectors(self, *, skip_ner=False, indices=None):
        if getattr(self._local, 'pid', None) != os.getpid():
            self._local.detectors = {}
            self._local.pid = os.getpid()
        selected = []
        for index in range(len(self.specs)) if indices is None else indices:
            spec = self.specs[index]
            if skip_ner and spec.name == 'builtin_ner':
                continue
            try:
                if index not in self._local.detectors:
                    self._local.detectors[index] = self._create(spec)
            except DetectorUnavailable:
                raise DetectorUnavailable("Selected detector unavailable; check dependencies and network permission") from None
            except Exception:
                raise ValueError("Selected detector could not initialize; check its configuration") from None
            selected.append((index, self._local.detectors[index]))
        return tuple(selected)

    def process(self, cleaner: TextCleaner, text: str, context: DetectionContext, *,
                protect_value: tuple[str, ...] = ()) -> UnifiedDocument:
        cfg = cleaner.cfg
        started = time.perf_counter()
        if not text or text.isspace():
            empty_metadata = cleaner._empty_metadata(text)
            if cfg.routing_policy != 'always_run':
                empty_metadata['routing_v1'] = {'version': 1, 'policy_identity': self.routing.identity,
                    'executed_stages': [], 'detector_calls': 0, 'skipped_ids': [],
                    'reasons': ['empty_input'], 'status': 'no_stages'}
            empty_metadata['findings_v2'] = []
            empty_metadata['counts_v2'] = {'version': 2, 'detector_hits': 0, 'resolved_replacements': 0}
            if cleaner._include_entities:
                empty_metadata['findings_v2_values'] = []
            empty_metadata.pop('findings', None)
            empty_metadata['provenance_v2'] = {'version': 2, 'detectors': [],
                'policy': {'name': self.policy.name, 'version': self.policy.version}}
            return UnifiedDocument(
                ProcessResult('', '', None, empty_metadata), SourceMap.identity(text).replace(0, len(text), ''))
        classes = None
        if cleaner._gliclass is not None:
            try:
                classes = cleaner._gliclass.classify(text)
            except Exception:
                raise ValueError("Document classification failed") from None
        language_decision = cleaner._language_decision(text)
        language, confidence, source, margin = (
            language_decision.language, language_decision.confidence, language_decision.source, language_decision.margin)
        cleaner._document_context.language = language
        cleaner._document_context.warnings = set()
        amap = AnonymizationMap() if cfg.replacement_mode == 'reversible' else None
        cleaner._document_context.anon_map = amap
        mapping = _canonical(cleaner, text)
        canonical = mapping._text
        if amap is not None:
            amap.reserved.update(PLACEHOLDER_TOKEN.findall(text))
            amap.reserved.update(PLACEHOLDER_TOKEN.findall(canonical))
            amap.reserved.update(tag for tag in cleaner._custom_markers if tag in text or tag in canonical)
        synthetic = cleaner._synthetic_replacer
        if synthetic:
            synthetic.reset_cache(text, language, cleaner._language_low_confidence(source, confidence, margin))
        hits = []
        regex_origins: dict[int, Detection] = {}
        provenance = []
        skip_ner = cleaner._skip_ner(language)
        ner_skipped = False
        completed: tuple[DetectorRun, ...] = ()
        route_context = RoutingContext(language_decision,
            tuple(dict.fromkeys((*cfg.routing_entity_types, *context.declared_entity_types))), len(canonical),
            requires_context=replace(context, document_format=None) != DetectionContext(),
            has_classification=classes is not None)
        route_reasons: list[str] = []
        skipped_ids: list[str] = []
        all_capabilities: list[DetectorCapabilities] = []
        seen_detector_ids: set[str] = set()
        while True:
            route = self.routing.plan(context=route_context, completed=completed)
            route_reasons.extend(route.reasons)
            skipped_ids.extend(route.skipped_ids)
            if not route.selected_ids:
                break
            stage = route.selected_ids[0]
            boundary = len(cfg.routing_fast_specs)
            indices = (range(boundary) if stage == 'fast' else range(boundary, len(self.specs)))
            if cfg.routing_policy == 'always_run':
                indices = range(len(self.specs))
            detectors = self._detectors(skip_ner=skip_ner, indices=indices)
            stage_skipped = skip_ner and (any(self.specs[i].name == 'builtin_ner' for i in indices)
                                         or any(isinstance(d, BuiltinNERDetector) for _, d in detectors))
            ner_skipped = ner_skipped or stage_skipped
            if stage_skipped:
                detectors = tuple((i, d) for i, d in detectors if not isinstance(d, BuiltinNERDetector))
            if cfg.language_policy != 'legacy' or cfg.unknown_language_action != 'multilingual':
                cleaner._document_context.warnings.update(cleaner._language_warnings(
                    source, confidence, margin, ner_skipped=ner_skipped))
            if cfg.routing_policy == 'always_run' and context.declared_entity_types and not protect_value:
                capable_types = {kind for _, detector in detectors if detector.capabilities.supports_context
                                 for kind in detector.capabilities.entity_types}
                if not set(context.declared_entity_types) <= capable_types:
                    raise ValueError('Required field hints have no context-capable detector')
            if cfg.routing_policy != 'always_run':
                for _, detector in detectors:
                    if detector.capabilities.id in seen_detector_ids:
                        raise ValueError('Routing detector aliases have duplicate capability identities')
                    seen_detector_ids.add(detector.capabilities.id)
            stage_warnings: set[str] = set()
            external_windowing = False
            for index, detector in detectors:
                capabilities = detector.capabilities
                detector_context = context if capabilities.supports_context else DetectionContext()
                helper = detector._helper if isinstance(detector, BuiltinRegexDetector) else None
                if helper is not None:
                    helper._document_context.warnings = stage_warnings
                try:
                    policy = self.specs[index].chunking
                    found, chunker = detect_with_chunking(
                        detector, canonical, language=language, context=detector_context,
                        document_format=context.document_format, policy=policy or cfg.detector_chunking,
                        inherited=policy is None, registry=cleaner._chunker_registry,
                        allow_network=cfg.allow_network_chunkers,
                    )
                    if not isinstance(found, tuple):
                        raise ValueError('Detector results must be a tuple')
                    for hit in found:
                        if not isinstance(hit, Detection):
                            raise ValueError('Detector result must contain Detection values')
                        hit.__post_init__()
                        hit.validate(canonical, coordinate_space='canonical')
                        if hit.detector_id != capabilities.id or hit.entity_type not in capabilities.entity_types:
                            raise ValueError('Detector finding does not match its declared capabilities')
                        if any(r.end > len(text) for r in hit.source_ranges):
                            raise ValueError('Detector source range exceeds the input')
                        projection = mapping.project(hit.start, hit.end)
                        projected_hit = replace(hit, source_ranges=projection.ranges,
                                                mapping_quality=projection.mapping_quality)
                        hits.append(projected_hit)
                        if isinstance(detector, BuiltinRegexDetector):
                            regex_origins[id(projected_hit)] = projected_hit
                except DetectorUnavailable:
                    raise DetectorUnavailable('Selected detector is unavailable during analysis') from None
                except Exception:
                    raise ValueError('Detector failed or returned invalid findings') from None
                finally:
                    if helper is not None:
                        cleaner._document_context.warnings.update(stage_warnings)
                        helper._document_context.clear()
                details = asdict(capabilities)
                if chunker != 'native':
                    details['chunker'] = chunker
                    external_windowing = True
                provenance.append(details)
            caps = tuple(detector.capabilities for _, detector in detectors)
            all_capabilities.extend(caps)
            status = 'failed' if stage_warnings else ('skipped' if stage_skipped else 'succeeded')
            completed += (DetectorRun(stage, caps, status, len(detectors), external_windowing),)
        if context.declared_entity_types and not protect_value:
            capable_types = {kind for cap in all_capabilities if cap.supports_context for kind in cap.entity_types}
            if not set(context.declared_entity_types) <= capable_types:
                raise ValueError('Required field hints have no context-capable detector')
        hits = drop_allowed(cleaner._allow_regex, canonical, hits, lambda hit: (hit.start, hit.end))
        schema_hits = []
        if protect_value and canonical:
            if cleaner._allow_regex is not None and cleaner._allow_regex.search(canonical):
                raise ValueError('protect_value conflicts with configured allow terms')
            for kind in protect_value:
                projection = mapping.project(0, len(canonical))
                hit = Detection(kind, 0, len(canonical), 'field_schema', None, 'canonical',
                                projection.ranges, projection.mapping_quality)
                hits.append(hit)
                schema_hits.append(hit)
            provenance.append({'id': 'field_schema', 'version': '1', 'entity_types': protect_value})
        if amap is not None:
            for kind in {hit.entity_type for hit in hits}:
                marker = re.compile(rf"<{re.escape(kind)}_[0-9]+>")
                amap.reserved.update(marker.findall(text))
                amap.reserved.update(marker.findall(canonical))
        try:
            decisions = self.policy.evaluate(tuple(hits))
        except ValueError:
            if protect_value:
                raise ValueError('protect_value conflicts with the selected protection policy') from None
            raise
        for decision in decisions:
            if any(decision.detection is hit for hit in schema_hits):
                kind = decision.detection.entity_type
                label = constants.LEGACY_TYPE_NAMES.get(kind, kind) if cfg.legacy_type_names else kind
                if decision.action == 'keep' or (decision.action != 'redact'
                        and cleaner._tags.get(label, f'<{label}>') is None):
                    raise ValueError('protect_value conflicts with the selected protection policy or tag')
        resolved = _resolve(decisions, tuple(schema_hits))
        replacements = []
        for start, end, decision in resolved:
            kind = decision.detection.entity_type
            original = canonical[start:end]
            if decision.action == 'redact':
                value = '<REDACTED>'
            elif amap is not None:
                value = amap._record_replacement(original, kind, start, end)
            elif synthetic and kind in FAKER_GENERATORS:
                value = synthetic.get_replacement(kind, original)
            else:
                label = constants.LEGACY_TYPE_NAMES.get(kind, kind) if cfg.legacy_type_names else kind
                tag = cleaner._tags.get(label, f'<{label}>')
                value = tag if tag is not None else ''.join(constants.CURRENCIES.get(char, char) for char in original)
            replacements.append((start, end, value))
        rendered_edits = []
        output_delta = 0
        for (start, end, value), (_, _, decision) in zip(replacements, resolved, strict=True):
            output_start = start + output_delta
            projection = mapping.project(start, end)
            isolated = mapping._is_isolated(start, end)
            rendered_edits.append(RenderedEdit(output_start, output_start + len(value),
                                               projection, decision.action, isolated))
            output_delta += len(value) - (end - start)
        for start, end, value in reversed(replacements):
            mapping = mapping.replace(start, end, value)
        metadata: ProcessMetadata = {
            'source_chars': len(text), 'regex_counts': {}, 'entity_counts': {},
            'language_confidence': confidence, 'language_source': source,
            'warnings': sorted(cleaner._document_context.warnings),
            'provenance': {'backend': None, 'models': []},
            'findings_v2': [asdict(decision.detection) | {
                'source_ranges': [asdict(r) for r in decision.detection.source_ranges],
                'action': decision.action, 'reason': decision.reason,
                'builtin_regex_origin': id(decision.detection) in regex_origins} for decision in decisions],
            'counts_v2': {'version': 2, 'detector_hits': len(hits), 'resolved_replacements': len(resolved)},
            'provenance_v2': {'version': 2, 'detectors': provenance,
                              'policy': {'name': self.policy.name, 'version': self.policy.version}},
        }
        metadata.update(cleaner._language_metadata(language_decision, ner_skipped=ner_skipped))
        if cfg.routing_policy != 'always_run':
            metadata['routing_v1'] = {'version': 1, 'policy_identity': self.routing.identity,
                'executed_stages': [run.stage_id for run in completed],
                'detector_calls': sum(run.calls for run in completed), 'skipped_ids': skipped_ids,
                'reasons': route_reasons,
                'status': 'stages_incomplete' if any(run.status != 'succeeded' for run in completed) else 'stages_finished'}
        if cleaner._include_entities:
            metadata['findings_v2_values'] = [
                {'finding_index': index, 'coordinate_space': 'canonical', 'value': canonical[hit.start:hit.end]}
                for index, hit in enumerate(hits)]
        if amap is not None:
            if cleaner._token_store is not None:
                metadata['anon_map_reference'] = cleaner._token_store.save(amap)
            else:
                metadata['anon_map'] = amap
        if classes is not None:
            metadata['classes'] = classes
        output = mapping._text
        stat = cleaner._build_stat_text(output, language) if cfg.check_statistical_model_processing else None
        if cleaner._metrics_callback:
            cleaner._metrics_callback(ProcessingMetrics(
                (time.perf_counter() - started) * 1000, language, None, self.policy.name, {}))
        return UnifiedDocument(ProcessResult(output, stat, language, metadata), mapping, tuple(rendered_edits))
