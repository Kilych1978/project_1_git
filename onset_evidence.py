"""Fixed-reference onset verification for an independently screened source clock.

This observer adds controls to existing spectral/PCM protection. It never
replaces their records, proves a raw clock, or grants permission to render.
The source clock is only a BEFORE search prior. Actual audio is searched at
the identity clock using the original physical projection and normalization.
"""
from __future__ import annotations

import copy
import math

from coarse_evidence import compile_native_clock, mapped_source_offset
from onset_clock import measure_onset_clock


EVIDENCE_KIND = 'onset_common_audio'
TIMING_GRID = 'ONSET_FIXED_REFERENCE_PRIMARY'
_LIMIT = 512
_STEP = 60.
_PHASE = 30.
_UNCERTAINTY = .012


def _known(report):
    hold = [row for row in report.get('windows', ()) if row.get('role') == 'HOLD']
    return bool(report.get('supported') is True and len(hold) == 4
                and hold[1].get('support') == 'SUPPORTED'
                and hold[1].get('distinct_matched_flux_peaks', 0) >= 2
                and report.get('gates') and all(report['gates'].values()))


def _predict(report, query):
    clock = report['clock']
    return float(clock['reference_at_pivot'] + clock['rate'] * (query - clock['pivot']))


def _uncertainty(report):
    return max(_UNCERTAINTY, float(report.get('timing_uncertainty_sec') or _UNCERTAINTY))


def _close_pcm(value):
    mmap = getattr(value, '_mmap', None)
    if mmap is not None:
        mmap.close()


class RegionalOnsetEvidence:
    """Append bounded onset controls while preserving the wrapped evidence.

    The caller must independently establish regional eligibility and raw PCM
    protection before installing this wrapper. ``source_clock_plan`` must be
    the exact original-input, single-piece proposal, never a rendered fit.
    """

    def __init__(self, evidence, source_clock_plan, *, _source=None):
        self.evidence = evidence
        self._source = _source
        original = self if _source is None else _source._original()
        self.source_clock_plan = copy.deepcopy(source_clock_plan)
        self._reference = self._target = None
        self._cache = {}
        source_duration = float(original.target_bank.duration)
        reference_duration = float(original.reference_bank.duration)
        mapping = compile_native_clock({'native_clock_plan': self.source_clock_plan},
                                       source_duration=source_duration,
                                       reference_duration=reference_duration)
        if (len(mapping.pieces) != 1 or len(self.source_clock_plan.get('clocks', ())) != 1
                or self.source_clock_plan.get('actual_output_verified') is True):
            raise ValueError('Onset verification requires one original-source clock piece.')
        piece = mapping.pieces[0]
        a = float((piece.reference[-1] - piece.reference[0]) /
                  (piece.target[-1] - piece.target[0]))
        b = float(piece.reference[0] - a * piece.target[0])
        if not math.isfinite(a) or not math.isfinite(b) or a <= 0:
            raise ValueError('Onset verification requires a finite increasing source clock.')
        self._source_clock = (a, b)
        if _source is None:
            # This flag affects only the existing output decode. It retains
            # its physical 12 kHz stream without adding another audio decode.
            backend = evidence
            while hasattr(backend, 'evidence'):
                backend = backend.evidence
            backend._original()._retain_for_onset = True

    def __getattr__(self, name):
        return getattr(self.evidence, name)

    def _original(self):
        return self if self._source is None else self._source._original()

    def _pcm(self):
        if self._reference is None:
            self._reference = self.reference_bank.open_pcm()
            try:
                self._target = self.target_bank.open_pcm()
            except Exception:
                _close_pcm(self._reference)
                self._reference = None
                raise
        return self._reference, self._target

    def _schedule(self):
        # Freeze all REFERENCE queries before either BEFORE or AFTER reads.
        # Every query has a complete 32 s reference context. Source prior
        # edge failures stay UNKNOWN on this same denominator.
        duration = float(self._original().reference_bank.duration)
        count = max(0, int(math.floor((duration - 17. - _PHASE) / _STEP)) + 1)
        if count <= _LIMIT:
            indices = range(count)
        else:
            # Deterministic, bounded stratification depends only on duration.
            indices = [int(i * (count - 1) // (_LIMIT - 1)) for i in range(_LIMIT)]
        return [_PHASE + _STEP * i for i in indices]

    def _observe(self, reference_time):
        key = round(float(reference_time), 9)
        if key in self._cache:
            return self._cache[key]
        query = float(reference_time)
        original = self._original()
        if self._source is None:
            a, b = self._source_clock
            hint = (query - b) / a
            if hint < 0 or not math.isfinite(hint):
                result = {'supported': False, 'status': 'INSUFFICIENT_CONTEXT',
                          'reason': 'SOURCE_SEARCH_PRIOR_OUTSIDE_INPUT', 'windows': (), 'gates': None}
            else:
                reference, source = self._pcm()
                result = measure_onset_clock(
                    source, reference, 12000, query, hint,
                    reference_layout=original.target_bank.parameters['physical_channels'],
                    target_layout=original.reference_bank.parameters['physical_channels']).to_dict()
        else:
            before = original._observe(query)
            if not _known(before):
                # Never permit new AFTER selection to establish a source event.
                result = {'supported': False, 'status': 'UNVERIFIABLE',
                          'reason': 'ORIGINAL_SOURCE_EVENT_UNKNOWN', 'windows': (), 'gates': None}
            else:
                reference, actual = self._pcm()
                result = measure_onset_clock(
                    actual, reference, 12000, query, query,
                    reference_layout=self.target_bank.parameters['physical_channels'],
                    target_layout=original.reference_bank.parameters['physical_channels'],
                    frozen_projection=before['selected_views'],
                    frozen_normalization=before['normalization']).to_dict()
        self._cache[key] = result
        return result

    def _row(self, query, sync_map, native_mapping):
        original = self._original()
        before = original._observe(query)
        observation = self._observe(query)
        before_known = _known(before)
        source_time = _predict(before, query) if before_known else None
        before_offset = None if source_time is None else query - source_time
        predicted = (None if source_time is None else
                     mapped_source_offset(sync_map, source_time, native_mapping=native_mapping))
        exact = 'native_clock_plan' in sync_map
        omitted = bool(exact and before_known and predicted is None)
        after_known = bool(before_known and _known(observation) and not omitted)
        observed_time = _predict(observation, query) if _known(observation) else None
        after_offset = None if not after_known else query - observed_time
        actual = self._source is not None
        expected = 0. if actual else predicted
        error = None if after_offset is None or expected is None else abs(after_offset - expected)
        uncertainty, before_uncertainty = _uncertainty(observation), _uncertainty(before)
        before_score = float(before['hold_frozen_mean']) if before_known else None
        score = float(observation['hold_frozen_mean']) if after_known else None
        status = ('CONFIRMED_MAP' if error <= max(.020, uncertainty) else 'CONFIRMED_DISCREPANCY') if after_known else 'UNRESOLVED'
        before_status = ('CONFIRMED_MAP' if abs(before_offset) <= max(.020, before_uncertainty)
                         else 'CONFIRMED_DISCREPANCY') if before_known else 'UNRESOLVED'
        holds = [row for row in observation.get('windows', ()) if row.get('role') == 'HOLD']
        residuals = [match['residual_sec'] for row in holds if row.get('support') == 'SUPPORTED'
                     for match in row.get('matches', ())]
        disagreement = None if not residuals else max(residuals) - min(residuals)
        left = holds[0] if holds and holds[0].get('support') == 'SUPPORTED' else None
        right = next((row for row in holds[2:] if row.get('support') == 'SUPPORTED'), None)
        left_score = float(left['frozen_score']) if after_known and left is not None else None
        right_score = float(right['frozen_score']) if after_known and right is not None else None
        selection = before.get('selected_views') or {}
        reverse_rate = (observation.get('clock') or {}).get('rate')
        return {
            'target_time': float(query if source_time is None else source_time),
            'source_event_time': source_time, 'source_event_known': before_known,
            'reference_time': float(query), 'comparison_reference_time': float(query),
            'comparison_key': f'onset-reference:{float(query):.9f}',
            'rendered_target_time': observed_time if actual and after_known else None,
            'predicted_offset': predicted, 'source_map_offset': predicted,
            'before_offset': before_offset, 'before_selected_offset': before_offset,
            'before_correlation': before_score, 'before_selected_correlation': before_score,
            'before_bidirectional_offset': before_offset,
            'before_bidirectional_correlation': before_score,
            'before_bidirectional_status': before_status,
            'before_error': None if before_offset is None else abs(before_offset),
            'before_error_raw': None if before_offset is None else abs(before_offset),
            'after_offset': after_offset, 'after_correlation': score, 'after_error': error,
            'raw_after_offset': after_offset, 'raw_after_correlation': score,
            'bidir_left_offset': after_offset, 'bidir_right_offset': after_offset,
            'bidir_consensus_offset': after_offset, 'bidir_consensus_correlation': score,
            'bidir_left_correlation': left_score, 'bidir_right_correlation': right_score,
            'bidir_disagreement': disagreement, 'bidir_prediction_error': error,
            'bidir_status': status, 'feature_backend': True, 'evidence_kind': EVIDENCE_KIND,
            'estimator': EVIDENCE_KIND, 'before_estimator': EVIDENCE_KIND,
            'after_estimator': EVIDENCE_KIND, 'timing_grid': TIMING_GRID,
            'uncertainty_sec': uncertainty, 'before_uncertainty_sec': before_uncertainty,
            'feature_status': 'CONFIRMED' if after_known else 'UNVERIFIABLE',
            'feature_original_status': 'CONFIRMED' if before_known else before.get('status'),
            'feature_observed_status': observation.get('status'),
            'feature_observed_offset': None if observed_time is None else query - observed_time,
            'feature_verification_lost': bool(omitted or actual and before_known and not after_known),
            'feature_map_event_omitted': omitted, 'feature_exact_source_plan': exact,
            'feature_actual_output': actual,
            'feature_rate': None if reverse_rate is None else 1. / float(reverse_rate),
            'reference_view': selection.get('target'), 'target_view': selection.get('reference'),
            'feature_band': copy.deepcopy(selection.get('bands')),
            'frozen_selection': copy.deepcopy(selection),
            'feature_normalization': copy.deepcopy(before.get('normalization')),
            'feature_validation_scope': {
                'reference_query_fixed_before_render': True,
                'source_event_coordinates': 'original SOURCE',
                'before_search_prior': 'independent original-source clock; search prior only',
                'after_search_prior': 'identity; fixed full +/-0.25 second search',
                'normalization_origin': 'BEFORE TRAIN physical PCM; spectral floors, flux RMS, channels and band mask frozen',
                'central_hold_index': 1, 'minimum_distinct_attacks': 2,
                'bidirectional_scope': 'disjoint temporal onset checks, not reciprocal raw PCM',
                'left_hold_center_local_sec': None if left is None else left['center_local'],
                'right_hold_center_local_sec': None if right is None else right['center_local'],
                'raw_clock_proven': False, 'render_authorized': False,
            },
            'feature_validation_interval_sec': _STEP, 'feature_requested_interval_sec': _STEP,
            'probes': copy.deepcopy(observation.get('windows', ())),
            'holdouts': copy.deepcopy(holds), 'feature_hit_boundary': False,
            'feature_reason': ('KNOWN_SOURCE_EVENT_OMITTED_BY_EXACT_CLOCK_PLAN' if omitted
                               else observation.get('reason', '')),
        }

    def validate(self, sync_map, target_duration, progress=None, interval_sec=None):
        original = self._original()
        mapping = compile_native_clock(sync_map, source_duration=original.target_bank.duration,
                                       reference_duration=original.reference_bank.duration)
        rows = self.evidence.validate(sync_map, target_duration, progress, interval_sec=interval_sec)
        times = self._schedule()
        if progress is not None:
            progress.stage('НЕЗАВИСИМАЯ ПРОВЕРКА АТАК ОБЩИХ ЗВУКОВ', 0.)
        for index, query in enumerate(times, 1):
            rows.append(self._row(query, sync_map, mapping))
            if progress is not None:
                def stamp(value):
                    seconds=max(0,int(round(value)))
                    return f'{seconds//3600:02d} ч {seconds//60%60:02d} мин {seconds%60:02d} с'
                progress.update(100. * index / len(times),
                    f'{index}/{len(times)} | эталон с {stamp(query-15.)} по {stamp(query+17.)}')
        if progress is not None:
            progress.done(100., 'Проверка атак завершена')
        return rows

    def for_output(self, output_info, output_dir, progress=None):
        return RegionalOnsetEvidence(self.evidence.for_output(output_info, output_dir, progress),
                                     self.source_clock_plan, _source=self._original())

    def close(self):
        for name in ('_reference', '_target'):
            _close_pcm(getattr(self, name))
            setattr(self, name, None)
        self.evidence.close()
