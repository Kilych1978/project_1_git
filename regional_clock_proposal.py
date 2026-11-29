"""Bounded original-SOURCE onset clocks with an external verification grid.

Original spectral correspondences only bound local searches. Each observer
fits its own frozen TRAIN/HOLD protocol; none proves a waveform clock. The
outer TRAIN and VERIFY contexts exclude all input reads, including bounded
bootstrap searches and their normalization crops.
Only one externally verified affine clock may become a plan candidate. Every
other branch and transition remains a review proposal, without a cut point.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

import onset_clock
import joint_envelope_clock
from clock_plan import assemble_clock_plan
from stable_clock import fit_stable_clocks

_CONTEXT = 32.
_PIVOT = 15.
_INTERVAL = 120.
_MAX_QUERIES = 64
_SEARCH = .25
_MAX_HINT_DISTANCE = 60.


def _number(value):
    try:
        if isinstance(value, (str, bytes, bool, np.bool_)):
            return None
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _pcm(value, name):
    if (not isinstance(value, np.ndarray) or value.ndim not in (1, 2)
            or len(value) < 2 or value.dtype.kind not in 'fiu'
            or value.ndim == 2 and not 1 <= value.shape[1] <= 32):
        raise ValueError(name + ' requires retained numeric physical PCM arrays.')
    result = value.view()
    result.flags.writeable = False
    return result


def _progress(progress, phase, index, total, row=None):
    if progress is None:
        return
    row = row or {}
    event = dict(phase=phase, index=index, total=total,
                 source_time=row.get('source_time'), reference_hint=row.get('reference_hint'),
                 status=row.get('status'))
    if callable(progress):
        progress(event)
    elif index == 0:
        title = {'regional_train': 'ПОИСК ОБЩИХ ЗВУКОВ: ОПОРНЫЕ УЧАСТКИ',
                 'regional_verify': 'ПОИСК ОБЩИХ ЗВУКОВ: ОТДЕЛЬНАЯ ПРОВЕРОЧНАЯ СЕТКА',
                 'regional_bootstrap': 'ПОИСК ОБЩИХ ЗВУКОВ: ПРЕДВАРИТЕЛЬНЫЕ ПОДСКАЗКИ'}[phase]
        progress.stage(title, 0.)
    else:
        source = row.get('source_time')
        def stamp(value):
            seconds = max(0, int(round(value)))
            return f'{seconds//3600:02d} ч {seconds//60%60:02d} мин {seconds%60:02d} с'
        begin = max(0., math.floor(source-_PIVOT)) if source is not None else 0.
        area = f'Исходник с {stamp(begin)} по {stamp(begin+_CONTEXT)}'
        status = ('подтверждено' if row.get('status') == 'CONFIRMED'
                  else 'найдена подсказка' if row.get('status') == 'SEARCH_HINT' else 'нет подтверждения')
        progress.update(100. * index / max(1, total),
                        f'{index}/{total} | {area} | {status}')
        if index == total:
            progress.done(100., 'Проверка исходных регионов завершена')


def _hints(observations, source_duration, reference_duration):
    hints, audit = [], []
    for index, row in enumerate(observations):
        reason = None
        if not isinstance(row, dict):
            audit.append(dict(input_index=index, reason='INVALID_ORIGINAL_SPECTRAL_HINT'))
            continue
        source = _number(row.get('source_event_time') if 'source_event_time' in row else row.get('target_time'))
        reference = _number(row.get('reference_time'))
        offset = _number(row.get('offset', row.get('before_selected_offset')))
        if reference is None and source is not None and offset is not None:
            reference = source + offset
        status = row.get('feature_status', row.get('status'))
        if status is None and row.get('accepted_for_tracking') is True:
            status = 'CONFIRMED'
        uncertainty = _number(row.get('uncertainty_sec', .020))
        rate = _number(row.get('rate', row.get('feature_rate', 1.)))
        rate_uncertainty = _number(row.get('rate_uncertainty'))
        if rate_uncertainty is None and uncertainty is not None:
            rate_uncertainty = 2 * uncertainty / 6.
        if (row.get('feature_actual_output') is True or row.get('actual_output') is True
                or row.get('output_map_consulted') is True):
            reason = 'ACTUAL_OUTPUT_IS_NOT_ORIGINAL_SOURCE_HINT'
        elif status != 'CONFIRMED' or row.get('source_event_known') is False:
            reason = 'ORIGINAL_SPECTRAL_HINT_NOT_CONFIRMED'
        elif (source is None or reference is None or not 0 <= source < source_duration
              or not 0 <= reference < reference_duration):
            reason = 'ORIGINAL_HINT_OUTSIDE_PCM_DOMAIN'
        elif offset is not None and abs(reference-source-offset) > 1.e-6:
            reason = 'ORIGINAL_HINT_COORDINATES_DISAGREE'
        elif (uncertainty is None or not 0 < uncertainty <= _SEARCH or rate is None
              or not .92 <= rate <= 1.08 or rate_uncertainty is None or rate_uncertainty < 0):
            reason = 'ORIGINAL_HINT_UNCERTAINTY_OR_RATE_UNBOUNDED'
        item = dict(id=str(row.get('comparison_key', row.get('id', f'spectral:{index}'))),
                    input_index=index, source_time=source, reference_hint=reference,
                    rate_hint=rate, uncertainty_sec=uncertainty, rate_uncertainty=rate_uncertainty,
                    hint_basis='ORIGINAL_SPECTRAL_SOURCE_EVENT')
        if reason:
            audit.append({**item, 'reason': reason})
        else:
            hints.append(item)
    return sorted(hints, key=lambda h: (h['source_time'], h['id'])), audit


def _nearest_hint(source, hints):
    bounded = []
    for hint in hints:
        distance = source-hint['source_time']
        uncertainty = hint['uncertainty_sec'] + abs(distance)*hint['rate_uncertainty']
        if abs(distance) <= _MAX_HINT_DISTANCE and uncertainty <= _SEARCH:
            bounded.append((abs(distance), hint['source_time'], hint['id'], distance, uncertainty, hint))
    if not bounded:
        return None
    _, _, _, distance, uncertainty, hint = min(bounded, key=lambda item: item[:3])
    return {**hint, 'reference_hint': hint['reference_hint']+hint['rate_hint']*distance,
            'hint_distance_sec': abs(distance), 'hint_uncertainty_sec': uncertainty}


def _schedule(duration, shift):
    count = max(0, math.floor((duration-(_CONTEXT-_PIVOT)-(_PIVOT+shift))/_INTERVAL)+1)
    indices = np.arange(count, dtype=np.int64)
    if count > _MAX_QUERIES:
        indices = np.unique(np.rint(np.linspace(0, count-1, _MAX_QUERIES)).astype(np.int64))
    return [float(_PIVOT+shift+int(i)*_INTERVAL) for i in indices], count


def _context(source, reference):
    return dict(source=[float(math.floor(source-_PIVOT)), float(math.floor(source-_PIVOT)+_CONTEXT)],
                reference=[float(math.floor(reference-_PIVOT)), float(math.floor(reference-_PIVOT)+_CONTEXT)])


def _overlap(first, second):
    return any(min(first[axis][1], second[axis][1])-max(first[axis][0], second[axis][0]) > 1.e-9
               for axis in ('source', 'reference'))



def _read_context(intervals, source_duration, reference_duration):
    """Conservatively reserve all reads, including bootstrap normalizers."""
    if not isinstance(intervals, Mapping):
        raise ValueError('SEARCH_HINT_FULL_READ_INTERVALS_MISSING')
    context = {}
    for axis, duration in (('source', source_duration), ('reference', reference_duration)):
        values = intervals.get(axis)
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError('SEARCH_HINT_FULL_READ_INTERVALS_INVALID')
        if len(values) == 2 and all(_number(value) is not None for value in values):
            values = [values]
        checked = []
        for value in values:
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError('SEARCH_HINT_FULL_READ_INTERVALS_INVALID')
            first, last = map(_number, value)
            if first is None or last is None or not 0 <= first < last <= duration+1.e-9:
                raise ValueError('SEARCH_HINT_FULL_READ_INTERVALS_OUTSIDE_PCM')
            checked.append([first, last])
        context[axis] = [min(value[0] for value in checked), max(value[1] for value in checked)]
        if context[axis][1]-context[axis][0] > (32. if axis == 'source' else 56.)+1.e-9:
            raise ValueError('SEARCH_HINT_READ_BUDGET_EXCEEDED')
    return context


def _combined_context(first, second):
    if first is None:
        return second
    if second is None:
        return first
    return {axis: [min(first[axis][0], second[axis][0]), max(first[axis][1], second[axis][1])]
            for axis in ('source', 'reference')}


def _bootstrap_search(reference, target, sr, source, observer, reference_channels, target_channels):
    """Only this freshly invoked bounded search can supply a SEARCH_HINT.

    Serialized input observations never enter this path. A hint only selects
    the subsequent observer search strip; it supplies no fitting event.
    """
    source_duration, reference_duration = len(target)/sr, len(reference)/sr
    module = None
    # If a callback fails after reading, reserve a conservative full potential
    # read instead of allowing a failed TRAIN search to leak into VERIFY.
    reserved = dict(source=[max(0., math.floor(source-15.)), min(source_duration, math.floor(source-15.)+32.)],
                    reference=[max(0., math.floor(source-28.)), min(reference_duration, math.ceil(source+28.))])
    try:
        import clock_search_hints as module
        planner = getattr(module, 'search_hint_read_intervals', None)
        if planner is not None:
            planned = planner(source, sr, source_duration, reference_duration)
            reserved = _read_context(planned, source_duration, reference_duration)
        callback = observer or module.propose_clock_search_hint
        report = callback(reference, target, sr, source,
                          reference_channels=reference_channels, target_channels=target_channels)
        module.validate_clock_search_hint(report, reference, target, sr, source)
        reserved = _read_context(report.get('raw_read_intervals'), source_duration, reference_duration)
        summary = _plain(report)
        if (report.get('source_event_known') is not False or report.get('raw_clock_proven') is not False
                or report.get('render_authorized') is not False):
            raise ValueError('SEARCH_HINT_EXCEEDS_SEARCH_ONLY_SCOPE')
        if report.get('status') != 'SEARCH_HINT':
            return None, dict(protocol_valid=True, report=summary), reserved
        source_time, reference_time, rate, uncertainty = (_number(report.get(name)) for name in
                                                         ('source_time', 'reference_time', 'rate', 'uncertainty_sec'))
        if (source_time is None or abs(source_time-source) > 1.e-9 or reference_time is None
                or not 0 <= reference_time < reference_duration or rate is None or not .92 <= rate <= 1.08
                or uncertainty is None or not 0 < uncertainty <= _SEARCH):
            raise ValueError('SEARCH_HINT_COORDINATES_OR_UNCERTAINTY_INVALID')
        hint = dict(id=f'bootstrap:{source:.9f}', source_time=source, reference_hint=reference_time,
                    rate_hint=rate, uncertainty_sec=uncertainty, hint_uncertainty_sec=uncertainty,
                    rate_uncertainty=_number(report.get('rate_uncertainty')), hint_distance_sec=0.,
                    hint_basis='JOINT_ENVELOPE_SEARCH_HINT', source_event_known=False)
        return hint, dict(protocol_valid=True, report=summary), reserved
    except Exception as error:
        return None, dict(protocol_valid=False, reason=str(error), error_type=type(error).__name__), reserved


def _immutable(array):
    if not isinstance(array, np.ndarray) or array.flags.writeable:
        return False
    owner = array
    while isinstance(owner, np.ndarray) and owner.base is not None:
        owner = owner.base
    return isinstance(owner, bytes) or isinstance(owner, memoryview) and owner.readonly


def _close(first, second, tolerance=1.e-8):
    return _number(first) is not None and _number(second) is not None and abs(float(first)-float(second)) <= tolerance


def _validated(report, module, source, hint, sr, reference, target):
    """Revalidate immutable protocol, selected grid, frozen score and all windows.

    ``supported`` is checked only after independent evidence checks. Observer
    injection is useful for testing but an unstructured fake cannot grant a
    correspondence, physical-clock proof or render authorization.
    """
    onset = module is onset_clock
    report_type = onset_clock.OnsetClockReport if onset else joint_envelope_clock.CoarseClockReport
    evidence_type = onset_clock.OnsetEvidence if onset else joint_envelope_clock.ClockEvidence
    if not isinstance(report, report_type):
        raise ValueError('OBSERVER_REPORT_NOT_IMMUTABLE_PROTOCOL_TYPE')
    if report.get('raw_clock_proven') is not False or report.get('render_authorized') is not False:
        raise ValueError('OBSERVER_EXCEEDS_COARSE_EVIDENCE_SCOPE')
    protocol, footprints = report.get('protocol'), report.get('footprints')
    if not isinstance(protocol, Mapping) or not isinstance(footprints, Mapping):
        raise ValueError('MISSING_OBSERVER_PROTOCOL')
    expected = dict(version=1, context_limit_sec=32., pivot_local_sec=15.,
                    source_center_sec=source, reference_hint_sec=hint,
                    train_centers_local_sec=module._TRAIN, hold_centers_local_sec=module._HOLD,
                    template_width_sec=module._WIDTH, search_halfwidth_sec=.25,
                    rate_requested=module._RATE_BOUNDS, rate_step=module._RATE_STEP,
                    intercept_step_sec=module._INTERCEPT_STEP)
    for name, value in expected.items():
        if _plain(protocol.get(name)) != _plain(value):
            raise ValueError('OBSERVER_FIXED_PROTOCOL_MISMATCH:' + name)
    if _plain(footprints) != _plain(module._footprints(source, hint, sr)):
        raise ValueError('OBSERVER_FULL_WINDOW_FOOTPRINTS_MISMATCH')
    for role, pcm, center in (('reference', reference, hint), ('target', target, source)):
        _, _, bounds = module._crop(pcm, sr, center-15.)
        if _plain(protocol.get(role+'_context_sec')) != _plain(bounds):
            raise ValueError('OBSERVER_CONTEXT_READ_MISMATCH')
        if footprints.get(role+'_roles_disjoint') is not True:
            raise ValueError('OBSERVER_TRAIN_HOLD_OVERLAP')
        if report.get('supported') and any(a < bounds[0] or b > bounds[1]
                                         for part in ('train', 'hold') for a, b in footprints[role+'_'+part]):
            raise ValueError('OBSERVER_INCOMPLETE_FIXED_WINDOWS')
    if not report.get('supported'):
        return []
    evidence = report.evidence
    if not isinstance(evidence, evidence_type):
        raise ValueError('SUPPORTED_OBSERVER_HAS_NO_IMMUTABLE_EVIDENCE')
    names = ('rates', 'pivot_corrections', 'local_delays', 'valid', 'train_curves',
             'hold_curves', 'train_scores', 'hold_scores') + (('variants',) if onset else ())
    if not all(_immutable(getattr(evidence, name, None)) for name in names):
        raise ValueError('OBSERVER_EVIDENCE_IS_MUTABLE')
    rates, corrections, delays, pred, valid = module._grid()
    for name, expected_array in (('rates', rates), ('pivot_corrections', corrections),
                                 ('local_delays', delays), ('valid', valid)):
        if not np.array_equal(getattr(evidence, name), expected_array):
            raise ValueError('OBSERVER_SEARCH_GRID_MISMATCH')
    if onset:
        if (evidence.variants.ndim != 2 or evidence.variants.shape[1] != 3
                or not len(evidence.variants) or evidence.train_curves.shape != (4, len(delays), len(evidence.variants))
                or evidence.hold_curves.shape != evidence.train_curves.shape):
            raise ValueError('OBSERVER_EVIDENCE_SHAPE_MISMATCH')
    elif (evidence.train_curves.shape != (4, len(rates), len(delays), len(evidence.reference_views), len(evidence.target_views))
          or evidence.hold_curves.shape != evidence.train_curves.shape):
        raise ValueError('OBSERVER_EVIDENCE_SHAPE_MISMATCH')
    for curves in (evidence.train_curves, evidence.hold_curves):
        if not np.isfinite(curves).all() or np.any(abs(curves) > 1.000001):
            raise ValueError('OBSERVER_LOCAL_CURVES_INVALID')
    for curves, scores, prediction in ((evidence.train_curves, evidence.train_scores, pred[:, :, :4]),
                                       (evidence.hold_curves, evidence.hold_scores, pred[:, :, 4:])):
        recomputed = module._score_models(curves, prediction, valid, delays).mean(axis=0)
        if scores.shape != recomputed.shape or not np.allclose(scores, recomputed, atol=1.e-10, rtol=1.e-10):
            raise ValueError('OBSERVER_SCORE_SURFACE_MISMATCH')
    selected = tuple(int(i) for i in np.unravel_index(np.argmax(evidence.train_scores), evidence.train_scores.shape))
    locked, clock = report.get('locked_parameters'), report.get('clock')
    if not isinstance(locked, Mapping) or not isinstance(clock, Mapping) or tuple(locked.get('grid_index', ())) != selected:
        raise ValueError('OBSERVER_TRAIN_SELECTION_NOT_LOCKED')
    ai, bi = selected[:2]
    rate, correction = float(rates[ai]), float(corrections[bi])
    intercept = hint+correction-rate*source
    for name, value in (('rate', rate), ('pivot', source), ('offset_at_pivot', hint+correction-source),
                        ('reference_at_pivot', hint+correction), ('absolute_intercept', intercept)):
        if not _close(clock.get(name), value) or not _close(locked.get(name), value):
            raise ValueError('OBSERVER_FROZEN_CLOCK_MISMATCH:' + name)
    if not _close(locked.get('pivot_correction_sec'), correction) or locked.get('normalization') != report.get('normalization'):
        raise ValueError('OBSERVER_NORMALIZATION_NOT_LOCKED')
    if onset:
        variant = evidence.variants[selected[2]]
        if (np.any(variant < 0) or variant[0] >= len(evidence.reference_views)
                or variant[1] >= len(evidence.target_views) or variant[2] >= len(onset_clock._MASKS)
                or locked.get('reference_view') != evidence.reference_views[variant[0]]
                or locked.get('target_view') != evidence.target_views[variant[1]]
                or tuple(locked.get('bands', ())) != onset_clock._MASKS[variant[2]]):
            raise ValueError('OBSERVER_SELECTED_VARIANT_MISMATCH')
    elif (locked.get('reference_view') != evidence.reference_views[selected[2]]
          or locked.get('target_view') != evidence.target_views[selected[3]]):
        raise ValueError('OBSERVER_SELECTED_VIEW_MISMATCH')
    views = report.get('selected_views', {})
    if views.get('reference') != locked.get('reference_view') or views.get('target') != locked.get('target_view'):
        raise ValueError('OBSERVER_PROJECTION_NOT_LOCKED')
    frozen_pred = pred[ai, bi]
    rival = valid & (np.max(abs(pred-frozen_pred), axis=2) >= module._RIVAL_DISTANCE)
    if onset:
        train_score = float(evidence.train_scores[selected])
        hold_score = float(evidence.hold_scores[selected])
        train_rival = float(evidence.train_scores[rival, :].max())
        hold_rival = float(evidence.hold_scores[rival, :].max())
        plausible = valid & np.any(evidence.train_scores >= train_score-module._PLAUSIBLE_DROP, axis=2)
    else:
        view_index = selected[2:]
        surface = evidence.train_scores[(slice(None), slice(None))+view_index]
        hold_surface = evidence.hold_scores[(slice(None), slice(None))+view_index]
        train_score, hold_score = float(surface[ai, bi]), float(hold_surface[ai, bi])
        train_rival, hold_rival = float(surface[rival].max()), float(hold_surface[rival].max())
        plausible = valid & (surface >= train_score-module._LIKELIHOOD_DROP)
    span = np.ptp(pred[plausible], axis=0)
    if (not _close(report.get('train_rival_margin'), train_score-train_rival)
            or not _close(report.get('hold_rival_margin'), hold_score-hold_rival)
            or not np.allclose(report.get('train_likelihood_mapping_span_sec'), span, atol=1.e-8)):
        raise ValueError('OBSERVER_RIVAL_OR_UNCERTAINTY_EVIDENCE_MISMATCH')
    windows = report.get('windows', ())
    if len(windows) != 8:
        raise ValueError('OBSERVER_MISSING_FIXED_WINDOWS')
    constraints = []
    for index, (window, q) in enumerate(zip(windows, module._CENTERS)):
        s = source+q-15.
        r = rate*s+intercept
        if (window.get('role') != ('TRAIN' if index < 4 else 'HOLD') or not _close(window.get('center_local'), q)
                or not _close(window.get('source_time'), s) or not _close(window.get('frozen_reference_time'), r)
                or not _close(window.get('frozen_delay'), r-s)):
            raise ValueError('OBSERVER_FIXED_WINDOW_CLOCK_MISMATCH')
        score = _number(window.get('frozen_score'))
        if score is None or not -1.000001 <= score <= 1.000001:
            raise ValueError('OBSERVER_WINDOW_SCORE_INVALID')
        supported = score >= (.35 if onset else .45)
        if onset:
            matches = window.get('matches', ())
            if (window.get('distinct_matched_flux_peaks') != len(matches)
                    or any(not isinstance(match, Mapping) or _number(match.get('source_time')) is None
                           or _number(match.get('reference_time')) is None
                           or abs(match['source_time']-s) > .401
                           or abs(match['reference_time']-(rate*match['source_time']+intercept)) > .013
                           for match in matches)):
                raise ValueError('OBSERVER_DISTINCT_ATTACK_EVIDENCE_INVALID')
            if (len({match['source_time'] for match in matches}) != len(matches)
                    or len({match['reference_time'] for match in matches}) != len(matches)):
                raise ValueError('OBSERVER_ATTACK_MATCHES_ARE_NOT_DISTINCT')
            supported = supported and len(matches) >= 2
            if window.get('support') != ('SUPPORTED' if supported else 'UNKNOWN'):
                raise ValueError('OBSERVER_WINDOW_SUPPORT_MISMATCH')
        if supported:
            constraints.append(dict(window_index=index, window_role=window['role'], source_time=s,
                                    reference_time=r, score=score, rate=rate,
                                    uncertainty_sec=.012 if onset else .040))
    if onset:
        gates = (np.mean([w['frozen_score'] for w in windows[:4]]) >= .45,
                 np.mean([w['frozen_score'] for w in windows[4:]]) >= .45,
                 sum(w['window_role'] == 'TRAIN' for w in constraints) >= 3,
                 sum(w['window_role'] == 'HOLD' for w in constraints) >= 3,
                 train_score-train_rival >= .055, hold_score-hold_rival >= .035,
                 span.max() <= .035)
    else:
        gates = (train_score >= .45, hold_score >= .45, hold_score-hold_rival >= .06, span.max() <= .08)
    if not all(gates):
        raise ValueError('OBSERVER_SUPPORTED_FLAG_FAILS_INDEPENDENT_GATES')
    return constraints


def _observe(reference, target, sr, row, onset_observer, envelope_observer, layouts):
    attempts, constraints = [], []
    for name, module, observer in (('onset', onset_clock, onset_observer),
                                    ('envelope', joint_envelope_clock, envelope_observer)):
        try:
            report = observer(reference, target, sr, row['source_time'], row['reference_hint'],
                              reference_layout=layouts[0], target_layout=layouts[1], retain_evidence=True)
            known = _validated(report, module, row['source_time'], row['reference_hint'], sr, reference, target)
            conflict = bool(report.get('projection_conflict'))
            attempts.append(dict(observer=name, protocol_valid=True, positive_conflict=conflict,
                                 measurement=_plain(report), evidence_validated=bool(known)))
            if known:
                constraints = [{**point, 'observer': name} for point in known]
                break
        except Exception as error:
            attempts.append(dict(observer=name, protocol_valid=False,
                                 reason=str(error), error_type=type(error).__name__))
    holds = [point for point in constraints if point['window_role'] == 'HOLD']
    primary = min(holds, key=lambda point: (abs(point['source_time']-row['source_time']), point['source_time'])) if holds else None
    event = dict(id=row['context_id'], context_id=row['context_id'], role=row['role'],
                 status='CONFIRMED' if primary else 'UNVERIFIABLE',
                 source_event_known=primary is not None, source_event_time=None,
                 target_time=None, reference_time=None, uncertainty_sec=None,
                 evidence_kind='regional_source_coarse_clock', raw_clock_proven=False,
                 render_authorized=False, query_source_time=row['source_time'],
                 reference_hint=row['reference_hint'], hint_basis=row.get('hint_basis'), observer=None,
                 reason='SUPPORTED_FIXED_HOLD_EVENT' if primary else 'NO_VALIDATED_SUPPORTED_HOLD_EVENT')
    if primary:
        event['proof'] = dict(context_id=row['context_id'], source_context_sec=row['source_context_sec'],
                              reference_context_sec=row.get('reference_context_sec'),
                              full_read_context=_plain(row.get('context')),
                              bootstrap_read_context=_plain(row.get('bootstrap_read_context')),
                              hint_basis=row.get('hint_basis'),
                              observer=primary['observer'], selected_window_index=primary['window_index'],
                              selected_window_role=primary['window_role'],
                              independently_validated_protocol=True, immutable_evidence_validated=True,
                              correspondence_scope='SUPPORTED_COARSE_HOLD_EVENT; NO_RAW_PCM_PROOF')
        event.update(primary, source_event_time=primary['source_time'], target_time=primary['source_time'],
                     offset=primary['reference_time']-primary['source_time'])
    observations = []
    for point in constraints:
        observations.append({**event, **point, 'id': row['context_id']+':'+str(point['window_index']),
                             'source_event_time': point['source_time'], 'target_time': point['source_time'],
                             'offset': point['reference_time']-point['source_time']})
    return event, observations, attempts


def _unknown(row, reason):
    return dict(id=row['context_id'], context_id=row['context_id'], role=row['role'],
                status='UNVERIFIABLE', source_event_known=False, source_event_time=None,
                target_time=None, reference_time=None, uncertainty_sec=None,
                query_source_time=row['source_time'], reference_hint=row.get('reference_hint'),
                hint_basis=row.get('hint_basis'),
                evidence_kind='regional_source_coarse_clock', raw_clock_proven=False,
                render_authorized=False, reason=reason)


def _fits(event, model):
    error = abs(event['reference_time']-(model['rate']*event['source_event_time']+model['intercept_sec']))
    tolerance = event['uncertainty_sec']+model['uncertainty_sec']+model.get('max_residual_sec', 0.)
    return dict(consistent=error <= tolerance+1.e-9, error_sec=error, tolerance_sec=tolerance,
                context_id=event['context_id'], observation_id=event['id'])


def propose_regional_clocks(reference_pcm, target_pcm, sample_rate, spectral_observations, *,
                            progress=None, reference_channels=None, target_channels=None,
                            onset_observer=None, envelope_observer=None, bootstrap_observer=None):
    """Propose a source-coarse clock from bounded original-input contexts.

    A 120 second SOURCE grid is frozen before any observer call, bounded to
    64 stratified queries. VERIFY uses its fixed 60 second shift and excludes
    every complete TRAIN footprint on both input axes, including failed TRAIN
    bootstrap searches and normalization crops. Only missing original hints
    trigger a fresh bounded bootstrap; its SEARCH_HINT is never a fit event. A short 32 second clip can support only a local observer result;
    internal HOLD windows never substitute for external full-track checks.
    """
    if (isinstance(sample_rate, (bool, np.bool_)) or not isinstance(sample_rate, (int, np.integer))
            or sample_rate < 4000):
        raise ValueError('Retained physical PCM requires one integer sample rate >=4000 Hz.')
    sr = int(sample_rate)
    reference, target = _pcm(reference_pcm, 'Reference'), _pcm(target_pcm, 'SOURCE')
    source_duration, reference_duration = len(target)/sr, len(reference)/sr
    for labels, pcm in ((reference_channels, reference), (target_channels, target)):
        if labels is not None and (not isinstance(labels, (list, tuple))
                                   or len(labels) != (1 if pcm.ndim == 1 else pcm.shape[1])
                                   or any(not isinstance(label, str) for label in labels)):
            raise ValueError('Physical channel labels must match the retained PCM.')
    hints, hint_audit = _hints(list(spectral_observations), source_duration, reference_duration)
    train_times, available_train = _schedule(source_duration, 0.)
    verify_times, available_verify = _schedule(source_duration, 60.)
    schedules = []
    for role, times in (('REGIONAL_TRAIN', train_times), ('REGIONAL_VERIFY', verify_times)):
        for index, source in enumerate(times):
            hint = _nearest_hint(source, hints)
            schedules.append(dict(context_id=f'{role.lower()}:{index}', role=role, source_time=source,
                                  hint=hint, status='PLANNED', independent=False,
                                  source_context_sec=[source-15., source+17.]))
    bootstrap_rows = [row for row in schedules if row['hint'] is None and bootstrap_observer is not False]
    if bootstrap_rows:
        _progress(progress, 'regional_bootstrap', 0, len(bootstrap_rows))
    for index, row in enumerate(bootstrap_rows):
        hint, report, reads = _bootstrap_search(reference, target, sr, row['source_time'], bootstrap_observer,
                                                reference_channels, target_channels)
        row.update(hint=hint, bootstrap_report=report, bootstrap_read_context=reads)
        row['status'] = 'SEARCH_HINT' if hint is not None else 'UNVERIFIABLE'
        _progress(progress, 'regional_bootstrap', index+1, len(bootstrap_rows), row)
    for row in schedules:
        source, hint = row['source_time'], row['hint']
        row['reference_hint'] = None if hint is None else hint['reference_hint']
        row['hint_basis'] = None if hint is None else hint['hint_basis']
        row['status'] = 'PLANNED'
        if hint is None:
            row['skip_reason'] = ('NO_BOUNDED_SEARCH_HINT' if bootstrap_observer is not False
                                  else 'NO_BOUNDED_ORIGINAL_SPECTRAL_HINT')
            row['context'] = row.get('bootstrap_read_context')
        else:
            observer_context = _context(source, hint['reference_hint'])
            row['observer_read_context'] = observer_context
            row['reference_context_sec'] = list(observer_context['reference'])
            row['context'] = _combined_context(observer_context, row.get('bootstrap_read_context'))
            if observer_context['reference'][0] < 0 or observer_context['reference'][1] > reference_duration:
                row['skip_reason'] = 'INCOMPLETE_FULL_32_SECOND_REFERENCE_CONTEXT'
    train_rows = [row for row in schedules if row['role'] == 'REGIONAL_TRAIN']
    verify_rows = [row for row in schedules if row['role'] == 'REGIONAL_VERIFY']
    # Context independence is fixed before observing either role. All TRAIN
    # reads remain excluded even when an observer subsequently returns UNKNOWN.
    for row in train_rows:
        if 'skip_reason' not in row:
            if any(other is not row and other.get('context') and _overlap(row['context'], other['context'])
                   for other in train_rows):
                row['skip_reason'] = 'TRAIN_FULL_CONTEXTS_OVERLAP'
            else:
                row['independent'] = True
    accepted_verify = []
    for row in verify_rows:
        if 'skip_reason' in row:
            continue
        if any(_overlap(row['context'], other['context']) for other in train_rows if other.get('context')):
            row['skip_reason'] = 'VERIFY_FULL_CONTEXT_OVERLAPS_TRAIN'
        elif any(_overlap(row['context'], other['context']) for other in accepted_verify):
            row['skip_reason'] = 'VERIFY_FULL_CONTEXT_OVERLAPS_OTHER_VERIFY'
        else:
            row['independent'] = True
            accepted_verify.append(row)
    onset_observer = onset_observer or onset_clock.measure_onset_clock
    envelope_observer = envelope_observer or joint_envelope_clock.measure_coarse_clock
    primary = {'REGIONAL_TRAIN': [], 'REGIONAL_VERIFY': []}
    all_constraints, audits = [], []
    frozen = None
    for phase, rows in (('regional_train', train_rows), ('regional_verify', verify_rows)):
        _progress(progress, phase, 0, len(rows))
        for index, row in enumerate(rows):
            if 'skip_reason' in row:
                event, constraints, attempts = _unknown(row, row['skip_reason']), [], []
            else:
                event, constraints, attempts = _observe(reference, target, sr, row, onset_observer,
                                                        envelope_observer, (reference_channels, target_channels))
            row['status'] = event['status']
            primary[row['role']].append(event)
            all_constraints.extend(constraints)
            audits.append({**_plain(row), 'attempts': attempts,
                           'selected_hold_window_index': event.get('window_index'),
                           'supported_constraint_count': len(constraints)})
            _progress(progress, phase, index+1, len(rows), row)
        if phase == 'regional_train':
            frozen = fit_stable_clocks(all_constraints, source_duration, window_sec=32., min_span_sec=32.)
    proposal = fit_stable_clocks(all_constraints, source_duration, window_sec=32., min_span_sec=32.)
    confirmed_train = [event for event in primary['REGIONAL_TRAIN'] if event['status'] == 'CONFIRMED']
    confirmed_verify = [event for event in primary['REGIONAL_VERIFY'] if event['status'] == 'CONFIRMED']
    independent_train = [event for event in confirmed_train if any(row['context_id'] == event['context_id'] and row['independent'] for row in train_rows)]
    independent_verify = [event for event in confirmed_verify if any(row['context_id'] == event['context_id'] and row['independent'] for row in verify_rows)]
    bins = sorted({min(5, int(6*event['query_source_time']/source_duration)) for event in independent_verify})
    known_fraction = len(independent_verify)/len(verify_rows) if verify_rows else 0.
    models = frozen.get('segments', [])
    single = (len(models) == 1 and frozen.get('all_confirmed_events_fit_one_clock') is True
              and not frozen.get('rejected_anchors') and len(proposal.get('segments', [])) == 1
              and proposal.get('all_confirmed_events_fit_one_clock') is True
              and not proposal.get('rejected_anchors'))
    checks = [_fits(event, models[0]) for event in all_constraints] if len(models) == 1 else []
    contradictions = [check for check in checks if not check['consistent']]
    protocol_errors = [row['context_id'] for row in audits if any(not a['protocol_valid'] for a in row['attempts'])]
    bootstrap_errors = [row['context_id'] for row in audits
                        if row.get('bootstrap_report', {}).get('protocol_valid') is False]
    conflicts = [row['context_id'] for row in audits if any(a.get('positive_conflict') for a in row['attempts'])]
    # The outer source grid, rather than eight windows in one context, defines
    # full-track coverage and the largest unsupported source interval.
    centers = sorted(event['query_source_time'] for event in independent_train+independent_verify)
    if centers:
        max_distance = max(centers[0], source_duration-centers[-1],
                           max((b-a)/2 for a, b in zip(centers, centers[1:])) if len(centers) > 1 else 0.)
        coverage_gaps = [dict(start_sec=max(0., a+17.), end_sec=min(source_duration, b-15.),
                              reason='SOURCE_CONTEXT_COVERAGE_GAP')
                         for a, b in zip(centers, centers[1:]) if b-a-32. > 60.+1.e-9]
        if centers[0]-15. > 60.+1.e-9:
            coverage_gaps.insert(0, dict(start_sec=0., end_sec=centers[0]-15., reason='SOURCE_PREFIX_COVERAGE_GAP'))
        if source_duration-centers[-1]-17. > 60.+1.e-9:
            coverage_gaps.append(dict(start_sec=centers[-1]+17., end_sec=source_duration, reason='SOURCE_SUFFIX_COVERAGE_GAP'))
    else:
        max_distance, coverage_gaps = source_duration, [dict(start_sec=0., end_sec=source_duration, reason='NO_CONFIRMED_CONTEXT')]
    reasons = []
    if len(independent_train) < 3: reasons.append('INSUFFICIENT_INDEPENDENT_TRAIN_CONTEXTS')
    if len(independent_verify) < 3: reasons.append('INSUFFICIENT_EXTERNAL_VERIFICATION_CONTEXTS')
    if known_fraction < .70: reasons.append('EXTERNAL_VERIFICATION_KNOWN_FRACTION_BELOW_70_PERCENT')
    if len(bins)/6 < .80: reasons.append('EXTERNAL_VERIFICATION_TIME_COVERAGE_BELOW_80_PERCENT')
    if max_distance > 60.+1.e-9 or coverage_gaps: reasons.append('SOURCE_COVERAGE_GAP_EXCEEDS_60_SECONDS')
    if not single: reasons.append('ALL_KNOWN_CONSTRAINTS_DO_NOT_ESTABLISH_ONE_CLOCK')
    if contradictions: reasons.append('KNOWN_CONTEXT_CONTRADICTS_FROZEN_TRAIN_CLOCK')
    if conflicts: reasons.append('COMPARABLE_PHYSICAL_PROJECTIONS_DISAGREE')
    if protocol_errors: reasons.append('OBSERVER_PROTOCOL_OR_IMMUTABLE_EVIDENCE_INVALID')
    if bootstrap_errors: reasons.append('BOOTSTRAP_SEARCH_HINT_PROTOCOL_INVALID')
    plan = None
    if not reasons:
        try:
            plan = assemble_clock_plan(models, [], source_duration, reference_duration)
        except ValueError:
            reasons.append('SINGLE_CLOCK_PLAN_GEOMETRY_INVALID')
    local_only = bool(confirmed_train) and not verify_rows
    status = 'SINGLE_STABLE_CLOCK_CANDIDATE' if plan else 'LOCAL_CLOCK_ONLY' if local_only else 'UNVERIFIED'
    return dict(schema=1, status=status,
                reason='SOURCE_COARSE_CLOCK_WITH_INDEPENDENT_EXTERNAL_VERIFICATION' if plan else '; '.join(reasons),
                plan_candidate=plan, candidate_clock_proposal=proposal, source_clock_report=proposal,
                frozen_training_clock_proposal=frozen,
                training_observations=primary['REGIONAL_TRAIN'], verification_observations=primary['REGIONAL_VERIFY'],
                context_observations=all_constraints, region_windows=audits,
                raw_observations=[], raw_clock_proven=False, render_authorized=False, actual_output_verified=False,
                source_only=True, output_map_consulted=False, unknown_offsets_filled_with_zero=False,
                all_known_events_retained=True, source_duration_sec=source_duration,
                reference_duration_sec=reference_duration, sample_rate=sr, hint_audit=hint_audit,
                bootstrap_reports=[dict(context_id=row['context_id'], **row['bootstrap_report'])
                                   for row in audits if 'bootstrap_report' in row],
                search_hint_scope='FRESH_BOUNDED_SEARCH_ONLY; NEVER_A_CONFIRMED_SOURCE_EVENT',
                verification_audit=[row for row in audits if row['role'] == 'REGIONAL_VERIFY'],
                training_audit=[row for row in audits if row['role'] == 'REGIONAL_TRAIN'],
                verification_schedule=dict(source_centers_sec=verify_times, interval_sec=120., fixed_shift_sec=60.,
                    planned_count=len(verify_rows), available_count=available_verify,
                    selection_basis='FIXED_SOURCE_GRID_BEFORE_ALL_OBSERVER_RESULTS', complete_context_sec=32.),
                training_schedule=dict(source_centers_sec=train_times, interval_sec=120.,
                    planned_count=len(train_rows), available_count=available_train, maximum_queries=64,
                    selection_basis='FIXED_SOURCE_GRID_STRATIFIED_BEFORE_ALL_OBSERVER_RESULTS'),
                unknown_counts=dict(training=len(train_rows)-len(confirmed_train), verification=len(verify_rows)-len(confirmed_verify),
                    internal_windows=sum(sum(w.get('support') == 'UNKNOWN' for w in a.get('measurement', {}).get('windows', []))
                                         for row in audits for a in row['attempts'])),
                verification_coverage=dict(time_bins=bins, time_bin_fraction=len(bins)/6, known_fraction=known_fraction,
                    farthest_source_time_from_confirmed_context_sec=max_distance, unsupported_intervals=coverage_gaps,
                    external_verification_sufficient=plan is not None),
                eligibility=dict(eligible=plan is not None, reasons=reasons, confirmed_train=len(confirmed_train),
                    independent_train_contexts=len(independent_train), planned_verifications=len(verify_rows),
                    independent_confirmed_verifications=len(independent_verify), verification_known_fraction=known_fraction,
                    verification_time_bins=bins, verification_time_bin_fraction=len(bins)/6,
                    confirmed_contradictions=contradictions, positive_conflict_ids=conflicts, protocol_error_ids=protocol_errors,
                    bootstrap_protocol_error_ids=bootstrap_errors,
                    farthest_source_time_from_confirmed_context_sec=max_distance,
                    scope='SOURCE_COARSE_PROPOSAL_ONLY; NO_RAW_PROOF_OR_RENDER_PERMISSION',
                    thresholds=dict(minimum_train_contexts=3, minimum_verify_contexts=3,
                                    minimum_known_fraction=.70, minimum_time_bin_fraction=.80, duration_bins=6,
                                    maximum_source_coverage_distance_sec=60., maximum_hint_distance_sec=60.)))


def propose_regional_clocks_from_banks(reference_bank, target_bank, spectral_observations, **kwargs):
    """Open caller-owned retained PCM mappings and release only those mappings."""
    reference = target = None
    try:
        rr = reference_bank.parameters.get('raw_pcm', {}).get('rate')
        tr = target_bank.parameters.get('raw_pcm', {}).get('rate')
        if type(rr) is not int or rr != tr:
            raise ValueError('Retained physical PCM banks need one shared sample rate.')
        reference = reference_bank.open_pcm()
        target = target_bank.open_pcm()
        for name, bank in (('reference_channels', reference_bank), ('target_channels', target_bank)):
            labels = bank.parameters.get('physical_channels')
            if name in kwargs and kwargs[name] is not None and list(kwargs[name]) != labels:
                raise ValueError('Caller labels cannot replace retained physical channel identities.')
            kwargs[name] = labels
        return propose_regional_clocks(reference, target, rr, spectral_observations, **kwargs)
    finally:
        for pcm in (target, reference):
            mmap = getattr(pcm, '_mmap', None)
            if mmap is not None and not mmap.closed:
                mmap.close()
