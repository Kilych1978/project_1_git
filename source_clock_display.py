"""Report a verified source clock without rebuilding it from legacy anchors.

The arrays in this module are display data. ``native_clock_plan`` remains
the sampling authority; neither point weights nor displayed confidence fit,
smooth, or authorize the clock.
"""
from __future__ import annotations

import math

import numpy as np

from clock_plan import clock_map_reference_at, time_map_from_clock_plan
import mapper


_MARGIN_SCOPE = 'CONTEXT_CLOCK_UNIQUENESS; selected HOLD likelihood versus rival clocks; not PCM correlation'
_SCORE_SCOPE = 'SUPPORTED_COARSE_HOLD_EVENT; normalized feature correlation; not raw PCM proof'
_CONFIDENCE_SCOPE = 'MEASURED_EVENT_SCORE_DISPLAY_ONLY; not probability or render authorization'


def _number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('Missing or invalid source-clock ' + name + '.')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Missing or invalid source-clock ' + name + '.') from error
    if not math.isfinite(result):
        raise ValueError('Missing or invalid source-clock ' + name + '.')
    return result


def _same(actual, expected, name):
    if abs(_number(actual, name)-expected) > 1.e-8:
        raise ValueError('Source-clock proof disagrees with ' + name + '.')


def _event_row(event, role, audits):
    """Use the selected primary HOLD measurement, never a query center."""
    if not isinstance(event, dict):
        raise ValueError('Invalid source-clock primary observation.')
    if event.get('status') != 'CONFIRMED':
        return None
    if event.get('source_event_known') is not True or event.get('role') != role:
        raise ValueError('A confirmed source-clock primary event needs its original role and known source time.')
    context_id = event.get('context_id')
    proof = event.get('proof')
    if (not isinstance(context_id, str) or not context_id
            or event.get('id') != context_id or not isinstance(proof, dict)
            or proof.get('context_id') != context_id
            or proof.get('independently_validated_protocol') is not True
            or proof.get('immutable_evidence_validated') is not True
            or proof.get('selected_window_role') != 'HOLD'):
        raise ValueError('Missing validated primary source-clock event proof.')
    matches = [audit for audit in audits if audit.get('context_id') == context_id]
    if len(matches) != 1:
        raise ValueError('A source-clock primary event requires one matching context audit.')
    audit = matches[0]
    if audit.get('role') != role or audit.get('independent') is not True or audit.get('status') != 'CONFIRMED':
        raise ValueError('Source-clock context is not independently confirmed.')
    observer = event.get('observer')
    attempts = [attempt for attempt in audit.get('attempts', [])
                if attempt.get('observer') == observer and attempt.get('protocol_valid') is True
                and attempt.get('evidence_validated') is True]
    if len(attempts) != 1 or proof.get('observer') != observer or observer not in {'onset', 'envelope'}:
        raise ValueError('Missing matching validated source-clock measurement.')
    measurement = attempts[0].get('measurement')
    if (not isinstance(measurement, dict) or measurement.get('supported') is not True
            or attempts[0].get('positive_conflict') is True):
        raise ValueError('Source-clock measurement is unsupported or contradictory.')
    index = event.get('window_index')
    windows = measurement.get('windows')
    if (type(index) is not int or not isinstance(windows, (list, tuple))
            or not 0 <= index < len(windows) or proof.get('selected_window_index') != index
            or audit.get('selected_hold_window_index') != index or event.get('window_role') != 'HOLD'):
        raise ValueError('Missing selected source-clock HOLD measurement.')
    window = windows[index]
    if (window.get('role') != 'HOLD'
            or (observer == 'onset' and window.get('support') != 'SUPPORTED')):
        raise ValueError('Selected source-clock event is not a supported HOLD window.')
    source = _number(event.get('source_event_time'), 'source event time')
    reference = _number(event.get('reference_time'), 'reference event time')
    score = _number(event.get('score'), 'event score')
    margin = _number(measurement.get('hold_rival_margin'), 'context-clock uniqueness margin')
    uncertainty = _number(event.get('uncertainty_sec'), 'event uncertainty')
    if not 0. <= score <= 1.000001 or not 0. <= margin <= 2.000001 or uncertainty <= 0.:
        raise ValueError('Invalid measured source-clock score, uniqueness margin or uncertainty.')
    if score < (.35 if observer == 'onset' else .45):
        raise ValueError('Source-clock primary score does not support its selected event.')
    _same(event.get('target_time'), source, 'primary target time')
    _same(window.get('source_time'), source, 'measured source time')
    _same(window.get('frozen_reference_time'), reference, 'measured reference time')
    _same(window.get('frozen_score'), score, 'measured event score')
    return dict(target_time=source, source_event_time=source, source_event_known=True,
                reference_time=reference, offset=reference-source, correlation=score,
                score=score, margin=margin, accepted_for_tracking=True,
                uncertainty_sec=uncertainty, context_id=context_id, id=context_id,
                role=role, context_role=role, window_role='HOLD', window_index=index,
                observer=observer, evidence_kind='regional_source_coarse_clock',
                correlation_scope=_SCORE_SCOPE, margin_scope=_MARGIN_SCOPE,
                confidence_scope=_CONFIDENCE_SCOPE, source_scope='ORIGINAL_PHYSICAL_SOURCE_CONTEXT',
                raw_clock_proven=False, render_authorized=False)


def prepare_source_clock_display(proposal, source_duration, reference_duration):
    """Return mapper/confidence reporting data for one protected regional clock.

    Other proposal paths return ``None`` unchanged. A claimed regional
    candidate with missing eligibility, raw protection, exact geometry or
    primary measurement proof fails closed instead of using legacy anchors.
    """
    if not isinstance(proposal, dict) or proposal.get('proposal_basis') != 'REGIONAL_SOURCE_ONSETS':
        return None
    if ((proposal.get('eligibility') or {}).get('eligible') is not True
            or (proposal.get('regional_raw_protection') or {}).get('passed') is not True):
        raise ValueError('Regional source clock lacks eligibility or protection of confirmed raw events.')
    plan = proposal.get('plan_candidate')
    mapping = time_map_from_clock_plan(plan)
    source_duration = _number(source_duration, 'source duration')
    reference_duration = _number(reference_duration, 'reference duration')
    if source_duration <= 0. or reference_duration <= 0. or len(mapping.pieces) != 1:
        raise ValueError('Source-clock display requires one exact complete source clock.')
    _same(plan.get('source_duration_sec'), source_duration, 'plan source duration')
    _same(plan.get('reference_duration_sec'), reference_duration, 'plan reference duration')
    audits = proposal.get('region_windows')
    if not isinstance(audits, (list, tuple)) or any(not isinstance(audit, dict) for audit in audits):
        raise ValueError('Missing source-clock context measurements.')
    rows = []
    for name, role in (('training_observations', 'REGIONAL_TRAIN'),
                       ('verification_observations', 'REGIONAL_VERIFY')):
        events = proposal.get(name)
        if not isinstance(events, (list, tuple)):
            raise ValueError('Missing source-clock primary observations.')
        for event in events:
            row = _event_row(event, role, audits)
            if row is not None:
                rows.append(row)
    if (not any(row['role'] == 'REGIONAL_TRAIN' for row in rows)
            or not any(row['role'] == 'REGIONAL_VERIFY' for row in rows)
            or len({row['context_id'] for row in rows}) != len(rows)):
        raise ValueError('Source-clock display needs distinct measured TRAIN and VERIFY primary contexts.')
    rows.sort(key=lambda row: (row['target_time'], row['context_id']))
    points = {key: np.asarray([row[field] for row in rows], dtype=np.float64)
              for key, field in (('time', 'target_time'), ('offset', 'offset'),
                                 ('correlation', 'correlation'), ('margin', 'margin'))}
    times, scores = points['time'], points['correlation']
    predicted_reference = clock_map_reference_at(mapping, times, reference_duration)
    if (not np.isfinite(predicted_reference).all() or np.any(times < 0.)
            or np.any(times >= source_duration)):
        raise ValueError('A confirmed source event is absent from the exact source-clock plan.')
    predicted_offset = predicted_reference-times
    residual = np.abs(points['offset']-predicted_offset)
    # Eligibility belongs to this frozen exact clock. Stale display metadata
    # must not silently attach measured events to a different native plan.
    clock = plan.get('clocks', [{}])[0]
    clock_uncertainty = _number(clock.get('uncertainty_sec', 0.), 'clock uncertainty')
    clock_residual = _number(clock.get('max_residual_sec', 0.), 'clock residual')
    if clock_uncertainty < 0. or clock_residual < 0.:
        raise ValueError('Invalid source-clock uncertainty.')
    for row, error in zip(rows, residual):
        if error > row['uncertainty_sec']+clock_uncertainty+clock_residual+1.e-9:
            raise ValueError('A measured primary event contradicts the frozen source-clock plan.')
        row['clock_fit_error_sec'] = float(error)
    keep = np.ones(len(rows), dtype=bool)
    points['accepted'] = keep.copy()
    clean = {key: value.copy() for key, value in points.items()}
    clean.update(weight=mapper.calculate_point_weights(points), original_index=np.arange(len(rows)))
    cleaned = dict(raw=points, clean=clean, quality_mask=keep.copy(),
                   median_outliers=~keep, prediction_outliers=~keep, final_mask=keep.copy(),
                   evidence_kind='regional_source_coarse_clock')
    grid = np.arange(0., source_duration, .25, dtype=np.float64)
    grid = np.append(grid, source_duration)
    reference_grid = mapping.pieces[0].reference_at(grid)
    display_map = dict(target_time=grid, reference_time=reference_grid, offset=reference_grid-grid,
                       confidence=np.interp(grid, times, scores), native_clock_plan=plan,
                       evidence_kind='independent_regional_coarse_clock',
                       confidence_scope=_CONFIDENCE_SCOPE,
                       display_grid_only=True, sampling_authority='native_clock_plan')
    metrics = mapper.calculate_map_metrics(clean, display_map)
    metrics.update(map_fit_mean_error=float(np.mean(residual)),
                   map_fit_median_error=float(np.median(residual)),
                   map_fit_max_error=float(np.max(residual)))
    roles = np.asarray([row['role'] for row in rows], dtype=object)
    trusted = dict(times=times.copy(), offsets=points['offset'].copy(), correlations=scores.copy(),
                   margins=points['margin'].copy(), classes=np.full(len(rows), 'SOURCE_COARSE_CLOCK', dtype=object),
                   confidence=scores.copy(), keep=keep.copy(), strong_continuity_rejected=~keep,
                   repaired=~keep, predicted_offset=predicted_offset.copy(), prediction_error=residual.copy(),
                   interpolated_offset=predicted_offset.copy(), residual=residual.copy(),
                   final_status=np.full(len(rows), 'SOURCE_COARSE_CLOCK', dtype=object),
                   anchor_times=times.copy(), anchor_offsets=points['offset'].copy(),
                   anchor_correlations=scores.copy(), anchor_margins=points['margin'].copy(),
                   anchor_confidence=scores.copy(), roles=roles, context_roles=roles.copy(),
                   context_ids=np.asarray([row['context_id'] for row in rows], dtype=object),
                   source_scope='ORIGINAL_PHYSICAL_SOURCE_CONTEXT', correlation_scope=_SCORE_SCOPE,
                   margin_scope=_MARGIN_SCOPE, confidence_scope=_CONFIDENCE_SCOPE,
                   evidence_kind='regional_source_coarse_clock', render_authorized=False)
    return dict(map_result=dict(cleaned=cleaned, map=display_map, metrics=metrics), trusted=trusted, rows=rows)
