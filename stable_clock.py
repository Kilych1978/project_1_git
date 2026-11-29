"""Propose stable affine audio clocks without per-note time deformation.

A model is a proposal, never a certificate that audio is aligned or that an
edit boundary is known.  Individual observation uncertainty intervals must be
feasible.  Missing observations are not zero offsets.  A proposed transition
keeps its whole source bracket unresolved: this module neither chooses a cut
nor interpolates a large offset change as a tempo ramp.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


_MAX_ANCHORS = 2000
_MAX_BOUNDARIES = 64
_LOCAL_POINTS = 8
_DEFAULT_UNCERTAINTY_SEC = .020
_NUMERICAL_SEC = 1e-9


@dataclass(frozen=True)
class _Point:
    source: float
    reference: float
    lower: float
    upper: float
    uncertainty: float
    score: float
    ids: tuple[str, ...]
    input_indices: tuple[int, ...]


def _finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _status(row: dict) -> str:
    status = row.get('feature_status', row.get('status'))
    if status is None and row.get('accepted_for_tracking') is True:
        return 'CONFIRMED'
    return str(status or 'UNVERIFIABLE')


def _identifier(row: dict, source: float | None, reference: float | None) -> str:
    value = row.get('comparison_key', row.get('id'))
    if value is not None:
        return str(value)
    return 'anchor:' + (f'{source:.9f}' if source is not None else '?') + ':' + (
        f'{reference:.9f}' if reference is not None else '?')


def _normalise(rows, duration, default_uncertainty, window_sec):
    points = []
    unverified = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            unverified.append(dict(input_index=index, status='INVALID', reason='Observation is not a mapping.'))
            continue
        status = _status(row)
        # An explicit missing source event must not fall back to target_time,
        # which some report rows use only as a display/reference coordinate.
        source = _finite(row.get('source_event_time') if 'source_event_time' in row
                         else row.get('target_time'))
        reference = _finite(row.get('reference_time'))
        offset = _finite(row.get('offset'))
        if reference is None and source is not None and offset is not None:
            reference = source + offset
        identifier = _identifier(row, source, reference)
        reason = None
        if status != 'CONFIRMED' or row.get('source_event_known') is False:
            reason = 'The source correspondence is not confirmed.'
        elif source is None or reference is None or source < 0 or reference < 0:
            reason = 'Finite nonnegative source/reference event times are required.'
        elif duration is not None and source > duration + _NUMERICAL_SEC:
            reason = 'Source event lies outside the declared source duration.'
        elif offset is not None and abs(reference - source - offset) > max(
                1e-6, 16 * math.ulp(max(abs(source), abs(reference), 1.))):
            reason = 'reference_time and source_time + offset disagree.'
        uncertainty = _finite(row.get('uncertainty_sec', default_uncertainty))
        if reason is None and (uncertainty is None or uncertainty <= 0):
            reason = 'A positive finite declared observation uncertainty is required.'
        if reason is None:
            resolution = max(_NUMERICAL_SEC, 16 * math.ulp(max(source, reference, 1.)))
            if uncertainty < resolution or uncertainty > window_sec:
                reason = 'Observation uncertainty is unresolved numerically or exceeds its analysis support.'
        if reason is not None:
            unverified.append(dict(id=identifier, input_index=index, status=status,
                                   source_time=source, reference_time=reference, reason=reason))
            continue
        score = _finite(row.get('score', row.get('correlation', 1.)))
        score = 1. if score is None else min(1., max(.01, score))
        points.append(_Point(source, reference, reference - uncertainty,
                             reference + uncertainty, uncertainty, score,
                             (identifier,), (index,)))
    points.sort(key=lambda point: (point.source, point.reference, point.ids))
    # Several channels or repeated diagnostics for one physical event are not
    # independent votes. Keep the interval intersection, and do not shrink the
    # uncertainty reported by the resulting model.
    unique = []
    duplicates = 0
    begin = 0
    while begin < len(points):
        end = begin + 1
        while end < len(points) and abs(points[end].source - points[begin].source) <= _NUMERICAL_SEC:
            end += 1
        group = points[begin:end]
        lower, upper = max(p.lower for p in group), min(p.upper for p in group)
        ids = tuple(sorted({name for p in group for name in p.ids}))
        indices = tuple(sorted(i for p in group for i in p.input_indices))
        if lower > upper + _NUMERICAL_SEC:
            unverified.append(dict(ids=list(ids), input_indices=list(indices), status='AMBIGUOUS',
                                   source_time=group[0].source, reference_time=None,
                                   reason='Conflicting observations name the same source event.',
                                   observations=[dict(ids=list(p.ids), input_indices=list(p.input_indices),
                                                      source_time=p.source, reference_time=p.reference,
                                                      reference_interval_sec=[p.lower, p.upper],
                                                      uncertainty_sec=p.uncertainty) for p in group]))
        else:
            duplicates += len(group) - 1
            smallest = min(p.uncertainty for p in group)
            weights = np.asarray([p.score * (smallest / p.uncertainty) ** 2 for p in group])
            mean = float(np.average([p.reference for p in group], weights=weights))
            reference = min(upper, max(lower, mean))
            unique.append(_Point(group[0].source, reference, lower, max(lower, upper),
                                 max(p.uncertainty for p in group),
                                 max(p.score for p in group), ids, indices))
        begin = end
    return unique, unverified, duplicates


def _fit(points, min_points, min_span, max_rate_change):
    """Find a feasible affine model for every retained uncertainty interval."""
    if len(points) < min_points or points[-1].source - points[0].source < min_span - _NUMERICAL_SEC:
        return None
    source = np.asarray([p.source for p in points], dtype=np.float64)
    centre = float(source[0] + (source[-1] - source[0]) / 2.)
    x = source - centre
    offset = np.asarray([p.reference - p.source for p in points])
    lower = np.asarray([p.lower - p.source for p in points])
    upper = np.asarray([p.upper - p.source for p in points])
    uncertainty = np.asarray([p.uncertainty for p in points])
    scores = np.asarray([p.score for p in points])
    weights = scores * (float(np.min(uncertainty)) / uncertainty) ** 2
    weights /= max(float(np.max(weights)), 1e-30)
    matrix = np.column_stack((x, np.ones(len(x))))
    slope, intercept = np.linalg.lstsq(matrix * np.sqrt(weights[:, None]),
                                      offset * np.sqrt(weights), rcond=None)[0]
    # A necessary low-cost feasibility screen. The unweighted interval widths
    # are not replaced with an average residual acceptance test below.
    residual = offset - (slope * x + intercept)
    if np.sum(scores * (residual / uncertainty) ** 2) > np.sum(scores) + 1e-9:
        return None
    lo, hi = -max_rate_change, max_rate_change
    # For positive dx, all pairs' interval constraints are necessary and
    # sufficient for a nonempty intercept intersection at an allowed slope.
    # Bounded to 2000 events; vectorised tails avoid quadratic Python objects.
    for j in range(1, len(points)):
        dx = x[j] - x[:j]
        lo = max(lo, float(np.max((lower[j] - upper[:j]) / dx)))
        hi = min(hi, float(np.min((upper[j] - lower[:j]) / dx)))
        if lo > hi + 1e-12:
            return None
    if lo > hi:
        lo = hi = (lo + hi) / 2.
    slope = min(hi, max(lo, float(slope)))
    b_lo = float(np.max(lower - slope * x))
    b_hi = float(np.min(upper - slope * x))
    if b_lo > b_hi + _NUMERICAL_SEC:
        return None
    intercept = min(b_hi, max(b_lo, float(np.average(offset - slope * x, weights=weights))))
    predicted = source + slope * x + intercept
    if np.any(predicted < np.asarray([p.lower for p in points]) - _NUMERICAL_SEC) or np.any(
            predicted > np.asarray([p.upper for p in points]) + _NUMERICAL_SEC):
        return None
    residual = np.asarray([p.reference for p in points]) - predicted
    return dict(rate=float(1. + slope), intercept_sec=float(intercept - slope * centre),
                rate_interval=[float(1. + lo), float(1. + hi)],
                source_start_sec=float(source[0]), source_end_sec=float(source[-1]),
                source_centre_sec=centre, offset_at_centre_sec=float(intercept),
                uncertainty_sec=float(max(uncertainty)),
                max_residual_sec=float(np.max(np.abs(residual))),
                normalized_residual_cost=float(np.mean((residual / uncertainty) ** 2)),
                anchor_count=len(points), train_ids=[p.ids[0] for p in points],
                duplicate_event_ids={p.ids[0]: list(p.ids[1:]) for p in points if len(p.ids) > 1},
                input_indices=[i for p in points for i in p.input_indices],
                status='AFFINE_CLOCK_PROPOSAL', constant_rate=True,
                _points=points)


def _prediction_interval(model, source):
    """Conservative bounds from all original per-event intervals and slopes."""
    lo_rate, hi_rate = model['rate_interval']
    lower, upper = -math.inf, math.inf
    for point in model['_points']:
        dx = float(source - point.source)
        lower = max(lower, point.lower + min(lo_rate * dx, hi_rate * dx))
        upper = min(upper, point.upper + max(lo_rate * dx, hi_rate * dx))
    return lower, upper


def _transition(left, right, max_rate_change):
    source_left, source_right = left['source_end_sec'], right['source_start_sec']
    if source_right <= source_left:
        return None
    signed_intervals = []
    for time in (source_left, source_right):
        ll, lu = _prediction_interval(left, time)
        rl, ru = _prediction_interval(right, time)
        signed_intervals.append((rl - lu, ru - ll))
    guard = max(left['uncertainty_sec'], right['uncertainty_sec'])
    positive = all(lo > guard for lo, _hi in signed_intervals)
    negative = all(hi < -guard for _lo, hi in signed_intervals)
    if not positive and not negative:
        return None
    lp, rp = left['_points'][-1], right['_points'][0]
    if rp.lower <= lp.upper + _NUMERICAL_SEC:
        # A target omission cannot reorder two retained common events in the
        # reference. Such observations need review, not overlapping Pieces.
        return None
    ds = rp.source - lp.source
    dr_min, dr_max = rp.lower - lp.upper, rp.upper - lp.lower
    cone_violation = (dr_max < (1. - max_rate_change) * ds
                      or dr_min > (1. + max_rate_change) * ds)
    common_rate = (max(left['rate_interval'][0], right['rate_interval'][0])
                   <= min(left['rate_interval'][1], right['rate_interval'][1]) + 1e-12)
    # Otherwise a curved, continuously varying clock could be approximated by
    # unrelated affine fragments. Do not introduce per-note clock changes to
    # improve that fit. A detected transition still needs raw boundary proof.
    if not common_rate and not cone_violation:
        return None
    return dict(source_bracket_sec=[source_left, source_right],
                reference_bracket_sec=[lp.reference, rp.reference],
                offset_jump_interval_at_left_sec=list(signed_intervals[0]),
                offset_jump_interval_at_right_sec=list(signed_intervals[1]),
                direction='REFERENCE_GAP_CANDIDATE' if positive else 'TARGET_GAP_CANDIDATE',
                boundary_verified=False, chosen_source_cut=None,
                continuous_rate_cone_violation=bool(cone_violation),
                continuous_rate_assumption=[1. - max_rate_change, 1. + max_rate_change],
                evidence='SUPPORTED_AFFINE_BRANCHES_REQUIRE_BOUNDARY_CONFIRMATION',
                interpolation_as_tempo_ramp_allowed=False,
                proposal_status='UNRESOLVED_TRANSITION', boundary_type='UNKNOWN',
                continuous_transition_excluded=bool(cone_violation),
                cut_authorized=False, render_authorized=False)


def _context_subset(points, begin, end, *, near_end=False, min_points=3):
    """Bound candidate-screening work, keeping nearest events and full span.

    This is only a boundary/outlier screen. All retained observations enter
    each final segment fit, so a sampled screen cannot certify ignored data.
    """
    count = end - begin
    capacity = max(_LOCAL_POINTS, min_points + 2)
    if count <= capacity:
        return points[begin:end]
    near = set(range(count - min_points, count) if near_end else range(min_points))
    keep = {0, count - 1, *near}
    for index in np.linspace(0, count - 1, capacity - len(keep) + 2)[1:-1]:
        keep.add(int(round(float(index))))
    return [points[begin + index] for index in sorted(keep)]


def _isolated_outliers(points, min_points, min_span, max_rate_change):
    """One pass only: never repeatedly discard a curve until it looks affine."""
    candidates = []
    times = np.asarray([point.source for point in points])
    for i in range(1, len(points) - 1):
        left = max(0, min(i - 3, int(np.searchsorted(times, times[i] - min_span/2, side='right')) - 1))
        right = min(len(points), max(i + 4, int(np.searchsorted(times, times[i] + min_span/2, side='left')) + 1))
        before = _context_subset(points, left, i, near_end=True, min_points=min_points)
        after = _context_subset(points, i + 1, right, min_points=min_points)
        if len(before) < 3 or len(after) < 3:
            continue
        model = _fit(before + after, max(4, min_points), min_span, max_rate_change)
        if model is None:
            continue
        lo, hi = _prediction_interval(model, points[i].source)
        point = points[i]
        if point.upper < lo - point.uncertainty or point.lower > hi + point.uncertainty:
            candidates.append(i)
    budget = max(1, min(8, len(points) // 20))
    # Adjacent exclusions do not have the promised two-sided isolated support.
    if len(candidates) > budget or any(b - a == 1 for a, b in zip(candidates, candidates[1:])):
        return points, [], bool(candidates)
    bad = set(candidates)
    rejected = [dict(source_time=p.source, reference_time=p.reference,
                     uncertainty_sec=p.uncertainty, train_ids=list(p.ids),
                     input_indices=list(p.input_indices),
                     reference_interval_sec=[p.lower, p.upper],
                     reason='ISOLATED_CONFLICT_WITH_TWO_SIDED_CLOCK_SUPPORT',
                     still_requires_independent_validation=True)
                for i, p in enumerate(points) if i in bad]
    return [p for i, p in enumerate(points) if i not in bad], rejected, False


def _provisional_branches(points, min_points, min_span, max_rate_change):
    """Recover sustained local support without claiming a complete partition.

    Unlike an isolated-outlier proposal, a fragment never spans a known event
    it cannot fit.  The four-window span and extra observations keep this
    diagnostic from turning individual notes into clocks.  All observations
    within each returned range still enter the interval feasibility test.
    """
    required_points = max(6, min_points)
    required_span = 4. * min_span
    n, begin = len(points), 0
    models = []
    while begin + required_points <= n and len(models) < _MAX_BOUNDARIES:
        end = begin + required_points
        while end <= n and points[end - 1].source - points[begin].source < required_span:
            end += 1
        if end > n:
            break
        model = _fit(points[begin:end], required_points, required_span, max_rate_change)
        if model is None:
            begin += 1
            continue
        # Feasibility is monotone when adding original interval constraints.
        # A binary search bounds work even for thousands of dense events.
        feasible_end, upper_end = end, n + 1
        while feasible_end + 1 < upper_end:
            middle = (feasible_end + upper_end) // 2
            longer = _fit(points[begin:middle], required_points, required_span, max_rate_change)
            if longer is None:
                upper_end = middle
            else:
                feasible_end, model = middle, longer
        models.append(model)
        begin = feasible_end
    return models


def _unresolved_relation(left, right, max_rate_change):
    """Describe a bracket; do not infer its contents from fitted endpoints."""
    relation = _transition(left, right, max_rate_change)
    if relation is not None:
        return relation
    lp, rp = left['_points'][-1], right['_points'][0]
    return dict(source_bracket_sec=[lp.source, rp.source],
                reference_bracket_sec=[lp.reference, rp.reference],
                direction='UNKNOWN', boundary_type='UNKNOWN',
                proposal_status='UNRESOLVED_TRANSITION',
                continuous_transition_excluded=False,
                continuous_rate_cone_violation=False,
                continuous_rate_assumption=[1. - max_rate_change, 1. + max_rate_change],
                evidence='LOCAL_AFFINE_SUPPORT_DOES_NOT_IDENTIFY_TRANSITION',
                reference_order_supported=bool(rp.lower > lp.upper + _NUMERICAL_SEC),
                boundary_verified=False, chosen_source_cut=None,
                interpolation_as_tempo_ramp_allowed=False,
                cut_authorized=False, render_authorized=False)


def _unassigned(points, models):
    used = {i for model in models for i in model['input_indices']}
    return [dict(train_ids=list(point.ids), input_indices=list(point.input_indices),
                 source_time=point.source, reference_time=point.reference,
                 reference_interval_sec=[point.lower, point.upper],
                 uncertainty_sec=point.uncertainty,
                 reason='CONFIRMED_EVENT_OUTSIDE_PROPOSED_AFFINE_SUPPORT',
                 still_requires_independent_validation=True)
            for point in points if any(i not in used for i in point.input_indices)]


def _unsupported(points, unverified, rejected, transitions, duration, window_sec):
    intervals = []
    half = window_sec / 2.
    if points:
        if duration is not None and points[0].source > half:
            intervals.append(dict(start_sec=0., end_sec=points[0].source - half,
                                  reason='BEFORE_OBSERVED_SUPPORT'))
        for left, right in zip(points, points[1:]):
            if right.source - left.source > window_sec:
                intervals.append(dict(start_sec=left.source + half, end_sec=right.source - half,
                                      reason='NO_DIRECT_EVENT_OBSERVATION'))
        if duration is not None and points[-1].source + half < duration:
            intervals.append(dict(start_sec=points[-1].source + half, end_sec=duration,
                                  reason='AFTER_OBSERVED_SUPPORT'))
    elif duration is not None:
        intervals.append(dict(start_sec=0., end_sec=duration, reason='NO_CONFIRMED_SOURCE_EVENTS'))
    for item in list(unverified) + list(rejected):
        source = item.get('source_time')
        if source is None:
            continue
        begin = max(0., source - half)
        end = min(duration, source + half) if duration is not None else source + half
        if end > begin:
            intervals.append(dict(start_sec=begin, end_sec=end,
                                  reason=item.get('reason', 'UNVERIFIED_SOURCE_OBSERVATION')))
    for transition in transitions:
        begin, end = transition['source_bracket_sec']
        reason = ('UNRESOLVED_EDIT_BOUNDARY' if transition.get('continuous_transition_excluded')
                  else 'UNRESOLVED_CLOCK_TRANSITION')
        intervals.append(dict(start_sec=begin, end_sec=end, reason=reason))
    return sorted(intervals, key=lambda interval: (interval['start_sec'], interval['end_sec'], interval['reason']))


def _public(model, index):
    result = {key: value for key, value in model.items() if not key.startswith('_')}
    result['id'] = index
    result['reference_start_sec'] = model['rate'] * model['source_start_sec'] + model['intercept_sec']
    result['reference_end_sec'] = model['rate'] * model['source_end_sec'] + model['intercept_sec']
    return result


def fit_stable_clocks(observations, duration=None, *, window_sec=6., max_rate_change=.08,
                      min_points=3, min_span_sec=None,
                      default_uncertainty_sec=_DEFAULT_UNCERTAINTY_SEC):
    """Propose constant clocks and unresolved transition brackets from events.

    ``duration`` is the SOURCE duration. ``target_time`` means source event S,
    and ``reference_time`` (or ``S + offset``) means R. A normalised anchor is
    accepted only with CONFIRMED status or explicit accepted_for_tracking=True.
    Missing uncertainty uses the explicitly reported conservative default.

    No returned model authorises an edit, extrapolation, or publication. All
    original independent event/render guards remain mandatory. In particular,
    unknown observations and rejected isolated anchors remain unsupported.

    ``segments`` preserves the established proposal interface. A failed full
    partition may still expose sustained ``candidate_segments`` for further
    source investigation; these never form a sampling plan. ``proposal_kind``
    distinguishes these cases, and ``all_confirmed_events_fit_one_clock`` is
    false whenever a known contradiction was excluded from a one-clock fit.
    """
    window_sec, max_rate_change = float(window_sec), float(max_rate_change)
    min_span = window_sec if min_span_sec is None else float(min_span_sec)
    default_uncertainty = float(default_uncertainty_sec)
    duration = None if duration is None else float(duration)
    if (not math.isfinite(window_sec) or window_sec <= 0 or not math.isfinite(min_span) or min_span <= 0
            or not isinstance(min_points, int) or isinstance(min_points, bool) or min_points < 3
            or not math.isfinite(max_rate_change) or not 0 < max_rate_change < 1
            or min_span < window_sec - _NUMERICAL_SEC
            or not math.isfinite(default_uncertainty) or not 0 < default_uncertainty <= window_sec
            or duration is not None and (not math.isfinite(duration) or duration <= 0)):
        raise ValueError('Stable-clock settings must be finite, positive and physically valid.')
    rows = list(observations)
    if len(rows) > _MAX_ANCHORS:
        raise ValueError(f'At most {_MAX_ANCHORS} observations may be fitted at once; do not silently decimate events.')
    points, unverified, duplicate_count = _normalise(rows, duration, default_uncertainty, window_sec)
    report = dict(schema=1, status='UNVERIFIED', reason='INSUFFICIENT_CONFIRMED_EVENTS',
                  proposal_only=True, actual_render_verified=False, source_duration_sec=duration,
                  parameters=dict(window_sec=window_sec, max_rate_change=max_rate_change,
                                  min_points=min_points, min_span_sec=min_span,
                                  default_uncertainty_sec=default_uncertainty,
                                  max_observation_uncertainty_sec=window_sec,
                                  provisional_min_points=max(6, min_points),
                                  provisional_min_span_sec=4. * min_span,
                                  max_observations=_MAX_ANCHORS, max_transition_candidates=_MAX_BOUNDARIES),
                  input_count=len(rows), distinct_confirmed_events=len(points),
                  retained_confirmed_events=len(points),
                  compatible_duplicate_count=duplicate_count, unverified_observations=unverified,
                  rejected_anchors=[], segments=[], transitions=[], unsupported_intervals=[],
                  candidate_segments=[], candidate_transitions=[],
                  unassigned_confirmed_observations=[], proposal_kind='NO_SUPPORTED_CLOCK',
                  all_confirmed_events_fit_one_clock=False,
                  all_retained_events_fit_one_clock=False,
                  boundary_verified=False, cut_authorized=False, render_authorized=False,
                  multi_clock_ready=False,
                  unknown_offsets_filled_with_zero=False, time_varying_rates_generated=False)

    def finish(models, transitions, reason, candidates=None, candidate_transitions=None):
        candidates = [] if candidates is None else candidates
        candidate_transitions = [] if candidate_transitions is None else candidate_transitions
        report['segments'] = [_public(model, i) for i, model in enumerate(models)]
        report['transitions'] = transitions
        report['candidate_segments'] = [_public(model, i) for i, model in enumerate(candidates)]
        report['candidate_transitions'] = candidate_transitions
        report['reason'] = reason
        if models:
            report['status'] = 'STABLE_CLOCKS_PROPOSED'
        if len(models) == 1:
            report['all_retained_events_fit_one_clock'] = True
            report['all_confirmed_events_fit_one_clock'] = not report['rejected_anchors'] and not any(
                item.get('observations') or item.get('status') == 'CONFIRMED' for item in unverified)
            report['proposal_kind'] = ('ONE_AFFINE_CLOCK_PROPOSAL' if
                                       report['all_confirmed_events_fit_one_clock'] else
                                       'ONE_AFFINE_CLOCK_WITH_UNSUPPORTED_CONFLICTS')
        elif models:
            report['proposal_kind'] = 'AFFINE_BRANCHES_UNVERIFIED_BOUNDARIES'
        elif candidates:
            report['proposal_kind'] = 'CANDIDATE_BRANCHES_UNRESOLVED_TRANSITIONS'
        supported = models or candidates
        report['unassigned_confirmed_observations'] = _unassigned(points, supported)
        report['all_retained_events_assigned_to_proposals'] = bool(supported) and not report[
            'unassigned_confirmed_observations']
        report['unsupported_intervals'] = _unsupported(
            points, unverified,
            report['rejected_anchors'] + report['unassigned_confirmed_observations'],
            transitions or candidate_transitions, duration, window_sec)
        if not models:
            begin = 0. if duration is not None else points[0].source if points else None
            end = duration if duration is not None else points[-1].source if points else None
            if begin is not None and end > begin:
                report['unsupported_intervals'].insert(0, dict(
                    start_sec=begin, end_sec=end, reason='NO_STABLE_CLOCK_MODEL'))
        return report

    def unresolved(reason):
        # A legacy isolated-outlier proposal may span its explicitly unsupported
        # event. Local recovery is stricter: known rejected events split support
        # rather than disappearing inside a candidate branch's source range.
        conflicts = report['rejected_anchors'] + [item for item in unverified if item.get('observations')]
        times = [point.source for point in points]
        cut_indices = sorted({0, len(points), *(int(np.searchsorted(times, item['source_time']))
                                               for item in conflicts)})
        candidates = []
        for begin, end in zip(cut_indices, cut_indices[1:]):
            candidates.extend(_provisional_branches(
                points[begin:end], min_points, min_span, max_rate_change))
        candidates = candidates[:_MAX_BOUNDARIES]
        relations = [{**_unresolved_relation(left, right, max_rate_change),
                      'left_segment_id': i, 'right_segment_id': i + 1}
                     for i, (left, right) in enumerate(zip(candidates, candidates[1:]))]
        if candidates:
            report['candidate_coverage'] = 'LOCAL_CONTIGUOUS_SUPPORT_ONLY'
            report['candidate_min_points'] = max(6, min_points)
            report['candidate_min_span_sec'] = 4. * min_span
        return finish([], [], reason, candidates, relations)

    if len(points) < min_points:
        return finish([], [], report['reason'])
    whole = _fit(points, min_points, min_span, max_rate_change)
    if whole is not None:
        return finish([whole], [], 'ONE_STABLE_AFFINE_CLOCK')
    points, rejected, too_many_conflicts = _isolated_outliers(points, min_points, min_span, max_rate_change)
    report['rejected_anchors'] = rejected
    report['retained_confirmed_events'] = len(points)
    if too_many_conflicts:
        return unresolved('TOO_MANY_OR_NONISOLATED_CONFLICTS')
    whole = _fit(points, min_points, min_span, max_rate_change)
    if whole is not None:
        return finish([whole], [], 'ONE_STABLE_CLOCK_WITH_UNSUPPORTED_ISOLATED_EVENT' if rejected
                      else 'ONE_STABLE_AFFINE_CLOCK')
    n = len(points)
    cache = {}

    def fitted(begin, end):
        key = begin, end
        if key not in cache:
            cache[key] = _fit(points[begin:end], min_points, min_span, max_rate_change)
        return cache[key]

    # Only stable branch disagreements may create partition candidates. No
    # arbitrary split is introduced merely because it reduces curve residuals.
    boundaries = []
    times = np.asarray([point.source for point in points])
    for k in range(min_points, n - min_points + 1):
        found = False
        for multiplier in (4., 2., 1.):
            begin = max(0, min(k - min_points, int(np.searchsorted(
                times, times[k-1] - multiplier*min_span, side='right')) - 1))
            left = _fit(_context_subset(points, begin, k, near_end=True, min_points=min_points),
                        min_points, min_span, max_rate_change)
            if left is None:
                continue
            for right_multiplier in (4., 2., 1.):
                end = min(n, max(k + min_points, int(np.searchsorted(
                    times, times[k] + right_multiplier*min_span, side='left')) + 1))
                right = _fit(_context_subset(points, k, end, min_points=min_points),
                             min_points, min_span, max_rate_change)
                if right is not None and _transition(left, right, max_rate_change) is not None:
                    found = True
                    break
            if found:
                break
        if found:
            boundaries.append(k)
    if not boundaries:
        return unresolved('RESIDUAL_DRIFT_OR_UNSUPPORTED_CLOCK_CHANGE')
    if len(boundaries) > _MAX_BOUNDARIES:
        return unresolved('TOO_MANY_CLOCK_CHANGES_FOR_A_STABLE_PROPOSAL')
    report['transition_candidate_count'] = len(boundaries)
    knots = [0, *boundaries, n]
    # States retain the last segment so every adjacent model pair must pass
    # the branch-disagreement gate. The structural penalty prefers fewer clocks.
    states = {}
    for end_i in range(1, len(knots)):
        end = knots[end_i]
        for start_i in range(end_i):
            start = knots[start_i]
            model = fitted(start, end)
            if model is None:
                continue
            cost = 1. + .001 * min(1., model['normalized_residual_cost'])
            if start_i == 0:
                states[(start_i, end_i)] = (cost, [model], [])
                continue
            best = None
            for previous_i in range(start_i):
                previous = states.get((previous_i, start_i))
                if previous is None:
                    continue
                transition = _transition(previous[1][-1], model, max_rate_change)
                if transition is None:
                    continue
                candidate = (previous[0] + cost, previous[1] + [model], previous[2] + [transition])
                if best is None or candidate[0] < best[0] - 1e-12:
                    best = candidate
            if best is not None:
                states[(start_i, end_i)] = best
    complete = [value for (start_i, end_i), value in states.items() if end_i == len(knots) - 1]
    if not complete:
        return unresolved('NO_SUPPORTED_STABLE_PARTITION')
    best = min(complete, key=lambda item: (item[0], len(item[1])))
    transitions = [{**item, 'left_segment_id': i, 'right_segment_id': i + 1}
                   for i, item in enumerate(best[2])]
    if any(not transition['continuous_rate_cone_violation'] for transition in transitions):
        # Parallel plateaus alone cannot distinguish a discontinuity from a
        # smooth sigmoid inside a sparsely observed interval. Preserve these
        # branches for denser/raw investigation, not as a usable clock plan.
        report['candidate_coverage'] = 'ALL_RETAINED_EVENTS_WITH_UNRESOLVED_TRANSITIONS'
        return finish([], [], 'CONTINUOUS_TRANSITION_NOT_EXCLUDED', best[1], transitions)
    return finish(best[1], transitions, 'PIECEWISE_STABLE_CLOCKS_REQUIRE_EDIT_REFINEMENT')
