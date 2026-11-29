"""Bounded SOURCE-only spectral search priors, never correspondence evidence.

Four fixed SOURCE templates vote for one affine clock *before* any peak is
selected. Complete delay curves are combined over time for each physical
channel pair and band mask. This is TRAIN-only discovery: the normalizer and
wide search read whole bounded crops, including samples which a later observer
may call HOLD. Callers must reserve the complete declared reads when assessing
independence of different outer contexts. A SEARCH_HINT cannot establish a
known source event, raw-clock proof, or permission to render.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from coarse_features import build_features_array
from coarse_matcher import _bands, _prepare

_TRAIN = (6., 12., 18., 24.)
_PIVOT = 15.
_CONTEXT = 32.
_RADIUS = 10.
_PADDING = 1.
_WIDTH = .8
_OFFSET_STEP = .01
_RATE_STEP = .002
_PRIMARY_RATES = (.98, 1.02)
_EXTENDED_RATES = (.92, 1.08)
_MIN_SCORE = .55
_MIN_MARGIN = .06
_RIVAL_DISTANCE = .25
_LIKELIHOOD_DROP = .04


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _readonly(value):
    array = np.ascontiguousarray(value)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class SearchHintEvidence:
    """Complete TRAIN joint model surface, maximized over declared variants."""
    rates: np.ndarray
    pivot_corrections: np.ndarray
    joint_scores: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class ClockSearchHintReport(Mapping[str, Any]):
    _data: Mapping[str, Any]
    evidence: SearchHintEvidence | None = None
    _binding: tuple = field(default=(), repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, '_data', _freeze(self._data))

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def to_dict(self):
        return _plain(self._data)


def _pcm(value, role):
    if (not isinstance(value, np.ndarray) or value.ndim not in (1, 2)
            or value.dtype.kind not in 'iuf'
            or value.ndim == 2 and not 1 <= value.shape[1] <= 32):
        raise ValueError(role + ' must be numeric physical PCM with at most 32 channels.')
    return value


def search_hint_read_intervals(source_center, sr, source_duration,
                               reference_duration, reference_center_guess=None):
    """Exact native-sample crop endpoints, without reading either input array."""
    guess = source_center if reference_center_guess is None else reference_center_guess
    if (isinstance(sr, bool) or not math.isfinite(float(sr)) or int(sr) != sr or sr <= 0
            or not all(math.isfinite(float(v)) for v in
                       (source_center, guess, source_duration, reference_duration))
            or min(source_duration, reference_duration) < 0):
        raise ValueError('Finite centers, durations and a positive integer sample rate are required.')
    def interval(begin, end, duration):
        frames = int(round(duration * sr))
        first = min(frames, max(0, math.floor(begin) * int(sr)))
        last = min(frames, max(0, (math.floor(begin) + int(round(end-begin))) * int(sr)))
        return [[first / sr, max(first, last) / sr]]
    return dict(source=interval(source_center-_PIVOT, source_center-_PIVOT+_CONTEXT, source_duration),
                reference=interval(guess-_PIVOT-_RADIUS-_PADDING,
                                   guess-_PIVOT+_CONTEXT+_RADIUS+_PADDING, reference_duration))


def _binding(reference, target, sr, source, guess):
    # No PCM hashing, scan, or full-track conversion is needed to bind the
    # immutable in-process report to the exact caller-owned input objects.
    return (id(reference), id(target), int(sr), float(source), float(guess),
            reference.shape, target.shape, reference.dtype.str, target.dtype.str)


def _crop(pcm, bounds, sr):
    first, last = (int(round(v * sr)) for v in bounds)
    return pcm[first:last]


def _sample(values, times, query):
    flat = values.reshape(len(values), -1)
    sampled = np.column_stack([np.interp(query, times, flat[:, i]) for i in range(flat.shape[1])])
    return sampled.reshape((len(query),) + values.shape[1:])


def _surface(ref, tgt, ri, ti, rates, corrections, source, guess, groups):
    """FFT NCC curves are sampled on the joint affine grid, never peak-picked."""
    hop = ref.hop
    x = ref.values[:, ri]
    y = tgt.values[:, ti]
    max_n = int(round(_WIDTH * float(np.max(rates)) / hop))
    fft_n = next_fast_len(len(x) + max_n - 1)
    xf = rfft(x, n=fft_n, axis=0)
    sums = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)], axis=0)
    squares = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x*x, axis=0)], axis=0)
    physical = np.concatenate([np.zeros((1, len(ri))), np.cumsum(ref.energy[:, ri]**2, axis=0)], axis=0)
    offsets = np.asarray(_TRAIN)-_PIVOT
    predictions = guess + corrections[None, :, None] + rates[:, None, None]*offsets[None, None, :]
    shape = (len(rates), len(corrections), len(ri), len(ti), len(groups))
    total = np.zeros(shape, np.float32)
    minimum = np.ones(shape, np.float32)
    good_count = np.zeros(shape, np.int8)
    valid = np.ones(shape[:2], bool)
    for ai, rate in enumerate(rates):
        n = max(8, int(round(_WIDTH * rate / hop)))
        relative = (np.arange(n)-(n-1)/2)*hop/rate
        centers = ref.times[0] + (np.arange(len(x)-n+1)+(n-1)/2)*hop
        roll_sum = sums[n:]-sums[:-n]
        power_bands = np.maximum(0., squares[n:]-squares[:-n]-roll_sum*roll_sum/n)
        reference_energy = (physical[n:]-physical[:-n])/n
        for wi, q in enumerate(_TRAIN):
            query = source+q-_PIVOT+relative
            desired = predictions[ai, :, wi]
            valid[ai] &= ((desired >= centers[0]+.51) & (desired <= centers[-1]-.51)
                          & (query[0] >= tgt.times[0]+.51) & (query[-1] <= tgt.times[-1]-.51))
            template = _sample(y, tgt.times, query)
            template -= template.mean(axis=0, keepdims=True)
            yf = rfft(template[::-1], n=fft_n, axis=0)
            for gi, (_, bands) in enumerate(groups):
                # Sum bands only after cross-correlation; physical channels
                # remain separate variants and never receive independent votes.
                product = np.einsum('frb,ftb->frt', xf[:, :, bands], yf[:, :, bands], optimize=True)
                numerator = irfft(product, n=fft_n, axis=0)[n-1:len(x)]
                xp = np.sum(power_bands[:, :, bands], axis=2)
                yp = np.sum(template[:, :, bands]**2, axis=(0, 2))
                denominator = np.sqrt(xp[:, :, None]*yp[None, None, :])
                curve = np.divide(numerator, denominator, out=np.full_like(numerator, -1.), where=denominator > 1.e-15)
                curve[(xp[:, :, None] < n*len(bands)*.015)
                      | (yp[None, None, :] < n*len(bands)*.015)
                      | (reference_energy[:, :, None] < 1.e-10)] = -1.
                np.clip(curve, -1., 1., out=curve)
                sampled = _sample(curve, centers, desired)
                total[ai, ..., gi] += sampled / len(_TRAIN)
                minimum[ai, ..., gi] = np.minimum(minimum[ai, ..., gi], sampled)
                good_count[ai, ..., gi] += sampled >= .45
    # A single good transient or a mostly silent template cannot make a hint.
    # Keep weak rival likelihoods too. Per-window eligibility gates only the
    # selected hint; it must not erase competing global clock solutions.
    total[~valid] = -1.
    return total, valid, minimum, good_count


def _selection(joint, valid, rates, corrections):
    selected = tuple(int(v) for v in np.unravel_index(np.argmax(joint), joint.shape))
    ai, bi = selected
    best = float(joint[selected])
    # Different physical mixes of the same clock are not clock rivals.
    delta = (corrections[None, :, None]-corrections[bi]
             + (rates[:, None, None]-rates[ai])*(np.asarray(_TRAIN)-_PIVOT))
    far = np.max(np.abs(delta), axis=2) > _RIVAL_DISTANCE
    candidates = valid & far
    rival_index = None
    if candidates.any():
        rival_index = tuple(int(v) for v in np.unravel_index(np.argmax(np.where(candidates, joint, -2.)), joint.shape))
    rival = float(joint[rival_index]) if rival_index is not None else -1.
    near = valid & (joint >= best-_LIKELIHOOD_DROP)
    if near.any():
        a, b = np.where(near)
        correction_range = [float(corrections[b].min()), float(corrections[b].max())]
        rate_range = [float(rates[a].min()), float(rates[a].max())]
        uncertainty = max(abs(correction_range[0]-corrections[bi]), abs(correction_range[1]-corrections[bi])) + _OFFSET_STEP
    else:
        correction_range, rate_range, uncertainty = [float(corrections[bi])]*2, [float(rates[ai])]*2, 10.
    return joint, selected, best, rival, rival_index, correction_range, rate_range, float(uncertainty)


def _evaluate(ref, tgt, ri, ti, rates, corrections, source, guess, groups):
    # Stream physical-pair variants instead of allocating rates x offsets x
    # 32 x 32 x bands. Every pair is still evaluated and retained in the
    # maximized complete clock surface; no channel is selected by energy rank.
    joint = np.full((len(rates), len(corrections)), -1., np.float32)
    winner = np.zeros(joint.shape+(3,), np.int16)
    selected_minimum = np.full_like(joint, -1.)
    selected_count = np.zeros(joint.shape, np.int8)
    valid = None
    for rf in range(0, len(ri), 4):
        for tf in range(0, len(ti), 4):
            surface, chunk_valid, minimum, counts = _surface(
                ref, tgt, ri[rf:rf+4], ti[tf:tf+4], rates, corrections,
                source, guess, groups)
            valid = chunk_valid if valid is None else valid & chunk_valid
            flat = surface.reshape(surface.shape[:2]+(-1,))
            chosen = np.argmax(flat, axis=2)
            chunk = np.take_along_axis(flat, chosen[..., None], axis=2)[..., 0]
            replace = chunk > joint
            variant = np.stack(np.unravel_index(chosen, surface.shape[2:]), axis=-1)
            variant[..., 0] += rf
            variant[..., 1] += tf
            winner[replace] = variant[replace]
            joint[replace] = chunk[replace]
            m = np.take_along_axis(minimum.reshape(flat.shape), chosen[..., None], axis=2)[..., 0]
            c = np.take_along_axis(counts.reshape(flat.shape), chosen[..., None], axis=2)[..., 0]
            selected_minimum[replace] = m[replace]
            selected_count[replace] = c[replace]
    return joint, valid, winner, selected_minimum, selected_count


def propose_clock_search_hint(reference_pcm, target_pcm, sr, source_center,
                              reference_center_guess=None, reference_channels=None,
                              target_channels=None):
    """Discover a bounded TRAIN-only hint from original input PCM, in seconds.

    ``reference_channels`` and ``target_channels`` are physical layout names or
    explicit labels accepted by coarse_features. The default guess is the
    SOURCE pivot itself. At most 32 s SOURCE and 54 s REF are read; edge crops
    are truncated in place. No disk access, output map, or known events occur.
    """
    reference = _pcm(reference_pcm, 'Reference')
    target = _pcm(target_pcm, 'Target')
    if isinstance(sr, bool) or not math.isfinite(float(sr)) or int(sr) != sr or sr <= 0:
        raise ValueError('A positive integer sample rate is required.')
    source, guess = float(source_center), float(source_center if reference_center_guess is None else reference_center_guess)
    intervals = search_hint_read_intervals(source, sr, len(target)/sr, len(reference)/sr, guess)
    sr = int(sr)
    result = dict(status='UNVERIFIABLE', supported=False, source_center_sec=source,
                  source_time=source, target_time=source, reference_center_guess_sec=guess,
                  reference_hint_sec=None, reference_hint=None, reference_time=None,
                  rate_hint=None, rate=None, offset_sec=None, uncertainty_sec=None,
                  rate_uncertainty=None, source_event_known=False, raw_clock_proven=False,
                  render_authorized=False, actual_output_verified=False, output_map_consulted=False,
                  source_only=True, selection_role='TRAIN_ONLY_SEARCH_PRIOR',
                  train_centers_local_sec=_TRAIN, template_width_sec=_WIDTH,
                  search_radius_sec=_RADIUS, offset_step_sec=_OFFSET_STEP,
                  raw_read_intervals=intervals, footprints=intervals,
                  normalization_scope='FULL_DECLARED_BOUNDED_READS; NO_INDEPENDENT_HOLD',
                  train_mean=None, joint_rival_margin=None, competing_solutions=[],
                  reason='No unique joint TRAIN search prior.')
    bound = _binding(reference, target, sr, source, guess)
    if any(b-a < 3. for intervals_role in intervals.values() for a, b in intervals_role):
        return ClockSearchHintReport(result, _binding=bound)
    rb = tb = None
    try:
        rb = build_features_array(_crop(reference, intervals['reference'][0], sr), sr, channel_layout=reference_channels)
        tb = build_features_array(_crop(target, intervals['source'][0], sr), sr, channel_layout=target_channels)
        rb.origin_sec += intervals['reference'][0][0]
        tb.origin_sec += intervals['source'][0][0]
        ref = _prepare(rb, rb.origin_sec, intervals['reference'][0][1])
        tgt = _prepare(tb, tb.origin_sec, intervals['source'][0][1])
        # Synthetic M/S and energy-union projections are not physical views.
        ri = [i for i in ref.active if i < len(rb.parameters['physical_channels'])]
        ti = [i for i in tgt.active if i < len(tb.parameters['physical_channels'])]
        if not ri or not ti or len(ref.times) < 100 or len(tgt.times) < 100:
            result['reason'] = 'NO_ACTIVE_PHYSICAL_TRAIN_SIGNAL'
            return ClockSearchHintReport(result, _binding=bound)
        groups = _bands(rb, ref.values.shape[-1])
        corrections = np.round(np.arange(-_RADIUS, _RADIUS+.0001, _OFFSET_STEP), 6)
        rates = np.round(np.arange(_PRIMARY_RATES[0], _PRIMARY_RATES[1]+.0001, _RATE_STEP), 6)
        joint, valid, winner, minimum, counts = _evaluate(ref, tgt, ri, ti, rates, corrections, source, guess, groups)
        selected = _selection(joint, valid, rates, corrections)
        # A bounded wider speed fallback is useful for DVD/film clocks. It is
        # triggered by TRAIN alone; all evaluated rates then remain rivals.
        if selected[2] < _MIN_SCORE or selected[3] > selected[2]-_MIN_MARGIN or selected[1][0] in (0, len(rates)-1):
            rates = np.round(np.arange(_EXTENDED_RATES[0], _EXTENDED_RATES[1]+.0001, _RATE_STEP), 6)
            joint, valid, winner, minimum, counts = _evaluate(ref, tgt, ri, ti, rates, corrections, source, guess, groups)
            selected = _selection(joint, valid, rates, corrections)
        joint, index, best, rival, rival_index, correction_range, rate_range, uncertainty = selected
        ai, bi = index
        rvi, tvi, gi = (int(v) for v in winner[index])
        full_index = (ai, bi, rvi, tvi, gi)
        rate, correction = float(rates[ai]), float(corrections[bi])
        margin = best-rival
        supported = bool(best >= _MIN_SCORE and margin >= _MIN_MARGIN and uncertainty <= .25
                         and abs(correction) < _RADIUS-.02
                         and ai not in (0, len(rates)-1) and valid[ai, bi]
                         and minimum[index] >= .20 and counts[index] >= 3)
        alternatives = []
        work = joint.copy()
        for _ in range(8):
            ix = tuple(int(v) for v in np.unravel_index(np.argmax(work), work.shape))
            score = float(work[ix])
            if score <= -1.:
                break
            alternatives.append(dict(rate=float(rates[ix[0]]), pivot_correction_sec=float(corrections[ix[1]]),
                                     reference_at_pivot=guess+float(corrections[ix[1]]), train_mean=score))
            distance = (corrections[None, :, None]-corrections[ix[1]]
                        +(rates[:, None, None]-rates[ix[0]])*(np.asarray(_TRAIN)-_PIVOT))
            work[np.max(abs(distance), axis=2) <= _RIVAL_DISTANCE] = -1.
        result.update(status='SEARCH_HINT' if supported else 'UNVERIFIABLE', supported=supported,
                      reference_hint_sec=guess+correction if supported else None,
                      reference_hint=guess+correction if supported else None,
                      reference_time=guess+correction if supported else None,
                      rate_hint=rate if supported else None, rate=rate if supported else None,
                      offset_sec=guess+correction-source if supported else None,
                      uncertainty_sec=uncertainty if supported else None,
                      rate_uncertainty=max(abs(rate_range[0]-rate), abs(rate_range[1]-rate))+_RATE_STEP,
                      train_mean=best, joint_rival_margin=margin,
                      selected_min_window_score=float(minimum[index]), selected_good_window_count=int(counts[index]),
                      selected_grid_index=full_index, selected_reference_view=ref.views[ri[rvi]],
                      selected_target_view=tgt.views[ti[tvi]], selected_band=groups[gi][0],
                      selected_rate=rate, selected_pivot_correction_sec=correction,
                      rate_search_bounds=[float(rates[0]), float(rates[-1])], rate_step=_RATE_STEP,
                      conditional_correction_range_sec=correction_range, conditional_rate_range=rate_range,
                      competing_solutions=alternatives,
                      reason='JOINT_TRAIN_ONLY_SEARCH_PRIOR' if supported else 'JOINT_TRAIN_SEARCH_NOT_UNIQUE_OR_STRONG',
                      uniqueness_scope='ALL_EVALUATED_JOINT_RATE_OFFSET_MODELS_AND_PHYSICAL_VIEW_BAND_VARIANTS',
                      normalization=dict(reference=ref.normalization, target=tgt.normalization))
        evidence = SearchHintEvidence(*(_readonly(value) for value in (rates, corrections, joint, valid)))
        return ClockSearchHintReport(result, evidence, bound)
    finally:
        for bank in (rb, tb):
            if bank is not None:
                bank.close()


def validate_clock_search_hint(report, reference_pcm, target_pcm, sr, source_center,
                               reference_center_guess=None):
    """Validate a typed immutable in-process prior; this never promotes it."""
    reference, target = _pcm(reference_pcm, 'Reference'), _pcm(target_pcm, 'Target')
    guess = source_center if reference_center_guess is None else reference_center_guess
    if not isinstance(report, ClockSearchHintReport) or report._binding != _binding(reference, target, sr, source_center, guess):
        raise ValueError('SEARCH_HINT_NOT_BOUND_TO_CURRENT_INPUTS_AND_QUERY')
    expected = search_hint_read_intervals(source_center, sr, len(target)/sr, len(reference)/sr, guess)
    if _plain(report.get('raw_read_intervals')) != expected or _plain(report.get('footprints')) != expected:
        raise ValueError('SEARCH_HINT_FULL_READ_INTERVALS_MISMATCH')
    if any(report.get(key) is not False for key in
           ('source_event_known', 'raw_clock_proven', 'render_authorized', 'output_map_consulted', 'actual_output_verified')):
        raise ValueError('SEARCH_HINT_EXCEEDS_SEARCH_ONLY_SCOPE')
    if report.get('status') not in ('SEARCH_HINT', 'UNVERIFIABLE') or report.get('supported') != (report.get('status') == 'SEARCH_HINT'):
        raise ValueError('SEARCH_HINT_INVALID_STATUS')
    if (report.get('source_time') != float(source_center)
            or report.get('target_time') != float(source_center)
            or report.get('source_center_sec') != float(source_center)
            or report.get('reference_center_guess_sec') != float(guess)):
        raise ValueError('SEARCH_HINT_QUERY_ALIASES_MISMATCH')
    if not report.get('supported'):
        if any(report.get(key) is not None for key in ('reference_time', 'reference_hint', 'reference_hint_sec', 'rate', 'rate_hint', 'uncertainty_sec')):
            raise ValueError('UNKNOWN_SEARCH_HINT_HAS_PUBLIC_CANDIDATE')
        return None
    evidence = report.evidence
    if not isinstance(evidence, SearchHintEvidence):
        raise ValueError('SEARCH_HINT_MISSING_IMMUTABLE_GRID')
    for array in (evidence.rates, evidence.pivot_corrections, evidence.joint_scores, evidence.valid):
        owner = array
        while isinstance(owner, np.ndarray) and owner.base is not None:
            owner = owner.base
        if array.flags.writeable or not isinstance(owner, bytes):
            raise ValueError('SEARCH_HINT_MUTABLE_GRID')
    scores = evidence.joint_scores
    expected_rates = np.round(np.arange(report['rate_search_bounds'][0], report['rate_search_bounds'][1]+.0001, _RATE_STEP), 6)
    expected_corrections = np.round(np.arange(-_RADIUS, _RADIUS+.0001, _OFFSET_STEP), 6)
    if (tuple(report['rate_search_bounds']) not in (_PRIMARY_RATES, _EXTENDED_RATES)
            or not np.array_equal(evidence.rates, expected_rates)
            or not np.array_equal(evidence.pivot_corrections, expected_corrections)):
        raise ValueError('SEARCH_HINT_GRID_PROTOCOL_MISMATCH')
    if (scores.shape != (len(evidence.rates), len(evidence.pivot_corrections))
            or evidence.valid.shape != scores.shape or not np.isfinite(scores).all()
            or np.any(abs(scores) > 1.000001)):
        raise ValueError('SEARCH_HINT_INVALID_GRID')
    index = tuple(report['selected_grid_index'][:2])
    maximum = np.unravel_index(np.argmax(scores), scores.shape)
    if index != maximum or not evidence.valid[index]:
        raise ValueError('SEARCH_HINT_NOT_TRAIN_MAXIMIZER')
    rate, correction = float(evidence.rates[index[0]]), float(evidence.pivot_corrections[index[1]])
    recomputed = _selection(scores, evidence.valid, evidence.rates, evidence.pivot_corrections)
    _, _, best, rival, _, correction_range, rate_range, uncertainty = recomputed
    if (report['joint_rival_margin'] != best-rival
            or report['uncertainty_sec'] != uncertainty
            or list(report['conditional_correction_range_sec']) != correction_range
            or list(report['conditional_rate_range']) != rate_range
            or report['rate_uncertainty'] != max(abs(rate_range[0]-rate), abs(rate_range[1]-rate))+_RATE_STEP):
        raise ValueError('SEARCH_HINT_LIKELIHOOD_SUMMARY_MISMATCH')
    if (report['rate_hint'] != rate or report['rate'] != rate or report['selected_rate'] != rate
            or report['reference_hint_sec'] != guess+correction
            or report['reference_time'] != guess+correction or report['reference_hint'] != guess+correction
            or report['offset_sec'] != guess+correction-source_center
            or report['selected_pivot_correction_sec'] != correction
            or report['train_mean'] != float(scores[index])
            or not .0 < report['uncertainty_sec'] <= .25
            or report['joint_rival_margin'] < _MIN_MARGIN
            or not _EXTENDED_RATES[0] <= rate <= _EXTENDED_RATES[1]
            or abs(correction) >= _RADIUS-.02):
        raise ValueError('SEARCH_HINT_INVALID_BOUNDED_SELECTION')
    return None


def discover_clock_search_hint(reference_pcm, target_pcm, sr, source_center, *,
                               reference_layout=None, target_layout=None):
    """Layout-keyword alias for callers using the observer naming convention."""
    return propose_clock_search_hint(reference_pcm, target_pcm, sr, source_center,
                                     reference_channels=reference_layout, target_channels=target_layout)
