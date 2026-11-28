"""Independent, coarse spectral-envelope clock measurement.

This observer never authorizes a render or establishes a raw waveform clock.
It fits one affine clock and feature-view pair on four fixed TRAIN windows,
then evaluates that frozen choice against every retained rival on disjoint
HOLD windows. Search uniqueness is conditional on fixed +/-250 ms strips.

``source_center`` is the target's pivot at protocol time 15 s, not the midpoint
of the 32 s context. ``reference_hint`` estimates its corresponding reference
time. Both are seconds in the supplied arrays. Large arrays are sliced before
conversion/resampling; at most 32 seconds per input are processed. Shorter
arrays are usable only when every full measurement footprint is available.
Physical layouts follow :mod:`coarse_features`; omitted layouts stay unknown.
No files are written. Optional evidence arrays contain every evaluated curve
and model surface, with invalid hypotheses marked -inf in the surfaces.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.ndimage import convolve1d

from coarse_features import FFT_SIZE, HOP_SAMPLES, SAMPLE_RATE, build_features_array


# Protocol constants are deliberately immutable and cannot be tuned with HOLD.
_TRAIN = (6., 12., 18., 24.)
_HOLD = (9., 15., 21., 27.)
_CENTERS = _TRAIN + _HOLD
_PIVOT = 15.
_CONTEXT = 32.
_WIDTH = .6
_SEARCH = .25
_RATE_BOUNDS = (.92, 1.08)
_RATE_STEP = .001
_DELAY_STEP = .005
_INTERCEPT_STEP = .0025
_MIN_MEAN = .45
_MIN_HOLD_MARGIN = .06
_RIVAL_DISTANCE = .04
_LIKELIHOOD_DROP = .02
_MAX_MAPPING_SPAN = .08
_TREND_TAPS = 101
_MAX_PHYSICAL_CHANNELS = 32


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
    # An immutable bytes owner also prevents callers re-enabling WRITEABLE.
    array = np.ascontiguousarray(value)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class ClockEvidence:
    """Complete in-memory likelihoods, in TRAIN-selected view order.

    Curves have axes [window, rate, local_delay, reference_view, target_view].
    Scores have axes [rate, pivot_correction, reference_view, target_view].
    ``valid`` applies to the first two score axes. No HOLD maximizer is used
    to alter the TRAIN fit. Arrays have immutable backing storage.
    """

    rates: np.ndarray
    pivot_corrections: np.ndarray
    local_delays: np.ndarray
    valid: np.ndarray
    train_curves: np.ndarray
    hold_curves: np.ndarray
    train_scores: np.ndarray
    hold_scores: np.ndarray
    reference_views: tuple[str, ...]
    target_views: tuple[str, ...]


@dataclass(frozen=True)
class CoarseClockReport(Mapping[str, Any]):
    """Read-only measurement summary with an optional complete evidence bank.

    Use ``report['clock']`` for the frozen candidate (including on rejection),
    ``report['supported']`` for the coarse screening result, and ``to_dict()``
    for an independent JSON-serializable summary. Missing evidence stays None.
    Neither support nor a candidate grants physical-clock proof or rendering.
    """

    _data: Mapping[str, Any]
    evidence: ClockEvidence | None = None

    def __post_init__(self):
        object.__setattr__(self, '_data', _freeze(self._data))

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def to_dict(self):
        """Return a mutable copy of the summary, excluding evidence arrays."""
        return _plain(self._data)


def _grid():
    requested = np.round(np.arange(.92, 1.08001, _RATE_STEP), 6)
    corrections = np.round(np.arange(-_SEARCH, _SEARCH + .0001, _INTERCEPT_STEP), 6)
    delays = np.round(np.arange(-_SEARCH, _SEARCH + .0001, _DELAY_STEP), 6)
    aa, bb = np.meshgrid(requested, corrections, indexing='ij')
    pred = bb[..., None] + (aa[..., None] - 1) * (np.asarray(_CENTERS) - _PIVOT)
    valid = np.all(np.abs(pred) <= _SEARCH + 1.e-10, axis=-1)
    keep = np.flatnonzero(valid.any(axis=1))
    return requested[keep], corrections, delays, pred[keep], valid[keep]


def _pcm(samples, role):
    # Do not normalize or inspect a whole track; all reads below are bounded.
    if not isinstance(samples, np.ndarray):
        raise ValueError(f'{role} PCM must be a numpy array (an mmap is supported).')
    if samples.ndim not in (1, 2) or (samples.ndim == 2 and samples.shape[1] < 1):
        raise ValueError(f'{role} PCM must have shape [samples] or [samples, channels].')
    if samples.ndim == 2 and samples.shape[1] > _MAX_PHYSICAL_CHANNELS:
        raise ValueError(f'{role} PCM supports at most {_MAX_PHYSICAL_CHANNELS} physical channels.')
    if samples.dtype.kind not in 'iuf':
        raise ValueError(f'{role} PCM must have an integer or real floating dtype.')
    return samples


def _crop(samples, sr, anchor):
    # Whole-second origins retain the feature-hop phase across large-array
    # slices. Truncate at the input edge; never move a fixed query/window to
    # fill 32 seconds. Full footprint validation decides whether it is usable.
    first = min(len(samples), max(0, math.floor(anchor)) * sr)
    last = min(len(samples), first + int(_CONTEXT * sr))
    return samples[first:last], first / sr, [first / sr, last / sr]


def _footprints(source_center, reference_hint, sr):
    hop = HOP_SAMPLES / SAMPLE_RATE
    fft_half = FFT_SIZE / (2 * SAMPLE_RATE)
    trend = (_TREND_TAPS // 2) * hop
    # scipy resample_poly's default finite FIR has this native-time radius.
    resample = 0. if sr == SAMPLE_RATE else 10. / min(sr, SAMPLE_RATE)
    rounding = 0. if sr == SAMPLE_RATE else 1. / sr
    reference_half = _WIDTH / 2 * _RATE_BOUNDS[1] + _SEARCH + trend + hop + fft_half + resample + rounding
    target_half = _WIDTH / 2 + trend + hop + fft_half + resample + rounding

    def intervals(centers, anchor, half):
        return [[float(anchor + q - _PIVOT - half), float(anchor + q - _PIVOT + half)] for q in centers]

    result = dict(reference_train=intervals(_TRAIN, reference_hint, reference_half),
                  reference_hold=intervals(_HOLD, reference_hint, reference_half),
                  target_train=intervals(_TRAIN, source_center, target_half),
                  target_hold=intervals(_HOLD, source_center, target_half),
                  reference_halfwidth=reference_half, target_halfwidth=target_half,
                  template_halfwidth_sec=_WIDTH / 2, reference_search_halfwidth_sec=_SEARCH,
                  maximum_local_rate=_RATE_BOUNDS[1], trend_halfwidth_sec=trend,
                  interpolation_guard_sec=hop, fft_halfwidth_sec=fft_half,
                  resampling_halfwidth_sec=resample, native_rounding_guard_sec=rounding,
                  coordinates='seconds in the supplied PCM arrays; conservative full input-sample support')
    for role in ('reference', 'target'):
        result[role + '_roles_disjoint'] = all(
            a[1] < b[0] or b[1] < a[0]
            for a in result[role + '_train'] for b in result[role + '_hold'])
        result[role + '_native_sample_intervals'] = {
            part: [[math.floor(a * sr), math.ceil(b * sr)] for a, b in result[role + '_' + part]]
            for part in ('train', 'hold')}
    return result


def _prepare(bank, centers, corehalf):
    mask = np.any(np.abs(bank.frame_times[:, None] - centers[None, :]) <= corehalf, axis=1)
    if not np.any(mask):
        raise ValueError('No feature frames in fixed TRAIN support.')
    raw = np.asarray(bank.values, dtype=np.float64)
    floor = max(1.e-6, float(raw[mask].max()) * 1.e-5)
    values = np.log(np.maximum(raw, floor))
    # A running filter can carry rounding changes from disjoint HOLD regions.
    values -= convolve1d(values, np.full(_TREND_TAPS, 1 / _TREND_TAPS), axis=0, mode='nearest')
    scale = np.std(values[mask], axis=0)
    scale = np.maximum(scale, np.maximum(.03, np.median(scale, axis=1, keepdims=True) * .2))
    values /= scale[None, :, :]
    energy = np.sqrt(np.mean(bank.energy[mask] ** 2, axis=0))
    active = np.flatnonzero((energy >= 1.e-5) & (energy >= energy.max() * .01)).tolist()
    kept, duplicates = [], {}
    for index in active:
        x = raw[mask, index].ravel()
        x = x / max(np.linalg.norm(x), 1.e-20)
        same = next((j for j in kept if np.linalg.norm(
            x - raw[mask, j].ravel() / max(np.linalg.norm(raw[mask, j]), 1.e-20)) < .01), None)
        if same is None:
            kept.append(index)
        else:
            duplicates[bank.views[index]] = bank.views[same]
    return values, kept, dict(floor=floor, scale=scale.tolist(), views=list(bank.views),
                              active=active, kept=kept, duplicates=duplicates,
                              training_core_halfwidth=corehalf, trend_halfwidth_sec=.5)


def _sample(values, bank, query):
    index = (np.asarray(query) - bank.origin_sec) / bank.hop_sec
    lo = np.floor(index).astype(int)
    fraction = index - lo
    if lo.min() < 0 or lo.max() + 1 >= len(values):
        raise ValueError('Feature interpolation footprint outside bounded context.')
    shape = (...,) + (None,) * (values.ndim - 1)
    return values[lo] * (1 - fraction)[shape] + values[lo + 1] * fraction[shape]


def _curves(ref, tgt, rv, tv, ri, ti, rates, delays, centers, reference_anchor, target_anchor):
    n = int(round(_WIDTH / ref.hop_sec))
    u = (np.arange(n) - (n - 1) / 2) * ref.hop_sec
    output = np.full((len(centers), len(rates), len(delays), len(ri), len(ti)), -1., np.float32)
    for k, q in enumerate(centers):
        y = _sample(tv[:, ti, :], tgt, q + target_anchor + u)
        y -= y.mean(axis=0, keepdims=True)
        yp = np.sum(y * y, axis=(0, 2))
        for ai, rate in enumerate(rates):
            x = _sample(rv[:, ri, :], ref, q + reference_anchor + delays[:, None] + rate * u[None, :])
            x -= x.mean(axis=1, keepdims=True)
            xp = np.sum(x * x, axis=(1, 3))
            numerator = np.einsum('dnrb,ntb->drt', x, y, optimize=True)
            denominator = np.sqrt(xp[:, :, None] * yp[None, None, :])
            score = np.divide(numerator, denominator, out=np.full_like(numerator, -1.), where=denominator > 1.e-15)
            score[(xp[:, :, None] < n * x.shape[-1] * .015) | (yp[None, None, :] < n * x.shape[-1] * .015)] = -1
            output[k, ai] = score
    return output


def _score_models(local, pred, valid, delays):
    index = (pred - delays[0]) / _DELAY_STEP
    lo = np.floor(np.clip(index, 0, len(delays) - 1.00000001)).astype(int)
    fraction = index - lo
    rows = []
    rate_indices = np.arange(len(local[0]))[:, None]
    for k in range(len(local)):
        a = local[k, rate_indices, lo[:, :, k]]
        b = local[k, rate_indices, lo[:, :, k] + 1]
        rows.append(a * (1 - fraction[:, :, k, None, None]) + b * fraction[:, :, k, None, None])
    scores = np.stack(rows)
    scores[:, ~valid, :, :] = -np.inf
    return scores


def measure_coarse_clock(reference_pcm, target_pcm, sample_rate, source_center, reference_hint,
                         *, reference_layout=None, target_layout=None, retain_evidence=False):
    """Measure one TRAIN-fitted envelope clock, without render authorization.

    Layouts accept the same named layouts or physical-label sequences as
    ``build_features_array``. Omitted or unrecognized layouts use c0, c1, ... .
    The fixed schedule, thresholds and search grid cannot be tuned per call.
    Invalid argument types raise ValueError. Missing full PCM support returns
    INSUFFICIENT_CONTEXT with all measured clock fields unknown. Four complete
    TRAIN and four complete HOLD windows are required; none are moved/padded.
    """
    refpcm, tgtpcm = _pcm(reference_pcm, 'Reference'), _pcm(target_pcm, 'Target')
    try:
        numeric_rate = float(sample_rate)
        valid_rate = (not isinstance(sample_rate, (bool, np.bool_))
                      and math.isfinite(numeric_rate) and numeric_rate > 0
                      and int(numeric_rate) == sample_rate)
    except (TypeError, ValueError, OverflowError):
        valid_rate = False
    if not valid_rate:
        raise ValueError('PCM sample rate must be a positive integer.')
    sr = int(sample_rate)
    try:
        source_center, reference_hint = float(source_center), float(reference_hint)
        valid_times = math.isfinite(source_center) and math.isfinite(reference_hint)
    except (TypeError, ValueError, OverflowError):
        valid_times = False
    if not valid_times:
        raise ValueError('Source pivot and reference hint must be finite.')
    rates, corrections, delays, pred, valid = _grid()
    footprints = _footprints(source_center, reference_hint, sr)
    refclip, reforigin, refbounds = _crop(refpcm, sr, reference_hint - _PIVOT)
    tgtclip, tgtorigin, tgtbounds = _crop(tgtpcm, sr, source_center - _PIVOT)
    protocol = dict(version=1, context_limit_sec=_CONTEXT, pivot_local_sec=_PIVOT,
                    source_center_sec=source_center, reference_hint_sec=reference_hint,
                    train_centers_local_sec=_TRAIN, hold_centers_local_sec=_HOLD,
                    required_train_windows=4, required_hold_windows=4,
                    template_width_sec=_WIDTH, search_halfwidth_sec=_SEARCH,
                    rate_requested=_RATE_BOUNDS, rate_step=_RATE_STEP,
                    intercept_step_sec=_INTERCEPT_STEP, local_delay_step_sec=_DELAY_STEP,
                    min_mean=_MIN_MEAN, min_hold_margin=_MIN_HOLD_MARGIN,
                    rival_distance_sec=_RIVAL_DISTANCE, likelihood_drop=_LIKELIHOOD_DROP,
                    maximum_train_likelihood_mapping_span_sec=_MAX_MAPPING_SPAN,
                    feasible_rate_bounds=[float(rates[0]), float(rates[-1])],
                    feasible_model_count=int(valid.sum()), trend_taps=_TREND_TAPS,
                    maximum_physical_channels=_MAX_PHYSICAL_CHANNELS,
                    learning='TRAIN only: log floor, scales, active/deduplicated views, view pair, rate and offset',
                    hold_policy='clock, normalization and view pair locked before any HOLD correlation; every retained rival evaluated',
                    reference_context_sec=refbounds, target_context_sec=tgtbounds,
                    source_pivot_in_context_sec=source_center-tgtorigin,
                    reference_hint_in_context_sec=reference_hint-reforigin,
                    channel_layout_policy='coarse_features physical labels; unknown layouts remain c0, c1, ...')
    base = dict(method='constant multiband log-envelope affine clock', status='INSUFFICIENT_CONTEXT',
                supported=False, reason=None, render_authorized=False, raw_clock_proven=False,
                clock=None, selected_views=None, normalization=None, train_mean=None,
                hold_frozen_mean=None, train_rival_best=None, hold_rival_best=None,
                train_rival_margin=None, hold_rival_margin=None,
                train_likelihood_mapping_span_sec=None, hold_best_diagnostic=None,
                windows=(), locked_parameters=None, protocol=protocol, footprints=footprints,
                uniqueness_scope='TRAIN_SELECTED_VIEW_PAIR_AND_FIXED_LOCAL_SEARCH',
                train_projection_alternatives=None,
                comparable_contradictory_train_projections=None,
                projection_conflict=None,
                conditional_search_limitation='Every predicted delay must remain in each fixed +/-0.25s strip. Feasible rates 0.977..1.023 are a prior; clocks outside these strips are untested.',
                coarse_timing_floor_sec=[.02, .04],
                uncertainty='20-40 ms default coarse timing floor; likelihood spans are not confidence intervals or sample-accurate clock proof.')
    missing = []
    for role, bounds in (('reference', refbounds), ('target', tgtbounds)):
        for part in ('train', 'hold'):
            for index, (first, last) in enumerate(footprints[role + '_' + part]):
                if first < bounds[0] or last > bounds[1]:
                    missing.append(dict(role=role, part=part, index=index, required_sec=[first, last], available_sec=bounds))
    if missing:
        base['reason'] = 'INCOMPLETE_FIXED_WINDOW_FOOTPRINTS'
        base['missing_support'] = missing
        return CoarseClockReport(base)
    if not footprints['reference_roles_disjoint'] or not footprints['target_roles_disjoint']:
        base['reason'] = 'TRAIN_HOLD_FOOTPRINTS_OVERLAP'
        return CoarseClockReport(base)
    # All potentially allocating PCM conversions happen after bounded slicing.
    if not np.isfinite(refclip).all() or not np.isfinite(tgtclip).all():
        raise ValueError('Bounded PCM contexts must contain only finite samples.')
    ref = build_features_array(refclip, sr, reference_layout)
    tgt = build_features_array(tgtclip, sr, target_layout)
    reference_anchor = reference_hint - _PIVOT - reforigin
    target_anchor = source_center - _PIVOT - tgtorigin
    rv, ri, rnorm = _prepare(ref, np.asarray(_TRAIN) + reference_anchor, _WIDTH / 2 * _RATE_BOUNDS[1] + _SEARCH)
    tv, ti, tnorm = _prepare(tgt, np.asarray(_TRAIN) + target_anchor, _WIDTH / 2)
    base['normalization'] = dict(reference=rnorm, target=tnorm)
    if not ri or not ti:
        base.update(status='NO_ACTIVE_TRAIN_SIGNAL', reason='NO_ACTIVE_TRAIN_SIGNAL')
        return CoarseClockReport(base)

    # Fit and snapshot TRAIN before computing any HOLD likelihoods.
    train_local = _curves(ref, tgt, rv, tv, ri, ti, rates, delays, _TRAIN, reference_anchor, target_anchor)
    train_windows = _score_models(train_local, pred[:, :, :4], valid, delays)
    train = np.mean(train_windows, axis=0)
    ai, bi, rvi, tvi = (int(x) for x in np.unravel_index(np.argmax(train), train.shape))
    rate = float(rates[ai])
    correction = float(corrections[bi])
    offset = reference_hint - source_center + correction
    frozen_pred = pred[ai, bi].copy()
    train_surface = train[:, :, rvi, tvi]
    train_score = float(train_surface[ai, bi])
    distance = np.max(np.abs(pred - frozen_pred), axis=-1)
    rival = valid & (distance >= _RIVAL_DISTANCE)
    train_rival = float(train_surface[rival].max())
    plausible = valid & (train_surface >= train_score - _LIKELIHOOD_DROP)
    span = np.ptp(pred[plausible], axis=0)
    # Projection alternatives use TRAIN only. Rival margins below concern the
    # selected pair; another physical projection can support a different clock.
    # Report that disagreement without expanding the frozen screening claim.
    alternatives = []
    for reference_view in range(len(ri)):
        for target_view in range(len(ti)):
            if (reference_view, target_view) == (rvi, tvi):
                continue
            surface = train[:, :, reference_view, target_view]
            pai, pbi = (int(x) for x in np.unravel_index(np.argmax(surface), surface.shape))
            score = float(surface[pai, pbi])
            displacement = float(distance[pai, pbi])
            alternatives.append(dict(reference_view=ref.views[ri[reference_view]],
                                     target_view=tgt.views[ti[target_view]],
                                     rate=float(rates[pai]),
                                     offset_at_pivot=float(reference_hint-source_center+corrections[pbi]),
                                     train_mean=score,
                                     score_below_selected=train_score-score,
                                     max_frozen_mapping_displacement_sec=displacement,
                                     comparable_score=score >= train_score-_LIKELIHOOD_DROP,
                                     contradictory_clock=displacement >= _RIVAL_DISTANCE))
    alternatives.sort(key=lambda item: item['train_mean'], reverse=True)
    conflicts = [item for item in alternatives if item['comparable_score'] and item['contradictory_clock']]
    base.update(train_projection_alternatives=alternatives,
                comparable_contradictory_train_projections=conflicts,
                projection_conflict=bool(conflicts))
    locked = dict(rate=rate, pivot_correction_sec=correction,
                  offset_at_pivot=offset, pivot=source_center,
                  reference_at_pivot=source_center + offset,
                  absolute_intercept=source_center + offset - rate * source_center,
                  grid_index=[ai, bi, rvi, tvi],
                  reference_view=ref.views[ri[rvi]], target_view=tgt.views[ti[tvi]],
                  normalization=base['normalization'])
    locked = _freeze(locked)
    hold_local = _curves(ref, tgt, rv, tv, ri, ti, rates, delays, _HOLD, reference_anchor, target_anchor)
    hold_windows = _score_models(hold_local, pred[:, :, 4:], valid, delays)
    hold = np.mean(hold_windows, axis=0)
    hold_surface = hold[:, :, rvi, tvi]
    hold_score = float(hold_surface[ai, bi])
    hold_rival = float(hold_surface[rival].max())
    margin = hold_score - hold_rival
    supported = (train_score >= _MIN_MEAN and hold_score >= _MIN_MEAN
                 and margin >= _MIN_HOLD_MARGIN and float(span.max()) <= _MAX_MAPPING_SPAN)
    hi, hj = (int(x) for x in np.unravel_index(np.argmax(hold_surface), hold_surface.shape))
    frozen_windows = np.r_[train_windows[:, ai, bi, rvi, tvi], hold_windows[:, ai, bi, rvi, tvi]]
    windows = []
    for k, q in enumerate(_CENTERS):
        z = (train_local if k < 4 else hold_local)[k if k < 4 else k - 4, ai, :, rvi, tvi]
        top = np.argsort(z)[-8:][::-1]
        source_time = source_center + q - _PIVOT
        windows.append(dict(center_local=float(q), source_time=source_time, role='TRAIN' if k < 4 else 'HOLD',
                            frozen_score=float(frozen_windows[k]), frozen_delay=float(reference_hint-source_center+frozen_pred[k]),
                            frozen_reference_time=float(reference_hint+q-_PIVOT+frozen_pred[k]),
                            top_grid_candidates=[dict(delay=float(reference_hint-source_center+delays[j]), score=float(z[j])) for j in top]))
    base.update(status='FROZEN_ENVELOPE_CLOCK_SUPPORTED' if supported else 'UNRESOLVED_OR_REJECTED',
                reason='COARSE_SCREENING_GATES_PASSED' if supported else 'COARSE_SCREENING_GATES_FAILED',
                supported=bool(supported), locked_parameters=locked,
                clock=dict(rate=rate, offset_at_pivot=offset, pivot=source_center,
                           reference_at_pivot=source_center+offset,
                           absolute_intercept=locked['absolute_intercept'],
                           mapping='reference = source + offset_at_pivot + (rate-1)*(source-pivot)'),
                selected_views=dict(reference=locked['reference_view'], target=locked['target_view']),
                train_mean=train_score, hold_frozen_mean=hold_score,
                train_rival_best=train_rival, hold_rival_best=hold_rival,
                train_rival_margin=train_score-train_rival, hold_rival_margin=margin,
                train_likelihood_mapping_span_sec=span.tolist(),
                hold_best_diagnostic=dict(rate=float(rates[hi]),
                                          offset_at_pivot=float(reference_hint-source_center+corrections[hj]),
                                          score=float(hold_surface[hi, hj]),
                                          max_frozen_mapping_displacement=float(distance[hi, hj]),
                                          retunes_locked_parameters=False), windows=windows)
    evidence = None
    if retain_evidence:
        evidence = ClockEvidence(*(_readonly(value) for value in
                                   (rates, corrections, delays, valid, train_local, hold_local, train, hold)),
                                 tuple(ref.views[i] for i in ri), tuple(tgt.views[i] for i in ti))
    return CoarseClockReport(base, evidence)
