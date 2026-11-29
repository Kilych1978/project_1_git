"""Bounded, TRAIN-fitted onset clock candidates in original SOURCE time.

This independent observer never proves a raw waveform clock or authorizes a
render. It fits one physical-channel/band projection and affine clock on four
fixed TRAIN windows, freezes them, then evaluates four disjoint HOLD windows.
Three supported windows out of four may pass screening; every unsupported
window remains UNKNOWN in the report. It never supplies a per-note time map.

``source_center`` is the SOURCE pivot at protocol time 15 s. ``reference_hint``
estimates its corresponding REF time. Both use seconds in the supplied PCM
arrays. At most 32 seconds per input are sliced before conversion/resampling.
Full search, FFT, differencing, smoothing, interpolation, resampling and native
rounding footprints must be available; missing windows are never moved/padded.
No files are read or written. Optional evidence retains every evaluated curve
and clock surface, including rivals. Search support is conditional on fixed
+/-250 ms strips, requested rates .98..1.02 and at least +/-12 ms uncertainty.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import correlate, find_peaks, resample_poly, stft

from coarse_features import _normalized_samples, _view_definitions


# Immutable protocol constants. Calls cannot tune gates or learn from HOLD.
_TRAIN = (6., 12., 18., 24.)
_HOLD = (9., 15., 21., 27.)
_CENTERS = _TRAIN + _HOLD
_PIVOT = 15.
_CONTEXT = 32.
_SAMPLE_RATE = 12000
_HOP = .001
_FFT = 256
_FLUX_LAG = 5
_WIDTH = .8
_SEARCH = .25
_BANDS = ((90, 300), (300, 1000), (1000, 3000), (3000, 5500))
_MASKS = ((0,), (1,), (2,), (3,), (0, 1), (2, 3), (0, 1, 2, 3))
_RATE_BOUNDS = (.98, 1.02)
_RATE_STEP = .0002
_INTERCEPT_STEP = .002
_MIN_SCORE = .45
_MIN_WINDOW = .35
_MIN_WINDOWS = 3
_MIN_TRAIN_MARGIN = .055
_MIN_HOLD_MARGIN = .035
_RIVAL_DISTANCE = .04
_PLAUSIBLE_DROP = .025
_MAX_TRAIN_SPAN = .035
_PEAK_DISTANCE = .020
_MIN_EVENTS = 2
_EVENT_TOLERANCE = .012
_TIMING_FLOOR = .012
_FEATURE_PAD = _FFT / (2 * _SAMPLE_RATE) + _FLUX_LAG * _HOP + .004 + _HOP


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
class OnsetEvidence:
    """All local curves and grid scores with immutable backing storage.

    Local curves: [window, local_delay, variant]. Model scores:
    [rate, pivot_correction, variant]. A variant is a physical REF channel,
    physical SOURCE channel and fixed band-mask index. Invalid scores are -inf.
    Duplicate channels never supply another independent temporal observation.
    """

    rates: np.ndarray
    pivot_corrections: np.ndarray
    local_delays: np.ndarray
    valid: np.ndarray
    train_curves: np.ndarray
    hold_curves: np.ndarray
    train_scores: np.ndarray
    hold_scores: np.ndarray
    variants: np.ndarray
    reference_views: tuple[str, ...]
    target_views: tuple[str, ...]


@dataclass(frozen=True)
class OnsetClockReport(Mapping[str, Any]):
    """Read-only candidate summary; ``to_dict`` returns an independent copy."""

    _data: Mapping[str, Any]
    evidence: OnsetEvidence | None = None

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


def _grid():
    rates = np.round(np.arange(_RATE_BOUNDS[0], _RATE_BOUNDS[1] + .000001, _RATE_STEP), 7)
    corrections = np.round(np.arange(-_SEARCH, _SEARCH + .00001, _INTERCEPT_STEP), 7)
    delays = np.round(np.arange(-_SEARCH, _SEARCH + .00001, _HOP), 7)
    aa, bb = np.meshgrid(rates, corrections, indexing='ij')
    pred = bb[:, :, None] + (aa[:, :, None] - 1) * (np.asarray(_CENTERS) - _PIVOT)
    valid = np.all(abs(pred) <= _SEARCH + 1.e-10, axis=2)
    return rates, corrections, delays, pred, valid


def _pcm(samples, role):
    if not isinstance(samples, np.ndarray):
        raise ValueError(f'{role} PCM must be a numpy array (mmap is supported).')
    if samples.ndim not in (1, 2) or (samples.ndim == 2 and samples.shape[1] < 1):
        raise ValueError(f'{role} PCM must have shape [samples] or [samples, channels].')
    if samples.ndim == 2 and samples.shape[1] > 32:
        raise ValueError(f'{role} PCM supports at most 32 physical channels.')
    if samples.dtype.kind not in 'iuf':
        raise ValueError(f'{role} PCM must have an integer or real floating dtype.')
    return samples


def _number(value, name):
    try:
        if isinstance(value, (bool, np.bool_, complex, np.complexfloating, str, bytes)):
            raise ValueError
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{name} must be a finite nonnegative real number.') from None
    if not math.isfinite(number) or number < 0:
        raise ValueError(f'{name} must be a finite nonnegative real number.')
    return number


def _validate_bounded_pcm(samples):
    if not np.isfinite(samples).all():
        raise ValueError('Bounded PCM contexts must contain only finite samples.')
    if samples.dtype.kind == 'f' and np.any(abs(samples) > np.finfo(np.float32).max):
        raise ValueError('Bounded float PCM must be representable as finite float32.')


def _crop(samples, sr, anchor):
    # Integer-second origins preserve the 1 ms feature phase for large arrays.
    latest = max(0, math.floor(len(samples) / sr - _CONTEXT))
    first = int(max(0, min(math.floor(anchor), latest)) * sr)
    last = min(len(samples), first + int(_CONTEXT * sr))
    return samples[first:last], first / sr, [first / sr, last / sr]


def _footprints(source_center, reference_hint, sr):
    resampling = 0. if sr == _SAMPLE_RATE else 10. / min(sr, _SAMPLE_RATE)
    rounding = 1. / sr
    pad = _FEATURE_PAD + resampling + rounding
    out = {}
    for role, anchor, half in (
            ('reference', reference_hint, _WIDTH / 2 * _RATE_BOUNDS[1] + _SEARCH + pad),
            ('target', source_center, _WIDTH / 2 + pad)):
        for part, centers in (('train', _TRAIN), ('hold', _HOLD)):
            out[role + '_' + part] = [[float(anchor + q - _PIVOT - half),
                                       float(anchor + q - _PIVOT + half)] for q in centers]
        out[role + '_roles_disjoint'] = all(
            a[1] < b[0] or b[1] < a[0]
            for a in out[role + '_train'] for b in out[role + '_hold'])
        out[role + '_native_sample_intervals'] = {
            part: [[math.floor(a * sr), math.ceil(b * sr)] for a, b in out[role + '_' + part]]
            for part in ('train', 'hold')}
    out.update(fft_halfwidth_sec=_FFT / (2 * _SAMPLE_RATE), flux_lag_sec=_FLUX_LAG * _HOP,
               smoothing_halfwidth_sec=.004, interpolation_guard_sec=_HOP,
               resampling_halfwidth_sec=resampling, native_rounding_guard_sec=rounding,
               reference_search_halfwidth_sec=_SEARCH,
               coordinates='seconds in the supplied PCM arrays; conservative full input-sample support')
    return out


def _mask(times, centers, half):
    return np.any(abs(times[:, None] - np.asarray(centers)[None, :]) <= half, axis=1)


def _features(pcm, sr, centers, half, layout, frozen_normalization=None):
    pcm = _normalized_samples(pcm)
    _, physical, _ = _view_definitions(pcm.shape[1], layout)
    if sr != _SAMPLE_RATE:
        divisor = math.gcd(sr, _SAMPLE_RATE)
        pcm = resample_poly(pcm, _SAMPLE_RATE // divisor, sr // divisor, axis=0)
    f, times, z = stft(pcm, fs=_SAMPLE_RATE, window='hann', nperseg=_FFT,
                       noverlap=_FFT - int(_SAMPLE_RATE * _HOP), boundary=None,
                       padded=False, axis=0)
    mag = abs(z).transpose(2, 1, 0).astype(np.float64)
    del z
    train = _mask(times, centers, half)
    trainmag = mag[train]
    if frozen_normalization is None:
        floor = np.maximum(np.quantile(trainmag, .50, axis=0), np.max(trainmag, axis=0) * .002)
        floor = np.maximum(floor, 1.e-8)
    else:
        frozen_normalization = _validate_normalization(frozen_normalization, physical, half, mag.shape[2])
        floor = np.asarray(frozen_normalization['spectral_floor'], dtype=np.float64)
    logmag = np.log1p(mag / floor[None, :, :])
    del mag
    flux = np.zeros_like(logmag)
    flux[_FLUX_LAG:] = np.maximum(logmag[_FLUX_LAG:] - logmag[:-_FLUX_LAG], 0)
    del logmag
    band = np.stack([np.mean(flux[:, :, (f >= lo) & (f < hi)], axis=2)
                     for lo, hi in _BANDS], axis=-1)
    del flux
    band = convolve1d(band, np.array([1, 2, 3, 4, 5, 4, 3, 2, 1]) / 25,
                      axis=0, mode='constant')
    scale = (np.maximum(np.sqrt(np.mean(band[train] ** 2, axis=0)), .01)
             if frozen_normalization is None else
             np.asarray(frozen_normalization['flux_rms_scale'], dtype=np.float64))
    band /= scale[None, :, :]
    if frozen_normalization is not None:
        return times, band, list(frozen_normalization['kept_channels']), physical, dict(frozen_normalization)
    raw_train = _mask(np.arange(len(pcm)) / _SAMPLE_RATE, centers, half)
    active = np.sqrt(np.mean(np.asarray(pcm, dtype=np.float64)[raw_train] ** 2, axis=0))
    kept, duplicates = [], {}
    for c in range(pcm.shape[1]):
        if active[c] < 1.e-6:
            continue
        v = trainmag[:, c].ravel()
        v = v / max(np.linalg.norm(v), 1.e-20)
        same = next((d for d in kept if np.linalg.norm(
            v - trainmag[:, d].ravel() / max(np.linalg.norm(trainmag[:, d]), 1.e-20)) < .005), None)
        if same is None:
            kept.append(c)
        else:
            duplicates[physical[c]] = physical[same]
    normalization = dict(spectral_floor=floor.tolist(), flux_rms_scale=scale.tolist(),
                         physical_channels=physical, kept_channels=kept,
                         duplicate_channels=duplicates, training_core_halfwidth_sec=half)
    return times, band, kept, physical, normalization


def _validate_normalization(value, physical, half, bins):
    """Refuse changed channel geometry and reuse only explicit BEFORE scales."""
    if not isinstance(value, Mapping):
        raise ValueError('Frozen onset normalization must be a mapping.')
    if list(value.get('physical_channels', ())) != list(physical):
        raise ValueError('Frozen onset normalization physical labels do not match PCM.')
    for name, shape in (('spectral_floor', (len(physical), bins)),
                        ('flux_rms_scale', (len(physical), len(_BANDS)))):
        try:
            array = np.asarray(value[name], dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            raise ValueError('Frozen onset normalization arrays are invalid.') from None
        if array.shape != shape or not np.isfinite(array).all() or np.any(array <= 0):
            raise ValueError('Frozen onset normalization arrays have invalid shape or scale.')
    kept = value.get('kept_channels')
    if (not isinstance(kept, (list, tuple))
            or any(type(c) is not int or not 0 <= c < len(physical) for c in kept)
            or len(set(kept)) != len(kept)):
        raise ValueError('Frozen onset active channels are invalid.')
    duplicates = value.get('duplicate_channels')
    if (not isinstance(duplicates, Mapping)
            or any(k not in physical or v not in [physical[c] for c in kept]
                   or k == v or physical.index(k) in kept for k, v in duplicates.items())):
        raise ValueError('Frozen onset duplicate-channel labels are invalid.')
    if value.get('training_core_halfwidth_sec') != half:
        raise ValueError('Frozen onset normalization training footprint does not match its role.')
    return _plain(value)


def _frozen_variant(selection, reference_views, target_views, ri, ti):
    if not isinstance(selection, Mapping) or set(selection) != {'reference', 'target', 'bands'}:
        raise ValueError('Frozen onset projection requires exact reference, target and bands fields.')
    try:
        r = reference_views.index(selection['reference'])
        t = target_views.index(selection['target'])
        bands = tuple(selection['bands'])
        if any(type(b) is not int for b in bands):
            raise ValueError
        m = _MASKS.index(bands)
    except (ValueError, TypeError):
        raise ValueError('Frozen onset projection labels or band mask do not match PCM.') from None
    if r not in ri or t not in ti:
        raise ValueError('Frozen onset projection must use BEFORE active physical channels.')
    return r, t, m


def _sample(times, values, query):
    position = (np.asarray(query) - times[0]) / _HOP
    lo = np.floor(position).astype(int)
    fraction = position - lo
    if lo.min() < 0 or lo.max() + 1 >= len(values):
        raise ValueError('Feature interpolation footprint outside bounded PCM context.')
    shape = (...,) + (None,) * (values.ndim - 1)
    return values[lo] * (1 - fraction)[shape] + values[lo + 1] * fraction[shape]


def _curves(rt, rf, tt, tf, variants, centers, reference_anchor, target_anchor, delays):
    n = int(round(_WIDTH / _HOP))
    u = (np.arange(n) - (n - 1) / 2) * _HOP
    ru = (np.arange(n + len(delays) - 1) - (n - 1) / 2) * _HOP - _SEARCH
    local = np.empty((len(centers), len(delays), len(variants)), np.float32)
    ones = np.ones(n)
    for k, q in enumerate(centers):
        yy = _sample(tt, tf, q + target_anchor + u)
        xx = _sample(rt, rf, q + reference_anchor + ru)
        for vi, (r, t, m) in enumerate(variants):
            bands = list(_MASKS[m])
            y, x = yy[:, t, bands], xx[:, r, bands]
            y = y - y.mean(axis=0)
            yp = np.sum(y * y)
            numerator = sum(correlate(x[:, j], y[:, j], mode='valid', method='fft')
                            for j in range(len(bands)))
            xp = sum(correlate(x[:, j] ** 2, ones, mode='valid', method='fft')
                     - correlate(x[:, j], ones, mode='valid', method='fft') ** 2 / n
                     for j in range(len(bands)))
            denominator = np.sqrt(np.maximum(xp * yp, 0))
            local[k, :, vi] = np.divide(numerator, denominator,
                                        out=np.full(len(delays), -1.), where=denominator > 1.e-9)
    return local


def _score_models(local, pred, valid, delays):
    scores = np.empty((len(local), *valid.shape, local.shape[-1]), np.float32)
    for k in range(len(local)):
        pp = np.clip((pred[:, :, k] - delays[0]) / _HOP, 0, len(delays) - 1.00001)
        lo = np.floor(pp).astype(int)
        fraction = pp - lo
        scores[k] = local[k, lo] * (1 - fraction[:, :, None]) + local[k, lo + 1] * fraction[:, :, None]
    scores[:, ~valid, :] = -np.inf
    return scores


def _window(rt, rf, tt, tf, variant, q, correction, rate,
            reference_anchor, target_anchor, source_center, reference_hint):
    r, t, m = variant
    bands = list(_MASKS[m])
    n = int(round(_WIDTH / _HOP))
    u = (np.arange(n) - (n - 1) / 2) * _HOP
    x = _sample(rt, rf[:, r, bands], q + reference_anchor + correction + rate * u)
    y = _sample(tt, tf[:, t, bands], q + target_anchor + u)
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    score = float(np.sum(xc * yc) / max(np.sqrt(np.sum(xc * xc) * np.sum(yc * yc)), 1.e-20))
    xe, ye = np.sqrt(np.mean(x * x, axis=1)), np.sqrt(np.mean(y * y, axis=1))
    px, _ = find_peaks(xe, distance=int(_PEAK_DISTANCE / _HOP),
                       prominence=max(.20, float(np.std(xe)) * .75))
    py, _ = find_peaks(ye, distance=int(_PEAK_DISTANCE / _HOP),
                       prominence=max(.20, float(np.std(ye)) * .75))
    pairs, used = [], set()
    for j in sorted(py, key=lambda j: ye[j], reverse=True):
        matches = [i for i in px if i not in used and abs(i - j) * _HOP <= _EVENT_TOLERANCE]
        if matches:
            i = min(matches, key=lambda i: abs(i - j))
            used.add(i)
            pairs.append(dict(source_time=float(source_center + q - _PIVOT + u[j]),
                              reference_time=float(reference_hint + q - _PIVOT + correction + rate * u[i]),
                              residual_sec=float((i - j) * _HOP),
                              reference_strength=float(xe[i]), target_strength=float(ye[j])))
    supported = score >= _MIN_WINDOW and len(pairs) >= _MIN_EVENTS
    return dict(center_local=float(q), source_time=float(source_center + q - _PIVOT),
                frozen_reference_time=float(reference_hint + q - _PIVOT + correction),
                frozen_delay=float(reference_hint - source_center + correction),
                frozen_score=score, support='SUPPORTED' if supported else 'UNKNOWN',
                distinct_matched_flux_peaks=len(pairs), reference_flux_peaks=len(px),
                target_flux_peaks=len(py), matches=pairs)


def measure_onset_clock(reference_pcm, target_pcm, sample_rate, source_center, reference_hint,
                        *, reference_layout=None, target_layout=None, retain_evidence=False,
                        frozen_projection=None, frozen_normalization=None):
    """Measure one local affine onset candidate with frozen disjoint HOLD.

    Integer/float PCM and mmap inputs are supported. Physical labels follow
    ``coarse_features``; omitted layouts remain c0,c1,... . Invalid arguments
    raise ValueError. Incomplete fixed measurement support returns UNKNOWN
    fields via INSUFFICIENT_CONTEXT. Complete curves/surfaces are available via
    ``report.evidence`` when requested. Support is a research screening result;
    ``raw_clock_proven`` and ``render_authorized`` are always False.

    Actual-output controls may supply BOTH ``frozen_projection`` (the BEFORE
    ``selected_views``) and ``frozen_normalization`` (the BEFORE normalization).
    Their physical labels, channel indices, mask and array shapes must match.
    No output channel/band choice, spectral floor, flux scale or active-channel
    estimation occurs; only the residual affine clock is fitted on TRAIN.
    """
    if (frozen_projection is None) != (frozen_normalization is None):
        raise ValueError('Frozen onset projection and normalization must be supplied together.')
    if frozen_normalization is not None and (not isinstance(frozen_normalization, Mapping)
                                            or set(frozen_normalization) != {'reference', 'target'}):
        raise ValueError('Frozen onset normalization requires both original signal roles.')
    refpcm, tgtpcm = _pcm(reference_pcm, 'Reference'), _pcm(target_pcm, 'Target')
    rate_value = _number(sample_rate, 'PCM sample rate')
    if int(rate_value) != rate_value or rate_value <= 0:
        raise ValueError('PCM sample rate must be a positive integer.')
    sr = int(rate_value)
    source_center = _number(source_center, 'SOURCE pivot')
    reference_hint = _number(reference_hint, 'REF hint')
    rates, corrections, delays, pred, valid = _grid()
    footprints = _footprints(source_center, reference_hint, sr)
    refclip, reforigin, refbounds = _crop(refpcm, sr, reference_hint - _PIVOT)
    tgtclip, tgtorigin, tgtbounds = _crop(tgtpcm, sr, source_center - _PIVOT)
    protocol = dict(version=1, context_limit_sec=_CONTEXT, pivot_local_sec=_PIVOT,
                    source_center_sec=source_center, reference_hint_sec=reference_hint,
                    train_centers_local_sec=_TRAIN, hold_centers_local_sec=_HOLD,
                    template_width_sec=_WIDTH, search_halfwidth_sec=_SEARCH,
                    fft_samples=_FFT, analysis_sample_rate=_SAMPLE_RATE, feature_hop_sec=_HOP,
                    flux_lag_sec=_FLUX_LAG * _HOP, bands_hz=_BANDS, band_masks=_MASKS,
                    rate_requested=_RATE_BOUNDS, rate_step=_RATE_STEP,
                    intercept_step_sec=_INTERCEPT_STEP, local_delay_step_sec=_HOP,
                    min_mean=_MIN_SCORE, min_window_score=_MIN_WINDOW,
                    minimum_supported_windows=_MIN_WINDOWS, total_windows_each_role=4,
                    minimum_distinct_flux_peaks=_MIN_EVENTS, event_tolerance_sec=_EVENT_TOLERANCE,
                    min_train_margin=_MIN_TRAIN_MARGIN, min_hold_margin=_MIN_HOLD_MARGIN,
                    rival_distance_sec=_RIVAL_DISTANCE, plausible_score_drop=_PLAUSIBLE_DROP,
                    maximum_train_mapping_span_sec=_MAX_TRAIN_SPAN,
                    reference_context_sec=refbounds, target_context_sec=tgtbounds,
                    learning='TRAIN only: spectral floor, flux scales, active/deduplicated physical channels, band mask, rate, offset',
                    hold_policy='All learned parameters locked before any HOLD correlation; unsupported windows stay UNKNOWN',
                    local_curve_rate=1., maximum_local_curve_timing_error_sec=.008,
                    exact_local_rate_scoring='Selected frozen clock only; rival margins use unit-local-rate curves',
                    evidence_scope='Distinct flux maxima, not independent annotated musical notes or duplicated channels')
    base = dict(method='constant multiband positive-spectral-flux affine clock',
                status='INSUFFICIENT_CONTEXT', supported=False, reason=None,
                raw_clock_proven=False, render_authorized=False, clock=None, selected_views=None,
                normalization=None, locked_parameters=None, train_mean=None, hold_frozen_mean=None,
                train_rival_best=None, hold_rival_best=None, train_rival_margin=None,
                hold_rival_margin=None, train_likelihood_mapping_span_sec=None,
                windows=(), gates=None, protocol=protocol, footprints=footprints,
                timing_uncertainty_sec=_TIMING_FLOOR,
                uncertainty='At least +/-12ms feature timing uncertainty, including the unit-local-rate candidate approximation; score neighborhoods are not confidence intervals or raw/sample-accurate clock proof.',
                conditional_search_limitation='Only .98..1.02 rates whose predicted centers remain inside every fixed +/-0.25s REF strip are evaluated. Search strips and rate bounds are priors.',
                clock_scope='One local bounded context; independently fitted local rates do not establish a full-track clock.')
    missing = []
    for role, bounds in (('reference', refbounds), ('target', tgtbounds)):
        for part in ('train', 'hold'):
            for index, (first, last) in enumerate(footprints[role + '_' + part]):
                if first < bounds[0] or last > bounds[1]:
                    missing.append(dict(role=role, part=part, index=index,
                                        required_sec=[first, last], available_sec=bounds))
    if missing:
        base.update(reason='INCOMPLETE_FIXED_WINDOW_FOOTPRINTS', missing_support=missing)
        return OnsetClockReport(base)
    if not footprints['reference_roles_disjoint'] or not footprints['target_roles_disjoint']:
        base['reason'] = 'TRAIN_HOLD_FOOTPRINTS_OVERLAP'
        return OnsetClockReport(base)
    _validate_bounded_pcm(refclip)
    _validate_bounded_pcm(tgtclip)
    reference_anchor, target_anchor = reference_hint - _PIVOT - reforigin, source_center - _PIVOT - tgtorigin
    rt, rf, ri, refviews, rnorm = _features(refclip, sr, np.asarray(_TRAIN) + reference_anchor,
                                         _WIDTH / 2 * _RATE_BOUNDS[1] + _SEARCH, reference_layout,
                                         None if frozen_normalization is None else frozen_normalization['reference'])
    tt, tf, ti, tgtviews, tnorm = _features(tgtclip, sr, np.asarray(_TRAIN) + target_anchor,
                                         _WIDTH / 2, target_layout,
                                         None if frozen_normalization is None else frozen_normalization['target'])
    base['normalization'] = dict(reference=rnorm, target=tnorm)
    base['protocol']['projection_and_normalization_frozen_from_before'] = frozen_projection is not None
    if frozen_projection is not None:
        base['protocol']['learning'] = ('TRAIN only: residual rate and offset; physical channels, '
                                        'band mask, spectral floor and flux scales frozen from BEFORE')
    if not ri or not ti:
        base.update(status='NO_ACTIVE_TRAIN_SIGNAL', reason='NO_ACTIVE_TRAIN_SIGNAL')
        return OnsetClockReport(base)
    variants = ([(r, t, m) for r in ri for t in ti for m in range(len(_MASKS))]
                if frozen_projection is None else
                [_frozen_variant(frozen_projection, refviews, tgtviews, ri, ti)])
    train_local = _curves(rt, rf, tt, tf, variants, _TRAIN, reference_anchor, target_anchor, delays)
    train_windows = _score_models(train_local, pred[:, :, :4], valid, delays)
    train = train_windows.mean(axis=0)
    ai, bi, vi = (int(x) for x in np.unravel_index(np.argmax(train), train.shape))
    rate, correction, variant = float(rates[ai]), float(corrections[bi]), variants[vi]
    offset = reference_hint - source_center + correction
    frozen_pred = pred[ai, bi].copy()
    distance = np.max(abs(pred - frozen_pred), axis=2)
    rival = valid & (distance >= _RIVAL_DISTANCE)
    train_score, train_rival = float(train[ai, bi, vi]), float(train[rival, :].max())
    plausible = valid & np.any(train >= train_score - _PLAUSIBLE_DROP, axis=2)
    span = np.ptp(pred[plausible], axis=0)
    locked = _freeze(dict(rate=rate, pivot=source_center, pivot_correction_sec=correction,
                          offset_at_pivot=offset, reference_at_pivot=source_center + offset,
                          absolute_intercept=source_center + offset - rate * source_center,
                          grid_index=[ai, bi, vi], reference_view=refviews[variant[0]],
                          target_view=tgtviews[variant[1]], bands=_MASKS[variant[2]],
                          normalization=base['normalization']))
    windows = []
    for k, q in enumerate(_TRAIN):
        row = _window(rt, rf, tt, tf, variant, q, float(frozen_pred[k]), rate,
                      reference_anchor, target_anchor, source_center, reference_hint)
        row['role'] = 'TRAIN'
        windows.append(row)
    # HOLD starts only after the entire model/projection/normalization snapshot.
    hold_local = _curves(rt, rf, tt, tf, variants, _HOLD, reference_anchor, target_anchor, delays)
    hold_windows = _score_models(hold_local, pred[:, :, 4:], valid, delays)
    hold = hold_windows.mean(axis=0)
    hold_score, hold_rival = float(hold[ai, bi, vi]), float(hold[rival, :].max())
    for k, q in enumerate(_HOLD):
        row = _window(rt, rf, tt, tf, variant, q, float(frozen_pred[k + 4]), rate,
                      reference_anchor, target_anchor, source_center, reference_hint)
        row['role'] = 'HOLD'
        windows.append(row)
    exact_train = float(np.mean([w['frozen_score'] for w in windows[:4]]))
    exact_hold = float(np.mean([w['frozen_score'] for w in windows[4:]]))
    train_supported = sum(w['support'] == 'SUPPORTED' for w in windows[:4])
    hold_supported = sum(w['support'] == 'SUPPORTED' for w in windows[4:])
    gates = dict(train_mean=exact_train >= _MIN_SCORE, hold_mean=exact_hold >= _MIN_SCORE,
                 train_windows=train_supported >= _MIN_WINDOWS, hold_windows=hold_supported >= _MIN_WINDOWS,
                 train_margin=train_score - train_rival >= _MIN_TRAIN_MARGIN,
                 hold_margin=hold_score - hold_rival >= _MIN_HOLD_MARGIN,
                 train_span=float(span.max()) <= _MAX_TRAIN_SPAN)
    supported = all(gates.values())
    base.update(status='FROZEN_ONSET_CLOCK_SUPPORTED' if supported else 'UNRESOLVED_OR_REJECTED',
                supported=bool(supported), reason='ONSET_SCREENING_GATES_PASSED' if supported else 'ONSET_SCREENING_GATES_FAILED',
                clock=dict(rate=rate, pivot=source_center, offset_at_pivot=offset,
                           reference_at_pivot=source_center + offset,
                           absolute_intercept=locked['absolute_intercept'],
                           mapping='reference = source + offset_at_pivot + (rate-1)*(source-pivot)'),
                locked_parameters=locked, selected_views=dict(reference=locked['reference_view'],
                                                              target=locked['target_view'], bands=locked['bands']),
                train_mean=exact_train, hold_frozen_mean=exact_hold,
                train_curve_mean=train_score, hold_curve_mean=hold_score,
                train_rival_best=train_rival, hold_rival_best=hold_rival,
                train_rival_margin=train_score - train_rival, hold_rival_margin=hold_score - hold_rival,
                train_likelihood_mapping_span_sec=span.tolist(), windows=windows, gates=gates,
                supported_train_windows=train_supported, supported_hold_windows=hold_supported)
    evidence = None
    if retain_evidence:
        evidence = OnsetEvidence(*(_readonly(value) for value in
                                   (rates, corrections, delays, valid, train_local, hold_local, train, hold,
                                    np.asarray(variants, dtype=np.int64))), tuple(refviews), tuple(tgtviews))
    return OnsetClockReport(base, evidence)
