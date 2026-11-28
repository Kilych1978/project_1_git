"""A limited structural certificate for stable, single-position audio clocks.

Passing means that each source piece has constant affine time, with no
unverified mixture of different source positions. It does NOT prove alignment,
edit boundaries, absence of source distortion, or ideal audio quality. No
waveform is sampled and no encoding, gain or EQ is changed here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from pcm_core.model import Piece, TimeMap
from pcm_core.blend import BlendMap
from pcm_core.recovery import RestoredMap


class _AuditFailure(ValueError):
    def __init__(self, status: str, reason: str, *, unsupported=False, branching=False):
        self.status, self.reason = status, reason
        self.unsupported, self.branching = unsupported, branching
        super().__init__(reason)


@dataclass
class _Budget:
    maximum: int
    used: int = 0

    def charge(self, count: int):
        self.used += count
        if self.used > self.maximum:
            raise _AuditFailure('UNVERIFIED_LIMIT',
                'План превышает предел структурной проверки; сертификат не выдан.', unsupported=True)


def _vector(value: Any, budget: _Budget, name: str, minimum=2) -> np.ndarray:
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError(f'{name}: требуется числовой массив.')
    budget.charge(len(value))
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or len(array) < minimum or not np.isfinite(array).all():
        raise ValueError(f'{name}: некорректные или нечисловые координаты.')
    return array


def _piece(value: Any, budget: _Budget) -> Piece:
    if type(value) is Piece:
        target, reference, curves = value.target, value.reference, value.corrections
    elif isinstance(value, dict):
        target, reference, curves = value['target'], value['reference'], value.get('corrections', [])
    else:
        raise _AuditFailure('UNVERIFIED_UNSUPPORTED', 'Неизвестный тип участка карты.', unsupported=True)
    target = _vector(target, budget, 'target')
    reference = _vector(reference, budget, 'reference')
    if target.shape != reference.shape:
        raise ValueError('Размеры исходной и эталонной шкал различаются.')
    if not (np.diff(target) > 0).all() or not (np.diff(reference) > 0).all():
        raise ValueError('Координаты карты должны строго возрастать.')
    if not isinstance(curves, (list, tuple)):
        raise ValueError('Некорректный список поправок.')
    checked = []
    for curve in curves:
        x = _vector(curve['target'], budget, 'correction.target')
        y = _vector(curve['delta'], budget, 'correction.delta')
        if x.shape != y.shape:
            raise ValueError('Размеры координат поправки различаются.')
        item = {'target': x, 'delta': y}
        if 'derivative' in curve:
            derivative = _vector(curve['derivative'], budget, 'correction.derivative')
            if derivative.shape != x.shape:
                raise ValueError('Размеры производных поправки различаются.')
            item['derivative'] = derivative
        checked.append(item)
    # Known Piece objects already implement exactly this numerical definition;
    # no to_dict/full-file copying or resampling is necessary for them.
    return value if type(value) is Piece else Piece(target, reference, checked)


def _equal_bounded(left: Any, right: Any, limit: int, depth=0, _count=None) -> bool:
    """Exact structural equality, used only to prove an inert restore wrapper."""
    if left is right:
        return True
    if _count is None:
        _count = [0]
    _count[0] += 1
    if depth > 32 or _count[0] > limit:
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _equal_bounded(left[k], right[k], limit, depth + 1, _count) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right) or len(left) + _count[0] > limit:
            return False
        return all(_equal_bounded(a, b, limit, depth + 1, _count) for a, b in zip(left, right))
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        _count[0] += left.size
        return _count[0] <= limit and np.array_equal(left, right)
    if isinstance(left, (str, int, float, bool, type(None))) and isinstance(right, (str, int, float, bool, type(None))):
        return type(left) is type(right) and left == right
    return False


def _layer(value: dict, budget: _Budget):
    x = _vector(value['reference'], budget, 'layer.reference')
    w = _vector(value['weight'], budget, 'layer.weight')
    rate, offset = float(value['rate']), float(value['offset'])
    if (x.shape != w.shape or not (np.diff(x) > 0).all() or
            np.min(w) < 0 or np.max(w) > 1 or w[0] != 0 or w[-1] != 0 or
            not math.isfinite(rate) or rate <= 0 or not math.isfinite(offset)):
        raise ValueError('Некорректный слой соединения PCM.')
    return x, w, rate, offset


def _same_affine_position(clock: dict, support: np.ndarray, rate: float, offset: float) -> bool:
    # Much tighter than the permitted *quality* tolerance: equivalence needs
    # algebraic identity up to IEEE roundoff, not a guessed waveform sample.
    eps = 64 * np.finfo(float).eps
    rscale = max(1., abs(rate), abs(clock['rate']))
    tscale = max(1., abs(offset), abs(clock['intercept_sec']), *abs(support[[0, -1]]))
    return (clock['reference_range'][0] <= support[0] and
            clock['reference_range'][1] >= support[-1] and
            clock['rate_variation'] <= eps * rscale and
            abs(clock['rate'] - rate) <= eps * rscale and
            abs(clock['intercept_sec'] - offset) <= eps * tscale)


def audit_sampling_plan(plan_or_dict: Any, *, affine_tolerance: float = 1e-8,
                        max_nodes: int = 500_000) -> dict:
    """Conservatively certify affine clocks without looking at audio samples.

    TimeMap/serialized pieces are accepted only if analytic rate extrema are
    constant within ``affine_tolerance`` (relative to max(1, rate)). Positive
    constant PAL rates are supported; alignment/rate plausibility remains a
    separate check. ``max_nodes`` bounds all inspected numeric coordinates,
    not recording duration. A nontrivial BlendMap/RestoredMap is unverified.
    """
    if not math.isfinite(float(affine_tolerance)) or affine_tolerance < 0:
        raise ValueError('affine_tolerance must be finite and nonnegative.')
    if type(max_nodes) is not int or max_nodes < 4:
        raise ValueError('max_nodes must be an integer of at least four.')
    report = {'passed': False, 'status': 'UNVERIFIED', 'reason': '',
              'policy': 'STABLE_AFFINE_CLOCKS_ONLY', 'affine_tolerance': float(affine_tolerance),
              'per_piece_clock': [], 'branching': False, 'unsupported': False,
              'gaps': [], 'trivial_wrappers': [], 'numeric_coordinates_checked': 0,
              'certificate_scope': 'Стабильные аффинные часы; нет неподтверждённого смешивания разных позиций исходника.',
              'alignment_verified': False, 'edit_boundaries_verified': False,
              'source_audio_quality_verified': False, 'ideal_audio_quality_guaranteed': False}
    budget = _Budget(max_nodes)

    def inspect(node: Any, path='plan', depth=0) -> list[dict]:
        if depth > 32:
            raise _AuditFailure('UNVERIFIED_LIMIT', 'Слишком много вложенных слоёв карты.', unsupported=True)
        if type(node) is BlendMap:
            kind, base, layers = 'pcm_overlap_add', node.base, node.layers
        elif type(node) is RestoredMap:
            kind = 'pcm_window_restore'
        elif type(node) is TimeMap:
            kind = 'TimeMap'
        elif isinstance(node, dict):
            kind = node.get('representation', 'TimeMap' if 'pieces' in node else None)
            if kind == 'pcm_overlap_add':
                base, layers = node['base'], node['sampling_layers']
        else:
            kind = None
        if kind == 'pcm_overlap_add':
            if not isinstance(layers, (list, tuple)):
                raise ValueError('Некорректный список слоёв PCM.')
            checked = [_layer(layer, budget) for layer in layers]
            nonzero = [layer for layer in checked if np.any(layer[1] != 0)]
            if not nonzero:
                clocks = inspect(base, path + '.base', depth + 1)
                report['trivial_wrappers'].append({'path': path, 'proof': 'EMPTY_OR_EXACT_ZERO_WEIGHTS'})
                return clocks
            # Identical affine positions are an analytic inert wrapper. If the
            # underlying clock itself cannot be certified, this exception fails.
            try:
                clocks = inspect(base, path + '.base', depth + 1)
            except _AuditFailure as error:
                report['underlying_status'] = error.status
                raise _AuditFailure('UNVERIFIED_MULTI_POSITION',
                    'Неподтверждённое многопозиционное соединение PCM; базовые часы также не сертифицированы.',
                    branching=True, unsupported=error.unsupported) from error
            if all(any(_same_affine_position(c, x, rate, offset) for c in clocks)
                   for x, _, rate, offset in nonzero):
                report['trivial_wrappers'].append({'path': path, 'proof': 'SAME_AFFINE_SOURCE_POSITION'})
                return clocks
            raise _AuditFailure('UNVERIFIED_MULTI_POSITION',
                'План смешивает разные позиции исходника. Улучшение NCC не подтверждает сохранность тембра.', branching=True)
        if kind == 'pcm_window_restore':
            if isinstance(node, dict):
                candidate, fallback = node['candidate'], node['fallback']
                intervals, fade = node['intervals'], float(node.get('fade_sec', .012))
            else:
                candidate, fallback = node.candidate, node.fallback
                intervals, fade = node.intervals, float(node.fade)
            if not math.isfinite(fade) or fade <= 0 or not isinstance(intervals, (list, tuple)):
                raise ValueError('Некорректный план восстановления PCM.')
            for interval in intervals:
                pair = _vector(interval, budget, 'restore.interval')
                if len(pair) != 2 or pair[1] <= pair[0]:
                    raise ValueError('Некорректная область восстановления PCM.')
            if not intervals or _equal_bounded(candidate, fallback, max_nodes):
                clocks = inspect(candidate, path + '.candidate', depth + 1)
                report['trivial_wrappers'].append({'path': path, 'proof':
                    'EMPTY_RESTORE_INTERVALS' if not intervals else 'IDENTICAL_CANDIDATE_AND_FALLBACK'})
                return clocks
            raise _AuditFailure('UNVERIFIED_MULTI_POSITION',
                'Оконное восстановление смешивает разные планы исходника; отдельного доказательства эквивалентности нет.', branching=True)
        if kind != 'TimeMap':
            raise _AuditFailure('UNVERIFIED_UNSUPPORTED',
                'Неизвестное представление плана считывания PCM; сертификат не выдан.', unsupported=True)
        pieces = node['pieces'] if isinstance(node, dict) else node.pieces
        if not isinstance(pieces, (list, tuple)) or not pieces or len(pieces) > 1024:
            raise ValueError('Некорректное или слишком большое число участков карты.')
        clocks = []
        previous = None
        for index, value in enumerate(pieces):
            piece = _piece(value, budget)
            # The rate-extrema calculation is analytic on cubic intervals; no
            # sparse probe grid can miss a brief ramp or nonlinear correction.
            extrema = np.asarray(piece.rate_extrema(), dtype=float)
            if not len(extrema) or not np.isfinite(extrema).all() or np.min(extrema) <= 0:
                raise ValueError('Карта имеет некорректную скорость чтения исходника.')
            rate = float((piece.reference[-1] - piece.reference[0]) /
                         (piece.target[-1] - piece.target[0]))
            minimum, maximum = float(np.min(extrema)), float(np.max(extrema))
            variation = maximum - minimum
            stable = variation <= affine_tolerance * max(1., abs(minimum), abs(maximum))
            clock = {'path': f'{path}.pieces[{index}]', 'piece_index': index,
                     'target_range': [float(piece.target[0]), float(piece.target[-1])],
                     'reference_range': [float(piece.reference[0]), float(piece.reference[-1])],
                     'rate': rate, 'rate_min': minimum, 'rate_max': maximum,
                     'rate_variation': variation, 'affine': bool(stable),
                     'intercept_sec': float(piece.reference[0] - rate * piece.target[0]),
                     'serialized_corrections': len(piece.corrections)}
            report['per_piece_clock'].append(clock)
            clocks.append(clock)
            if previous is not None:
                target_gap = clock['target_range'][0] - previous['target_range'][1]
                reference_gap = clock['reference_range'][0] - previous['reference_range'][1]
                if target_gap < -1e-9 or reference_gap < -1e-9:
                    raise ValueError('Участки карты перекрываются или меняют порядок звука.')
                if target_gap > 1e-9 or reference_gap > 1e-9:
                    report['gaps'].append({'left_piece': index - 1, 'right_piece': index,
                        'target_gap_sec': max(0., target_gap), 'reference_gap_sec': max(0., reference_gap),
                        'edit_boundary_verified': False})
            previous = clock
        if any(not clock['affine'] for clock in clocks):
            raise _AuditFailure('UNVERIFIED_VARIABLE_CLOCK',
                'Карта содержит переменную локальную скорость или кривизну времени. Сохранность музыки этим планом не подтверждена.')
        return clocks

    try:
        inspect(plan_or_dict)
        report.update(passed=True, status='STABLE_AFFINE_CLOCKS',
            reason='На каждом участке часы аффинны; неподтверждённого смешивания разных позиций исходника нет. Это не доказательство синхронизации или правильности монтажа.')
    except _AuditFailure as error:
        report.update(status=error.status, reason=error.reason,
                      branching=error.branching, unsupported=error.unsupported)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        report.update(status='UNVERIFIED_INVALID_PLAN', reason='Некорректный план: ' + str(error))
    finally:
        report['numeric_coordinates_checked'] = budget.used
    return report
