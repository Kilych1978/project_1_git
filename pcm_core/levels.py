"""Dry pre-encoding level checks on normalized PCM blocks.

No gain, limiting, clipping, codec promotion or audio mutation is performed.
A stable time-map certificate and representable PCM headroom are independent.
"""
from __future__ import annotations

import math
import numpy as np


_INTEGER_BITS = {
    'pcm_s8': 8, 'pcm_u8': 8,
    'pcm_s16le': 16, 'pcm_s16be': 16,
    'pcm_s24le': 24, 'pcm_s24be': 24,
    'pcm_s32le': 32, 'pcm_s32be': 32,
}
_FLOAT_BITS = {'pcm_f32le': 32, 'pcm_f32be': 32, 'pcm_f64le': 64, 'pcm_f64be': 64}


class PCMHeadroomError(RuntimeError):
    """A PCM block cannot safely be passed to the selected encoder unchanged."""

    def __init__(self, report):
        self.report = dict(report)
        self.codec = report['codec']
        self.start_frame = report['start_frame']
        self.out_of_range_values = report['out_of_range_values']
        self.nonfinite_values = report['nonfinite_values']
        if self.nonfinite_values:
            message = (f"PCM содержит {self.nonfinite_values} нечисловых или бесконечных значений "
                       f"в блоке с отсчёта {self.start_frame}; запись кандидата отменена.")
        elif report.get('float_encoding_overflow_values', 0):
            message = (f"Значения PCM не помещаются в конечный формат {self.codec}; "
                       "запись кандидата отменена.")
        else:
            message = (f"PCM содержит {self.out_of_range_values} значений вне диапазона {self.codec} "
                       f"в блоке с отсчёта {self.start_frame}; запись кандидата отменена.")
        super().__init__(message)


def validate_pcm_block(values, codec, *, start_frame=0):
    """Check one normalized real PCM block before its encoder write.

    Integer PCM uses [-1, 1 - 2**(1-bits)], with half one integer LSB allowed
    for rounding. Counts distinguish values outside the exact interval from
    true excess beyond that tolerance. Float PCM permits finite values above
    unity; only nonfinite values or overflow of its float representation fail.
    The returned report concerns this block, not an unscanned whole recording.
    """
    codec = str(codec).lower()
    if codec not in _INTEGER_BITS and codec not in _FLOAT_BITS:
        raise ValueError('Неподдерживаемый формат проверки уровня PCM: ' + codec)
    if type(start_frame) is not int or start_frame < 0:
        raise ValueError('start_frame должен быть неотрицательным целым числом.')
    raw = np.asarray(values)
    if raw.ndim not in (1, 2) or raw.dtype.kind not in 'fiu' or (raw.ndim == 2 and raw.shape[1] < 1):
        raise ValueError('Ожидается вещественный нормализованный PCM: [frames] или [frames, channels].')
    # Comparing an f32 array to a weak f64 scalar may round the S32 threshold
    # back to 1.0 in NumPy. Do level comparisons in f64, including the f64 path.
    block = np.asarray(raw, dtype=np.float64)
    finite = np.isfinite(block)
    good_values = block[finite]
    minimum = float(np.min(good_values)) if len(good_values) else None
    maximum = float(np.max(good_values)) if len(good_values) else None
    report = {'passed': True, 'status': 'PCM_LEVELS_VALID', 'codec': codec,
              'start_frame': start_frame, 'frames': int(raw.shape[0]),
              'channels': int(raw.shape[1]) if raw.ndim == 2 else 1,
              'sample_values': int(raw.size), 'nonfinite_values': int(raw.size - np.count_nonzero(finite)),
              'min_finite': minimum, 'max_finite': maximum,
              'finite_peak_abs': max(abs(minimum or 0.), abs(maximum or 0.)),
              'below_range_values': 0, 'above_range_values': 0,
              'out_of_range_values': 0, 'outside_exact_range_values': 0,
              'rounding_tolerance_values': 0, 'float_encoding_overflow_values': 0,
              'scope': 'This pre-encoding block only; samples are unchanged.'}
    if codec in _INTEGER_BITS:
        bits = _INTEGER_BITS[codec]
        lsb = math.ldexp(1.0, 1 - bits)
        lower, upper, tolerance = -1.0, 1.0 - lsb, lsb / 2.
        below = finite & (block < lower - tolerance)
        above = finite & (block > upper + tolerance)
        exact = finite & ((block < lower) | (block > upper))
        excess = int(np.count_nonzero(below) + np.count_nonzero(above))
        outside = int(np.count_nonzero(exact))
        report.update(integer_bits=bits, representable_min=lower, representable_max=upper,
                      half_lsb_tolerance=tolerance,
                      below_range_values=int(np.count_nonzero(below)),
                      above_range_values=int(np.count_nonzero(above)),
                      out_of_range_values=excess, outside_exact_range_values=outside,
                      rounding_tolerance_values=outside-excess)
    else:
        bits = _FLOAT_BITS[codec]
        maximum_float = np.finfo(np.float32 if bits == 32 else np.float64).max
        report.update(float_bits=bits, amplitude_limit_applied=False,
                      float_encoding_overflow_values=int(np.count_nonzero(finite & (np.abs(block) > maximum_float))))
    if report['nonfinite_values']:
        report.update(passed=False, status='NONFINITE_PCM')
    elif report['out_of_range_values']:
        report.update(passed=False, status='PCM_HEADROOM_EXCEEDED')
    elif report['float_encoding_overflow_values']:
        report.update(passed=False, status='NONFINITE_PCM_ENCODING')
    if not report['passed']:
        raise PCMHeadroomError(report)
    return report
