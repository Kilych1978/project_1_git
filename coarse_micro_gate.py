"""Avoid a full micro search after a separately proved macro-alignment failure.

This gate never alters the established PCM estimator, its thresholds, or a
rendered result. Unknown spectral measurements are not treated as zero delay.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

from pcm_core.config import Settings


_MIN_KNOWN = 5
_MIN_GROSS_FRACTION = .70
_MIN_GROSS_SPAN_SEC = 20.0
_QUERY_INTERVAL_SEC = 60.0


def _finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _macro_skip_evidence(rows, radius):
    threshold = max(.25, radius * 4.)
    spectral = [row for row in rows if row.get('feature_backend')]
    known = {}
    valid_rows = 0
    for row in spectral:
        if row.get('feature_status') != 'CONFIRMED' or row.get('source_event_known') is not True:
            continue
        position = _finite(row.get('source_event_time'))
        offset = _finite(row.get('before_selected_offset'))
        uncertainty = _finite(row.get('uncertainty_sec'))
        if position is None or position < 0 or offset is None or uncertainty is None or uncertainty < 0:
            continue
        valid_rows += 1
        # Multiple diagnostics for the same event are not independent votes.
        known.setdefault(round(position, 6), dict(
            time=position, offset=offset, uncertainty=uncertainty,
            lower_bound=max(0., abs(offset) - uncertainty)))
    if len(known) < _MIN_KNOWN:
        return None, []
    points = list(known.values())
    gross = [point for point in points if point['lower_bound'] > threshold]
    fraction = len(gross) / len(points)
    if len(gross) < _MIN_KNOWN or fraction < _MIN_GROSS_FRACTION:
        return None, []
    begin = min(point['time'] for point in gross)
    end = max(point['time'] for point in gross)
    if end - begin < _MIN_GROSS_SPAN_SEC:
        return None, []
    return {
        'scope': 'confirmed original spectral source events; UNKNOWN offsets are not estimated',
        'query_interval_sec': _QUERY_INTERVAL_SEC,
        'scheduled_spectral_windows': len(spectral),
        'confirmed_distinct_source_events': len(points),
        'unknown_or_invalid_spectral_windows': len(spectral) - valid_rows,
        'gross_offset_events': len(gross), 'gross_fraction_of_confirmed': fraction,
        'gross_source_begin_sec': begin, 'gross_source_end_sec': end,
        'gross_source_span_sec': end - begin,
        'gross_offset_lower_bound_min_sec': min(point['lower_bound'] for point in gross),
        'gross_offset_lower_bound_max_sec': max(point['lower_bound'] for point in gross),
        'micro_search_radius_sec': radius, 'gross_offset_threshold_sec': threshold,
        'minimum_confirmed_events': _MIN_KNOWN,
        'minimum_gross_fraction_of_confirmed': _MIN_GROSS_FRACTION,
        'minimum_gross_source_span_sec': _MIN_GROSS_SPAN_SEC,
        'unknown_offsets_filled_with_zero': False,
    }, points


def _write_skip_plot(directory, points, radius):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    figure, axis = plt.subplots(figsize=(12, 4.5))
    try:
        axis.axhspan(-radius * 1000, radius * 1000, color='tab:green', alpha=.2,
                     label=f'Диапазон PCM-микропоиска: ±{radius * 1000:g} мс')
        axis.scatter([point['time'] for point in points], [point['offset'] * 1000 for point in points],
                     s=18, color='tab:orange', label='Измеренные исходные смещения')

        def timestamp(value, _position):
            seconds = max(0, int(round(value)))
            return f'{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}'

        axis.xaxis.set_major_formatter(FuncFormatter(timestamp))
        axis.set(xlabel='Время исходной дорожки, HH:MM:SS', ylabel='Смещение, мс',
                 title='PCM-уточнение пропущено: сначала требуется крупная синхронизация')
        axis.text(.01, .02, 'Микроизмерения не выполнялись. UNKNOWN не означает нулевой сдвиг.',
                  transform=axis.transAxes, fontsize=9)
        axis.grid(True, alpha=.25)
        axis.legend(loc='best', fontsize=9)
        figure.tight_layout()
        figure.savefig(directory / '14_pcm_micro_validation.jpg', dpi=130)
    finally:
        plt.close(figure)


def maybe_refine_rendered_audio(selected, analysis, mapping, render_result, out, refine_callback):
    """Return the unchanged PCM callback result, or an explicit no-audio skip.

    The skip applies only to a retained original after coarse processing has
    failed. A newly rendered coarse file always receives the normal PCM path.
    The feature provider is already available in the current analysis session;
    this function never decodes audio or reads a previous run's folders.
    """
    evidence = analysis.get('coarse_evidence')
    if evidence is None or not render_result.get('copied_without_reencode'):
        return refine_callback(selected, analysis, mapping, render_result, out)
    radius = Settings().micro_radius
    started = time.monotonic()
    try:
        rows = evidence.validate(mapping, selected.target.duration, interval_sec=_QUERY_INTERVAL_SEC)
        skip_evidence, points = _macro_skip_evidence(rows, radius)
    except Exception:
        # Failure to obtain evidence is never evidence of a large offset.
        return refine_callback(selected, analysis, mapping, render_result, out)
    if skip_evidence is None:
        return refine_callback(selected, analysis, mapping, render_result, out)

    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    reason = ('Крупная синхронизация не подтверждена; исходная дорожка сохранена. '
              'Надёжно измеренные смещения значительно превышают диапазон PCM-микропоиска '
              f'±{radius * 1000:g} мс. Сначала требуется исправить крупный рассинхрон; '
              'полный PCM-микропоиск не запускался.')
    retained = str(render_result.get('output_path') or selected.target.path)
    report = {
        'status': 'SKIPPED_MACRO_UNALIGNED', 'reason': reason,
        'baseline_file': retained, 'retained_file': retained,
        'output_file': None, 'output_created': False,
        'coarse_algorithm': 'spectral_common_audio', 'sample_rate': Settings().analysis_rate,
        'measurements': [], 'actual_output_windows': [], 'independent_windows': [],
        'stage_timings_sec': [], 'additional_improvement_confirmed': False,
        'skip_evidence': skip_evidence,
    }
    try:
        _write_skip_plot(directory, points, radius)
    except Exception as error:
        report['plot_error'] = str(error)
    report['elapsed_sec'] = time.monotonic() - started
    (directory / 'PCM_MICRO_REPORT.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = ['PCM-УТОЧНЕНИЕ НЕ ЗАПУСКАЛОСЬ', '=' * 78, reason, '',
             f"Подтверждённых исходных событий: {skip_evidence['confirmed_distinct_source_events']}",
             f"Событий с крупным сдвигом: {skip_evidence['gross_offset_events']} "
             f"({skip_evidence['gross_fraction_of_confirmed'] * 100:.1f}% измеримых)",
             f"Минимальная нижняя граница крупного сдвига: {skip_evidence['gross_offset_lower_bound_min_sec']:.6f} с",
             f"Размах исходных времён этих событий: {skip_evidence['gross_source_span_sec']:.3f} с",
             'Неизвестные окна не получили выдуманных измерений. Новый аудиофайл не создан.']
    if 'plot_error' in report:
        lines.append('График недоступен: ' + report['plot_error'])
    (directory / 'PCM_MICRO_REPORT_RU.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n' + reason, flush=True)
    return mapping, render_result, report
