"""Bounded PCM refinement using one frozen affine residual clock only.

The established PCM estimator supplies observations without relaxed gates.
Training proposes a single clock; disjoint holdouts and the decoded written
file must preserve every previously measured event. No adaptive curves,
overlap-add, per-note clocks, or fallback to the old adaptive refiner occur.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from coarse_native_render import render_native_coarse
from common import Progress
from musical_integrity import audit_sampling_plan
from pcm_core import micro
from pcm_core.config import Settings
from pcm_core.levels import PCMHeadroomError
from pcm_core.model import Piece, TimeMap
from scanner import probe_audio_file
from progress_display import scope_lines, words
from stable_clock import fit_stable_clocks


_MAX_POINTS_PER_SPLIT = 200
_MIN_CONFIRMED = 3
_MIN_COVERAGE = .70
_MAX_CORRELATION_LOSS = .05


class _KeepBaseline(Exception):
    pass


class _PointPhase:
    """Presentation only: one throttled line and a duration for each phase."""
    def __init__(self, title, report, times, duration, reference_times=None):
        self.title, self.report, self.times = title, report, times
        self.reference_times = reference_times if reference_times is not None else times
        self.duration = duration
        self.progress = Progress(context='PCM')
        self.started = None
        self.last_update = -math.inf
        self.completed = 0
        self.message = ''

    def __enter__(self):
        self.started = time.monotonic()
        self.progress.stage(self.title + '\n' + '\n'.join(scope_lines(self.duration, self.times)))
        if self.times:
            self.advance(0, self.times[0], self.reference_times[0])
        return self

    def advance(self, done, source_time, reference_time):
        self.completed = done
        self.message = (f'{done}/{len(self.times)} | База {words(source_time)}'
                        f' | Эталон {words(reference_time)}')
        now = time.monotonic()
        if now - self.last_update >= .5 or done >= len(self.times):
            self.progress.update(100. * done / max(1, len(self.times)), self.message)
            self.last_update = now

    def __exit__(self, kind, _value, _traceback):
        self.report['stage_timings_sec'].append(dict(
            stage=self.title, elapsed_sec=time.monotonic()-self.started,
            completed_points=self.completed, total_points=len(self.times),
            status='COMPLETED' if kind is None else 'INTERRUPTED'))
        if kind is None:
            self.progress.done(100., self.message)


def _open_s16(path):
    path = Path(path)
    size = path.stat().st_size
    if size <= 0 or size % 2:
        raise ValueError('Первый канал PCM пуст или содержит неполный отсчёт S16.')
    return np.memmap(path, mode='r', dtype='<i2', shape=(size // 2,))


def _close(array):
    if array is not None:
        owner = getattr(array, '_mmap', None)
        if owner is not None:
            owner.close()


def _schedule(duration, settings):
    # Short diagnostics still need independent physical windows. Only the
    # estimator's support/spacing changes; score/ambiguity/consensus gates do not.
    settings = replace(settings, anchor_step=min(settings.anchor_step, max(.125, duration / 12.)))
    half_support = (min(.45, settings.anchor_step / 6.)
                    + min(settings.micro_window, settings.anchor_step / 8.) / 2.
                    + 2. * settings.micro_radius + settings.sinc_radius / settings.analysis_rate)
    usable = duration - 2. * half_support
    if usable <= 0:
        return settings, [], [], half_support
    minimum_spacing = max(2. * half_support + 2. / settings.analysis_rate,
                          settings.anchor_step / 2.)
    count = min(2 * _MAX_POINTS_PER_SPLIT, int(math.floor(usable / minimum_spacing)) + 1)
    if count < 2 * _MIN_CONFIRMED:
        return settings, [], [], half_support
    times = np.linspace(half_support, duration - half_support, count)
    return settings, times[::2].tolist(), times[1::2].tolist(), half_support


def _measurement(record, split):
    row = record.to_dict()
    row['split'] = split
    known = record.status == 'MEASURED' and record.correction_sec is not None
    row['source_event_known'] = bool(known)
    row['source_event_time'] = float(record.target_time) if known else None
    row['reference_event_time'] = (float(record.target_time + record.correction_sec) if known else None)
    return row


def _is_measured(record):
    return bool(record.status == 'MEASURED' and record.correction_sec is not None
                and math.isfinite(float(record.correction_sec)))


def _coverage(measured, scheduled):
    if len(measured) < _MIN_CONFIRMED or len(scheduled) < _MIN_CONFIRMED:
        return False
    span = max(scheduled) - min(scheduled)
    return (len(measured) >= _MIN_COVERAGE * len(scheduled)
            and max(r.target_time for r in measured) - min(r.target_time for r in measured)
            >= _MIN_COVERAGE * span)


def _compare(before, after, split, uncertainty, settings, *, predicted_reference, actual=False):
    event = float(before.target_time + before.correction_sec)
    old = float(before.correction_sec)
    new = float(after.correction_sec) if _is_measured(after) else None
    sample = 1. / settings.analysis_rate
    status = 'VERIFIED'
    if abs(predicted_reference - event) > uncertainty + sample:
        status = 'CLOCK_CONTRADICTION'
    elif new is None:
        status = 'UNVERIFIABLE'
    elif after.polarity != before.polarity:
        status = 'POLARITY_REGRESSION'
    elif after.score < before.score - _MAX_CORRELATION_LOSS:
        status = 'CORRELATION_REGRESSION'
    elif abs(new) > abs(old) + sample:
        status = 'REGRESSION'
    elif abs(new) > uncertainty + sample:
        status = 'RESIDUAL_TOO_LARGE'
    improved = bool(status == 'VERIFIED'
                    and abs(new) + max(sample, settings.min_improvement) < abs(old))
    return dict(target_time=float(before.target_time), reference_time=event,
                source_event_time=float(before.target_time), source_event_known=True,
                probe_kind=split, split=split, status=status, improved=improved,
                baseline_residual_sec=old, residual_sec=new,
                baseline_score=float(before.score), expected_score=float(after.score), score=float(after.score),
                actual_score=float(after.score) if actual else None,
                baseline_margin=float(before.margin), expected_margin=float(after.margin),
                measurement_status=after.status, predicted_reference_time=float(predicted_reference),
                micro_changed=True, verification_window_sec=min(settings.micro_window, settings.anchor_step / 8.),
                uncertainty_sec=uncertainty, actual_written_file=bool(actual))


def _require_checks(rows, label):
    bad = [row for row in rows if row['status'] != 'VERIFIED']
    if bad:
        raise _KeepBaseline(f'{label}: не подтверждена сохранность {len(bad)} ранее измеренных событий.')
    improvements = [row for row in rows if row['split'] == 'HOLD' and row['improved']]
    if len(improvements) < _MIN_CONFIRMED:
        raise _KeepBaseline(f'{label}: меньше трёх независимых улучшений с точностью не хуже одного отсчёта.')


def _fine_plan(rate, intercept, duration, reference_duration):
    mapping = TimeMap([Piece(np.array([0., duration]),
                             np.array([intercept, rate * duration + intercept]))])
    integrity = audit_sampling_plan(mapping)
    if not integrity['passed']:
        raise ValueError('Один остаточный аффинный план не прошёл проверку устойчивых часов.')
    plan = dict(schema=1, status='CLOCK_PLAN_PROPOSAL_READY', source_duration_sec=duration,
                reference_duration_sec=reference_duration,
                clocks=[dict(rate=rate, intercept_sec=intercept)], mapping=mapping.to_dict(),
                boundary_decisions=[], unresolved_boundaries=[], actual_output_verified=False,
                certificate_scope='One residual affine clock; independent and actual PCM checks required.')
    return mapping, plan, integrity


def _audit_baseline_clock(coarse_map, copied_original):
    """Inspect the complete upstream sampling clock before residual analysis."""
    try:
        if coarse_map.get('native_clock_plan') is not None:
            from clock_plan import time_map_from_clock_plan
            mapping = time_map_from_clock_plan(coarse_map['native_clock_plan'])
        else:
            target = np.asarray(coarse_map['target_time'], dtype=np.float64)
            reference = np.asarray(coarse_map['reference_time'], dtype=np.float64)
            if 'offset' in coarse_map and not np.allclose(
                    reference-target, np.asarray(coarse_map['offset'], dtype=np.float64), rtol=0., atol=1e-8):
                raise ValueError('Несовместимые узлы и смещения исходной карты.')
            mapping = TimeMap([Piece(target, reference)])
        integrity = audit_sampling_plan(mapping)
        if copied_original and any(np.max(np.abs(piece.reference-piece.target)) > 1e-8
                                   or piece.corrections for piece in mapping.pieces):
            raise ValueError('Сохранённому исходнику должна соответствовать identity-карта.')
        return integrity
    except (ValueError, KeyError, TypeError) as error:
        return dict(passed=False, status='UNVERIFIED_UPSTREAM_CLOCK', reason=str(error),
                    source_audio_quality_verified=False, ideal_audio_quality_guaranteed=False)


def _compose(coarse_map, rate, intercept, output_duration):
    """Apply an affine outer clock exactly, including every upstream piece."""
    from clock_plan import time_map_from_clock_plan

    result = dict(coarse_map)
    if 'reference_time' in result:
        old = np.asarray(result['reference_time'], dtype=np.float64)
        result['reference_time'] = rate * old + intercept
        result['offset'] = result['reference_time'] - np.asarray(result['target_time'], dtype=np.float64)
    result['stable_pcm_residual_clock'] = dict(rate=rate, intercept_sec=intercept,
                                              representation='one_global_affine')
    upstream = coarse_map.get('native_clock_plan')
    if upstream is not None:
        old_map = time_map_from_clock_plan(upstream)
        plan = copy.deepcopy(upstream)
    else:
        old_map = TimeMap([Piece(np.asarray(coarse_map['target_time'], dtype=np.float64),
                                 np.asarray(coarse_map['reference_time'], dtype=np.float64))])
        if not audit_sampling_plan(old_map)['passed']:
            raise ValueError('Исходная карта не является устойчивым clock для единственного финального рендера.')
        plan = dict(schema=1, status='CLOCK_PLAN_PROPOSAL_READY',
                    source_duration_sec=float(old_map.pieces[-1].target[-1]),
                    boundary_decisions=[], unresolved_boundaries=[], actual_output_verified=False,
                    certificate_scope='Exact stable upstream clock composed with one PCM residual affine clock.')
    combined = TimeMap([Piece(piece.target.copy(), rate * piece.reference + intercept)
                        for piece in old_map.pieces])
    integrity = audit_sampling_plan(combined)
    if not integrity['passed']:
        raise ValueError('Композиция исходных часов не прошла проверку устойчивого PCM-плана.')
    plan['mapping'] = combined.to_dict()
    plan['clocks'] = [dict(rate=float(piece.rate[0]),
                           intercept_sec=float(piece.reference[0] - piece.rate[0] * piece.target[0]))
                      for piece in combined.pieces]
    plan['reference_duration_sec'] = float(output_duration)
    for boundary in plan.get('boundary_decisions', []):
        if boundary.get('axis') == 'reference':
            boundary['point_sec'] = rate * boundary['point_sec'] + intercept
            boundary['interval_sec'] = [rate * float(t) + intercept for t in boundary['interval_sec']]
    regions = []
    for left, right in zip(combined.pieces[:-1], combined.pieces[1:]):
        a, b = float(left.target[-1]), float(right.target[0])
        c, d = float(left.reference[-1]), float(right.reference[0])
        regions.append(dict(source_begin_sec=a, source_end_sec=b, reference_begin_sec=c,
                            reference_end_sec=d, source_omitted_sec=max(0., b-a),
                            reference_without_source_sec=max(0., d-c)))
    plan.update(edit_regions=regions,
                reference_prefix_without_source_sec=max(0., float(combined.pieces[0].reference[0])),
                reference_suffix_without_source_sec=max(0., output_duration-float(combined.pieces[-1].reference[-1])),
                composed_residual_affine=dict(rate=rate, intercept_sec=intercept),
                residual_pcm_actual_verified=False)
    # Compilation also verifies complete source extent and supported rates.
    time_map_from_clock_plan(plan)
    result['native_clock_plan'] = plan
    return result


def _decode_actual(path, destination, progress=None, duration=0.):
    errors = destination.with_suffix('.log')
    with errors.open('wb') as log:
        process = subprocess.Popen(['ffmpeg', '-hide_banner', '-nostdin', '-v', 'error',
                                    '-progress', 'pipe:1', '-i', str(path), '-map', '0:a:0', '-vn', '-sn', '-dn',
                                    '-af', 'pan=mono|c0=c0', '-ar', '48000', '-c:a', 'pcm_s16le',
                                    '-f', 's16le', '-n', str(destination)],
                                   stdout=subprocess.PIPE, stderr=log, text=True)
        try:
            if progress is not None:
                progress.stage('ДЕКОДИРОВАНИЕ ЗАПИСАННОГО PCM: ПЕРВЫЙ КАНАЛ')
                progress.update(0., 'Эталон 00:00:00 / ' + words(duration))
            for line in process.stdout:
                if line.startswith('out_time_us=') and progress is not None:
                    value = line.partition('=')[2].strip()
                    if value.lstrip('-').isdigit():
                        done = int(value) / 1e6
                        progress.update(min(99.9, 100. * done / max(duration, 1e-9)),
                                        'Эталон ' + words(done) + ' / ' + words(duration))
            result = process.wait()
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
        finally:
            process.stdout.close()
    if result:
        raise RuntimeError('Не удалось декодировать записанный PCM-кандидат для независимой проверки.')
    if progress is not None:
        progress.done(100., 'Первый канал записанного файла декодирован | Эталон ' + words(duration))
    return _open_s16(destination)


def _plot(report, directory):
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(12, 4.5))
    try:
        measurements = [r for r in report['measurements'] if r['source_event_known']]
        if measurements:
            axis.scatter([r['target_time'] for r in measurements],
                         [r['correction_sec'] * 1000 for r in measurements],
                         s=16, label='Измерено до уточнения')
        actual = [r for r in report['actual_output_windows'] if r['residual_sec'] is not None]
        if actual:
            axis.scatter([r['target_time'] for r in actual], [r['residual_sec'] * 1000 for r in actual],
                         s=16, label='Проверка записанного кандидата')
        axis.set(title='Один устойчивый остаточный PCM-clock: ' + report['status'],
                 xlabel='Время проверенного базового аудио, с', ylabel='Измеренный остаточный сдвиг, мс')
        axis.text(.01, .02, report['reason'], transform=axis.transAxes, fontsize=8, wrap=True)
        axis.grid(alpha=.25)
        if measurements or actual:
            axis.legend()
        figure.tight_layout()
        figure.savefig(directory / '14_pcm_micro_validation.jpg', dpi=130)
    finally:
        plt.close(figure)


def _write_report(report, directory, make_plots):
    if make_plots:
        try:
            _plot(report, directory)
        except Exception as error:
            report['plot_error'] = str(error)
    (directory / 'PCM_MICRO_REPORT.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    text = ['УСТОЙЧИВОЕ PCM-УТОЧНЕНИЕ: ОДИН ОБЩИЙ АФФИННЫЙ CLOCK', '=' * 78,
            'Статус: ' + report['status'], report['reason'], '',
            'Новый аудиофайл создан: ' + ('да' if report['output_created'] else 'нет'),
            'Результат: ' + str(report['output_file']),
            'TRAIN/HOLD не используют общие звуковые окна; слабые и неизвестные измерения не получают нулевых сдвигов.',
            'Адаптивные кривые, смешивание нескольких позиций PCM и старый refiner не применяются.',
            'Проверка ограничена выбранными событиями и не является сертификатом идеального качества всей дорожки.']
    (directory / 'PCM_MICRO_REPORT_RU.txt').write_text('\n'.join(text) + '\n', encoding='utf-8')


def refine_stable_audio(selected, analysis, coarse_map, render_result, output_dir,
                        settings=None, make_plots=True, protect_best=True):
    """Keep the verified baseline, or publish one independently checked affine correction."""
    started = time.monotonic()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    baseline_path = Path(render_result['output_path'])
    settings = settings or Settings(anchor_step=5., min_improvement=1. / 48000)
    original_map, original_result = coarse_map, render_result
    report = dict(status='BASELINE_KEPT', reason='Безопасное общее PCM-улучшение не подтверждено.',
                  baseline_file=str(baseline_path), retained_file=str(baseline_path),
                  output_file=None, output_created=False,
                  measurements=[], independent_windows=[], actual_output_windows=[],
                  fine_map=None, stage_timings_sec=[], algorithm='one_global_stable_affine_residual',
                  sample_rate=settings.analysis_rate, protect_best=bool(protect_best),
                  additional_improvement_confirmed=False, unknown_offsets_filled_with_zero=False,
                  actual_output_candidate_accepted=False,
                  local_curves_generated=False, overlap_add_used=False,
                  certificate_scope='Bounded independent PCM events and one constant residual clock only.')
    reference = baseline = actual = None
    work = candidate = published = None
    accepted = False
    try:
        if settings.analysis_rate != 48000:
            raise _KeepBaseline('Существующие проверенные каналы предназначены для анализа PCM 48 кГц.')
        upstream_integrity = _audit_baseline_clock(coarse_map, bool(render_result.get('copied_without_reencode')))
        report['baseline_musical_integrity'] = upstream_integrity
        if not upstream_integrity['passed']:
            raise _KeepBaseline('Базовый план не подтверждает устойчивые часы: ' + upstream_integrity['reason'])
        baseline_pcm = render_result.get('verified_first_channel_pcm')
        if not baseline_pcm or not analysis.get('reference_pcm'):
            raise _KeepBaseline('Нет готового проверенного первого канала; повторный адаптивный анализ не запускается.')
        reference = _open_s16(analysis['reference_pcm'])
        baseline = _open_s16(baseline_pcm)
        duration, reference_duration = len(baseline) / 48000., len(reference) / 48000.
        output_duration = reference_duration if abs(reference_duration-duration) <= .1 else duration
        identity = TimeMap.affine(duration)
        report.update(baseline_duration=duration, expected_output_duration=output_duration,
                      fine_map=identity.to_dict(), initial_settings=asdict(settings))
        settings, train_times, hold_times, support = _schedule(min(duration, reference_duration), settings)
        report.update(settings=asdict(settings), selected_settings=asdict(settings), schedule=dict(
            train_count=len(train_times), hold_count=len(hold_times), train_times_sec=train_times,
            hold_times_sec=hold_times, physical_half_support_sec=support,
            maximum_points_per_split=_MAX_POINTS_PER_SPLIT, minimum_confirmed_fraction=_MIN_COVERAGE))
        if not train_times or not hold_times:
            raise _KeepBaseline('Недостаточная длительность для независимых TRAIN/HOLD PCM-окон.')
        uncertainty = max(1. / 48000., settings.raw_consensus)
        observations, frozen = [], []
        measured_by_split = {}
        for split, times in (('TRAIN', train_times), ('HOLD', hold_times)):
            title = ('УСТОЙЧИВОЕ PCM-УТОЧНЕНИЕ: ОБУЧАЮЩИЕ ТОЧКИ' if split == 'TRAIN'
                     else 'УСТОЙЧИВОЕ PCM-УТОЧНЕНИЕ: НЕЗАВИСИМЫЕ ТОЧКИ')
            records = []
            with _PointPhase(title, report, times, duration) as phase:
                for index, t in enumerate(times, 1):
                    record = micro.measure(reference, baseline, identity, float(t), settings)
                    records.append(record)
                    event = (float(record.target_time+record.correction_sec) if _is_measured(record)
                             else float(record.reference_time))
                    phase.advance(index, record.target_time, event)
            report['measurements'].extend(_measurement(record, split) for record in records)
            measured = [record for record in records if _is_measured(record)]
            measured_by_split[split] = measured
            frozen.extend((split, record) for record in measured)
            if split == 'TRAIN':
                observations = [dict(id=f'TRAIN:{i}', status='CONFIRMED', source_event_known=True,
                                     source_event_time=float(m.target_time),
                                     reference_time=float(m.target_time+m.correction_sec),
                                     uncertainty_sec=uncertainty, score=float(m.score))
                                for i, m in enumerate(measured)]
        if any(row['status'] == 'INCONSISTENT' for row in report['measurements']):
            raise _KeepBaseline('PCM-наблюдения противоречат единому clock; локальные различия не сглаживаются.')
        for split, times in (('TRAIN', train_times), ('HOLD', hold_times)):
            if not _coverage(measured_by_split[split], times):
                raise _KeepBaseline(f'{split}: недостаточно надёжных, распределённых по дорожке PCM-событий.')
        fit_window = min(2., max(.125, (max(train_times)-min(train_times)) * .4))
        centre = (train_times[0]+train_times[-1])/2.
        with _PointPhase('ПОДБОР ОБЩИХ УСТОЙЧИВЫХ PCM-ЧАСОВ', report, [centre], duration) as phase:
            proposal = fit_stable_clocks(observations, duration=duration, window_sec=fit_window,
                                        min_span_sec=fit_window, min_points=_MIN_CONFIRMED,
                                        max_rate_change=min(.08, settings.max_rate_change),
                                        default_uncertainty_sec=uncertainty)
            phase.advance(1, centre, centre)
        report['stable_clock_proposal'] = proposal
        if (len(proposal['segments']) != 1 or proposal['transitions'] or proposal['rejected_anchors']
                or proposal['retained_confirmed_events'] != len(observations)):
            raise _KeepBaseline('Измеренные события не подтверждают один общий устойчивый остаточный clock.')
        model = proposal['segments'][0]
        rate, intercept = float(model['rate']), float(model['intercept_sec'])
        fine, plan, integrity = _fine_plan(rate, intercept, duration, output_duration)
        report.update(proposed_fine_map=fine.to_dict(), musical_integrity=integrity,
                      residual_clock=dict(rate=rate, intercept_sec=intercept, uncertainty_sec=uncertainty))
        # Freeze composition before touching an output: an exact upstream plan
        # must not silently become an approximate array-only representation.
        composed = _compose(coarse_map, rate, intercept, output_duration)
        if coarse_map.get('native_clock_plan') is not None:
            report['upstream_clock_plan'] = copy.deepcopy(coarse_map['native_clock_plan'])
        report['composed_native_clock_plan'] = composed['native_clock_plan']
        preflight = []
        report['independent_windows'] = preflight
        frozen_times = [before.target_time for _, before in frozen]
        frozen_reference_times = [float(before.target_time+before.correction_sec) for _, before in frozen]
        with _PointPhase('ПРЕДВАРИТЕЛЬНАЯ PCM-ПРОВЕРКА КАНДИДАТА', report, frozen_times, duration,
                         frozen_reference_times) as phase:
            for index, (split, before) in enumerate(frozen, 1):
                after = micro.measure(reference, baseline, fine, before.target_time, settings)
                preflight.append(_compare(before, after, split, uncertainty, settings,
                                          predicted_reference=float(fine.forward([before.target_time])[0])))
                phase.advance(index, before.target_time, float(before.target_time+before.correction_sec))
        report['independent_windows'] = preflight
        _require_checks(preflight, 'Предварительная проверка')
        # Preflight uses the verified baseline, but the candidate always samples
        # the ORIGINAL selected stream with the complete composed clock once.
        # A second interpolation/quantization of the coarse WAV is never used.
        info = selected.target
        selection = SimpleNamespace(target=info, reference=SimpleNamespace(duration=output_duration))
        work = Path(tempfile.mkdtemp(prefix='_stable_pcm_', dir=directory))
        report.update(render_source=str(info.path), source_sampling='single_pass_from_original',
                      single_pass_from_original=True)
        native_started = time.monotonic()
        try:
            private_result = render_native_coarse(selection, composed, work, Progress(context='PCM'))
        finally:
            report['stage_timings_sec'].append(dict(stage='ОДНОПРОХОДНАЯ ЗАПИСЬ PCM ИЗ ИСХОДНИКА',
                                                    elapsed_sec=time.monotonic()-native_started))
        candidate = Path(private_result['output_path'])
        report['actual_output_file'] = str(candidate)
        written_info = probe_audio_file(candidate)
        if (written_info.sample_rate != info.sample_rate or written_info.channels != info.channels
                or written_info.codec_name != private_result['encoder']):
            raise _KeepBaseline('Формат записанного PCM-кандидата не соответствует исходным каналам и точности.')
        report['native_format_check'] = dict(
            passed=True, sample_rate=written_info.sample_rate, channels=written_info.channels,
            encoder=written_info.codec_name, declared_native_sample_frames=round(output_duration * info.sample_rate))
        actual_path = work / 'written_first.s16le'
        decode_started = time.monotonic()
        try:
            actual = _decode_actual(candidate, actual_path, Progress(context='PCM'), output_duration)
        finally:
            report['stage_timings_sec'].append(dict(stage='ДЕКОДИРОВАНИЕ ЗАПИСАННОГО ПЕРВОГО КАНАЛА',
                                                    elapsed_sec=time.monotonic()-decode_started))
        # Native sample quantization and the independent 48 kHz analysis decode
        # need not end on the same fractional frame at e.g. 44.1 kHz. Bound the
        # difference from the declared plan, never derive a new plan from it.
        frame_tolerance = max(1, math.ceil(48000 / info.sample_rate))
        if abs(len(actual) - round(output_duration * 48000)) > frame_tolerance:
            raise _KeepBaseline('Записанный кандидат имеет неожиданную длину; базовый файл сохранён.')
        actual_identity = TimeMap.affine(len(actual) / 48000.)
        actual_rows = []
        report['actual_output_windows'] = actual_rows
        with _PointPhase('PCM-ПРОВЕРКА ЗАПИСАННОГО ФАЙЛА', report, frozen_times, duration,
                         frozen_reference_times) as phase:
            for index, (split, before) in enumerate(frozen, 1):
                # The original confirmed physical event fixes the REF time. Never
                # move an actual check to an easier new best-matching window.
                event = float(before.target_time + before.correction_sec)
                after = micro.measure(reference, actual, actual_identity, event, settings)
                actual_rows.append(_compare(before, after, split, uncertainty, settings,
                                            predicted_reference=float(fine.forward([before.target_time])[0]), actual=True))
                phase.advance(index, before.target_time, event)
        report['actual_output_windows'] = actual_rows
        _require_checks(actual_rows, 'Проверка записанного файла')
        destination = directory / (Path(selected.target.path).stem + '_STABLE_PCM_SYNCED.wav')
        if destination.resolve() in {baseline_path.resolve(), Path(selected.target.path).resolve()} or destination.exists():
            raise _KeepBaseline('Путь результата занят; существующий файл не перезаписан.')
        if os.name == 'nt':
            candidate.rename(destination)
            published = destination
        else:
            destination.hardlink_to(candidate)
            published = destination
            candidate.unlink()
        candidate = None
        if 'native_clock_plan' in composed:
            composed['native_clock_plan']['residual_pcm_actual_verified'] = True
        report.update(status='PCM_REFINED', reason='Один общий аффинный PCM-clock подтверждён независимыми окнами и записанным файлом.',
                      fine_map=fine.to_dict(), output_file=str(destination), output_created=True,
                      additional_improvement_confirmed=True, actual_output_verified=True,
                      actual_output_candidate_accepted=True, actual_output_file=str(destination))
        coarse_map = composed
        render_result = {**render_result, 'output_path': destination, 'encoder': private_result['encoder'],
                         'codec_plan': private_result['codec_plan'], 'copied_without_reencode': False,
                         'segments': private_result['segments'], 'render_seconds': private_result['render_seconds'],
                         'report_path': private_result['report_path'],
                         'output_created': True, 'uses_original_directly': False, 'pcm_refined': True,
                         'coarse_output_path': baseline_path, 'verified_first_channel_pcm': actual_path,
                         'stable_pcm_render_report': private_result['report_path']}
        accepted = True
    except _KeepBaseline as error:
        report['reason'] = str(error)
    except PCMHeadroomError as error:
        report.update(status='BASELINE_KEPT', headroom_check=error.report,
                      reason=('Недостаточный запас уровня для записи PCM-кандидата в исходной точности; '
                              'проверенный базовый файл сохранён. Усиление, лимитер и обрезка не применялись.'))
    except Exception as error:
        report.update(status='BASELINE_KEPT_ERROR', reason='Устойчивое PCM-уточнение отменено: ' + str(error),
                      error_type=type(error).__name__)
    finally:
        _close(actual)
        _close(baseline)
        _close(reference)
        if not accepted:
            coarse_map, render_result = original_map, original_result
            if published is not None:
                published.unlink(missing_ok=True)
            if work is not None:
                shutil.rmtree(work, ignore_errors=True)
        report['elapsed_sec'] = time.monotonic() - started
        _write_report(report, directory, make_plots)
    return coarse_map, render_result, report
