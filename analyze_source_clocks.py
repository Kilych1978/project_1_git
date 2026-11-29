"""Read one retained ORIGINAL-source analysis and export a numeric proposal.

No source decoder, renderer, time-map reader or network client is used here.
Physical PCM stays in the original readonly memory mappings owned by the
regional proposer; only bounded JSON/text reports enter the output archive.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
from pathlib import Path, PureWindowsPath
import shutil
import sys
import zipfile

from collect_analysis_clips import _bank_path, _checked, _hash, _identity


UPLOAD_LIMIT_BYTES = 25 * 1024**2
MAX_INPUT_JSON_BYTES = 16 * 1024**2
MAX_REPORT_BYTES = 64 * 1024**2
MAX_TOTAL_REPORT_BYTES = 80 * 1024**2
ARCHIVE_NAME = 'SOURCE_CLOCKS_RESULTS.zip'
REPORT_NAME = 'REGIONAL_SOURCE_CLOCK_REPORT.json'
_FILES = (REPORT_NAME, 'SUMMARY.json', 'SOURCE_IDENTITIES.json',
          'SOURCE_CLOCKS_SCHEMA.json', 'SUMMARY_RU.txt')
_MISSING = ('Нужен сохранённый исходный анализ текущего запуска. '
            'Выберите папку отчёта с initial_metadata.json, COARSE_MATCH_REPORT.json '
            'и _coarse_features/reference, target. Полную синхронизацию этот помощник не запускает.')


def _read_json(path):
    if path.stat().st_size > MAX_INPUT_JSON_BYTES:
        raise ValueError('Слишком большой входной JSON: ' + path.name)
    with path.open('r', encoding='utf-8-sig') as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError('Нужен объект JSON: ' + path.name)
    return value


def _source_path(value):
    """Compare recorded paths lexically without opening/stat-ing native audio."""
    if not isinstance(value, str) or not value or '\x00' in value:
        raise ValueError('В исходных метаданных нет корректного пути источника.')
    windows = PureWindowsPath(value)
    if windows.is_absolute():
        return ('windows', str(windows).casefold())
    path = Path(value)
    if not path.is_absolute():
        raise ValueError('Путь исходника в метаданных должен быть абсолютным.')
    return ('local', os.path.normcase(os.path.normpath(value)))


def _validate_source(role, bank, initial):
    """Bind an original retained bank to the selected run's input metadata."""
    parameters = bank.parameters
    source = initial.get(role)
    identity = parameters.get('source_identity')
    if not isinstance(source, dict) or not isinstance(identity, dict):
        raise ValueError('Не удалось связать исходный кэш с текущим отчётом: ' + role + '. ' + _MISSING)
    if _source_path(source.get('path')) != _source_path(identity.get('path')):
        raise ValueError('Исходник кэша не совпадает с текущим отчётом: ' + role)
    if (type(identity.get('size_bytes')) is not int or identity['size_bytes'] < 0
            or type(identity.get('mtime_ns')) is not int or identity['mtime_ns'] < 0):
        raise ValueError('Некорректная сохранённая идентичность исходника: ' + role)
    if type(source.get('size_bytes')) is not int or source['size_bytes'] != identity['size_bytes']:
        raise ValueError('Размер исходника кэша не совпадает с текущим отчётом: ' + role)
    for metadata_key, parameter_key in (('sample_rate', 'source_sample_rate'),
                                         ('stream_index', 'source_stream_index')):
        expected = source.get(metadata_key)
        if type(expected) is not int or expected != parameters.get(parameter_key):
            raise ValueError('Параметры исходника кэша не совпадают с отчётом: ' + role)
    raw = parameters.get('raw_pcm', {})
    labels = parameters.get('physical_channels')
    if (type(raw.get('rate')) is not int or raw['rate'] != 12000
            or raw.get('dtype') != '<f4' or type(raw.get('frames')) is not int
            or raw['frames'] < 1 or type(raw.get('channels')) is not int
            or not 1 <= raw['channels'] <= 32
            or not isinstance(labels, list) or len(labels) != raw['channels']
            or len(set(labels)) != len(labels)
            or any(not isinstance(label, str) or not 1 <= len(label) <= 64 for label in labels)
            or source.get('channels') != raw['channels']
            or parameters.get('decoded_samples') != raw['frames']
            or not math.isclose(bank.duration, raw['frames'] / 12000, rel_tol=0., abs_tol=1.e-9)):
        raise ValueError('Нужен полный физический PCM исходника: 12000 Гц, float32; ' + role)
    return {
        'recorded_source_identity': {key: identity[key] for key in ('path', 'size_bytes', 'mtime_ns')},
        'source_identity_scope': 'RECORDED_DURING_ORIGINAL_ANALYSIS; NATIVE_FILE_NOT_OPENED_OR_REHASHED',
        'source_sample_rate': parameters['source_sample_rate'],
        'source_stream_index': parameters['source_stream_index'],
        'analysis_sample_rate': 12000, 'analysis_dtype': '<f4',
        'analysis_frames': raw['frames'], 'duration_sec': bank.duration,
        'physical_channels': list(labels),
    }


def _clock_progress(event):
    from common import Progress
    phase = {'regional_train':'Опорная сетка',
             'regional_verify':'Отдельная проверочная сетка',
             'regional_bootstrap':'Начальный совместный поиск'}.get(event.get('phase'), 'Поиск исходных опор')
    index, total = event.get('index', 0), event.get('total', 0)
    source = event.get('source_time')
    if not hasattr(_clock_progress, '_display'):
        _clock_progress._display = Progress()
    display = _clock_progress._display
    if source is None:
        display.stage(f'{phase.upper()} | участков: {total}', 0.)
        return
    begin = max(0, int(math.floor(source - 15.)))
    def stamp(value):
        return f'{value//3600:02d} ч {value//60%60:02d} мин {value%60:02d} с'
    status = {'CONFIRMED':'подтверждено', 'SEARCH_HINT':'подсказка найдена'}.get(
        event.get('status'), 'нет подтверждения')
    display.update(100.*index/max(1,total),
        f'{index}/{total} | исходник с {stamp(begin)} по {stamp(begin+32)} | {status}')
    if index == total:
        display.done(100., f'{phase}: проверено {total} участков')


def _write_text_atomic(path, chunks, limit=None):
    limit = MAX_REPORT_BYTES if limit is None else limit
    temporary = path.with_name(path.name + '.tmp')
    try:
        size = 0
        with temporary.open('xb') as file:
            for chunk in chunks:
                data = chunk.encode('utf-8')
                size += len(data)
                if size > limit:
                    raise ValueError('Числовой отчёт слишком велик; архив не создан: ' + path.name)
                file.write(data)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json_atomic(path, value):
    # No default=str/array conversion: PCM mappings, byte payloads and arbitrary
    # Python objects cannot silently become archive contents. Nonfinite values
    # also indicate an invalid numeric report rather than an exportable result.
    encoder = json.JSONEncoder(ensure_ascii=False, indent=2, allow_nan=False)
    def chunks():
        yield from encoder.iterencode(value)
        yield '\n'
    _write_text_atomic(path, chunks())


def _new_directory(root):
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for index in range(1000):
        suffix = '' if index == 0 else f'_{index:03d}'
        path = root / ('ANALYSIS_CLOCKS_' + stamp + suffix)
        try:
            path.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return path
    raise ValueError('Не удалось создать новую уникальную папку анализа.')


def _schema():
    return {
        '$schema': 'https://json-schema.org/draft/2020-12/schema',
        'title': 'Retained original source-clock analysis summary', 'type': 'object',
        'required': ['schema', 'mode', 'status', 'proposal_only', 'source_only', 'files'],
        'properties': {
            'schema': {'const': 1},
            'mode': {'const': 'retained-original-source-clock-analysis'},
            'status': {'type': 'string'}, 'proposal_only': {'const': True},
            'source_only': {'const': True}, 'raw_clock_proven': {'const': False},
            'render_authorized': {'const': False}, 'actual_output_verified': {'const': False},
            'files': {'type': 'array', 'items': {'type': 'string'}},
        },
        'report_file': REPORT_NAME,
        'report_scope': 'FULL_REGIONAL_PROPOSAL; bounded original SOURCE contexts across the retained duration',
        'identity_file': 'SOURCE_IDENTITIES.json',
        'identity_hash_scope': 'SHA256 of small selected metadata files; large original banks use size/mtime_ns',
        'archive_scope': 'NUMERIC_JSON_AND_TEXT_ONLY; NO_AUDIO_OR_BANK_COPIES',
    }


def _archive(output):
    names = _FILES + ('SHA256.json',)
    if sum((output / name).stat().st_size for name in names) > MAX_TOTAL_REPORT_BYTES:
        raise ValueError('Общий числовой отчёт слишком велик; архив не создан.')
    destination = output / ARCHIVE_NAME
    temporary = output / (ARCHIVE_NAME + '.tmp')
    try:
        with zipfile.ZipFile(temporary, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name in names:
                archive.write(output / name, name)
                if temporary.stat().st_size > UPLOAD_LIMIT_BYTES:
                    raise ValueError('Числовой архив превысил 25 МиБ; данные не усечены и не сохранены.')
        if temporary.stat().st_size > UPLOAD_LIMIT_BYTES:
            raise ValueError('Числовой архив превысил 25 МиБ; данные не усечены и не сохранены.')
        with zipfile.ZipFile(temporary) as archive:
            if archive.namelist() != list(names) or archive.testzip() is not None:
                raise ValueError('Не прошла проверка целостности числового архива.')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def analyze_source_clocks(report_dir, *, progress=_clock_progress):
    """Return (new output directory, summary); never decode or apply a map."""
    from coarse_features import FeatureBank
    from regional_clock_proposal import propose_regional_clocks_from_banks

    selected = Path(report_dir).expanduser()
    if (selected.is_symlink() or getattr(selected, 'is_junction', lambda: False)()
            or not selected.is_dir()):
        raise ValueError('Выберите обычную папку текущего отчёта. ' + _MISSING)
    root = selected.resolve()
    initial_path = _checked(root / 'initial_metadata.json', root)
    coarse_path = _checked(root / 'COARSE_MATCH_REPORT.json', root)
    initial_before = {path: _identity(path) for path in (initial_path, coarse_path)}
    initial, coarse = _read_json(initial_path), _read_json(coarse_path)
    observations = coarse.get('observations')
    if (coarse.get('mode') not in ('SPECTRAL_COMMON_AUDIO', 'INSUFFICIENT_COMMON_AUDIO')
            or not isinstance(observations, list)
            or any(coarse.get(key) is True for key in ('actual_output', 'feature_actual_output', 'output_map_consulted'))):
        raise ValueError('Нужны исходные observations из COARSE_MATCH_REPORT.json текущего отчёта.')
    banks, before, sources, metadata_hashes = {}, {}, {}, {}
    output = None
    try:
        before.update(initial_before)
        input_hashes = {path.name: _hash(path) for path in (initial_path, coarse_path)}
        for role in ('reference', 'target'):
            metadata, files = _bank_path(root, role)
            if metadata.stat().st_size > MAX_INPUT_JSON_BYTES:
                raise ValueError('Слишком большой FEATURES.json.')
            before.update({path: _identity(path) for path in files})
            banks[role] = FeatureBank.load(metadata)
            metadata_hashes[metadata] = _hash(metadata)
            sources[role] = _validate_source(role, banks[role], initial)
            raw = banks[role].parameters['raw_pcm']
            if files[-1].stat().st_size != raw['frames'] * raw['channels'] * 4:
                raise ValueError('Неполный сохранённый физический PCM: ' + role)
            sources[role]['cache_metadata'] = metadata.relative_to(root).as_posix()
            sources[role]['cache_files'] = [
                dict(path=path.relative_to(root).as_posix(), **before[path],
                     **({'sha256': metadata_hashes[path]} if path == metadata else {})) for path in files]
            if banks[role].values.flags.writeable or banks[role].energy.flags.writeable:
                raise ValueError('Исходные признаки должны быть открыты только для чтения.')
        print('Чтение исходных физических банков 12000 Гц. Оба источника целиком доступны через read-only mmap.', flush=True)
        print('Измеряются ограниченные 32-секундные контексты по длительности; затем отдельная проверочная сетка.', flush=True)
        proposal = propose_regional_clocks_from_banks(banks['reference'], banks['target'],
                                                       observations, progress=progress)
        if (not isinstance(proposal, dict) or proposal.get('source_only') is not True
                or any(proposal.get(key) is not False for key in
                       ('raw_clock_proven', 'render_authorized', 'actual_output_verified', 'output_map_consulted'))):
            raise ValueError('Региональный отчёт выходит за область исходного предложения.')
        if any(_identity(path) != identity for path, identity in before.items()):
            raise ValueError('Входной отчёт или кэш изменился во время чтения; результаты не сохранены.')
        for path in (initial_path, coarse_path):
            if _hash(path) != input_hashes[path.name]:
                raise ValueError('Исходные метаданные изменились; результаты не сохранены.')
        if any(_hash(path) != digest for path, digest in metadata_hashes.items()):
            raise ValueError('Метаданные исходного кэша изменились; результаты не сохранены.')
        # Close even on Windows before creating an export. No original mapping
        # is serialized and the proposer closes its separately owned PCM maps.
        for bank in banks.values():
            bank.close()
        banks.clear()
        created = datetime.datetime.now().isoformat()
        summary = dict(
            schema=1, mode='retained-original-source-clock-analysis', created=created,
            status=proposal.get('status'), reason=proposal.get('reason'),
            proposal_only=True, source_only=True, raw_clock_proven=False,
            render_authorized=False, actual_output_verified=False, full_track_alignment_confirmed=False,
            native_source_files_opened=False, decoding_performed=False, synchronization_performed=False,
            time_map_applied=False, output_map_consulted=False, cache_files_modified=False,
            audio_included=False, uploaded=False,
            input_hint_file='COARSE_MATCH_REPORT.json', input_hint_field='observations',
            input_hint_scope='BOUNDED_SEARCH_HINTS_ONLY; NOT_CLOCK_PROOF',
            analysis_scope='RETAINED_SOURCE_DURATION_WITH_BOUNDED_REGIONAL_CONTEXTS; NOT_EVERY_SAMPLE',
            source_duration_sec=proposal.get('source_duration_sec'),
            reference_duration_sec=proposal.get('reference_duration_sec'),
            sample_rate=12000, eligibility=proposal.get('eligibility'),
            training_schedule=proposal.get('training_schedule'),
            verification_schedule=proposal.get('verification_schedule'),
            verification_coverage=proposal.get('verification_coverage'),
            unknown_counts=proposal.get('unknown_counts'), files=list(_FILES), archive=ARCHIVE_NAME,
        )
        identities = dict(schema=1, created=created, selected_report=str(root), sources=sources,
                          input_reports={name: dict(sha256=digest,
                            **before[root / name]) for name, digest in input_hashes.items()},
                          native_source_files_opened=False, native_source_hashes_computed=False,
                          cache_integrity_scope='SIZE_AND_MTIME_NS_BEFORE_AND_AFTER; METADATA_SHA256',
                          cache_files_modified=False)
        output = _new_directory(root)
        _write_json_atomic(output / REPORT_NAME, proposal)
        _write_json_atomic(output / 'SUMMARY.json', summary)
        _write_json_atomic(output / 'SOURCE_IDENTITIES.json', identities)
        _write_json_atomic(output / 'SOURCE_CLOCKS_SCHEMA.json', _schema())
        text = ('АНАЛИЗ ЧАСОВ ИСХОДНЫХ ДОРОЖЕК\n\n'
                'Статус предложения: ' + str(proposal.get('status')) + '\n'
                'Причина: ' + str(proposal.get('reason')) + '\n\n'
                'Использованы только оригинальные физические банки текущего отчёта: 12000 Гц, float32.\n'
                'Измерены ограниченные 32-секундные контексты по длительности и отдельная проверочная сетка.\n'
                'Исходные спектральные observations служили только подсказками для поиска.\n'
                'Это предложение часов: точность PCM, готовая синхронизация и итоговый звук не подтверждены.\n'
                'Декодирования, применения карты, рендера и автоматической отправки не было.\n'
                'Архив содержит только числовые отчёты и текст; аудио и копий банков нет.\n'
                'SHA256 относится к метаданным и результатам; большие банки проверены по размеру и mtime_ns.\n')
        _write_text_atomic(output / 'SUMMARY_RU.txt', (text,))
        _write_json_atomic(output / 'SHA256.json', {name: _hash(output / name) for name in _FILES})
        _archive(output)
        if any(_identity(path) != identity for path, identity in before.items()):
            raise ValueError('Входной отчёт или кэш изменился; результаты не сохранены.')
        print('Готово. Сохранено предложение часов, без подтверждения итоговой синхронизации.', flush=True)
        print(f'Прикрепите вручную: {output / ARCHIVE_NAME} '
              f'({(output / ARCHIVE_NAME).stat().st_size / 1024**2:.2f} МиБ). Ничего не отправлено автоматически.', flush=True)
        return output, summary
    except BaseException:
        if output is not None:
            shutil.rmtree(output, ignore_errors=True)
        raise
    finally:
        for bank in banks.values():
            bank.close()


def _choose_report():
    value = input('Полный путь к папке ТЕКУЩЕГО отчёта (Enter — отмена): ').strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    return Path(value) if value else None


def main(argv=None):
    parser = argparse.ArgumentParser(description='Числовое предложение часов из сохранённого исходного анализа.')
    parser.add_argument('--report-dir', type=Path, help='Папка текущего отчёта с _coarse_features.')
    args = parser.parse_args(argv)
    print('АНАЛИЗ ЧАСОВ ИСХОДНИКОВ: сохранённые оригинальные физические банки 12000 Гц.')
    print('Полная синхронизация, декодирование и рендер не запускаются. Аудио в архив не включается.')
    try:
        chosen = args.report_dir if args.report_dir is not None else _choose_report()
        if chosen is None:
            print('Выбор отменён. Файлы не созданы.')
            return 0
        analyze_source_clocks(chosen)
    except (OSError, ValueError, TypeError, ImportError, RuntimeError, RecursionError, zipfile.BadZipFile) as error:
        print('Анализ остановлен: ' + str(error), file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):
        print('\nАнализ отменён. Неполные результаты удалены.', file=sys.stderr)
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
