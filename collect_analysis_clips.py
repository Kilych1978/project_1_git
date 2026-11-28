"""Export existing 12 kHz physical analysis PCM; never decode or align audio."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import zipfile


DEFAULT_TIMES = ('3:15', '1:13:45', '1:19:45')  # Diagnostic locations only.
UPLOAD_LIMIT_BYTES = 25 * 1024**2
_FALLBACK = ('Сохранённый анализ исходников недоступен. Запустите '
             'COLLECT_SOURCE_CLIPS.cmd для фрагментов исходного качества; '
             'полную синхронизацию повторять не нужно.')


def _time(value):
    try:
        fields = [float(part) for part in str(value).replace(',', '.').split(':')]
    except (TypeError, ValueError) as error:
        raise ValueError('Некорректное время. Примеры: 3:15, 1:13:45.') from error
    if (not 1 <= len(fields) <= 3 or any(not math.isfinite(n) or n < 0 for n in fields)
            or any(n >= 60 for n in fields[1:])):
        raise ValueError('Некорректное время. Примеры: 3:15, 1:13:45.')
    return sum(n * 60**i for i, n in enumerate(reversed(fields)))


def _checked(path, root):
    """No cache file or directory may lead outside the explicitly chosen run."""
    path = Path(path)
    if not path.resolve().is_relative_to(root):
        raise ValueError('Путь кэша ведёт за пределы выбранной папки отчёта.')
    current = path
    while current != root:
        if current.is_symlink() or getattr(current, 'is_junction', lambda: False)():
            raise ValueError('Ссылки и перенаправления внутри кэша не поддерживаются.')
        if current.parent == current:
            raise ValueError('Некорректный путь кэша.')
        current = current.parent
    if not path.is_file():
        raise ValueError('Файл кэша не найден: ' + path.name + '. ' + _FALLBACK)
    return path


def _bank_path(root, role):
    paths = list((root / '_coarse_features' / role).glob('coarse-features*/FEATURES.json'))
    if len(paths) != 1:
        detail = 'Несколько наборов анализа' if paths else 'Нет сохранённого анализа'
        raise ValueError(detail + ' для ' + role + '. Выберите папку одного запуска. ' + _FALLBACK)
    path = _checked(paths[0], root)
    metadata = json.loads(path.read_text(encoding='utf-8-sig'))
    name = metadata.get('parameters', {}).get('raw_pcm', {}).get('path')
    if (not isinstance(name, str) or not name or name in ('.', '..')
            or '/' in name or '\\' in name or Path(name).is_absolute()):
        raise ValueError('Нет корректного физического PCM в кэше. ' + _FALLBACK)
    files = [path] + [_checked(path.parent / item, root)
                      for item in ('band_rms.f32', 'energy.f32', name)]
    return path, files


def _identity(path):
    info = path.stat()
    return {'size_bytes': info.st_size, 'mtime_ns': info.st_mtime_ns}


def _hash(path):
    value = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def _write_float_wav(path, pcm, begin, end, rate):
    """IEEE float WAV, including fact; payload copied byte-for-byte from mmap."""
    channels, frames = pcm.shape[1], end - begin
    size = frames * channels * 4
    if size > 2**32 - 56:
        raise ValueError('Диагностический WAV слишком велик.')
    with path.open('xb') as file:
        file.write(struct.pack('<4sI4s4sIHHIIHH4sII4sI',
            b'RIFF', size + 48, b'WAVE', b'fmt ', 16, 3, channels,
            rate, rate * channels * 4, channels * 4, 32, b'fact', 4, frames, b'data', size))
        for start in range(begin, end, 16384):
            file.write(pcm[start:min(end, start + 16384)].tobytes(order='C'))
    return {'channels': channels, 'sample_rate': rate, 'frames': frames,
            'sample_format': 'f32le', 'wave_format_code': 3, 'bits_per_sample': 32,
            'bytes': path.stat().st_size, 'sha256': _hash(path),
            'channel_mask_in_wav': 'NOT_EMBEDDED_USE_MANIFEST_PHYSICAL_ORDER'}


def collect_analysis_clips(report_dir, times, output_parent=None, window_sec=32.):
    """Return (new directory, manifest) from exactly one selected run's caches.

    Times are the SAME absolute decoded source PCM time in both originals.
    These are downsampled analysis samples, not native-quality source excerpts
    or evidence that any proposed map has been verified.
    """
    from coarse_features import FeatureBank

    selected = Path(report_dir).expanduser()
    if selected.is_symlink() or not selected.is_dir():
        raise ValueError('Выберите обычную папку текущего отчёта. ' + _FALLBACK)
    root = selected.resolve()
    try:
        points = list(times)
        if (not 1 <= len(points) <= 8 or any(isinstance(point, bool) or not isinstance(point, (int, float))
                              or not math.isfinite(point) or point < 0 for point in points)
                or isinstance(window_sec, bool) or not math.isfinite(float(window_sec)) or window_sec <= 0):
            raise ValueError
    except (TypeError, ValueError) as error:
        raise ValueError('Нужны неотрицательные времена и положительная длительность окна.') from error
    banks, pcm, cache_before = {}, {}, {}
    output = None
    output_created = False
    try:
        for role in ('reference', 'target'):
            metadata, files = _bank_path(root, role)
            cache_before.update({path: _identity(path) for path in files})
            banks[role] = FeatureBank.load(metadata)
            pcm[role] = banks[role].open_pcm()
        rates = {bank.parameters['raw_pcm']['rate'] for bank in banks.values()}
        if len(rates) != 1 or rates != {12000}:
            raise ValueError('Нужны два исходных физических PCM-кэша частотой 12000 Гц.')
        rate = 12000
        common = min(len(values) for values in pcm.values())
        if not common or any(point > common / rate for point in points):
            raise ValueError('Запрошенное время выходит за пределы общего сохранённого анализа.')
        frames = min(common, max(1, round(float(window_sec) * rate)))
        estimated = frames * sum(values.shape[1] for values in pcm.values()) * 4 + 65536
        if estimated > UPLOAD_LIMIT_BYTES:
            raise ValueError('Пара слишком велика для архива 25 МиБ. Уменьшите --window.')
        parent = root if output_parent is None else Path(output_parent).expanduser().resolve()
        if parent.is_relative_to(root / '_coarse_features'):
            raise ValueError('Нельзя сохранять диагностику внутри исходного кэша.')
        parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        output = parent / ('ANALYSIS_DIAGNOSTICS_' + stamp)
        output.mkdir(exist_ok=False)
        output_created = True
        sources = {}
        spatial = {'FL', 'FR', 'FC', 'LFE', 'BL', 'BR', 'SL', 'SR', 'BC', 'FLC', 'FRC'}
        for role, bank in banks.items():
            labels = list(bank.parameters['physical_channels'])
            sources[role] = {
                'cache_metadata': bank.metadata_path.relative_to(root).as_posix(),
                'analysis_sample_rate': rate, 'analysis_sample_format': 'f32le',
                'native_source_sample_rate': bank.parameters.get('source_sample_rate'),
                'native_source_sample_format': 'NOT_RETAINED_IN_CACHE_METADATA',
                'physical_channels': labels, 'channels': len(labels),
                'semantic_channel_layout': 'DECLARED_IN_SOURCE_BANK' if all(x in spatial for x in labels) else 'UNKNOWN',
                'duration_sec': len(pcm[role]) / rate,
                'original_source_identity_recorded_during_analysis': bank.parameters.get('source_identity'),
            }
        manifest = {
            'schema': 1, 'mode': 'retained-original-physical-analysis-pcm-clips',
            'status': 'COMPLETE', 'created': datetime.datetime.now().isoformat(),
            'sample_rate': rate, 'sample_format': 'f32le', 'requested_window_sec': float(window_sec),
            'timeline': 'SAME absolute sequentially decoded SOURCE PCM time; no time-map application',
            'native_quality': False, 'downsampled_analysis_audio': True,
            'native_source_files_opened': False, 'decoding_performed': False,
            'synchronization_performed': False, 'time_map_applied': False,
            'alignment_confirmed': False, 'audio_uploaded': False,
            'sources': sources, 'clips': [], 'archives': [],
        }
        for index, point in enumerate(points, 1):
            begin = max(0, min(common - frames, round(float(point) * rate) - frames // 2))
            end = begin + frames
            clip = {'requested_time_sec': float(point), 'start_sec': begin / rate,
                    'end_sec': end / rate, 'duration_sec': frames / rate,
                    'start_frame': begin, 'frame_count': frames,
                    'files': {}, 'audio_files': {}}
            print(f'Фрагмент {index}/{len(points)}: {begin / rate:.3f}–{end / rate:.3f} с; '
                  'физические каналы, анализ 12000 Гц.', flush=True)
            for role in ('reference', 'target'):
                name = f'{index:02d}_{role}_analysis.wav'
                clip['files'][role] = name
                clip['audio_files'][role] = _write_float_wav(output / name, pcm[role], begin, end, rate)
            archive = output / f'ANALYSIS_CLIPS_{index:02d}.zip'
            pair_manifest = dict(manifest, clips=[clip], archives=[archive.name])
            hashes = {clip['files'][role]: clip['audio_files'][role]['sha256'] for role in ('reference', 'target')}
            with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipped:
                for name in clip['files'].values():
                    zipped.write(output / name, name)
                zipped.writestr('CLIPS.json', json.dumps(pair_manifest, ensure_ascii=False, indent=2) + '\n')
                zipped.writestr('SHA256.json', json.dumps(hashes, indent=2) + '\n')
            if archive.stat().st_size > UPLOAD_LIMIT_BYTES:
                raise ValueError('Архив превысил 25 МиБ; уменьшите --window.')
            with zipfile.ZipFile(archive) as zipped:
                if zipped.testzip() is not None:
                    raise ValueError('Не прошла проверка целостности диагностического архива.')
            manifest['clips'].append(clip)
            manifest['archives'].append(archive.name)
        if any(_identity(path) != identity for path, identity in cache_before.items()):
            raise ValueError('Кэш изменился во время чтения; диагностические данные не сохранены.')
        manifest['cache_files_modified'] = False
        (output / 'CLIPS.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print('\nГотово. Это 12-кГц анализ, не фрагменты исходного качества. Ничего не отправлено автоматически.')
        for name in manifest['archives']:
            path = output / name
            print(f'Прикрепите вручную: {path} ({path.stat().st_size / 1024**2:.2f} МиБ)')
        return output, manifest
    except BaseException:
        if output_created:
            shutil.rmtree(output, ignore_errors=True)
        raise
    finally:
        for values in pcm.values():
            values._mmap.close()
        for bank in banks.values():
            bank.close()


def _choose_report():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
    except (ImportError, RuntimeError):
        value = input('Полный путь к папке текущего отчёта (Enter — отмена): ').strip().strip('"')
        return Path(value) if value else None
    except Exception:
        value = input('Полный путь к папке текущего отчёта (Enter — отмена): ').strip().strip('"')
        return Path(value) if value else None
    root.withdraw()
    try:
        value = filedialog.askdirectory(parent=root, title='Выберите папку текущего отчёта с _coarse_features')
        return Path(value) if value else None
    finally:
        root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Быстро извлечь физический PCM из выбранного текущего анализа.')
    parser.add_argument('--report-dir', type=Path)
    parser.add_argument('--times', nargs='+', default=DEFAULT_TIMES)
    parser.add_argument('--window', type=float, default=32.)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    print('СБОР ДИАГНОСТИКИ ИЗ СОХРАНЁННОГО АНАЛИЗА: 12000 ГЦ, FLOAT32, ВСЕ ФИЗИЧЕСКИЕ КАНАЛЫ.')
    print('Исходные DTS/AC3 не открываются; полное декодирование и синхронизация не запускаются.')
    chosen = args.report_dir if args.report_dir is not None else _choose_report()
    if chosen is None:
        print('Выбор отменён. Файлы не созданы.')
        return 0
    try:
        collect_analysis_clips(chosen, [_time(value) for value in args.times], args.output_dir, args.window)
    except (OSError, ValueError, ImportError) as error:
        print('Сбор остановлен: ' + str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
