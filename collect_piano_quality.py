"""Collect a short reference/ALREADY PROCESSED pair; never process audio quality."""
from __future__ import annotations

import argparse
import datetime
import importlib
import json
import math
import os
from pathlib import Path
import sys


WINDOW_SECONDS = 20.0
DEFAULT_TIME = '22:47'  # Requested diagnostic location, never an alignment setting.
UPLOAD_LIMIT_BYTES = 32 * 1024**2
MODE = 'piano-quality-reference-and-already-processed'


def _load_helper():
    try:
        helper = importlib.import_module('source_clips')
    except ImportError as error:
        raise RuntimeError(
            'Не найден сборщик source_clips.py или его модуль tools. '
            'Распакуйте все три файла PIANO_QUALITY_COLLECTOR в существующую '
            'папку программы версии 6.9.16 рядом с source_clips.py; '
            'отдельно этот маленький комплект не работает.'
        ) from error
    if not all(hasattr(helper, name) for name in ('collect_source_clips', 'WINDOW_SECONDS', '_package')):
        raise RuntimeError('Нужен source_clips.py из версии 6.9.16 с collect_source_clips и _package.')
    return helper


def _parse_time(value):
    try:
        fields = [float(part) for part in str(value).replace(',', '.').split(':')]
    except (TypeError, ValueError) as error:
        raise ValueError('Некорректное время. Пример: 22:47 или 0:22:47.') from error
    if (not 1 <= len(fields) <= 3 or any(not math.isfinite(part) or part < 0 for part in fields)
            or any(part >= 60 for part in fields[1:])):
        raise ValueError('Некорректное время. Пример: 22:47 или 0:22:47.')
    return sum(part * 60**index for index, part in enumerate(reversed(fields)))


def _desktop():
    # The Windows Desktop can be redirected, for example into OneDrive.
    if os.name == 'nt':
        try:
            import ctypes
            buffer = ctypes.create_unicode_buffer(32768)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 0x10, None, 0, buffer) == 0 and buffer.value:
                return Path(buffer.value)
        except (AttributeError, OSError):
            pass
    return Path.home() / 'Desktop'


def _console_path(prompt):
    value = input(prompt).strip()
    if not value or value.casefold() == 'q':
        return None
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        value = value[1:-1]
    return Path(value).expanduser()


def _console_inputs(reference=None, processed=None, time_text=None):
    print('Окна выбора недоступны. Введите полные пути; Enter или q в поле файла — отмена.')
    if processed is None:
        processed = _console_path('Полный путь к УЖЕ ОБРАБОТАННОМУ русскому WAV: ')
        if processed is None:
            return None
    if reference is None:
        reference = _console_path('Полный путь к английскому эталону: ')
        if reference is None:
            return None
    if time_text is None:
        value = input(f'Центр 20-секундного фрагмента [{DEFAULT_TIME}], q — отмена: ').strip()
        if value.casefold() == 'q':
            return None
        time_text = value or DEFAULT_TIME
    return Path(reference), Path(processed), time_text


def _choose_inputs(reference=None, processed=None, time_text=None):
    try:
        import tkinter as tk
        from tkinter import filedialog, simpledialog
    except ImportError:
        return _console_inputs(reference, processed, time_text)
    try:
        root = tk.Tk()
    except tk.TclError:
        return _console_inputs(reference, processed, time_text)
    root.withdraw()
    try:
        if processed is None:
            selected = filedialog.askopenfilename(
                parent=root, title='1. Выберите УЖЕ ОБРАБОТАННЫЙ русский WAV',
                filetypes=[('WAV', '*.wav *.wave *.w64'), ('Все файлы', '*.*')])
            if not selected:
                return None
            processed = Path(selected)
        if reference is None:
            selected = filedialog.askopenfilename(
                parent=root, title='2. Выберите английскую эталонную дорожку',
                filetypes=[('Аудио', '*.wav *.wave *.flac *.dts *.ac3 *.eac3 *.mka *.m4a *.aac *.mp3 *.w64 *.ogg *.opus'),
                           ('Все файлы', '*.*')])
            if not selected:
                return None
            reference = Path(selected)
        if time_text is None:
            time_text = simpledialog.askstring(
                '3. Центр диагностического фрагмента',
                'Введите время, вокруг которого сохранить 20 секунд.\n'
                'Например, 22:47 даст 22:37–22:57.\n'
                'Это время диагностики, а не настройка синхронизации.',
                initialvalue=DEFAULT_TIME, parent=root)
            if time_text is None:
                return None
        return Path(reference), Path(processed), time_text
    finally:
        root.destroy()


def _label_manifest(output, manifest):
    manifest.update(
        mode=MODE, collector_version=1,
        comparison_kind='reference-vs-already-processed-result',
        same_input_before_after_proof=False,
        original_before_processing_available=False,
        processing_performed=False, synchronization_performed=False, time_map_applied=False,
        interpretation_limit='English reference versus ALREADY PROCESSED Russian result; '
        'the unprocessed original is unavailable. This is not same-input before/after evidence.',
        timeline='same absolute sequentially decoded PCM time in each selected file; '
        'no synchronization, alignment or time-map application')
    sources = manifest['sources']
    if 'target' in sources:
        sources['processed'] = sources.pop('target')
    for role, label, state in (
            ('reference', 'English reference / английский эталон', 'reference'),
            ('processed', 'ALREADY PROCESSED Russian result / УЖЕ ОБРАБОТАННЫЙ русский результат', 'already_processed')):
        if role in sources:
            sources[role].update(role_label=label, processing_state=state)
    for clip in manifest['clips']:
        files = clip['files']
        if 'target' in files:
            old = files.pop('target')
            new = old.replace('_target_', '_processed_', 1)
            if (output / old).is_file():
                (output / old).rename(output / new)
            files['processed'] = new
        if 'target' in clip.get('audio_files', {}):
            clip['audio_files']['processed'] = clip['audio_files'].pop('target')
    old_log = output / 'target_ffmpeg.log'
    if old_log.is_file():
        old_log.rename(output / 'processed_ffmpeg.log')
    manifest['decoder_logs'] = [name.replace('target_ffmpeg.log', 'processed_ffmpeg.log')
                                for name in manifest.get('decoder_logs', [])]


def _repackage(helper, output, manifest):
    _label_manifest(output, manifest)
    # These archives were generated by this invocation, before role relabeling.
    for index in range(1, len(manifest['clips']) + 1):
        (output / f'SOURCE_CLIPS_{index:02d}.zip').unlink(missing_ok=True)
    manifest['archives'] = [f'SOURCE_CLIPS_{index:02d}.zip' for index in range(1, len(manifest['clips']) + 1)]
    archives = helper._package(output, manifest)
    manifest['archives'] = [path.name for path in archives]
    (output / 'CLIPS.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for path in archives:
        if path.stat().st_size > UPLOAD_LIMIT_BYTES:
            raise RuntimeError('Архив больше 32 МиБ; не отправляйте его как готовый комплект: ' + str(path))


def collect_piano_quality(reference, processed, point, output_parent=None,
                          ffmpeg=None, ffprobe=None, show_progress=True):
    """Export one faithful all-channel 20-second pair with explicit source roles.

    Returns ``(output_directory, manifest)``. The helper's process-local window
    setting is restored even when decoding fails. No source files are edited.
    """
    helper = _load_helper()
    reference, processed = Path(reference).expanduser().resolve(), Path(processed).expanduser().resolve()
    if reference == processed:
        raise ValueError('Выберите два разных файла: английский эталон и уже обработанный русский результат.')
    for path in (reference, processed):
        if not path.is_file():
            raise ValueError('Аудиофайл не найден: ' + str(path))
    if not isinstance(point, (int, float)) or not math.isfinite(point) or point < 0:
        raise ValueError('Центр фрагмента должен быть неотрицательным временем в секундах.')
    parent = Path(output_parent).expanduser().resolve() if output_parent is not None else _desktop()
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    base = parent / ('PIANO_CHECK_' + stamp)
    base.mkdir(parents=True, exist_ok=False)
    previous_window = helper.WINDOW_SECONDS
    try:
        helper.WINDOW_SECONDS = WINDOW_SECONDS
        output, manifest = helper.collect_source_clips(
            reference, processed, [point], base, ffmpeg=ffmpeg, ffprobe=ffprobe,
            show_progress=show_progress)
    except BaseException:
        # The helper also saves diagnostics on failure. Label those honestly.
        for saved in base.glob('SOURCE_CHANNEL_DIAGNOSTICS_*/CLIPS.json'):
            try:
                manifest = json.loads(saved.read_text(encoding='utf-8'))
                _repackage(helper, saved.parent, manifest)
            except Exception as label_error:
                print('Не удалось дополнить описание ошибки: ' + str(label_error), file=sys.stderr)
        raise
    finally:
        helper.WINDOW_SECONDS = previous_window
    _repackage(helper, output, manifest)
    print('\nГОТОВО: английский эталон + УЖЕ ОБРАБОТАННЫЙ русский результат.')
    print('Это не проверка «до/после» одного исходника: необработанный оригинал отсутствует.')
    print('Диагностическая папка: ' + str(output))
    for name in manifest['archives']:
        path = output / name
        print(f'Прикрепите вручную: {path} ({path.stat().st_size / 1024**2:.2f} МиБ)')
    return output, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description='20 секунд: английский эталон и УЖЕ ОБРАБОТАННЫЙ русский результат.')
    parser.add_argument('--reference', type=Path, help='Английский эталон')
    parser.add_argument('--processed', type=Path, help='Уже обработанный русский WAV')
    parser.add_argument('--time', dest='time_text', help='Центр фрагмента: 22:47 или 0:22:47')
    parser.add_argument('--output-dir', type=Path, help='Родительская папка результатов; по умолчанию Рабочий стол')
    args = parser.parse_args(argv)
    print('ДИАГНОСТИКА: ЭТАЛОН + УЖЕ ОБРАБОТАННЫЙ РЕЗУЛЬТАТ; 20 СЕКУНД, ВСЕ КАНАЛЫ.')
    print('Синхронизация и обработка качества не запускаются. Выбранные файлы не изменяются.')
    try:
        _load_helper()
        if args.reference is not None and args.processed is not None and args.time_text is not None:
            selected = (args.reference, args.processed, args.time_text)
        else:
            selected = _choose_inputs(args.reference, args.processed, args.time_text)
        if selected is None:
            print('Отменено. Сбор фрагментов не запускался.')
            return 0
        reference, processed, time_text = selected
        point = _parse_time(time_text)
        collect_piano_quality(reference, processed, point, args.output_dir)
        return 0
    except (KeyboardInterrupt, EOFError):
        print('\nОтменено пользователем. Выбранные файлы не изменены.')
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        print('\nОШИБКА: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
