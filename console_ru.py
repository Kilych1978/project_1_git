"""Known terminal labels in Russian; data, paths, reports and input stay intact."""
from contextlib import contextmanager
from functools import wraps
import re
import sys


_LABELS = {
    'Final output': 'Готовый аудиофайл',
    'Final verification': 'Итоговая проверка',
    'Local anchor search complete.': 'Поиск локальных опорных точек завершён.',
    'predicted offset': 'Предсказанный сдвиг', 'actual offset': 'Измеренный сдвиг',
    'residual': 'Остаточный сдвиг', 'correlation': 'Корреляция', 'bidirectional': 'Двусторонняя проверка',
    'BASELINE FALLBACK': 'СОХРАНЕНА БАЗОВАЯ КАРТА',
    'ПОДГОТОВКА AUDIO DATA': 'ПОДГОТОВКА ЗВУКОВЫХ ДАННЫХ',
    'ПОСТРОЕНИЕ REFERENCE WAVEFORM': 'ПОСТРОЕНИЕ ВОЛНЫ ЭТАЛОНА',
    'ПОСТРОЕНИЕ TARGET WAVEFORM': 'ПОСТРОЕНИЕ ВОЛНЫ ИСПРАВЛЯЕМОЙ ДОРОЖКИ',
    'ПОСТРОЕНИЕ REFERENCE ENVELOPE': 'ПОСТРОЕНИЕ ОГИБАЮЩЕЙ ЭТАЛОНА',
    'ПОСТРОЕНИЕ TARGET ENVELOPE': 'ПОСТРОЕНИЕ ОГИБАЮЩЕЙ ИСПРАВЛЯЕМОЙ ДОРОЖКИ',
    'ПОСТРОЕНИЕ WAVEFORM ГРАФИКА': 'ГРАФИК ЗВУКОВЫХ ВОЛН',
    'ПОСТРОЕНИЕ ENVELOPE ГРАФИКА': 'ГРАФИК ОГИБАЮЩЕЙ',
    'ПОСТРОЕНИЕ GLOBAL ALIGNMENT ГРАФИКА': 'ГРАФИК ГЛОБАЛЬНОГО СОВМЕЩЕНИЯ',
    'ПОСТРОЕНИЕ LOCAL ANCHOR ГРАФИКА': 'ГРАФИК ЛОКАЛЬНЫХ ОПОРНЫХ ТОЧЕК',
    'ПОСТРОЕНИЕ CONFIDENCE-AWARE MAP': 'КАРТА С УЧЁТОМ НАДЁЖНОСТИ',
    'СРАВНЕНИЕ BASE / CONFIDENCE-AWARE': 'СРАВНЕНИЕ БАЗОВОЙ КАРТЫ И КАРТЫ С УЧЁТОМ НАДЁЖНОСТИ',
    'СОХРАНЕНИЕ CONFIDENCE CLASSIFICATION': 'СОХРАНЕНИЕ КЛАССИФИКАЦИИ НАДЁЖНОСТИ',
    'СОХРАНЕНИЕ CONFIDENCE-AWARE MAP': 'СОХРАНЕНИЕ КАРТЫ С УЧЁТОМ НАДЁЖНОСТИ',
    'ГРАФИК CONFIDENCE-AWARE MAP': 'ГРАФИК КАРТЫ С УЧЁТОМ НАДЁЖНОСТИ',
    'ГРАФИК BEFORE / AFTER': 'ГРАФИК ДО И ПОСЛЕ КОРРЕКЦИИ',
    'СОХРАНЕНИЕ VALIDATION ТОЧЕК': 'СОХРАНЕНИЕ КОНТРОЛЬНЫХ ТОЧЕК',
    'АНАЛИЗ VALIDATION OUTLIERS': 'АНАЛИЗ ВЫБРОСОВ ПРОВЕРКИ',
    'СОХРАНЕНИЕ ROBUST MAP': 'СОХРАНЕНИЕ ПРОВЕРЕННОЙ КАРТЫ',
    'ПОСТРОЕНИЕ ROBUST MAP ГРАФИКА': 'ГРАФИК ПРОВЕРЕННОЙ КАРТЫ',
    'АНАЛИЗ DRIFT': 'АНАЛИЗ ИЗМЕНЕНИЯ СДВИГА',
    'ПОДТВЕРЖДЕНИЕ ПЕРЕД APPLY': 'ПОДТВЕРЖДЕНИЕ ПЕРЕД ЗАПИСЬЮ',
    'Исходный codec': 'Исходный кодек', 'Исходный sample rate': 'Исходная частота дискретизации',
    'TARGET codec': 'Кодек исправляемой дорожки', 'Выходной encoder': 'Кодировщик результата',
    'Реальные длительности после decode': 'Длительности после декодирования',
    'начальный offset': 'начальный сдвиг', 'конечный offset': 'конечный сдвиг', 'общий drift': 'общее изменение сдвига',
    'Начальный offset': 'Начальный сдвиг', 'Конечный offset': 'Конечный сдвиг',
    'Исходный TARGET НЕ изменён.': 'Исходная исправляемая дорожка НЕ изменена.',
    'Исходный TARGET не изменён.': 'Исходная исправляемая дорожка не изменена.',
    'Декодировать первый канал Reference.': 'Декодировать первый канал эталона.',
    'Декодировать первый канал Target.': 'Декодировать первый канал исправляемой дорожки.',
    'Построить waveform / амплитудную огибающую.': 'Построить звуковую волну и амплитудную огибающую.',
    'Сглаживать карту без уничтожения реального drift.': 'Сглаживать карту с сохранением реального изменения сдвига.',
    'Предлагать применить карту к исходному Target.': 'Предлагать применить карту к исходной исправляемой дорожке.',
    'Следующий этап может переходить к APPLY.': 'Карта готова к этапу записи.',
    'CONFIDENCE-AWARE NONLINEAR SYNCHRONIZATION': 'НЕЛИНЕЙНАЯ СИНХРОНИЗАЦИЯ С ПРОВЕРКОЙ НАДЁЖНОСТИ',
    'CONFIDENCE CLASSIFICATION': 'НАДЁЖНОСТЬ ЛОКАЛЬНЫХ СОВПАДЕНИЙ',
    'VALIDATION DIAGNOSTICS': 'ДИАГНОСТИКА ПРОВЕРКИ',
    'GLOBAL WAVEFORM ALIGNMENT': 'ГЛОБАЛЬНОЕ СОВМЕЩЕНИЕ ЗВУКОВЫХ ВОЛН',
    'GLOBAL RESULTS': 'РЕЗУЛЬТАТ ГЛОБАЛЬНОГО СОВМЕЩЕНИЯ',
    'LOCAL WAVEFORM ANCHOR SEARCH': 'ПОИСК ЛОКАЛЬНЫХ ОПОРНЫХ ТОЧЕК',
    'AUDIO PREPROCESSING COMPLETE': 'ПОДГОТОВКА ЗВУКА ЗАВЕРШЕНА',
    'FINAL ROBUST MAP VERDICT': 'ИТОГ ПРОВЕРКИ КАРТЫ ВРЕМЕНИ',
    'ENVELOPE GRAPH': 'ГРАФИК ОГИБАЮЩЕЙ', 'GLOBAL ALIGNMENT GRAPH': 'ГРАФИК ГЛОБАЛЬНОГО СОВМЕЩЕНИЯ',
    'LOCAL ANCHOR GRAPH': 'ГРАФИК ЛОКАЛЬНЫХ ОПОРНЫХ ТОЧЕК',
    'Reference duration': 'Длительность эталона', 'Target duration': 'Длительность исправляемой дорожки',
    'Создаются только короткие монофрагменты. Синхронизация фильма не запускается.': 'Создаются только короткие монофрагменты. Синхронизация дорожек не запускается.',
    'Разбить фильм на независимые временные окна.': 'Разбить звуковую дорожку на независимые временные окна.',
    'Difference from Reference': 'Отличие от длительности эталона',
    'Final rendered duration': 'Длительность записанного результата', 'Output format': 'Формат результата',
    'Final sync median residual': 'Медиана остаточного сдвига',
    'Final sync mean residual': 'Средний остаточный сдвиг', 'Final sync max residual': 'Наибольший остаточный сдвиг',
    'Reference envelope': 'Огибающая эталона', 'Target envelope': 'Огибающая исправляемой дорожки',
    'Reference decoded': 'Эталон декодирован', 'Target decoded': 'Исправляемая дорожка декодирована',
    'Decode completed: REFERENCE': 'Декодирование эталона завершено',
    'Decode completed: TARGET': 'Декодирование исправляемой дорожки завершено',
    'Decode REFERENCE': 'Декодирование эталона', 'Decode TARGET': 'Декодирование исправляемой дорожки',
    'Robust global offset': 'Устойчивый глобальный сдвиг', 'Global alignment complete': 'Глобальное совмещение завершено',
    'Local anchor search complete': 'Поиск локальных опорных точек завершён',
    'Total points': 'Всего точек', 'Accepted track': 'Принято точек', 'Global offset': 'Глобальный сдвиг',
    'Local points': 'Локальных точек', 'Valid points': 'Надёжных точек', 'Tracked points': 'Прослеженных точек',
    'Correlation': 'Корреляция', 'mean': 'среднее', 'median': 'медиана', 'minimum': 'минимум', 'maximum': 'максимум',
    'WARNING': 'ПРЕДУПРЕЖДЕНИЕ', 'Offset min': 'Минимальный сдвиг', 'Offset median': 'Медианный сдвиг',
    'Offset max': 'Максимальный сдвиг', 'Validation verdict': 'Результат независимой проверки',
    'BEFORE': 'ДО КОРРЕКЦИИ', 'AFTER': 'ПОСЛЕ КОРРЕКЦИИ',
    'Mean error': 'Средняя ошибка', 'Median error': 'Медианная ошибка', 'Max error': 'Наибольшая ошибка',
    'Mean correlation': 'Средняя корреляция', 'Mean residual': 'Средний остаточный сдвиг',
    'Median residual': 'Медианный остаточный сдвиг', 'Max residual': 'Наибольший остаточный сдвиг',
    'P90 residual': '90-й процентиль остатка', 'P95 residual': '95-й процентиль остатка',
    'Residual <= 50ms': 'Остаток не больше 50 мс', 'Verdict': 'Оценка', 'Score': 'Баллы',
    'Validation outlier candidates': 'Кандидатов в выбросы проверки',
    'Candidate HARD outliers': 'Кандидатов в сильные расхождения',
    'Confirmed discrepancies': 'Подтверждённых расхождений',
    'Ambiguous validation points': 'Неоднозначных контрольных точек',
    'HARD candidates requiring manual review': 'Сильных расхождений для ручной проверки',
    'Ambiguous HARD candidates': 'Неоднозначных сильных расхождений',
    'Error improvement': 'Уменьшение ошибки', 'Correlation gain': 'Прирост корреляции',
    'Raw points loaded': 'Исходные точки загружены', 'Metrics saved': 'Метрики сохранены',
    'Median map error': 'Медианная ошибка карты', 'Max map error': 'Наибольшая ошибка карты',
    'Trusted anchors': 'Надёжных опорных точек', 'Base start offset': 'Начальный сдвиг базовой карты',
    'Confidence start offset': 'Начальный сдвиг карты с проверкой надёжности',
    'Base end offset': 'Конечный сдвиг базовой карты',
    'Confidence end offset': 'Конечный сдвиг карты с проверкой надёжности',
    'Mean absolute change': 'Среднее абсолютное изменение', 'Maximum absolute change': 'Наибольшее абсолютное изменение',
    'Safe-map guard status': 'Итог защиты карты', 'Local quarantine centers': 'Центров исключённых участков',
    'Local guard repair passes': 'Проходов локального восстановления',
    'Start offset': 'Начальный сдвиг', 'End offset': 'Конечный сдвиг', 'Map change': 'Изменение карты',
    'Robust verdict': 'Оценка проверенной карты', 'Robust score': 'Баллы проверенной карты',
    'Lossless PCM fallback: YES': 'Сохранение без потерь: PCM',
    'STRONG': 'НАДЁЖНЫЕ', 'ACCEPTABLE': 'ДОПУСТИМЫЕ', 'WEAK': 'СЛАБЫЕ', 'INVALID': 'ОТКЛОНЁННЫЕ',
    'Render segments': 'Отрезков записи', 'Encoder': 'Кодировщик', 'Render': 'Запись',
    'Map points': 'Точек карты', 'Drift graph': 'График изменения сдвига',
    'Validation graph': 'График проверки', 'Error graph': 'График ошибки',
    'Validation': 'Проверка', 'Runs': 'Проходов', 'points': 'точек',
    'codec': 'кодек', 'channels': 'каналов', 'layout': 'схема каналов', 'sample rate': 'частота дискретизации',
    'REFERENCE': 'ЭТАЛОН', 'Reference': 'Эталон', 'TARGET': 'ИСПРАВЛЯЕМАЯ ДОРОЖКА',
    'Target': 'Исправляемая дорожка', 'Difference': 'Разница',
    'BAD': 'НЕ ПРОШЛА ПРОВЕРКУ', 'GOOD': 'ХОРОШО', 'EXCELLENT': 'ОТЛИЧНО',
    'PASSED': 'ПРОЙДЕНО', 'FAILED': 'НЕ ПРОЙДЕНО',
    'NO_CHANGE': 'БЕЗ ОСНОВНОЙ КОРРЕКЦИИ', 'PRESERVE_TARGET': 'СОХРАНЁН ИСХОДНИК',
    'FALLBACK_BASELINE': 'ОСНОВНАЯ КАРТА ОТКЛОНЕНА',
    'FULL_CANDIDATE': 'КАРТА ПОДТВЕРЖДЕНА',
    'MIXED_SAFE_MAP_DENSE': 'СОХРАНЕНЫ ПОДТВЕРЖДЁННЫЕ УЧАСТКИ',
    'LOCAL_QUARANTINE_SAFE_MAP': 'ПРОБЛЕМНЫЕ УЧАСТКИ ИСКЛЮЧЕНЫ',
}

_PREFIX = re.compile(r'(?m)^(?P<space>[ \t]*)(?P<number>\d+\.\s*)?(?P<label>'+ '|'.join(re.escape(x) for x in sorted(_LABELS,key=len,reverse=True))+r')(?=$|[ \t:|])')
_PATH = re.compile(r'^(?:[A-Za-z]:[\\/]|/|\\\\)')
_FILE = re.compile(r'^(?:\d+\.\s*)?[^<>:"\r\n|]+\.(?:wav|wave|flac|dts|ac3|eac3|mka|mp3|m4a|ogg|opus|aac|jpg|png|zip|json|csv|txt)$',re.I)
_STATUS=re.compile(r'(?<=: )(?P<code>BAD|GOOD|EXCELLENT|PASSED|FAILED|NO_CHANGE|PRESERVE_TARGET|FALLBACK_BASELINE|FULL_CANDIDATE|MIXED_SAFE_MAP_DENSE|LOCAL_QUARANTINE_SAFE_MAP)(?=$|\r?\n)')

# Old print sites align English labels before translation. Their padding is
# meaningless once the Russian label has a different length. Only these known
# summary keys are tables; arbitrary prose, prompts, paths and progress are not.
_SUMMARY_LABELS = frozenset(_LABELS.values()) | frozenset({
    'Анализируется', 'Размер PCM', 'Длительность', 'Скорость',
    'Максимальная коррекция карты', 'Исходная средняя ошибка',
    'После карты средняя ошибка', 'Исходная точность ±50 ms',
    'После карты точность ±50 ms', 'Общее время',
    'Исходная дорожка', 'Отчёты',
})
_SUMMARY_LINE = re.compile(r'^(?P<indent>[ \t]*)(?P<label>[^:\r\n]+?)[ \t]*:[ \t]*(?P<value>\S[^\r\n]*)$')
_MAX_SUMMARY_ROWS = 64
_MAX_PENDING_CHARS = 64 * 1024


def _summary_row(line):
    if '\r' in line or _PATH.match(line.lstrip()):
        return None
    match = _SUMMARY_LINE.fullmatch(line)
    if match is None or match['label'].rstrip() not in _SUMMARY_LABELS:
        return None
    return match['indent'], match['label'].rstrip(), match['value']


def _aligned_rows(rows):
    if len(rows)==1:
        indent,label,value,ending=rows[0]
        return indent+label+': '+value+ending
    width = max(len(indent) + len(label) for indent, label, _value, _ending in rows)
    return ''.join(indent + label + ' ' * (width-len(indent)-len(label))
                   + ' : ' + value + ending for indent, label, value, ending in rows)


def align_summary_tables(text):
    """Align known, already translated summary blocks without changing values.

    This presentation helper is shared by terminal output and its Russian log.
    Unknown lines and original line endings remain byte-for-byte text. Work is
    bounded to 64 consecutive keys, regardless of the length of the journal.
    """
    result, rows = [], []
    for record in str(text).splitlines(keepends=True):
        line = record.rstrip('\r\n')
        ending = record[len(line):]
        row = _summary_row(line) if ending != '\r' else None
        if row is None:
            if rows:
                result.append(_aligned_rows(rows)); rows.clear()
            result.append(record)
        else:
            rows.append((*row, ending))
            if len(rows) >= _MAX_SUMMARY_ROWS:
                result.append(_aligned_rows(rows)); rows.clear()
    if rows:
        result.append(_aligned_rows(rows))
    return ''.join(result)


def russian(text):
    """Translate known label prefixes only; never rewrite path/name chunks."""
    text=str(text)
    if _PATH.match(text.strip()) or _FILE.fullmatch(text.strip()):return text
    text=_PREFIX.sub(lambda match:match['space']+(match['number'] or '')+_LABELS[match['label']],text)
    return _STATUS.sub(lambda match:_LABELS[match['code']],text)


class RussianStream:
    _russian_terminal=True
    def __init__(self,stream):
        self.stream=stream
        self._pending=''
        self._rows=[]
        self._passthrough=False

    def _flush_rows(self):
        if self._rows:
            self.stream.write(_aligned_rows(self._rows))
            self._rows.clear()

    def _line(self,line):
        value=russian(line)
        row=_summary_row(value)
        if row is None:
            self._flush_rows()
            self.stream.write(value+'\n')
        else:
            self._rows.append((*row,'\n'))
            if len(self._rows)>=_MAX_SUMMARY_ROWS:
                self._flush_rows()

    def _flush_pending(self):
        self._flush_rows()
        if self._pending:
            self.stream.write(russian(self._pending))
            self._pending=''

    def write(self,text):
        # print() can supply a label, spaces, value and newline in separate
        # writes. Wait for the complete line so columns use the final label.
        # Carriage-return progress bypasses this buffer and redraws immediately.
        for token in re.split(r'([\r\n])',text):
            if token=='\r':
                self._flush_pending()
                self.stream.write(token)
                self._passthrough=True
            elif token=='\n':
                if self._passthrough:
                    self.stream.write(token)
                    self._passthrough=False
                else:
                    self._line(self._pending)
                    self._pending=''
            elif self._passthrough:
                self.stream.write(russian(token))
            else:
                self._pending+=token
                if len(self._pending)>_MAX_PENDING_CHARS:
                    self._flush_pending()
                    self._passthrough=True
        return len(text)
    def flush(self):
        # input() flushes stdout before waiting. Never leave its prompt or an
        # unfinished caller line hidden behind pending table rows.
        self._flush_pending()
        return self.stream.flush()
    def __getattr__(self,key):return getattr(self.stream,key)


@contextmanager
def russian_console():
    if getattr(sys.stdout,'_russian_terminal',False):
        yield
        return
    stdout,stderr=sys.stdout,sys.stderr
    translated_stdout,translated_stderr=RussianStream(stdout),RussianStream(stderr)
    sys.stdout,sys.stderr=translated_stdout,translated_stderr
    try:yield
    finally:
        try:
            translated_stdout.flush()
            translated_stderr.flush()
        finally:
            sys.stdout,sys.stderr=stdout,stderr


def russian_session(function):
    @wraps(function)
    def run(*args,**kwargs):
        with russian_console():return function(*args,**kwargs)
    return run
