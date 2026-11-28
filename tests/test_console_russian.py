import builtins
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from console_ru import RussianStream,align_summary_tables,russian,russian_console
from pcm_refiner import _ProgressCallback


class RussianConsoleTests(unittest.TestCase):
    def test_fragmented_print_calls_align_final_russian_summary_labels(self):
        out=io.StringIO()
        with contextlib.redirect_stdout(out),russian_console():
            print('Reference duration :', 'неизвестна до декодирования')
            print('Target duration    :', '5247.264 s ( 01:27:27 )')
            print('Difference         :', 'будет рассчитана после декодирования')
            print()
            print('Reference:')
            print('  codec      :', 'dts')
            print('  channels   :', 6)
            print('  layout     :', '5.1(side)')
            print('  sample rate:', 48000)
        lines=out.getvalue().splitlines()
        duration=lines[:3]
        channels=lines[5:]
        self.assertEqual(len({line.index(':') for line in duration}),1)
        self.assertEqual(len({line.index(':') for line in channels}),1)
        self.assertTrue(duration[1].endswith(' : 5247.264 s ( 01:27:27 )'))
        self.assertTrue(channels[0].startswith('  кодек'))
        self.assertTrue(channels[2].endswith(' : 5.1(side)'))
        self.assertEqual(lines[4],'Эталон:')

    def test_native_and_translated_summary_blocks_have_their_own_width(self):
        out=io.StringIO()
        with contextlib.redirect_stdout(out),russian_console():
            for text in ('STRONG      : 91','ACCEPTABLE  : 0','WEAK        : 0','INVALID     : 0'):
                print(text)
            print()
            for text in ('Максимальная коррекция карты : 4101.8 мс',
                         'Start offset             : +0.000000 s',
                         'Исходная средняя ошибка      : 2.2613318242934923 s',
                         'Confidence start offset : +0.153667 s'):
                print(text)
        first,second=out.getvalue().strip().split('\n\n')
        self.assertEqual(len({line.index(':') for line in first.splitlines()}),1)
        self.assertEqual(len({line.index(':') for line in second.splitlines()}),1)
        self.assertLess(first.index(':'),second.index(':'))
        self.assertIn('2.2613318242934923 s',second)

    def test_prompt_flush_exposes_pending_metrics_and_unfinished_prompt(self):
        out=io.StringIO();stream=RussianStream(out)
        stream.write('STRONG    : 91\nWEAK: 0\n')
        stream.write('Введите номер и нажмите Enter: ')
        stream.flush()
        lines=out.getvalue().splitlines()
        self.assertEqual(lines[0].index(':'),lines[1].index(':'))
        self.assertTrue(out.getvalue().endswith('Введите номер и нажмите Enter: '))
        self.assertEqual(out.getvalue().count('Введите номер'),1)

    def test_carriage_progress_bypasses_summary_buffer_without_extra_lines(self):
        out=io.StringIO();stream=RussianStream(out)
        stream.write('STRONG   : 91\nWEAK: 0\n')
        progress='\r[ 20.00%] PCM | 2/10 | База 00:00:02'
        stream.write(progress);stream.flush()
        stream.write('\r[ 40.00%] PCM | 4/10 | База 00:00:04');stream.flush()
        stream.write('\n')
        value=out.getvalue()
        self.assertEqual(value.count('\r'),2)
        self.assertEqual(value.count('\n'),3)
        self.assertTrue(value.endswith('База 00:00:04\n'))
        self.assertLess(value.index('НАДЁЖНЫЕ'),value.index('[ 20.00%]'))
        self.assertNotIn('\n[ 40.00%]',value)

    def test_paths_urls_timestamps_and_unrecognized_colon_messages_stay_intact(self):
        values=[r'C:\Reference\Target.wav','http://127.0.0.1:58494/token/',
                '00:12:34.123','Диагностика: оставляем как есть',
                r'Каталог: C:\Users\Reference\Target.wav']
        out=io.StringIO()
        with contextlib.redirect_stdout(out),russian_console():
            for value in values:print(value)
        self.assertEqual(out.getvalue(),'\n'.join(values)+'\n')

    def test_alignment_helper_preserves_crlf_and_bounded_large_output(self):
        value='НАДЁЖНЫЕ     : 91\r\nСЛАБЫЕ: 0\r\n\r\nhttp://127.0.0.1:80/\r\n'
        aligned=align_summary_tables(value)
        self.assertEqual(aligned.count('\r\n'),4)
        self.assertEqual(aligned.splitlines()[0].index(':'),aligned.splitlines()[1].index(':'))
        self.assertTrue(aligned.endswith('http://127.0.0.1:80/\r\n'))
        out=io.StringIO();stream=RussianStream(out)
        for i in range(200):stream.write(f'STRONG : {i}\n')
        payload='x'*70000
        stream.write(payload);stream.flush()
        self.assertEqual(out.getvalue().count('НАДЁЖНЫЕ'),200)
        self.assertTrue(out.getvalue().endswith(payload))

    def test_russian_run_log_uses_terminal_table_layout_without_modifying_raw_log(self):
        from reports import create_russian_report_copies
        original=('Reference duration : неизвестна до декодирования\n'
                  'Target duration    : 5247.264 s ( 01:27:27 )\n'
                  'Difference         : будет рассчитана после декодирования\n\n'
                  r'C:\Users\Reference\Target.wav'+'\n'
                  'Reference restored.wav\n1. Reference restored.wav\n')
        terminal=io.StringIO()
        with contextlib.redirect_stdout(terminal),russian_console():
            print(original,end='')
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'RUN_LOG.txt';source.write_text(original,encoding='utf-8')
            create_russian_report_copies(Path(directory))
            translated=(Path(directory)/'RUN_LOG_RU.txt').read_text(encoding='utf-8')
            self.assertEqual(source.read_text(encoding='utf-8'),original)
        self.assertTrue(translated.endswith(terminal.getvalue()))
        self.assertNotIn('Target ДЛИТЕЛЬНОСТЬ',translated)

    def test_repeated_grid_headers_are_compact_and_audio_specific(self):
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            for grid in (1,2):
                callback=_ProgressCallback(f'СОХРАННОСТЬ БАЗОВОГО РЕЗУЛЬТАТА | сетка {grid}/2',duration=5252.01)
                callback.window(4056.476,4056.601);callback(8114,10504);callback.finish()
        text=out.getvalue()
        self.assertEqual(text.count('ПРОВЕРКА СОХРАНЁННОГО ЗВУКА: СРАВНЕНИЕ С БАЗОЙ'),1)
        self.assertEqual(text.count('Длительность: 01:27:32'),1)
        self.assertIn('Сетка: 1/2',text);self.assertIn('Сетка: 2/2',text)
        self.assertIn('8114/10504 точек | Позиция 01:07:36 | Осталось',text)
        self.assertNotIn('фильм',text.lower())
        self.assertNotIn('BASELINE',text);self.assertNotIn('ETA',text)

    def test_filenames_and_stored_report_text_are_preserved(self):
        for value in ('Reference.wav','1. Reference.wav','Reference restored.wav',r'C:\Дорожки\Reference.wav'):
            self.assertEqual(russian(value),value)
        out=io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            report=Path(directory)/'REPORT_RU.txt'
            with contextlib.redirect_stdout(out),russian_console():
                print('Validation verdict:')
                print(r'C:\Дорожки\Reference.wav')
                report.write_text('Validation verdict: BAD',encoding='utf-8')
            self.assertEqual(report.read_text(encoding='utf-8'),'Validation verdict: BAD')
        self.assertIn('Результат независимой проверки:',out.getvalue())
        self.assertIn(r'C:\Дорожки\Reference.wav',out.getvalue())

    def test_input_is_not_patched_or_translated(self):
        with patch('builtins.input',return_value='1') as original:
            with russian_console():
                self.assertIs(builtins.input,original)
                self.assertEqual(input('Введите номер и нажмите Enter: '),'1')
            self.assertIs(builtins.input,original)
            original.assert_called_once_with('Введите номер и нажмите Enter: ')

    def test_reference_target_labels_are_russian_without_changing_codes(self):
        self.assertEqual(russian('Reference:'),'Эталон:')
        self.assertEqual(russian('TARGET / РАССИНХРОН:'),'ИСПРАВЛЯЕМАЯ ДОРОЖКА / РАССИНХРОН:')
        self.assertEqual(russian('Mean residual: 0.006 s'),'Средний остаточный сдвиг: 0.006 s')
        self.assertEqual(russian('BAD'),'НЕ ПРОШЛА ПРОВЕРКУ')
        self.assertNotIn('фильм',russian('7. Разбить фильм на независимые временные окна.'))


if __name__=='__main__':unittest.main()
