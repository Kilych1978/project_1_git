"""Verify the drop-in collector preserves decoded samples and labels honestly."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import wave
import zipfile

import numpy as np

import collect_piano_quality as collector
import source_clips


RATE = 48000


def source_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_six_channel_source(path, rate, offset):
    # Independent frequencies and a changing phase expose dropped/reordered
    # channels, wrong crop boundaries, and resampling differences.
    expressions = '|'.join(
        f'0.035*sin(2*PI*{173 + offset + 79 * channel}*t)'
        f'+0.012*sin(2*PI*{251 + 47 * channel}*t*t)'
        for channel in range(6)
    )
    subprocess.run(
        ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-f', 'lavfi', '-i',
         f'aevalsrc={expressions}:s={rate}:d=24.5:c=5.1',
         '-c:a', 'pcm_s24le', str(path)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def independently_decoded_pcm(path):
    # Preserve native channels; this command has no -ac, pan, or seek option.
    result = subprocess.run(
        ['ffmpeg', '-v', 'error', '-nostdin', '-i', str(path), '-map', '0:a:0',
         '-ar', str(RATE), '-f', 's16le', 'pipe:1'],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return np.frombuffer(result.stdout, dtype='<i2').reshape(-1, 6)


class PianoQualityCollectorTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),
                         'Real FFmpeg and FFprobe are required for sample verification')
    def test_exact_twenty_seconds_all_channels_hashes_and_honest_archive_roles(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = root / 'English_reference_with_underscores.wav'
            processed = root / 'Russian_ALREADY_PROCESSED_with_underscores.wav'
            make_six_channel_source(reference, 44100, 0)
            make_six_channel_source(processed, 48000, 23)
            before = {path: (source_hash(path), path.stat().st_mtime_ns)
                      for path in (reference, processed)}
            original_window = source_clips.WINDOW_SECONDS
            with contextlib.redirect_stdout(io.StringIO()):
                output, manifest = collector.collect_piano_quality(
                    reference, processed, 12.25, root, show_progress=False)

            self.assertEqual(source_clips.WINDOW_SECONDS, original_window)
            self.assertTrue(output.parent.name.startswith('PIANO_CHECK_'))
            self.assertEqual(output.parent.parent, root)
            self.assertEqual(manifest['status'], 'COMPLETE')
            self.assertEqual(manifest['schema'], 1)
            self.assertEqual(manifest['mode'], 'piano-quality-reference-and-already-processed')
            self.assertEqual(manifest['comparison_kind'], 'reference-vs-already-processed-result')
            self.assertIs(manifest['same_input_before_after_proof'], False)
            self.assertIs(manifest['original_before_processing_available'], False)
            self.assertIs(manifest['processing_performed'], False)
            self.assertIs(manifest['source_files_modified'], False)
            self.assertEqual(manifest['requested_window_sec'], 20.0)
            self.assertEqual(set(manifest['sources']), {'reference', 'processed'})
            self.assertIn('English', manifest['sources']['reference']['role_label'])
            self.assertIn('ALREADY PROCESSED', manifest['sources']['processed']['role_label'])
            self.assertNotIn('target', manifest['sources'])
            clip = manifest['clips'][0]
            self.assertEqual(clip['requested_time_sec'], 12.25)
            self.assertEqual(clip['start_sec'], 2.25)
            self.assertEqual(clip['duration_sec'], 20.0)
            self.assertEqual(clip['start_frame'], 108000)
            self.assertEqual(clip['frame_count'], 20 * RATE)
            self.assertEqual(set(clip['files']), {'reference', 'processed'})
            self.assertEqual(set(clip['audio_files']), {'reference', 'processed'})
            self.assertEqual(json.loads((output / 'CLIPS.json').read_text(encoding='utf-8')), manifest)

            archive_paths = [output / name for name in manifest['archives']]
            self.assertEqual(len(archive_paths), 1)
            self.assertLess(archive_paths[0].stat().st_size, 32 * 1024**2)
            with zipfile.ZipFile(archive_paths[0]) as archive:
                self.assertIsNone(archive.testzip())
                archived_manifest = json.loads(archive.read('CLIPS.json'))
                self.assertEqual(archived_manifest['mode'], manifest['mode'])
                self.assertEqual(set(archived_manifest['sources']), {'reference', 'processed'})
                self.assertIs(archived_manifest['same_input_before_after_proof'], False)
                hashes = json.loads(archive.read('SHA256.json'))
                for role, path in (('reference', reference), ('processed', processed)):
                    source = manifest['sources'][role]
                    self.assertEqual(source['channels'], 6)
                    self.assertEqual(source['decoded_channel_order'],
                                     ['FL', 'FR', 'FC', 'LFE', 'BL', 'BR'])
                    self.assertTrue(source['decode']['sequential_decode'])
                    name = clip['files'][role]
                    payload = archive.read(name)
                    self.assertEqual(hashlib.sha256(payload).hexdigest(), hashes[name])
                    self.assertEqual(hashes[name], clip['audio_files'][role]['sha256'])
                    with wave.open(io.BytesIO(payload)) as wav:
                        self.assertEqual((wav.getnchannels(), wav.getframerate(),
                                          wav.getsampwidth(), wav.getnframes()),
                                         (6, RATE, 2, 20 * RATE))
                        actual = np.frombuffer(wav.readframes(wav.getnframes()),
                                               dtype='<i2').reshape(-1, 6)
                    expected = independently_decoded_pcm(path)
                    np.testing.assert_array_equal(actual, expected[108000:108000 + 20 * RATE])
                    self.assertEqual(before[path], (source_hash(path), path.stat().st_mtime_ns))

    def test_window_restores_when_existing_helper_fails(self):
        observed_windows = []
        helper = types.SimpleNamespace(WINDOW_SECONDS=32.0)

        def fail(*args, **kwargs):
            observed_windows.append(helper.WINDOW_SECONDS)
            raise RuntimeError('intentional decoder failure')

        helper.collect_source_clips = fail
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference, processed = root / 'reference.wav', root / 'processed.wav'
            reference.touch()
            processed.touch()
            with mock.patch.object(collector, '_load_helper', return_value=helper):
                with self.assertRaisesRegex(RuntimeError, 'intentional decoder failure'):
                    collector.collect_piano_quality(reference, processed, 12.25, root)
        self.assertEqual(observed_windows, [20.0])
        self.assertEqual(helper.WINDOW_SECONDS, 32.0)

    def test_gui_cancel_returns_cleanly_without_creating_output(self):
        with mock.patch.object(collector, '_choose_inputs', return_value=None), \
             mock.patch.object(collector, 'collect_piano_quality') as collect, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(collector.main([]), 0)
        collect.assert_not_called()

    def test_native_dialog_order_default_time_and_cancel(self):
        tkinter = types.ModuleType('tkinter')
        root = mock.Mock()
        tkinter.Tk = mock.Mock(return_value=root)
        tkinter.TclError = RuntimeError
        tkinter.filedialog = types.SimpleNamespace(
            askopenfilename=mock.Mock(side_effect=['/tmp/RU_processed.wav', '/tmp/EN_reference.dts']))
        tkinter.simpledialog = types.SimpleNamespace(askstring=mock.Mock(return_value='22:47'))
        with mock.patch.dict(sys.modules, {'tkinter': tkinter}):
            selected = collector._choose_inputs()
        self.assertEqual(selected, (Path('/tmp/EN_reference.dts'), Path('/tmp/RU_processed.wav'), '22:47'))
        prompts = tkinter.filedialog.askopenfilename.call_args_list
        self.assertIn('УЖЕ ОБРАБОТАННЫЙ', prompts[0].kwargs['title'])
        self.assertIn('английскую', prompts[1].kwargs['title'])
        self.assertEqual(tkinter.simpledialog.askstring.call_args.kwargs['initialvalue'], '22:47')
        root.destroy.assert_called_once_with()

        root.reset_mock()
        tkinter.filedialog.askopenfilename.reset_mock(side_effect=True)
        tkinter.filedialog.askopenfilename.return_value = ''
        tkinter.simpledialog.askstring.reset_mock()
        with mock.patch.dict(sys.modules, {'tkinter': tkinter}):
            self.assertIsNone(collector._choose_inputs())
        tkinter.simpledialog.askstring.assert_not_called()
        root.destroy.assert_called_once_with()

    def test_missing_tkinter_uses_literal_full_path_console_prompts(self):
        reference = '/tmp/EN_reference_with_underscores.dts'
        processed = '/tmp/RU_already_processed_with_underscores.wav'
        with mock.patch.dict(sys.modules, {'tkinter': None}), \
             mock.patch('builtins.input', side_effect=[f'"{processed}"', f'"{reference}"', '']), \
             contextlib.redirect_stdout(io.StringIO()):
            selected = collector._choose_inputs()
        self.assertEqual(selected, (Path(reference), Path(processed), '22:47'))

    def test_failure_artifacts_also_identify_already_processed_result(self):
        helper = types.SimpleNamespace(WINDOW_SECONDS=32.0, _package=source_clips._package)

        def fail(reference, processed, points, output_parent, **kwargs):
            output = output_parent / 'SOURCE_CHANNEL_DIAGNOSTICS_failed'
            output.mkdir()
            clip = {'requested_time_sec': points[0], 'frame_count': 20 * RATE,
                    'files': {'reference': '01_reference_all_channels.wav',
                              'target': '01_target_all_channels.wav'}}
            for name in clip['files'].values():
                with wave.open(str(output / name), 'wb') as wav:
                    wav.setnchannels(6)
                    wav.setsampwidth(2)
                    wav.setframerate(RATE)
                    wav.writeframes(b'\0' * 6 * 2 * 3)
            (output / 'ERROR.txt').write_text('decoder failed after three frames', encoding='utf-8')
            (output / 'target_ffmpeg.log').write_text('intentional failure', encoding='utf-8')
            manifest = {'schema': 1, 'mode': 'original-source-all-channel-diagnostics',
                        'status': 'ERROR', 'requested_window_sec': helper.WINDOW_SECONDS,
                        'sources': {'reference': {'channels': 6}, 'target': {'channels': 6}},
                        'clips': [clip], 'decoder_logs': ['target_ffmpeg.log'], 'archives': []}
            source_clips._package(output, manifest)
            raise RuntimeError('intentional partial decode failure')

        helper.collect_source_clips = fail
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference, processed = root / 'reference.wav', root / 'processed.wav'
            reference.touch()
            processed.touch()
            with mock.patch.object(collector, '_load_helper', return_value=helper), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'intentional partial decode failure'):
                    collector.collect_piano_quality(reference, processed, 12.25, root)
            self.assertEqual(helper.WINDOW_SECONDS, 32.0)
            saved = next(root.glob('PIANO_CHECK_*/SOURCE_CHANNEL_DIAGNOSTICS_*/CLIPS.json'))
            manifest = json.loads(saved.read_text(encoding='utf-8'))
            self.assertEqual(manifest['status'], 'ERROR')
            self.assertEqual(manifest['mode'], collector.MODE)
            self.assertEqual(set(manifest['sources']), {'reference', 'processed'})
            self.assertIn('ALREADY PROCESSED', manifest['sources']['processed']['role_label'])
            self.assertIs(manifest['same_input_before_after_proof'], False)
            self.assertEqual(manifest['decoder_logs'], ['processed_ffmpeg.log'])
            with zipfile.ZipFile(saved.parent / manifest['archives'][0]) as archive:
                self.assertIsNone(archive.testzip())
                archived = json.loads(archive.read('CLIPS.json'))
                self.assertEqual(archived['status'], 'ERROR')
                self.assertEqual(archived['mode'], collector.MODE)
                self.assertEqual(set(archived['clips'][0]['files']), {'reference', 'processed'})
                self.assertIn('ERROR.txt', archive.namelist())
                self.assertIn('01_processed_all_channels.wav', archive.namelist())
                self.assertNotIn('01_target_all_channels.wav', archive.namelist())

    def test_explicit_cli_bypasses_dialogs_and_preserves_literal_underscores(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = root / 'EN_with_underscores.wav'
            processed = root / 'RU_already_processed_with_underscores.wav'
            reference.touch()
            processed.touch()
            with mock.patch.object(collector, '_choose_inputs') as choose, \
                 mock.patch.object(collector, 'collect_piano_quality', return_value=(root, {})) as collect, \
                 contextlib.redirect_stdout(io.StringIO()):
                result = collector.main(['--reference', str(reference), '--processed', str(processed),
                                         '--time', '22:47', '--output-dir', str(root)])
            self.assertEqual(result, 0)
            choose.assert_not_called()
            args, kwargs = collect.call_args
            self.assertEqual(args[0], reference)
            self.assertEqual(args[1], processed)
            self.assertEqual(args[2], 1367.0)
            self.assertEqual(args[3] if len(args) > 3 else kwargs['output_parent'], root)

    def test_invalid_time_is_reported_without_extraction(self):
        with mock.patch.object(collector, 'collect_piano_quality') as collect, \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()) as errors:
            result = collector.main(['--reference', 'reference.wav', '--processed', 'processed.wav',
                                     '--time', '22:99'])
        self.assertEqual(result, 2)
        self.assertIn('Некорректное время', errors.getvalue())
        collect.assert_not_called()

    def test_missing_existing_source_helper_has_drop_in_guidance(self):
        missing = ModuleNotFoundError("No module named 'source_clips'", name='source_clips')
        with mock.patch('importlib.import_module', side_effect=missing):
            with self.assertRaisesRegex(RuntimeError, 'source_clips') as raised:
                collector._load_helper()
        self.assertIn('6.9.16', str(raised.exception))


if __name__ == '__main__':
    unittest.main()
