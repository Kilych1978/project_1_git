"""Real decoder pipes must be released on success and interrupted consumption."""
import contextlib
import io
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

import analyzer


class _Progress:
    def speed(self, processed):
        return 1.

    def eta(self, processed, duration):
        return max(0., duration - processed)

    def update(self, *args):
        pass


@unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg is required')
class AnalysisStreamCleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.processes = []
        self.readers = []
        real_popen, real_thread = subprocess.Popen, threading.Thread

        def capture_process(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            self.processes.append(process)
            return process

        def capture_thread(*args, **kwargs):
            thread = real_thread(*args, **kwargs)
            self.readers.append(thread)
            return thread

        self.enterContext(patch.object(analyzer.subprocess, 'Popen', side_effect=capture_process))
        self.enterContext(patch.object(analyzer.threading, 'Thread', side_effect=capture_thread))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def info(self, path, duration):
        return SimpleNamespace(path=path, channels=2, codec_name='pcm_s16le',
                               sample_rate=48000, duration=duration, stream_index=0)

    def assert_released(self):
        self.assertTrue(self.processes)
        for process in self.processes:
            self.assertIsNotNone(process.returncode)
            self.assertTrue(process.stdout.closed)
            self.assertTrue(process.stderr.closed)
        self.assertTrue(all(not thread.is_alive() for thread in self.readers))

    def test_repeated_decode_closes_pipes_and_preserves_first_channel(self):
        source = self.root / 'stereo.wav'
        rng = np.random.default_rng(953)
        samples = rng.integers(-5000, 5000, size=(48000, 2), dtype=np.int16)
        wavfile.write(source, 48000, samples)
        original = source.read_bytes()
        for number in range(3):
            output = self.root / f'channel_{number}.pcm'
            result = analyzer.decode_first_channel_stream(
                self.info(source, 1.), output, _Progress(), 0., 1.)
            self.assertEqual(result['samples'], len(samples))
            np.testing.assert_array_equal(np.fromfile(output, dtype='<i2'), samples[:, 0])
            self.assert_released()
        self.assertEqual(source.read_bytes(), original)

    def test_failed_consumer_reaps_process_and_unblocks_readers(self):
        source = self.root / 'long.wav'
        wavfile.write(source, 48000, np.zeros((48000 * 12, 2), dtype=np.int16))

        class FailedProgress(_Progress):
            def update(self, *args):
                raise OSError('test consumer failure')

        with self.assertRaisesRegex(OSError, 'test consumer failure'):
            analyzer.decode_first_channel_stream(
                self.info(source, 12.), self.root / 'partial.pcm', FailedProgress(), 0., 1.)
        self.assert_released()

    def test_decoder_failure_retains_diagnostic_and_closes_pipes(self):
        source = self.root / 'invalid.wav'
        source.write_bytes(b'This is not an audio file.')
        with self.assertRaisesRegex(RuntimeError, 'ffmpeg завершился ошибкой'):
            analyzer.decode_first_channel_stream(
                self.info(source, 1.), self.root / 'failed.pcm', _Progress(), 0., 1.)
        self.assert_released()


if __name__ == '__main__':
    unittest.main()
