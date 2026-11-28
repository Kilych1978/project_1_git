"""Retained analysis PCM is exact, bounded, opt-in, and caller-owned."""
import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

import coarse_features as features


def _signal(count=12517, channels=6):
    rng = np.random.default_rng(18273)
    return rng.normal(0, .04, (count, channels)).astype(np.float32)


def _close_pcm(pcm):
    pcm._mmap.close()


def _info(path, rate=48000, channels=6):
    return SimpleNamespace(path=Path(path), sample_rate=rate, channels=channels,
                           channel_layout='5.1(side)' if channels == 6 else 'stereo',
                           stream_index=0, duration=0.)


class RetainedCoarsePCMTests(unittest.TestCase):
    def test_default_stores_no_pcm_and_retention_does_not_change_features(self):
        samples = _signal(channels=2)
        with tempfile.TemporaryDirectory() as directory:
            default = features.build_features_array(samples, 12000, 'stereo', directory)
            retained = features.build_features_array(samples, 12000, 'stereo', directory, retain_pcm=True)
            try:
                self.assertNotIn('raw_pcm', default.parameters)
                self.assertFalse((default.metadata_path.parent / 'raw_channels.f32').exists())
                self.assertEqual(default.values.tobytes(), retained.values.tobytes())
                self.assertEqual(default.energy.tobytes(), retained.energy.tobytes())
                self.assertEqual(default.origin_sec, retained.origin_sec)
                self.assertEqual(default.duration, retained.duration)
                with self.assertRaisesRegex(ValueError, 'no retained'):
                    default.open_pcm()
            finally:
                default.close()
                retained.close()

    def test_retains_every_physical_sample_in_input_order_without_derived_views(self):
        original = _signal()
        permutation = [2, 4, 0, 5, 1, 3]
        samples = original[:, permutation]
        labels = ['FC', 'SL', 'FL', 'SR', 'FR', 'LFE']
        digest = hashlib.sha256(samples.tobytes()).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            bank = features.build_features_array(samples, 12000, labels, directory, retain_pcm=True)
            pcm = bank.open_pcm()
            try:
                self.assertIsInstance(pcm, np.memmap)
                self.assertEqual(pcm.mode, 'r')
                self.assertFalse(pcm.flags.writeable)
                self.assertEqual(pcm.shape, samples.shape)
                self.assertEqual(pcm.dtype.str, '<f4')
                np.testing.assert_array_equal(pcm, samples)
                np.testing.assert_array_equal(pcm[-137:], samples[-137:])
                self.assertEqual(bank.views, labels + ['M', 'S', 'energy_union'])
                self.assertEqual(bank.parameters['raw_pcm'], {
                    'path': 'raw_channels.f32', 'rate': 12000, 'channels': 6,
                    'frames': len(samples), 'dtype': '<f4'})
                metadata = json.loads(bank.metadata_path.read_text(encoding='utf-8'))
                self.assertEqual(metadata['schema'], 1)
                self.assertEqual(metadata['parameters']['raw_pcm'], bank.parameters['raw_pcm'])
                with self.assertRaises(ValueError):
                    pcm[0, 0] = 1
            finally:
                _close_pcm(pcm)
                bank.close()
        self.assertEqual(hashlib.sha256(samples.tobytes()).hexdigest(), digest)

    def test_resampled_integer_mono_is_normalized_and_retained_exactly(self):
        for rate, up, down in ((44100, 40, 147), (48000, 1, 4)):
            samples = np.arange(-21013, 21013, 3, dtype=np.int16)
            original = samples.copy()
            expected = resample_poly(samples.astype(np.float32)[:, None] / 32768,
                                     up, down, axis=0)
            with tempfile.TemporaryDirectory() as directory:
                bank = features.build_features_array(samples, rate, directory=directory, retain_pcm=True)
                pcm = bank.open_pcm()
                try:
                    np.testing.assert_array_equal(pcm, expected)
                    self.assertEqual(pcm.shape[1], 1)
                    self.assertEqual(bank.parameters['physical_channels'], ['c0'])
                    self.assertEqual(bank.duration, len(expected) / 12000)
                finally:
                    _close_pcm(pcm)
                    bank.close()
            np.testing.assert_array_equal(samples, original)

    def test_requires_directory_instead_of_retaining_unbounded_arrays(self):
        with self.assertRaisesRegex(ValueError, 'destination directory'):
            features.build_features_array(_signal(channels=2), 12000, retain_pcm=True)

    def test_pcm_mapping_is_owned_by_caller_and_survives_bank_close(self):
        samples = _signal(channels=2)
        with tempfile.TemporaryDirectory() as directory:
            bank = features.build_features_array(samples, 12000, directory=directory, retain_pcm=True)
            metadata_path = bank.metadata_path
            bank.close()
            loaded = features.FeatureBank.load(metadata_path)
            pcm = loaded.open_pcm()
            try:
                loaded.close()
                np.testing.assert_array_equal(pcm[120:240], samples[120:240])
                self.assertFalse(pcm._mmap.closed)
            finally:
                _close_pcm(pcm)
            self.assertTrue(pcm._mmap.closed)

    def test_invalid_metadata_and_external_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = features.build_features_array(_signal(channels=2), 12000,
                                                 directory=directory, retain_pcm=True)
            original = copy.deepcopy(bank.parameters)
            cases = [
                ('path', '../raw_channels.f32'), ('path', r'..\raw_channels.f32'),
                ('path', '/tmp/raw_channels.f32'), ('path', ''),
                ('rate', 44100), ('rate', True), ('dtype', '<f8'),
                ('channels', 3), ('channels', 2.0), ('frames', 1),
                ('frames', -1), ('frames', True),
            ]
            try:
                for key, value in cases:
                    with self.subTest(key=key, value=value):
                        bank.parameters = copy.deepcopy(original)
                        bank.parameters['raw_pcm'][key] = value
                        with self.assertRaises(ValueError):
                            bank.open_pcm()
                bank.parameters = copy.deepcopy(original)
                bank.parameters['physical_channels'] = ['c0']
                with self.assertRaisesRegex(ValueError, 'physical channels'):
                    bank.open_pcm()
                bank.parameters = copy.deepcopy(original)
                bank.parameters['decoded_samples'] += 1
                with self.assertRaisesRegex(ValueError, 'sample count'):
                    bank.open_pcm()
            finally:
                bank.close()

    def test_truncated_extra_or_missing_pcm_is_rejected_when_opening(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = features.build_features_array(_signal(channels=2), 12000,
                                                 directory=directory, retain_pcm=True)
            raw = bank.metadata_path.parent / 'raw_channels.f32'
            data = raw.read_bytes()
            try:
                for invalid in (data[:-4], data + b'\0\0\0\0'):
                    raw.write_bytes(invalid)
                    with self.assertRaisesRegex(ValueError, 'Truncated|inconsistent'):
                        bank.open_pcm()
                raw.unlink()
                with self.assertRaisesRegex(ValueError, 'unavailable'):
                    bank.open_pcm()
            finally:
                bank.close()

    def test_empty_pcm_has_explicit_error_and_short_pcm_retains_unframed_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            for count in (0, 1, 511):
                bank = features.build_features_array(np.arange(count, dtype=np.float32), 12000,
                                                     directory=directory, retain_pcm=True)
                try:
                    self.assertEqual(len(bank.values), 0)
                    self.assertEqual(bank.parameters['raw_pcm']['frames'], count)
                    if count:
                        pcm = bank.open_pcm()
                        try:
                            np.testing.assert_array_equal(pcm[:, 0], np.arange(count, dtype=np.float32))
                        finally:
                            _close_pcm(pcm)
                    else:
                        with self.assertRaisesRegex(ValueError, 'empty'):
                            bank.open_pcm()
                finally:
                    bank.close()

    def test_raw_writes_are_bounded_by_analysis_chunk_and_do_not_accumulate(self):
        sizes = []
        original = features._Writer.append_pcm

        def append(writer, samples):
            sizes.append(len(samples))
            self.assertFalse(writer.chunks)
            return original(writer, samples)

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(features._Writer, 'append_pcm', append):
                bank = features.build_features_array(_signal(12000 * 7 + 17), 12000,
                                                     directory=directory, retain_pcm=True)
            try:
                self.assertGreater(len(sizes), 7)
                self.assertLessEqual(max(sizes), features._PCM_CHUNK_SAMPLES)
                self.assertEqual(sum(sizes), bank.parameters['raw_pcm']['frames'])
                self.assertLess(bank.parameters['peak_buffer_samples'], 12000 + features.FFT_SIZE)
            finally:
                bank.close()

    def test_failure_after_partial_raw_write_removes_entire_bank_folder(self):
        samples = _signal(12000 * 3)
        with tempfile.TemporaryDirectory() as directory:
            original = features._Accumulator._frames
            calls = 0

            def fail_after_write(accumulator, windows):
                nonlocal calls
                calls += 1
                if calls > 1:
                    raise RuntimeError('Synthetic analysis failure after retained write')
                return original(accumulator, windows)

            with patch.object(features._Accumulator, '_frames', fail_after_write):
                with self.assertRaisesRegex(RuntimeError, 'after retained write'):
                    features.build_features_array(samples, 12000, directory=directory, retain_pcm=True)
            self.assertEqual(list(Path(directory).iterdir()), [])

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg is required for exact streamed PCM.')
    def test_real_file_pcm_matches_ffmpeg_exactly_at_44100_and_48000(self):
        for rate in (44100, 48000):
            with self.subTest(rate=rate), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'source.wav'
                source = np.round(_signal(rate // 2 + 37) * 32767).astype(np.int16)
                wavfile.write(path, rate, source)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                identity = path.stat().st_mtime_ns
                expected = subprocess.run([
                    'ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(path),
                    '-map', '0:0', '-vn', '-sn', '-dn', '-ar', '12000',
                    '-acodec', 'pcm_f32le', '-f', 'f32le', 'pipe:1'],
                    check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
                banks = []
                try:
                    for chunk in (257, 17003):
                        with patch.object(features, '_PCM_CHUNK_SAMPLES', chunk):
                            bank = features.build_features_file(_info(path, rate), directory, retain_pcm=True)
                        banks.append(bank)
                        pcm = bank.open_pcm()
                        try:
                            self.assertEqual(pcm.tobytes(), expected)
                            self.assertEqual(pcm.shape, (len(expected) // 24, 6))
                        finally:
                            _close_pcm(pcm)
                    self.assertEqual(banks[0].values.tobytes(), banks[1].values.tobytes())
                    self.assertEqual(banks[0].energy.tobytes(), banks[1].energy.tobytes())
                    self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
                    self.assertEqual(identity, path.stat().st_mtime_ns)
                finally:
                    for bank in banks:
                        bank.close()

    def test_decoder_error_after_pcm_is_emitted_removes_raw_and_metadata(self):
        payload = _signal(12000, 2).tobytes()

        class FailedDecoder:
            def __init__(self):
                self.stdout = io.BytesIO(payload)

            def wait(self, timeout=None):
                return 1

            def poll(self):
                return 1

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.bin'
            path.write_bytes(b'immutable source')
            output = Path(directory) / 'features'
            with patch.object(features.subprocess, 'Popen', return_value=FailedDecoder()):
                with self.assertRaisesRegex(RuntimeError, 'FFmpeg'):
                    features.build_features_file(_info(path, channels=2), output, retain_pcm=True)
            self.assertEqual(list(output.iterdir()), [])
            self.assertEqual(path.read_bytes(), b'immutable source')


if __name__ == '__main__':
    unittest.main()
