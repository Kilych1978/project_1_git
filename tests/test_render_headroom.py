"""Resampling may expose intersample peaks even for a stable affine clock."""
from pathlib import Path
import hashlib
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from musical_integrity import audit_sampling_plan
from pcm_core.audio import probe
from pcm_core.config import Settings
from pcm_core.levels import PCMHeadroomError, validate_pcm_block
from pcm_core.model import TimeMap
from pcm_core.render import render
from tests.helpers import read_audio, write_audio


def identity(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()


class PCMBlockLevelTests(unittest.TestCase):
    def test_exact_integer_rails_pass_for_16_24_32_without_audio_changes(self):
        for bits in (16, 24, 32):
            with self.subTest(bits=bits):
                upper = 1. - 2. ** (1 - bits)
                values = np.array([[-1., upper], [0., .5]], dtype=np.float64)
                original = values.copy()
                report = validate_pcm_block(values, f'pcm_s{bits}le', start_frame=71)
                self.assertTrue(report['passed'])
                self.assertEqual(report['out_of_range_values'], 0)
                self.assertEqual(report['start_frame'], 71)
                np.testing.assert_array_equal(values, original)

    def test_half_lsb_rounding_tolerance_is_separate_from_true_headroom_excess(self):
        bits = 16
        lsb = 2. ** (1 - bits)
        upper = 1. - lsb
        safe = np.array([-1.-lsb*.25, upper+lsb*.25])
        result = validate_pcm_block(safe, 'pcm_s16le')
        self.assertEqual(result['outside_exact_range_values'], 2)
        self.assertEqual(result['rounding_tolerance_values'], 2)
        self.assertEqual(result['out_of_range_values'], 0)
        bad = np.array([[-1.-lsb*.75, upper+lsb*.75], [.5, 0.]])
        with self.assertRaises(PCMHeadroomError) as caught:
            validate_pcm_block(bad, 'pcm_s16le', start_frame=16384)
        report = caught.exception.report
        self.assertEqual(report['out_of_range_values'], 2)
        self.assertEqual(report['below_range_values'], 1)
        self.assertEqual(report['above_range_values'], 1)
        self.assertEqual(report['rounding_tolerance_values'], 0)
        self.assertEqual(report['start_frame'], 16384)

    def test_f32_values_do_not_round_the_s32_threshold_up_to_one(self):
        with self.assertRaises(PCMHeadroomError):
            validate_pcm_block(np.array([1.], dtype=np.float32), 'pcm_s32le')

    def test_finite_float_headroom_is_preserved_without_amplitude_limit(self):
        for codec in ('pcm_f32le', 'pcm_f64le'):
            with self.subTest(codec=codec):
                values = np.array([[-1.2, 1.5], [0., 2.]], dtype=np.float64)
                report = validate_pcm_block(values, codec)
                self.assertTrue(report['passed'])
                self.assertFalse(report['amplitude_limit_applied'])
                self.assertEqual(report['finite_peak_abs'], 2.)

    def test_nonfinite_pcm_is_rejected_for_integer_and_float(self):
        for codec in ('pcm_s16le', 'pcm_s24le', 'pcm_s32le', 'pcm_f32le', 'pcm_f64le'):
            with self.subTest(codec=codec):
                with self.assertRaises(PCMHeadroomError) as caught:
                    validate_pcm_block(np.array([0., np.nan, np.inf, -np.inf]), codec)
                self.assertEqual(caught.exception.report['nonfinite_values'], 3)
                self.assertEqual(caught.exception.report['status'], 'NONFINITE_PCM')

    def test_f32_encoding_cannot_silently_turn_finite_f64_into_infinity(self):
        with self.assertRaises(PCMHeadroomError) as caught:
            validate_pcm_block(np.array([1.e100]), 'pcm_f32le')
        self.assertEqual(caught.exception.report['float_encoding_overflow_values'], 1)
        self.assertTrue(validate_pcm_block(np.array([1.e100]), 'pcm_f64le')['passed'])


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg tools required.')
class RenderHeadroomTests(unittest.TestCase):
    def test_actual_fractional_stable_s16_shift_aborts_before_clipped_output_and_preserves_source(self):
        sr = 48000
        index = np.arange(sr // 4)
        source = np.rint(1.2 * np.sin(2*np.pi*.25*index + np.pi/4) * 32768).astype('<i2')
        self.assertLess(np.max(np.abs(source.astype(float) / 32768)), .85)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'source.wav'
            wavfile.write(path, sr, source)
            before = identity(path)
            mapping = TimeMap.affine(len(source)/sr, offset=-.5/sr)
            self.assertTrue(audit_sampling_plan(mapping)['passed'])
            work = root / 'trial'
            work.mkdir()
            with self.assertRaises(PCMHeadroomError) as caught:
                render(probe(path), mapping, len(source)/sr, work, Settings(), log=lambda *a: None)
            self.assertGreater(caught.exception.report['finite_peak_abs'], 1.19)
            self.assertGreater(caught.exception.report['out_of_range_values'], 100)
            self.assertEqual(identity(path), before)
            self.assertFalse((work / 'CANDIDATE_TARGET.wav').exists())
            self.assertFalse((work / 'target_multichannel.f32').exists())
            self.assertFalse(list(work.glob('*SYNCED*')))

    def test_fullscale_s16_identity_copy_is_not_rejected(self):
        sr = 48000
        source = np.tile(np.array([-32768, 32767, 0, 123, -456], dtype='<i2'), 300)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'source.wav'
            wavfile.write(path, sr, source)
            before = identity(path)
            work = root / 'trial'
            work.mkdir()
            result = render(probe(path), TimeMap.affine(len(source)/sr), len(source)/sr,
                            work, Settings(), log=lambda *a: None)
            rate, actual = wavfile.read(result)
            self.assertEqual(rate, sr)
            np.testing.assert_array_equal(actual, source)
            self.assertEqual(identity(path), before)

    def test_bad_later_block_removes_a_partially_written_trial(self):
        sr = 48000
        source = np.zeros(sr, dtype='<i2')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'source.wav'
            wavfile.write(path, sr, source)
            work = root / 'trial'
            work.mkdir()
            def blocks(samples, mapping, times, sample_rate, radius):
                result = np.zeros((len(times), 1), dtype=np.float32)
                if times[0] > 0:
                    result[1, 0] = 1.2
                return result
            with patch('pcm_core.render.sample_map', side_effect=blocks):
                with self.assertRaises(PCMHeadroomError) as caught:
                    render(probe(path), TimeMap.affine(1.), 1., work, Settings(), log=lambda *a: None)
            self.assertEqual(caught.exception.report['start_frame'], 16384)
            self.assertFalse((work / 'CANDIDATE_TARGET.wav').exists())
            self.assertFalse((work / 'target_multichannel.f32').exists())

    def test_float_render_retains_finite_peaks_above_one(self):
        sr = 48000
        values = np.column_stack([np.full(1600, 1.2, dtype='<f4'), np.full(1600, -1.3, dtype='<f4')])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'source.wav'
            write_audio(path, values, codec='pcm_f32le')
            work = root / 'trial'
            work.mkdir()
            result = render(probe(path), TimeMap.affine(len(values)/sr), len(values)/sr,
                            work, Settings(), log=lambda *a: None)
            _, actual = read_audio(result)
            np.testing.assert_array_equal(actual, values)


if __name__ == '__main__':
    unittest.main()
