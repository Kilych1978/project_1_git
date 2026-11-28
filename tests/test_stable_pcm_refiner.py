"""Real affine-only PCM refinement; rejected trials never replace the baseline."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import signal
from scipy.io import wavfile

from clock_plan import assemble_clock_plan, time_map_from_clock_plan
from musical_integrity import audit_sampling_plan
from pcm_core.config import Settings
from pcm_core.micro import Measurement
from pcm_core.model import TimeMap
from scanner import probe_audio_file
import stable_pcm_refiner as stable


SR = 48000


def _noise(duration=2., channels=2, seed=517):
    rng = np.random.default_rng(seed)
    values = signal.sosfilt(signal.butter(4, 6000, fs=SR, output='sos'),
                            rng.normal(size=(round(duration * SR), channels)), axis=0)
    return np.rint(values / np.max(np.abs(values)) * 16000).astype('<i2')


def _identity(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()


def _context(root, reference, target):
    root = Path(root)
    if reference.ndim == 1:
        reference = reference[:, None]
    if target.ndim == 1:
        target = target[:, None]
    source = root / 'source.wav'
    wavfile.write(source, SR, target)
    ref_pcm, target_pcm = root / 'reference.s16le', root / 'verified_baseline.s16le'
    reference[:, 0].astype('<i2').tofile(ref_pcm)
    target[:, 0].astype('<i2').tofile(target_pcm)
    duration = len(target) / SR
    selected = SimpleNamespace(target=probe_audio_file(source),
                               reference=SimpleNamespace(duration=len(reference) / SR))
    mapping = dict(target_time=np.array([0., duration]), reference_time=np.array([0., duration]),
                   offset=np.zeros(2))
    result = dict(output_path=source, verified_first_channel_pcm=target_pcm,
                  copied_without_reencode=True, output_created=False)
    return selected, {'reference_pcm': ref_pcm}, mapping, result


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg tools required.')
class StablePCMRefinerTests(unittest.TestCase):
    def test_real_six_channel_6ms_shift_uses_one_affine_and_preserves_source(self):
        reference = _noise(channels=6)
        delay = round(.006 * SR)
        target = np.vstack([np.zeros((delay, 6), dtype='<i2'), reference[:-delay]])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected, analysis, mapping, result = _context(root, reference, target)
            originals = {path: _identity(path) for path in
                         (selected.target.path, analysis['reference_pcm'], result['verified_first_channel_pcm'])}
            updated, actual_result, report = stable.refine_stable_audio(
                selected, analysis, mapping, result, root / 'output', make_plots=True)
            self.assertEqual(report['status'], 'PCM_REFINED', report['reason'])
            self.assertTrue(report['output_created'])
            self.assertTrue(report['actual_output_candidate_accepted'])
            self.assertEqual(report['actual_output_file'], str(actual_result['output_path']))
            fine = TimeMap.from_dict(report['fine_map'])
            self.assertEqual(len(fine.pieces), 1)
            self.assertEqual(len(fine.pieces[0].target), 2)
            self.assertFalse(fine.pieces[0].corrections)
            self.assertTrue(audit_sampling_plan(fine)['passed'])
            self.assertAlmostEqual(report['residual_clock']['rate'], 1., places=7)
            self.assertAlmostEqual(report['residual_clock']['intercept_sec'], -.006, places=7)
            before = {(r['split'], r['target_time']): r for r in report['measurements']}
            holds = [r for r in report['actual_output_windows'] if r['split'] == 'HOLD']
            self.assertGreaterEqual(sum(r['improved'] for r in holds), 3)
            for row in report['actual_output_windows']:
                self.assertEqual(row['status'], 'VERIFIED')
                self.assertEqual(row['score'], row['actual_score'])
                self.assertLess(abs(row['residual_sec']), 1 / SR)
                frozen = before[row['split'], row['target_time']]
                self.assertEqual(row['reference_time'], frozen['target_time'] + frozen['correction_sec'])
            rate, actual = wavfile.read(actual_result['output_path'])
            self.assertEqual(rate, SR)
            self.assertEqual(actual.dtype, np.int16)
            expected = np.vstack([reference[:-delay], np.zeros((delay, 6), dtype='<i2')])
            np.testing.assert_allclose(actual.astype(float), expected, atol=1., rtol=0.)
            np.testing.assert_allclose(updated['reference_time'], mapping['reference_time'] - .006, atol=1e-8)
            for path, original in originals.items():
                self.assertEqual(_identity(path), original)
            stored = json.loads((root / 'output/PCM_MICRO_REPORT.json').read_text())
            self.assertEqual(stored['status'], 'PCM_REFINED')
            self.assertTrue((root / 'output/14_pcm_micro_validation.jpg').exists())
            self.assertTrue((root / 'output/PCM_MICRO_REPORT_RU.txt').exists())

    def test_periodic_unrelated_and_silence_create_no_audio(self):
        n = SR * 2
        time = np.arange(n) / SR
        tone = np.rint(10000 * np.sin(2 * np.pi * 1000 * time)).astype('<i2')
        cases = [('tone', tone, np.roll(tone, 288)),
                 ('unrelated', _noise(seed=1), _noise(seed=2)),
                 ('silence', np.zeros(n, '<i2'), np.zeros(n, '<i2'))]
        for name, reference, target in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                args = _context(root, reference, target)
                mapping, result, report = stable.refine_stable_audio(*args, root / 'output', make_plots=False)
                self.assertEqual(report['status'], 'BASELINE_KEPT', report['reason'])
                self.assertFalse(report['output_created'])
                self.assertIs(mapping, args[2])
                self.assertIs(result, args[3])
                self.assertFalse(list((root / 'output').rglob('*.wav')))
                self.assertFalse(any(r['source_event_known'] for r in report['measurements']))

    def test_already_aligned_result_is_not_copied(self):
        source = _noise()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = _context(root, source, source)
            _, result, report = stable.refine_stable_audio(*args, root / 'output', make_plots=False)
            self.assertEqual(report['status'], 'BASELINE_KEPT')
            self.assertFalse(report['output_created'])
            self.assertIsNone(report['output_file'])
            self.assertEqual(report['retained_file'], str(args[3]['output_path']))
            self.assertIs(result, args[3])
            self.assertFalse(list((root / 'output').rglob('*.wav')))

    def test_sinusoidal_one_ms_modulation_never_generates_curves_or_ola(self):
        reference = _noise(3.4)
        times = np.arange(len(reference)) / SR
        positions = times + .006 + .001 * np.sin(2 * np.pi * 2 * times)
        target = np.column_stack([np.interp(positions, times, reference[:, c], left=0., right=0.)
                                  for c in range(reference.shape[1])]).round().astype('<i2')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = _context(root, reference, target)
            _, _, report = stable.refine_stable_audio(*args, root / 'output', make_plots=False)
            self.assertEqual(report['status'], 'BASELINE_KEPT', report['reason'])
            self.assertFalse(report['output_created'])
            self.assertFalse(report['local_curves_generated'])
            self.assertFalse(report['overlap_add_used'])
            fine = TimeMap.from_dict(report['fine_map'])
            self.assertEqual(len(fine.pieces), 1)
            self.assertFalse(fine.pieces[0].corrections)
            self.assertTrue(audit_sampling_plan(fine)['passed'])
            self.assertFalse(list((root / 'output').rglob('*.wav')))

    def test_written_corruption_rejects_candidate_and_keeps_previous_valid_file(self):
        reference = _noise()
        delay = 288
        target = np.vstack([np.zeros((delay, 2), dtype='<i2'), reference[:-delay]])
        real_render = stable.render_native_coarse

        def corrupted(*args, **kwargs):
            private = real_render(*args, **kwargs)
            rate, samples = wavfile.read(private['output_path'])
            wavfile.write(private['output_path'], rate, np.zeros_like(samples))
            return private

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = _context(root, reference, target)
            original = _identity(args[0].target.path)
            out = root / 'output'
            out.mkdir()
            previous = out / 'previous_verified.wav'
            previous.write_bytes(b'Previous valid output is owned by another stage.')
            previous_identity = _identity(previous)
            with patch.object(stable, 'render_native_coarse', corrupted):
                mapping, result, report = stable.refine_stable_audio(*args, out, make_plots=False)
            self.assertEqual(report['status'], 'BASELINE_KEPT', report['reason'])
            self.assertFalse(report['output_created'])
            self.assertFalse(report['actual_output_candidate_accepted'])
            self.assertTrue(any(r['status'] == 'UNVERIFIABLE' for r in report['actual_output_windows']))
            self.assertIs(mapping, args[2])
            self.assertIs(result, args[3])
            self.assertEqual(_identity(previous), previous_identity)
            self.assertEqual(_identity(args[0].target.path), original)
            self.assertEqual(list(out.rglob('*.wav')), [previous])
            self.assertFalse(list(out.glob('_stable_pcm_*')))

    def test_other_channel_integer_overshoot_is_expected_quality_rejection(self):
        reference = _noise()
        times = np.arange(len(reference), dtype=float)
        target = reference.copy()
        target[:, 0] = np.rint(np.interp(times-288.5, times, reference[:, 0], left=0., right=0.)).astype('<i2')
        # All input samples are legal S16 and the measured first channel is
        # quiet. Half-sample bandlimited sampling overshoots unity only in the
        # otherwise unmeasured second physical channel.
        target[:, 1] = np.resize(np.array([27803, 27803, -27803, -27803], dtype='<i2'), len(target))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = _context(root, reference, target)
            original = _identity(args[0].target.path)
            mapping, result, report = stable.refine_stable_audio(*args, root / 'output', make_plots=False)
            self.assertEqual(report['status'], 'BASELINE_KEPT', report['reason'])
            self.assertFalse(report['output_created'])
            self.assertIsNone(report['output_file'])
            self.assertFalse(report['actual_output_candidate_accepted'])
            self.assertEqual(report['headroom_check']['status'], 'PCM_HEADROOM_EXCEEDED')
            self.assertEqual(report['headroom_check']['channels'], 2)
            self.assertGreater(report['headroom_check']['finite_peak_abs'], 1.)
            self.assertGreater(report['headroom_check']['out_of_range_values'], 0)
            self.assertNotIn('error_type', report)
            self.assertIs(mapping, args[2])
            self.assertIs(result, args[3])
            self.assertEqual(_identity(args[0].target.path), original)
            self.assertFalse(list((root / 'output').rglob('*.wav')))
            self.assertFalse(list((root / 'output').glob('_stable_pcm_*')))

    def test_lost_preflight_measurement_is_not_discarded_to_pass(self):
        reference = _noise()
        target = np.vstack([np.zeros((288, 2), dtype='<i2'), reference[:-288]])
        real_measure = stable.micro.measure
        changed_calls = 0

        def loses_one(ref, samples, mapping, time, settings):
            nonlocal changed_calls
            if abs(mapping.forward([0.])[0]) > .001:
                changed_calls += 1
                if changed_calls == 1:
                    return Measurement(time, float(mapping.forward([time])[0]), None)
            return real_measure(ref, samples, mapping, time, settings)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = _context(root, reference, target)
            with patch.object(stable.micro, 'measure', loses_one), patch.object(stable, 'render_native_coarse') as render:
                _, _, report = stable.refine_stable_audio(*args, root / 'output', make_plots=False)
            self.assertEqual(report['status'], 'BASELINE_KEPT')
            self.assertTrue(any(r['status'] == 'UNVERIFIABLE' for r in report['independent_windows']))
            self.assertEqual(len(report['independent_windows']), sum(r['source_event_known'] for r in report['measurements']))
            self.assertFalse(report['output_created'])
            render.assert_not_called()

    def test_constant_small_residual_rate_remains_exactly_affine(self):
        reference = _noise(3.)
        times = np.arange(len(reference)) / SR
        wanted_rate, intercept = 1.00020, .006
        positions = wanted_rate * times + intercept
        target = np.column_stack([np.interp(positions, times, reference[:, c], left=0., right=0.)
                                  for c in range(2)]).round().astype('<i2')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = _context(root, reference, target)
            _, _, report = stable.refine_stable_audio(*args, root / 'output', make_plots=False)
            self.assertEqual(report['status'], 'PCM_REFINED', report['reason'])
            self.assertAlmostEqual(report['residual_clock']['rate'], wanted_rate, delta=2e-5)
            self.assertAlmostEqual(report['residual_clock']['intercept_sec'], intercept, delta=2e-5)
            fine = TimeMap.from_dict(report['fine_map'])
            self.assertTrue(audit_sampling_plan(fine)['passed'])
            self.assertLess(np.ptp(fine.pieces[0].rate_extrema()), 1e-12)

    def test_nonzero_coarse_and_fine_render_original_once_with_exact_total_clock(self):
        reference = _noise(channels=6)
        total_delay = 576
        original = np.vstack([np.zeros((total_delay, 6), dtype='<i2'), reference[:-total_delay]])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected, analysis, coarse, result = _context(root, reference, original)
            source_identity = _identity(selected.target.path)
            # A fractional coarse interpolation makes a second interpolation
            # observably different from a direct total-clock render.
            coarse['reference_time'] -= .006123
            coarse['offset'] -= .006123
            private = stable.render_native_coarse(selected, coarse, root / 'coarse', None)
            rate, coarse_samples = wavfile.read(private['output_path'])
            baseline_pcm = root / 'coarse_first.s16le'
            coarse_samples[:, 0].astype('<i2').tofile(baseline_pcm)
            result.update(private, copied_without_reencode=False, output_created=True,
                          verified_first_channel_pcm=baseline_pcm)
            baseline_identity = _identity(private['output_path'])
            real_render = stable.render_native_coarse
            sampled_sources = []

            def record_source(selection, *args, **kwargs):
                sampled_sources.append(Path(selection.target.path))
                return real_render(selection, *args, **kwargs)

            with patch.object(stable, 'render_native_coarse', record_source):
                updated, final, report = stable.refine_stable_audio(
                    selected, analysis, coarse, result, root / 'output', make_plots=False)
            self.assertEqual(report['status'], 'PCM_REFINED', report['reason'])
            self.assertEqual(sampled_sources, [selected.target.path])
            self.assertTrue(report['single_pass_from_original'])
            self.assertEqual(report['source_sampling'], 'single_pass_from_original')
            self.assertEqual(report['render_source'], str(selected.target.path))
            self.assertIn('native_clock_plan', updated)
            self.assertTrue(updated['native_clock_plan']['residual_pcm_actual_verified'])
            direct = real_render(selected, updated, root / 'direct', None)
            direct_rate, direct_samples = wavfile.read(direct['output_path'])
            final_rate, final_samples = wavfile.read(final['output_path'])
            self.assertEqual(final_rate, direct_rate)
            np.testing.assert_array_equal(final_samples, direct_samples)
            self.assertEqual(final['segments'], direct['segments'])
            self.assertNotEqual(final['segments'], private['segments'])
            self.assertEqual(_identity(selected.target.path), source_identity)
            self.assertEqual(_identity(private['output_path']), baseline_identity)

    def test_full_pal_macro_error_is_not_forced_through_a_micro_curve(self):
        reference = _noise(2.)
        times = np.arange(len(reference)) / SR
        target = np.column_stack([np.interp(.96 * times, times, reference[:, c], left=0., right=0.)
                                  for c in range(2)]).round().astype('<i2')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = _context(root, reference, target)
            with patch.object(stable, 'render_native_coarse') as render:
                _, _, report = stable.refine_stable_audio(*args, root / 'output', make_plots=False)
            self.assertEqual(report['status'], 'BASELINE_KEPT')
            self.assertFalse(report['output_created'])
            self.assertFalse(report['local_curves_generated'])
            render.assert_not_called()

    def test_missing_verified_pcm_does_not_call_adaptive_refiner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = _noise()
            args = _context(root, source, source)
            del args[3]['verified_first_channel_pcm']
            with patch.object(stable.micro, 'measure') as measure:
                mapping, result, report = stable.refine_stable_audio(*args, root / 'output', make_plots=False)
            self.assertEqual(report['status'], 'BASELINE_KEPT')
            self.assertFalse(report['output_created'])
            self.assertIs(mapping, args[2])
            self.assertIs(result, args[3])
            measure.assert_not_called()

    def test_unsafe_arrays_only_new_baseline_is_not_laundered_by_global_residual(self):
        source = _noise()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = _context(root, source, source)
            args[3]['copied_without_reencode'] = False
            args[2].update(target_time=np.array([0., 1., 2.]),
                           reference_time=np.array([0., 1.05, 2.]),
                           offset=np.array([0., .05, 0.]))
            with patch.object(stable.micro, 'measure') as measure, patch.object(stable, 'render_native_coarse') as render:
                mapping, result, report = stable.refine_stable_audio(*args, root / 'output', make_plots=False)
            self.assertEqual(report['status'], 'BASELINE_KEPT')
            self.assertFalse(report['baseline_musical_integrity']['passed'])
            self.assertFalse(report['output_created'])
            self.assertIs(mapping, args[2])
            self.assertIs(result, args[3])
            measure.assert_not_called()
            render.assert_not_called()

    def test_unresolved_native_edit_is_rejected_before_pcm_or_render(self):
        source = _noise()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = _context(root, source, source)
            args[3]['copied_without_reencode'] = False
            args[2]['native_clock_plan'] = assemble_clock_plan(
                [dict(rate=1., intercept_sec=0.), dict(rate=1., intercept_sec=.1)],
                [dict(axis='source', interval_sec=[.9, 1.1], independent_sides_verified=False)], 2., 2.)
            with patch.object(stable.micro, 'measure') as measure, patch.object(stable, 'render_native_coarse') as render:
                _, _, report = stable.refine_stable_audio(*args, root / 'output', make_plots=False)
            self.assertEqual(report['status'], 'BASELINE_KEPT')
            self.assertFalse(report['baseline_musical_integrity']['passed'])
            measure.assert_not_called()
            render.assert_not_called()

    def test_original_baseline_cannot_claim_nonidentity_sampling_map(self):
        source = _noise()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = _context(root, source, source)
            args[2]['reference_time'] += .01
            args[2]['offset'] += .01
            with patch.object(stable.micro, 'measure') as measure:
                _, _, report = stable.refine_stable_audio(*args, root / 'output', make_plots=False)
            self.assertEqual(report['status'], 'BASELINE_KEPT')
            self.assertFalse(report['baseline_musical_integrity']['passed'])
            measure.assert_not_called()


class StablePCMScheduleAndCompositionTests(unittest.TestCase):
    def test_better_timing_cannot_hide_a_correlation_loss(self):
        before = Measurement(2., 2., .006, score=.95, margin=.2, polarity=1, status='MEASURED')
        after = Measurement(2., 2.006, 0., score=.88, margin=.2, polarity=1, status='MEASURED')
        row = stable._compare(before, after, 'HOLD', .0003, Settings(),
                              predicted_reference=2.006, actual=True)
        self.assertEqual(row['status'], 'CORRELATION_REGRESSION')
        self.assertFalse(row['improved'])
        self.assertEqual(row['residual_sec'], 0.)
        self.assertEqual(row['score'], .88)

    def test_measured_holdout_conflicting_with_frozen_clock_is_not_refit(self):
        before = Measurement(2., 2., -.006, score=.95, margin=.2, polarity=1, status='MEASURED')
        after = Measurement(2., 2.006, 0., score=.98, margin=.2, polarity=1, status='MEASURED')
        row = stable._compare(before, after, 'HOLD', .0003, Settings(), predicted_reference=2.006)
        self.assertEqual(row['status'], 'CLOCK_CONTRADICTION')
        self.assertEqual(row['reference_time'], 1.994)
        self.assertFalse(row['improved'])

    def test_uniform_bounded_splits_have_disjoint_physical_support(self):
        for duration in (2., 32., 5252., 10 * 3600.):
            settings, train, hold, half_support = stable._schedule(duration, Settings())
            self.assertLessEqual(len(train), 200)
            self.assertLessEqual(len(hold), 200)
            self.assertLessEqual(settings.anchor_step, 30.)
            self.assertGreaterEqual(len(train), 3)
            self.assertGreaterEqual(len(hold), 3)
            all_times = np.sort(train + hold)
            self.assertGreater(float(np.min(np.diff(all_times))), 2 * half_support)
            self.assertGreaterEqual(all_times[0], half_support)
            self.assertLessEqual(all_times[-1], duration-half_support)
            self.assertAlmostEqual(float(np.max(np.diff(all_times))), float(np.min(np.diff(all_times))), places=8)

    def test_upstream_multi_piece_clock_is_composed_exactly_without_filling_gap(self):
        upstream = assemble_clock_plan(
            [dict(rate=.999, intercept_sec=.1), dict(rate=.999, intercept_sec=.4)],
            [dict(axis='source', interval_sec=[1.19, 1.21], point_sec=1.2,
                  decision='RAW_UNIQUE_BOUNDARY', independent_sides_verified=True)], 3., 3.5)
        source = np.array([0., .5, 1., 1.2, 1.3, 2., 3.])
        old = time_map_from_clock_plan(upstream)
        values = old.forward(source)
        coarse = dict(target_time=source, reference_time=values, offset=values-source,
                      native_clock_plan=upstream)
        original = json.dumps(upstream, sort_keys=True)
        rate, offset = 1.0002, -.006
        composed = stable._compose(coarse, rate, offset, 3.5)
        self.assertFalse(composed['native_clock_plan']['residual_pcm_actual_verified'])
        mapping = time_map_from_clock_plan(composed['native_clock_plan'])
        self.assertEqual(len(mapping.pieces), 2)
        np.testing.assert_allclose(mapping.forward(source), rate * values + offset, atol=1e-12, rtol=0.)
        gap = (mapping.pieces[0].reference[-1] + mapping.pieces[1].reference[0]) / 2.
        self.assertTrue(np.isnan(mapping.inverse([gap])[0]))
        self.assertTrue(audit_sampling_plan(mapping)['passed'])
        self.assertEqual(json.dumps(upstream, sort_keys=True), original)

    def test_arrays_only_composition_requires_complete_source_domain(self):
        partial = dict(target_time=np.array([.1, 2.]), reference_time=np.array([.2, 2.1]),
                       offset=np.array([.1, .1]))
        with self.assertRaisesRegex(ValueError, 'complete source extent'):
            stable._compose(partial, 1., -.006, 2.)


if __name__ == '__main__':
    unittest.main()
