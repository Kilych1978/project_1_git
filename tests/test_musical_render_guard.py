"""Structural musical-clock gates run before any audio candidate is created."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from clock_plan import assemble_clock_plan
from common import Progress
from render_guard import RENDER_GUARD_JSON, run_render_aware_safety_loop


def affine_map(offset=.3, rate=1., duration=90.):
    target = np.array([0., duration])
    reference = rate * target + offset
    return dict(target_time=target, reference_time=reference,
                offset=reference - target, confidence=np.ones(2))


def identity(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()


class MusicalRenderGuardTests(unittest.TestCase):
    def run_guard(self, root, mapping, *, reference_duration=90., wrong_audio=False, headroom_failure=False):
        source = root / 'original_source.wav'
        source.write_bytes(b'Original source fixture; no renderer may replace or modify these bytes.')
        before = identity(source)
        target = SimpleNamespace(path=source, duration=90., codec_name='pcm_s16le',
                                 format_name='wav', sample_rate=48000, channels=6,
                                 channel_layout='5.1', stream_index=0)
        selected = SimpleNamespace(target=target, reference=SimpleNamespace(duration=reference_duration))
        baseline_rows = [dict(target_time=30., before_selected_offset=.3,
                              before_selected_correlation=.95, feature_backend=True,
                              before_uncertainty_sec=.002, comparison_key='fixed-source-event:30')]
        audio_paths, pcm_paths, verified_paths = [], [], []

        def native_render(selected, actual_map, directory, progress, codec_plan=None):
            self.assertTrue(directory.is_dir())
            if headroom_failure:
                from pcm_core.levels import validate_pcm_block
                validate_pcm_block(np.array([[1.2]]), 'pcm_s16le')
            destination = directory / 'original_source_SYNCED.wav'
            destination.write_bytes(b'Complete private candidate; verification measures the actual file.')
            audio_paths.append(destination)
            return dict(output_path=destination, encoder='pcm_s16le', segments=[],
                        codec_plan=codec_plan or {}, render_seconds=0.)

        def verify(selected, analysis, path, directory, **kwargs):
            self.assertTrue(Path(path).is_file())
            verified_paths.append(Path(path))
            pcm = directory / 'written_first_channel.s16le'
            pcm.write_bytes(b'\x01\x00\x02\x00')
            pcm_paths.append(pcm)
            residual = .3 if Path(path) == source else (.6 if wrong_audio else 0.)
            return dict(rendered_first_channel_pcm=pcm, validation_points=[dict(
                target_time=30., after_offset=residual, after_correlation=.95,
                feature_backend=True, uncertainty_sec=.002, comparison_key='fixed-source-event:30')])

        # The array guard may make one proposal before the structural audit.
        # Its fixture result preserves the requested map so this test exercises
        # the real structural gate, not a mocked approval or changed clock.
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch('render_guard.RENDER_GUARD_MAX_PASSES', 3))
            rebuild = stack.enter_context(patch('render_guard.build_non_regressive_sync_map',
                                                return_value=(mapping, {'mode': 'fixture-preserves-map'})))
            native = stack.enter_context(patch('coarse_native_render.render_native_coarse', side_effect=native_render))
            legacy = stack.enter_context(patch('render_guard.render_target_with_sync_map',
                                               side_effect=AssertionError('Segmented renderer must never run.')))
            apply = stack.enter_context(patch('render_guard.build_apply_map',
                                              side_effect=AssertionError('Legacy apply map must never be built.')))
            verification = stack.enter_context(patch('render_guard.verify_rendered_sync', side_effect=verify))
            stack.enter_context(patch('render_guard.compare_micro_rendered_against_original', return_value={}))
            result = run_render_aware_safety_loop(
                selected, {}, mapping, mapping, baseline_rows, [], root / 'result', {}, Progress())
        self.assertEqual(identity(source), before)
        legacy.assert_not_called()
        apply.assert_not_called()
        return SimpleNamespace(result=result, source=source, native=native, rebuild=rebuild,
                               verify=verification, audio_paths=audio_paths, pcm_paths=pcm_paths,
                               verified_paths=verified_paths, output=root / 'result')

    def assert_saved_audit(self, fixture, *, passed):
        _, _, report, _ = fixture.result
        audit = report['musical_integrity']
        self.assertIs(audit['passed'], passed)
        self.assertTrue(audit['status'])
        self.assertTrue(audit['reason'])
        self.assertIs(audit['alignment_verified'], False)
        self.assertIs(report['musical_integrity_rejected'], not passed)
        saved = json.loads((fixture.output / RENDER_GUARD_JSON).read_text(encoding='utf-8'))
        self.assertEqual(saved['musical_integrity'], audit)
        self.assertEqual(saved['musical_integrity_rejected'], not passed)
        return report, audit

    def assert_retained_source(self, fixture):
        final_map, render, report, comparison = fixture.result
        self.assertEqual(render['output_path'], fixture.source)
        self.assertEqual(render['encoder'], 'copy')
        self.assertTrue(render['copied_without_reencode'])
        self.assertTrue(render['uses_original_directly'])
        self.assertFalse(render['output_created'])
        self.assertFalse(report['output_created'])
        self.assertTrue(report['fallback_to_baseline'])
        self.assertEqual(report['render_output'], str(fixture.source))
        self.assertEqual(fixture.verified_paths[-1], fixture.source)
        self.assertTrue(Path(render['verified_first_channel_pcm']).is_file())
        np.testing.assert_array_equal(final_map['offset'], 0.)
        self.assertFalse(list(fixture.output.rglob('*.wav')))
        self.assertEqual(comparison['regression_count'], 0)

    def test_stable_arrays_use_native_without_coarse_evidence_and_save_limited_audit(self):
        for offset, rate in ((.3, .999), (.0005, 1.)):
            with self.subTest(offset=offset), tempfile.TemporaryDirectory() as temp:
                proposed = affine_map(offset, rate)
                fixture = self.run_guard(Path(temp), proposed)
                fixture.native.assert_called_once()
                self.assertLessEqual(fixture.rebuild.call_count, 1)
                self.assertEqual(fixture.verify.call_count, 1)
                self.assertEqual(fixture.verified_paths[0], fixture.audio_paths[0])
                final_map, render, _, comparison = fixture.result
                self.assertTrue(render['output_path'].is_file())
                np.testing.assert_allclose(final_map['offset'], proposed['offset'])
                report, audit = self.assert_saved_audit(fixture, passed=True)
                self.assertTrue(report['passed'])
                self.assertTrue(report['output_created'])
                self.assertEqual(comparison['improvement_count'], 1)
                self.assertEqual(report['pass_records'][0]['musical_integrity'], audit)
                self.assertFalse(audit['ideal_audio_quality_guaranteed'])

    def test_exact_piece_plan_is_preserved_without_legacy_gate_or_gap_interpolation(self):
        plan = assemble_clock_plan(
            [dict(rate=1., intercept_sec=0.), dict(rate=1., intercept_sec=.5)],
            [dict(axis='source', point_sec=45., interval_sec=[44.999, 45.001],
                  independent_sides_verified=True, decision='RAW_UNIQUE_BOUNDARY')], 90., 90.5)
        mapping = dict(target_time=np.array([0., 44., 45., 46., 90.]),
                       reference_time=np.array([0., 44., 45., 46.5, 90.5]),
                       offset=np.array([0., 0., 0., .5, .5]), native_clock_plan=plan)
        original_plan = copy.deepcopy(plan)
        with tempfile.TemporaryDirectory() as temp:
            fixture = self.run_guard(Path(temp), mapping, reference_duration=90.5)
            fixture.native.assert_called_once()
            fixture.rebuild.assert_not_called()
            sent_map = fixture.native.call_args.args[1]
            self.assertEqual(sent_map['native_clock_plan'], original_plan)
            self.assertEqual(plan, original_plan)
            self.assertEqual(fixture.result[0]['native_clock_plan'], original_plan)
            report, audit = self.assert_saved_audit(fixture, passed=True)
            self.assertTrue(report['output_created'])
            self.assertEqual(len(audit['per_piece_clock']), 2)
            self.assertAlmostEqual(audit['gaps'][0]['reference_gap_sec'], .5)
            self.assertFalse(audit['branching'])

    def test_variable_array_clock_is_rejected_before_pass_directory_or_audio(self):
        mapping = dict(target_time=np.array([0., 45., 90.]),
                       reference_time=np.array([.3, 45.4, 90.3]),
                       offset=np.array([.3, .4, .3]))
        with tempfile.TemporaryDirectory() as temp:
            fixture = self.run_guard(Path(temp), mapping)
            fixture.native.assert_not_called()
            self.assertEqual(fixture.verify.call_count, 1)
            self.assertFalse(list((fixture.output / '_render_guard').glob('pass_*')))
            self.assert_retained_source(fixture)
            _, audit = self.assert_saved_audit(fixture, passed=False)
            self.assertEqual(audit['status'], 'UNVERIFIED_VARIABLE_CLOCK')

    def test_expected_headroom_rejection_keeps_original_and_records_cause(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = self.run_guard(Path(temp), affine_map(), headroom_failure=True)
            self.assert_retained_source(fixture)
            fixture.native.assert_called_once()
            self.assertEqual(fixture.verify.call_count, 1)
            report = fixture.result[2]
            self.assertEqual(report['pass_records'][0]['selection_reason'], 'PCM_HEADROOM_REJECTED')
            self.assertEqual(report['pass_records'][0]['headroom_check']['out_of_range_values'], 1)
            self.assertEqual(report['pass_records'][0]['headroom_check']['status'], 'PCM_HEADROOM_EXCEEDED')

    def test_zero_nominal_offsets_do_not_override_nonzero_exact_sampling_clock(self):
        plan = assemble_clock_plan([dict(rate=1., intercept_sec=.3)], [], 90., 90.)
        mapping = {**affine_map(0.), 'native_clock_plan': plan}
        with tempfile.TemporaryDirectory() as temp:
            fixture = self.run_guard(Path(temp), mapping)
            fixture.native.assert_called_once()
            fixture.rebuild.assert_not_called()
            self.assertEqual(fixture.native.call_args.args[1]['native_clock_plan'], plan)
            self.assertNotEqual(fixture.result[1]['output_path'], fixture.source)
            report, audit = self.assert_saved_audit(fixture, passed=True)
            self.assertTrue(report['output_created'])
            self.assertFalse(report['fallback_to_baseline'])
            self.assertAlmostEqual(audit['per_piece_clock'][0]['intercept_sec'], .3)

    def test_invalid_exact_plans_never_fall_back_to_renderable_legacy_arrays(self):
        ready = assemble_clock_plan([dict(rate=1., intercept_sec=.3)], [], 90., 90.)
        unresolved = assemble_clock_plan(
            [dict(rate=1., intercept_sec=0.), dict(rate=1., intercept_sec=.3)],
            [dict(axis='source', point_sec=None, interval_sec=[44.999, 45.001],
                  independent_sides_verified=True, decision='RAW_UNIQUE_BOUNDARY')], 90., 90.)
        wrong_source = assemble_clock_plan([dict(rate=1., intercept_sec=.3)], [], 91., 90.)
        wrong_reference = assemble_clock_plan([dict(rate=1., intercept_sec=.3)], [], 90., 91.)
        hidden = copy.deepcopy(ready)
        hidden['mapping']['pieces'][0]['corrections'] = [
            dict(target=[0., 90.], delta=[0., 0.], derivative=[.002, -.002])]
        unsupported = copy.deepcopy(ready)
        unsupported['mapping'] = dict(representation='external_unknown_sampler',
                                      pieces=copy.deepcopy(ready['mapping']['pieces']))
        for name, plan in (('unresolved', unresolved), ('wrong_source_duration', wrong_source),
                           ('wrong_reference_duration', wrong_reference), ('hidden_curve', hidden),
                           ('unsupported_sampler', unsupported)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                mapping = {**affine_map(), 'native_clock_plan': plan}
                fixture = self.run_guard(Path(temp), mapping)
                fixture.native.assert_not_called()
                fixture.rebuild.assert_not_called()
                self.assertFalse(list((fixture.output / '_render_guard').glob('pass_*')))
                self.assert_retained_source(fixture)
                self.assert_saved_audit(fixture, passed=False)

    def test_actual_regression_aborts_stable_plan_once_and_reverifies_untouched_source(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = self.run_guard(Path(temp), affine_map(), wrong_audio=True)
            fixture.native.assert_called_once()
            self.assertLessEqual(fixture.rebuild.call_count, 1)
            self.assertEqual(fixture.verify.call_count, 2)
            self.assertEqual(fixture.verified_paths, [fixture.audio_paths[0], fixture.source])
            self.assertFalse(fixture.audio_paths[0].exists())
            self.assertFalse(fixture.pcm_paths[0].exists())
            self.assertEqual(len(list((fixture.output / '_render_guard').glob('pass_*'))), 1)
            self.assert_retained_source(fixture)
            report, audit = self.assert_saved_audit(fixture, passed=True)
            # A structurally stable clock can fail actual-output verification.
            # Keep that distinction rather than certifying the rejected audio.
            self.assertTrue(report['fallback_to_baseline'])
            self.assertEqual(report['pass_records'][0]['comparison']['regression_count'], 1)
            self.assertEqual(report['pass_records'][0]['musical_integrity'], audit)
            self.assertEqual(report['quarantine_centers'], [])


if __name__ == '__main__':
    unittest.main()
