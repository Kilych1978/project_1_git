"""Synthetic native Piece-routing checks, not a full-track quality certificate."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
import wave

import numpy as np

from clock_plan import assemble_clock_plan, time_map_from_clock_plan
from coarse_native_render import render_native_coarse
from musical_integrity import audit_sampling_plan
from scanner import probe_audio_file
from tests.helpers import SR, write_audio


FREQUENCIES = np.array([173., 307., 479., 661., 887., 1153.])
AMPLITUDES = .09 + .012 * np.arange(6)
PHASES = np.arange(6) * np.pi / 11


def tones(times):
    times = np.asarray(times, dtype=np.float64)
    return AMPLITUDES * np.sin(2 * np.pi * times[:, None] * FREQUENCIES + PHASES)


def boundary(axis, point):
    return dict(axis=axis, point_sec=point, interval_sec=[point - .001, point + .001],
                independent_sides_verified=True, decision='RAW_UNIQUE_BOUNDARY')


def identity(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()


def read_s16(path):
    # Independent FFmpeg decode preserves six physical channels without pan or -ac.
    result = subprocess.run(
        ['ffmpeg', '-v', 'error', '-nostdin', '-i', str(path), '-map', '0:a:0',
         '-c:a', 'pcm_s16le', '-f', 's16le', 'pipe:1'],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return np.frombuffer(result.stdout, dtype='<i2').reshape(-1, 6)


def selected_source(root, duration, reference_duration, *, omitted_marker=None):
    times = np.arange(round(duration * SR)) / SR
    values = tones(times)
    if omitted_marker is not None:
        low, high = omitted_marker
        inside = (times >= low) & (times < high)
        # Each omitted channel carries a different, strong tone. Exact retained
        # PCM equality must exclude every marker sample, including cut edges.
        marker_frequencies = 2203 + 211 * np.arange(6)
        values[inside] = .27 * np.sin(2 * np.pi * times[inside, None] * marker_frequencies + .71)
    path = root / 'synthetic_six_channel_source.wav'
    write_audio(path, values, layout='5.1', codec='pcm_s16le')
    info = probe_audio_file(path)
    if info is None:
        raise RuntimeError('FFprobe did not read the synthetic source.')
    return SimpleNamespace(target=info, reference=SimpleNamespace(duration=reference_duration))


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),
                     'Native PCM checks require real FFmpeg and FFprobe')
class ClockPlanRenderTests(unittest.TestCase):
    def assert_stable_proposal(self, plan):
        report = audit_sampling_plan(time_map_from_clock_plan(plan))
        self.assertTrue(report['passed'], report)
        self.assertEqual(report['status'], 'STABLE_AFFINE_CLOCKS')
        self.assertFalse(report['branching'])
        self.assertTrue(all(piece['rate_variation'] < 1e-12 for piece in report['per_piece_clock']))
        # The structural audit alone does not certify the movie, edit evidence,
        # source quality, or the final output's audible quality.
        for key in ('alignment_verified', 'edit_boundaries_verified',
                    'source_audio_quality_verified', 'ideal_audio_quality_guaranteed'):
            self.assertIs(report[key], False)
        self.assertIs(plan['actual_output_verified'], False)

    def assert_native_contract(self, result, selected, plan, before):
        output = probe_audio_file(result['output_path'])
        self.assertEqual((output.codec_name, output.sample_format, output.sample_rate,
                          output.channels, output.channel_layout),
                         ('pcm_s16le', 's16', SR, 6, '5.1'))
        self.assertEqual(result['encoder'], 'pcm_s16le')
        with wave.open(str(result['output_path']), 'rb') as wav:
            self.assertEqual((wav.getsampwidth(), wav.getnchannels(), wav.getframerate(), wav.getnframes()),
                             (2, 6, SR, round(selected.reference.duration * SR)))
        samples = read_s16(result['output_path'])
        self.assertEqual(samples.shape, (round(selected.reference.duration * SR), 6))
        self.assertEqual(identity(selected.target.path), before)
        self.assertEqual(len(result['segments']), len(plan['mapping']['pieces']))
        self.assertTrue(all(segment['mapping_error'] == 0. for segment in result['segments']))
        report = json.loads(result['report_path'].read_text(encoding='utf-8'))
        self.assertEqual(report['native_clock_plan'], plan)
        self.assertEqual(report['sample_frames'], len(samples))
        self.assertTrue(report['source_unchanged'])
        self.assertFalse(list(result['output_path'].parent.rglob('target_multichannel.f32')))
        return samples

    def test_positive_reference_gap_is_exact_silence_with_no_cloning_or_crossfade(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            duration, cut, gap = 1.5, .5, .125
            selected = selected_source(root, duration, duration + gap)
            before = identity(selected.target.path)
            source_pcm = read_s16(selected.target.path)
            plan = assemble_clock_plan(
                [dict(rate=1., intercept_sec=0.), dict(rate=1., intercept_sec=gap)],
                [boundary('source', cut)], duration, duration + gap)
            self.assert_stable_proposal(plan)
            result = render_native_coarse(selected, {'native_clock_plan': plan}, root / 'render', None)
            actual = self.assert_native_contract(result, selected, plan, before)
            cut_frame, gap_frames = round(cut * SR), round(gap * SR)
            expected = np.concatenate((source_pcm[:cut_frame],
                                       np.zeros((gap_frames, 6), dtype='<i2'), source_pcm[cut_frame:]))
            # Whole-output equality includes both exact edit edges, every
            # channel, and all neighboring notes; no overlap-add can hide here.
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(actual[cut_frame:cut_frame + gap_frames], 0)

    def test_negative_offset_edit_omits_source_marker_without_ola_or_neighbour_clone(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            duration, cut, omitted = 1.75, .5, .25
            selected = selected_source(root, duration, duration - omitted,
                                       omitted_marker=(cut, cut + omitted))
            before = identity(selected.target.path)
            source_pcm = read_s16(selected.target.path)
            plan = assemble_clock_plan(
                [dict(rate=1., intercept_sec=0.), dict(rate=1., intercept_sec=-omitted)],
                [boundary('reference', cut)], duration, duration - omitted)
            self.assert_stable_proposal(plan)
            result = render_native_coarse(selected, {'native_clock_plan': plan}, root / 'render', None)
            actual = self.assert_native_contract(result, selected, plan, before)
            expected = np.concatenate((source_pcm[:round(cut * SR)],
                                       source_pcm[round((cut + omitted) * SR):]))
            np.testing.assert_array_equal(actual, expected)
            self.assertAlmostEqual(plan['edit_regions'][0]['source_omitted_sec'], omitted)
            self.assertEqual(plan['edit_regions'][0]['reference_without_source_sec'], 0.)

    def test_fractional_constant_clocks_follow_analytic_pure_tones_outside_edits(self):
        rate, duration, first_offset, point, shift = .999, 1.5, .03125, .625, .125
        for axis, offset_change in (('source', shift), ('reference', -shift)):
            with self.subTest(axis=axis), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                reference_duration = 1.8
                selected = selected_source(root, duration, reference_duration)
                before = identity(selected.target.path)
                second_offset = first_offset + offset_change
                plan = assemble_clock_plan(
                    [dict(rate=rate, intercept_sec=first_offset),
                     dict(rate=rate, intercept_sec=second_offset)],
                    [boundary(axis, point)], duration, reference_duration)
                self.assert_stable_proposal(plan)
                result = render_native_coarse(selected, {'native_clock_plan': plan}, root / 'render', None)
                actual = self.assert_native_contract(result, selected, plan, before)
                times = np.arange(len(actual)) / SR
                # Compute the expected routing from the fixture clocks, never
                # through the production map's inverse/interpolator.
                if axis == 'source':
                    left_end = rate * point + first_offset
                    right_begin = rate * point + second_offset
                else:
                    left_end = right_begin = point
                final_end = rate * duration + second_offset
                domains = ((first_offset, left_end, first_offset),
                           (right_begin, final_end, second_offset))
                for begin, end, offset in domains:
                    interior = (times >= begin + .01) & (times < end - .01)
                    self.assertGreater(np.count_nonzero(interior), SR // 4)
                    source_times = (times[interior] - offset) / rate
                    # Three S16 steps cover source/output quantization and the
                    # existing finite Lanczos kernel for these low pure tones.
                    np.testing.assert_allclose(actual[interior].astype(float) / 32768.,
                                               tones(source_times), atol=3 / 32768., rtol=0.)
                silence = ((times < first_offset) | (times >= final_end)
                           | ((times >= left_end) & (times < right_begin)))
                np.testing.assert_array_equal(actual[silence], 0)
                if axis == 'source':
                    self.assertGreater(np.count_nonzero((times >= left_end) & (times < right_begin)), 1000)

    def test_unresolved_and_wrong_duration_plans_are_rejected_before_any_new_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = selected_source(root, 1.5, 1.5)
            before = identity(selected.target.path)
            unresolved = assemble_clock_plan(
                [dict(rate=1., intercept_sec=0.), dict(rate=1., intercept_sec=.1)],
                [{**boundary('source', .5), 'point_sec': None}], 1.5, 1.5)
            wrong_source = assemble_clock_plan([dict(rate=1., intercept_sec=0.)], [], 1.6, 1.5)
            wrong_reference = assemble_clock_plan([dict(rate=1., intercept_sec=0.)], [], 1.5, 1.6)
            initial_files = set(root.iterdir())
            for name, plan in (('unresolved', unresolved), ('wrong_source', wrong_source),
                               ('wrong_reference', wrong_reference)):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    render_native_coarse(selected, {'native_clock_plan': plan}, root / name, None)
                self.assertEqual(set(root.iterdir()), initial_files)
                self.assertEqual(identity(selected.target.path), before)

    def test_hidden_curves_or_overlap_layers_cannot_fall_back_to_legacy_map(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = selected_source(root, 1.5, 1.5)
            before = identity(selected.target.path)
            plan = assemble_clock_plan([dict(rate=1., intercept_sec=0.)], [], 1.5, 1.5)
            hidden_hermite = copy.deepcopy(plan)
            hidden_hermite['mapping']['pieces'][0]['corrections'] = [
                dict(target=[0., 1.5], delta=[0., 0.], derivative=[.002, -.002])]
            bowed_knots = copy.deepcopy(plan)
            bowed_knots['mapping']['pieces'][0].update(target=[0., .75, 1.5], reference=[0., .751, 1.5])
            overlap = copy.deepcopy(plan)
            overlap['mapping'] = dict(
                representation='pcm_overlap_add', base=copy.deepcopy(plan['mapping']),
                sampling_layers=[dict(reference=[.3, .5, .7], weight=[0., .5, 0.], rate=1., offset=.003)])
            initial_files = set(root.iterdir())
            for name, bad in (('hidden_hermite', hidden_hermite), ('bowed_knots', bowed_knots),
                              ('overlap', overlap)):
                # A valid legacy map must never rescue a rejected exact plan.
                sync_map = dict(native_clock_plan=bad, target_time=[0., 1.5],
                                reference_time=[0., 1.5], offset=[0., 0.])
                with self.subTest(name=name), self.assertRaises(ValueError):
                    render_native_coarse(selected, sync_map, root / name, None)
                self.assertEqual(set(root.iterdir()), initial_files)
                self.assertEqual(identity(selected.target.path), before)


if __name__ == '__main__':
    unittest.main()
