"""Physical mixed-channel onset proposals still need the real native/audio guards.

These checks certify fixture event timing within onset uncertainty, not raw
sample precision or arbitrary movie edits. No acceptance guard is mocked.
"""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve, firwin

from analyzer import build_envelope_from_pcm, decode_first_channel_stream
from clock_plan import assemble_clock_plan
from coarse_evidence import CoarseEvidence
from coarse_features import build_features_file
from coarse_native_render import render_native_coarse
from coarse_pcm_guard import PCMProtectedEvidence
from common import Progress
from onset_clock import measure_onset_clock
from render_guard import run_render_aware_safety_loop
from safety import assess_safe_validation, build_zero_sync_map
from scanner import probe_audio_file
from tests.helpers import read_audio, write_audio


_SR = 12000
_DURATION = 72.
_RATE = 1.0013
_INTERCEPT = .071
_LAYOUT = ['FL', 'FR', 'FC', 'LFE', 'SL', 'SR']


def _eq(audio, low=None, high=None):
    cut = high if low is None else low if high is None else [low, high]
    taps = firwin(63, cut, pass_zero=low is None, fs=_SR)
    return fftconvolve(audio, taps, mode='same').astype(np.float32)


def _events(seed, *, regular=False):
    rng = np.random.default_rng(seed)
    samples = np.zeros(round(_DURATION * _SR), np.float32)
    if regular:
        events = np.arange(.5, _DURATION - .5, .23) + rng.uniform(-.045, .045, 309)
    else:
        events = .5 + np.cumsum(rng.uniform(.11, .38, 400))
        events = events[events < _DURATION - .5]
    for event in events:
        length = round(rng.uniform(.025, .075) * _SR)
        time = np.arange(length) / _SR
        envelope = np.minimum(time / .0018, 1.) * np.exp(-time / rng.uniform(.009, .025))
        frequency = rng.uniform(350., 4800.)
        chirp = np.sin(2 * np.pi * (frequency * time + rng.uniform(-4500, 4500) * time * time))
        attack = (.6 * rng.normal(size=length) + .4 * chirp) * envelope * rng.uniform(*((.12, .24) if regular else (.05, .30)))
        start = round(event * _SR)
        samples[start:start + length] += attack.astype(np.float32)
    return samples, events


def _physical_pair(*, edited=False, regular=False):
    common, events = _events(34891, regular=regular)
    other, _ = _events(78124, regular=regular)
    time = np.arange(len(common)) / _SR
    rng = np.random.default_rng(992)
    voice = (.006 * np.sin(2 * np.pi * (190 * time + 1.1 * np.sin(.7 * time)))
             + .003 * rng.normal(size=len(time))).astype(np.float32)
    reference = np.stack([
        common + voice * .15,
        -.7 * _eq(common, 250, 5200) + voice * .2,
        voice + other * .15,
        _eq(common, high=180) * .5,
        other * .2 + voice * .2,
        _eq(common, 1100, 5000) * .8 + voice * .1,
    ], axis=1).astype(np.float32)
    reference_positions = _RATE * time + _INTERCEPT
    if edited:
        reference_positions[time >= 36.] -= .25
    warped = np.interp(reference_positions, time, common, left=0., right=0.).astype(np.float32)
    target = -.63 * _eq(warped, 400, 5100)
    target += (.0011 * rng.normal(size=len(time))
               + .002 * np.sin(2 * np.pi * (241 * time + .7 * np.cos(.9 * time)))).astype(np.float32)
    return reference, np.repeat(target[:, None], 2, axis=1), common, events


def _identity(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()


def _map_from_onset(result):
    clock = result['clock']
    plan = assemble_clock_plan([
        dict(rate=clock['rate'], intercept_sec=clock['absolute_intercept'])], [], _DURATION, _DURATION)
    target = np.array([0., _DURATION])
    reference = clock['rate'] * target + clock['absolute_intercept']
    return dict(target_time=target, reference_time=reference, offset=reference - target,
                native_clock_plan=plan, evidence_kind='onset_shared_component_clock')


def _event_lag(reference, actual, event):
    # Independent short-time energy comparison at a fixed known REF event.
    # The selected local event and the energy projection never depend on a map.
    first, last = round((event - .035) * _SR), round((event + .115) * _SR)
    source = uniform_filter1d(np.asarray(reference[first:last], float) ** 2, 25)
    output = uniform_filter1d(np.asarray(actual[first:last], float) ** 2, 25)
    source -= source.mean()
    output -= output.mean()
    curve = np.correlate(output, source, mode='full')
    lags = np.arange(-len(source) + 1, len(source))
    allowed = abs(lags) <= round(.025 * _SR)
    return lags[allowed][np.argmax(curve[allowed])] / _SR


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),
                     'Real audio integration requires FFmpeg and FFprobe')
class OnsetNativeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.reference, cls.target, cls.common, cls.events = _physical_pair()
        cls.onset = measure_onset_clock(
            cls.reference, cls.target, _SR, 15., 15.,
            reference_layout=_LAYOUT, target_layout=['FL', 'FR'])
        cls.mapping = _map_from_onset(cls.onset)
        write_audio(cls.root / 'reference.wav', cls.reference, rate=_SR, layout='5.1')
        write_audio(cls.root / 'target.wav', cls.target, rate=_SR, layout='stereo')
        cls.selected = SimpleNamespace(reference=probe_audio_file(cls.root / 'reference.wav'),
                                       target=probe_audio_file(cls.root / 'target.wav'))
        cls.before = {role: _identity(getattr(cls.selected, role).path) for role in ('reference', 'target')}
        cls.analysis, cls.guard = cls._analysis(cls.selected, cls.root / 'analysis')
        cls.source_rows = cls.guard.validate(cls.mapping, _DURATION, interval_sec=30.)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, 'guard'):
            cls.guard.close()
        cls.temp.cleanup()

    @classmethod
    def _analysis(cls, selected, root):
        root.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            banks = [build_features_file(getattr(selected, role), root / role)
                     for role in ('reference', 'target')]
            paths = []
            for role in ('reference', 'target'):
                path = root / (role + '.pcm')
                decode_first_channel_stream(getattr(selected, role), path, Progress(), 0., 100.)
                paths.append(path)
            envelope = build_envelope_from_pcm(paths[0], Progress(), 0., 100.)
        evidence = PCMProtectedEvidence(CoarseEvidence(*banks, search_radius=.6), *paths)
        return dict(reference_envelope=envelope, reference_pcm=paths[0], target_pcm=paths[1],
                    coarse_evidence=evidence), evidence

    def _dispatch(self, name, mapping, rows=None, analysis=None, selected=None, initial=None):
        directory = self.root / name
        directory.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            return run_render_aware_safety_loop(
                selected or self.selected, analysis or self.analysis, mapping,
                mapping if initial is None else initial,
                self.source_rows if rows is None else rows, [], directory, {}, Progress())

    def assert_sources_unchanged(self):
        for role, before in self.before.items():
            self.assertEqual(_identity(getattr(self.selected, role).path), before)

    def test_one_onset_clock_passes_real_source_and_written_file_guards(self):
        self.assertTrue(self.onset['supported'], self.onset.to_dict())
        self.assertFalse(self.onset['raw_clock_proven'])
        self.assertFalse(self.onset['render_authorized'])
        self.assertFalse(self.mapping['native_clock_plan']['actual_output_verified'])
        source = assess_safe_validation(self.source_rows)
        self.assertTrue(source['passed'], source)
        self.assertGreater(source['improved_count'], 5, source)
        known = [row for row in self.source_rows if row.get('source_event_known')]
        self.assertGreaterEqual(len(known), 8)
        final_map, rendered, report, comparison = self._dispatch('positive', self.mapping)
        self.assertTrue(report['output_created'], report)
        self.assertFalse(report['fallback_to_baseline'], report)
        self.assertEqual(report['audio_render_attempts'], 1)
        self.assertTrue(report['passed'], report)
        self.assertEqual(comparison['regression_count'], 0)
        self.assertGreaterEqual(comparison['improvement_count'], 8)
        self.assertEqual(final_map['native_clock_plan'], self.mapping['native_clock_plan'])
        info, actual = read_audio(rendered['output_path'])
        self.assertEqual((info.sample_rate, info.channels), (_SR, 2))
        self.assertEqual(len(actual), round(_DURATION * _SR))
        # A mono source represented by two physical channels remains dual mono.
        np.testing.assert_array_equal(actual[:, 0], actual[:, 1])
        self.assertLess(np.max(abs(actual)), .9)
        event_lags = []
        for fixed_reference in (8., 16., 24., 40., 48., 56., 64.):
            event = min(self.events, key=lambda value: abs(value - fixed_reference))
            event_lags.append(_event_lag(self.common, actual[:, 0], event))
        self.assertLessEqual(max(abs(value) for value in event_lags), .012, event_lags)
        # Native sampling selects one source position. Independently check a
        # bandlimited copy at that position; a delayed duplicate/echo changes it.
        native_time = np.arange(len(actual)) / _SR
        clock = self.mapping['native_clock_plan']['clocks'][0]
        positions = (native_time - clock['intercept_sec']) / clock['rate']
        expected = np.interp(positions, native_time, self.target[:, 0], left=0., right=0.)
        # Linear interpolation is only a quality oracle here. Lanczos retains
        # extra high-frequency energy, so compare after a fixed low-pass filter.
        expected_low = _eq(expected, high=1800)
        actual_low = _eq(actual[:, 0], high=1800)
        interior = (positions > .02) & (positions < _DURATION - .02)
        self.assertLess(np.sqrt(np.mean((actual_low[interior] - expected_low[interior]) ** 2)), .0015)
        self.assert_sources_unchanged()

    def test_an_edit_contradicts_the_first_regional_clock_and_retains_source(self):
        reference, target, _common, _events_ = _physical_pair(edited=True)
        onset = measure_onset_clock(reference, target, _SR, 15., 15.,
                                    reference_layout=_LAYOUT, target_layout=['FL', 'FR'])
        self.assertTrue(onset['supported'], onset.to_dict())
        mapping = _map_from_onset(onset)
        target_path = self.root / 'edited_target.wav'
        write_audio(target_path, target, rate=_SR, layout='stereo')
        selected = SimpleNamespace(reference=self.selected.reference, target=probe_audio_file(target_path))
        before = _identity(target_path)
        analysis, guard = self._analysis(selected, self.root / 'edited_analysis')
        try:
            rows = guard.validate(mapping, _DURATION, interval_sec=30.)
            source = assess_safe_validation(rows)
            self.assertFalse(source['passed'], source)
            self.assertGreater(source['worsened_count'], 2, source)
            # The real shell retains the source after this source-level veto.
            _final, rendered, report, _comparison = self._dispatch(
                'edited', mapping, rows, analysis, selected, initial=build_zero_sync_map(_DURATION))
            self.assertEqual(report['audio_render_attempts'], 0)
            self.assertFalse(report['output_created'])
            self.assertEqual(rendered['output_path'], target_path)
            self.assertEqual(_identity(target_path), before)
        finally:
            guard.close()
        self.assert_sources_unchanged()

    def test_regular_attack_repeatability_loss_rejects_onset_and_true_clocks(self):
        # A feature matcher can lose its unique-peak margin even for the true
        # rendered clock. Preserve this realistic limitation as a fail-closed
        # case; source support cannot replace actual-file evidence.
        reference, target, common, events = _physical_pair(regular=True)
        onset = measure_onset_clock(reference, target, _SR, 15., 15.,
                                    reference_layout=_LAYOUT, target_layout=['FL', 'FR'])
        self.assertTrue(onset['supported'], onset.to_dict())
        for role, values, layout in [('reference', reference, '5.1'),
                                     ('target', target, 'stereo')]:
            write_audio(self.root / ('regular_' + role + '.wav'), values, rate=_SR, layout=layout)
        selected = SimpleNamespace(
            reference=probe_audio_file(self.root / 'regular_reference.wav'),
            target=probe_audio_file(self.root / 'regular_target.wav'))
        before = [_identity(getattr(selected, role).path) for role in ('reference', 'target')]
        analysis, guard = self._analysis(selected, self.root / 'regular_analysis')
        candidate = _map_from_onset(onset)
        truth = copy.deepcopy(candidate)
        truth['native_clock_plan'] = assemble_clock_plan([
            dict(rate=_RATE, intercept_sec=_INTERCEPT)], [], _DURATION, _DURATION)
        truth['reference_time'] = _RATE * truth['target_time'] + _INTERCEPT
        truth['offset'] = truth['reference_time'] - truth['target_time']
        written = {}
        real_native = render_native_coarse

        def capture_written_file(selected, mapping, directory, progress, codec_plan=None):
            result = real_native(selected, mapping, directory, progress, codec_plan=codec_plan)
            written['actual'] = read_audio(result['output_path'])[1]
            return result

        try:
            for name, mapping in [('regular_onset', candidate), ('regular_truth', truth)]:
                with self.subTest(clock=name):
                    rows = guard.validate(mapping, _DURATION, interval_sec=30.)
                    self.assertTrue(assess_safe_validation(rows)['passed'])
                    with patch('coarse_native_render.render_native_coarse', side_effect=capture_written_file):
                        _final, rendered, report, _comparison = self._dispatch(
                            name, mapping, rows, analysis, selected)
                    checked = report['pass_records'][0]['comparison']
                    self.assertEqual((checked['considered_points'], checked['improvement_count'],
                                      checked['regression_count']), (10, 9, 1))
                    self.assertTrue(checked['regressions'][0]['verification_lost'])
                    self.assertTrue(report['fallback_to_baseline'])
                    self.assertFalse(report['output_created'])
                    self.assertEqual(rendered['output_path'], selected.target.path)
                    details = json.loads((self.root / name / '_render_guard' / 'pass_1' /
                                          'FINAL_RENDER_VALIDATION.json').read_text())
                    lost = [row for row in details['validation_points']
                            if row.get('feature_verification_lost')]
                    self.assertEqual(len(lost), 1)
                    row = lost[0]
                    self.assertEqual(row['reference_time'], 66.)
                    self.assertEqual(row['feature_status'], 'UNVERIFIABLE')
                    self.assertEqual(row['feature_reason'], 'No reliable common spectral events.')
                    self.assertGreater(row['before_selected_correlation'], .96)
                    self.assertEqual(sum(p['passes_peak_gate'] for p in row['probes']), 2)
                    original = next(item for item in rows if item['comparison_key'] == row['comparison_key'])
                    self.assertEqual(row['frozen_selection'], original['frozen_selection'])
                    self.assertEqual(row['feature_normalization'], original['feature_normalization'])
                    self.assertFalse(list((self.root / name).rglob('*.wav')))
                    if name == 'regular_truth':
                        # Read the real file before the failed guard deletes it.
                        # Known correct timing still cannot waive lost evidence.
                        actual = written['actual']
                        np.testing.assert_array_equal(actual[:, 0], actual[:, 1])
                        lags = [_event_lag(common, actual[:, 0], min(events, key=lambda t: abs(t - query)))
                                for query in (8., 16., 24., 40., 48., 56., 64.)]
                        self.assertLessEqual(max(abs(value) for value in lags), .012, lags)
            for role, identity in zip(('reference', 'target'), before):
                self.assertEqual(_identity(getattr(selected, role).path), identity)
        finally:
            guard.close()
        self.assert_sources_unchanged()

    def test_actual_wrong_clock_is_rejected_and_its_file_removed(self):
        real_native = render_native_coarse
        wrong = copy.deepcopy(self.mapping)
        wrong['native_clock_plan'] = assemble_clock_plan([
            dict(rate=_RATE, intercept_sec=.34)], [], _DURATION, _DURATION)
        wrong['reference_time'] = _RATE * wrong['target_time'] + .34
        wrong['offset'] = wrong['reference_time'] - wrong['target_time']

        def wrong_written_file(selected, mapping, directory, progress, codec_plan=None):
            return real_native(selected, wrong, directory, progress, codec_plan=codec_plan)

        with patch('coarse_native_render.render_native_coarse', side_effect=wrong_written_file):
            _final, rendered, report, _comparison = self._dispatch('wrong_actual', self.mapping)
        self.assertEqual(report['audio_render_attempts'], 1)
        self.assertTrue(report['fallback_to_baseline'])
        self.assertFalse(report['output_created'])
        self.assertGreater(report['pass_records'][0]['comparison']['regression_count'], 5)
        self.assertEqual(rendered['output_path'], self.selected.target.path)
        self.assertFalse(list((self.root / 'wrong_actual').rglob('*.wav')))
        self.assert_sources_unchanged()

    def test_time_varying_or_unresolved_clock_never_starts_native_render(self):
        times = np.array([0., 24., 48., _DURATION])
        offsets = np.array([.071, .10, .19, .20])
        curved = dict(target_time=times, reference_time=times + offsets, offset=offsets)
        unresolved = copy.deepcopy(self.mapping)
        unresolved['native_clock_plan']['unresolved_boundaries'] = [
            dict(axis='source', interval_sec=[35.9, 36.1], reason='No unique point.')]
        for name, mapping in [('curved', curved), ('unresolved', unresolved)]:
            with self.subTest(name=name):
                _final, rendered, report, _comparison = self._dispatch(name, mapping)
                self.assertTrue(report['musical_integrity_rejected'])
                self.assertEqual(report['audio_render_attempts'], 0)
                self.assertFalse(report['output_created'])
                self.assertEqual(rendered['output_path'], self.selected.target.path)
                self.assertFalse(list((self.root / name).rglob('*.wav')))
        self.assert_sources_unchanged()


if __name__ == '__main__':
    unittest.main()
