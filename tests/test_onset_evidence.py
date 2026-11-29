"""Written audio uses the same source event and frozen BEFORE feature weights."""
import copy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from clock_plan import assemble_clock_plan
from coarse_evidence import CoarseEvidence
from coarse_features import build_features_array
from onset_clock import measure_onset_clock
from onset_evidence import RegionalOnsetEvidence, TIMING_GRID
from render_guard import compare_rendered_against_original
from tests.test_onset_clock import _eq, _events, _SR


_DURATION = 132.
_RATE, _INTERCEPT = 1.0021, .037


class _Evidence:
    def __init__(self, reference, target, *, source=None):
        self.reference_bank, self.target_bank = reference, target
        self.source = source
        self.closed = False
        self.old_rows = [{'target_time': 5., 'comparison_key': 'old-pcm',
                          'evidence_kind': 'protected_first_channel_pcm',
                          'source_event_known': True, 'feature_verification_lost': True}]

    def _original(self):
        return self if self.source is None else self.source._original()

    def validate(self, *args, **kwargs):
        return copy.deepcopy(self.old_rows)

    def for_output(self, output_bank, *args, **kwargs):
        return _Evidence(self.reference_bank, output_bank, source=self._original())

    def close(self):
        self.closed = True


def _mapping(rate=_RATE, intercept=_INTERCEPT):
    plan = assemble_clock_plan([dict(rate=rate, intercept_sec=intercept)], [], _DURATION, _DURATION)
    return {'native_clock_plan': plan}


def _hash(bank):
    return hashlib.sha256((bank.metadata_path.parent / 'raw_channels.f32').read_bytes()).hexdigest()


class OnsetEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        common = np.zeros(round(_DURATION * _SR), np.float32)
        for origin, seed in ((15., 34891), (75., 34899)):
            common[round(origin * _SR):round((origin + 32.) * _SR)] = _events(seed)
        time = np.arange(len(common)) / _SR
        rng = np.random.default_rng(991)
        reference = np.stack([common, -.7 * _eq(common, 250, 5200)], axis=1)
        source = -.63 * _eq(np.interp(_RATE * time + _INTERCEPT, time, common), 400, 5100)
        source += rng.normal(0, .0005, len(common)).astype(np.float32)
        source = np.repeat(source[:, None], 2, axis=1)
        correct = np.stack([np.interp((time - _INTERCEPT) / _RATE, time, source[:, c], left=0., right=0.)
                            for c in range(2)], axis=1).astype(np.float32)
        wrong = np.stack([np.interp(time - .19, time, correct[:, c], left=0., right=0.)
                          for c in range(2)], axis=1).astype(np.float32)
        cls.banks = {}
        for role, pcm in [('reference', reference), ('source', source), ('correct', correct), ('wrong', wrong)]:
            cls.banks[role] = build_features_array(pcm, _SR, ['FL', 'FR'], cls.root / role, retain_pcm=True)
        cls.before_hashes = {role: _hash(cls.banks[role]) for role in ('reference', 'source')}
        cls.mapping = _mapping()
        cls.backend = _Evidence(cls.banks['reference'], cls.banks['source'])
        cls.original = RegionalOnsetEvidence(cls.backend, cls.mapping['native_clock_plan'])
        cls.baseline = cls.original.validate(cls.mapping, _DURATION)

    @classmethod
    def tearDownClass(cls):
        cls.original.close()
        for bank in cls.banks.values():
            bank.close()
        cls.temp.cleanup()

    def _actual(self, role='correct', mapping=None):
        evidence = self.original.for_output(self.banks[role], self.root)
        self.addCleanup(evidence.close)
        return evidence, evidence.validate(mapping or self.mapping, _DURATION)

    def test_correct_actual_clock_improves_frozen_original_events_and_preserves_old_rows(self):
        evidence, actual = self._actual()
        self.assertTrue(self.backend._retain_for_onset)
        self.assertEqual(self.baseline[:1], self.backend.old_rows)
        self.assertEqual(actual[:1], self.backend.old_rows)
        baseline = [r for r in self.baseline if r.get('timing_grid') == TIMING_GRID]
        checked = [r for r in actual if r.get('timing_grid') == TIMING_GRID]
        self.assertEqual(len(baseline), 2)
        self.assertTrue(all(r['source_event_known'] for r in baseline), baseline)
        compared = compare_rendered_against_original(baseline, checked)
        self.assertTrue(compared['passed'], compared)
        self.assertEqual(compared['improvement_count'], 2, compared)
        for before, after in zip(baseline, checked):
            self.assertEqual(after['source_event_time'], before['source_event_time'])
            self.assertEqual(after['comparison_key'], before['comparison_key'])
            self.assertEqual(after['frozen_selection'], before['frozen_selection'])
            self.assertEqual(after['feature_normalization'], before['feature_normalization'])
            self.assertLess(after['after_error'], .012)
            self.assertGreaterEqual(after['uncertainty_sec'], .012)
            self.assertTrue(after['feature_actual_output'])
        for role, identity in self.before_hashes.items():
            self.assertEqual(_hash(self.banks[role]), identity)
        self.assertFalse(evidence._target.flags.writeable)

    def test_wrong_actual_clock_is_a_regression(self):
        _evidence, rows = self._actual('wrong')
        compared = compare_rendered_against_original(self.baseline[1:], rows[1:])
        self.assertFalse(compared['passed'], compared)
        self.assertGreater(compared['regression_count'], 0)

    def test_unknown_source_event_cannot_become_after_known(self):
        source = RegionalOnsetEvidence(_Evidence(self.banks['reference'], self.banks['source']),
                                       self.mapping['native_clock_plan'])
        self.addCleanup(source.close)
        source._cache = {query: {'supported': False, 'status': 'UNVERIFIABLE', 'windows': (), 'gates': None}
                         for query in source._schedule()}
        actual = source.for_output(self.banks['correct'], self.root)
        self.addCleanup(actual.close)
        with patch('onset_evidence.measure_onset_clock', side_effect=AssertionError('AFTER must not select')):
            rows = actual.validate(self.mapping, _DURATION)[1:]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(not r['source_event_known'] and r['after_error'] is None for r in rows))
        self.assertTrue(all(r['timing_grid'] == TIMING_GRID for r in rows))

    def test_exact_map_omission_veto_survives_a_correct_actual_audio_match(self):
        _evidence, rows = self._actual(mapping=_mapping(1., -40.))
        row = rows[1]
        self.assertTrue(row['source_event_known'])
        self.assertTrue(row['feature_map_event_omitted'])
        self.assertTrue(row['feature_verification_lost'])
        self.assertIsNone(row['after_error'])
        self.assertFalse(compare_rendered_against_original(self.baseline[1:], rows[1:])['passed'])

    def test_frozen_projection_and_normalization_tampering_is_refused(self):
        before = self.original._observe(30.)
        reference = self.banks['reference'].open_pcm()
        actual = self.banks['correct'].open_pcm()
        self.addCleanup(reference._mmap.close)
        self.addCleanup(actual._mmap.close)
        for kind in ('label', 'mask', 'floor-shape', 'scale', 'physical', 'channels'):
            projection = copy.deepcopy(before['selected_views'])
            normalization = copy.deepcopy(before['normalization'])
            if kind == 'label': projection['reference'] = 'FC'
            if kind == 'mask': projection['bands'] = [0, 2]
            if kind == 'floor-shape': normalization['reference']['spectral_floor'] = [[1.]]
            if kind == 'scale': normalization['target']['flux_rms_scale'][0][0] = 0.
            if kind == 'physical': normalization['reference']['physical_channels'] = ['FR', 'FL']
            if kind == 'channels': normalization['reference']['kept_channels'] = [99]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                measure_onset_clock(actual, reference, _SR, 30., 30., reference_layout=['FL', 'FR'],
                                    target_layout=['FL', 'FR'], frozen_projection=projection,
                                    frozen_normalization=normalization)

    def test_read_contexts_and_schedule_are_bounded_and_mmaps_are_owned(self):
        import onset_clock
        measured = []
        original_features = onset_clock._features
        source = RegionalOnsetEvidence(_Evidence(self.banks['reference'], self.banks['source']),
                                       self.mapping['native_clock_plan'])
        def bounded(pcm, sr, *args, **kwargs):
            measured.append(len(pcm))
            self.assertLessEqual(len(pcm), 32 * sr)
            return original_features(pcm, sr, *args, **kwargs)
        with patch('onset_clock._features', side_effect=bounded):
            source._observe(30.)
        handles = [source._reference._mmap, source._target._mmap]
        source.close()
        self.assertEqual(len(measured), 2)
        self.assertTrue(all(m.closed for m in handles))
        with patch.object(self.banks['reference'], 'duration', 60000.):
            schedule = self.original._schedule()
        self.assertEqual(len(schedule), 512)
        self.assertEqual(schedule[0], 30.)
        self.assertTrue(all((query - 30.) % 60. == 0 for query in schedule))

    def test_output_decode_retains_physical_pcm_only_when_wrapper_enables_it(self):
        coarse = CoarseEvidence(self.banks['reference'], self.banks['source'])
        info = SimpleNamespace(channels=2, channel_layout=['FL', 'FR'])
        bank = SimpleNamespace(close=lambda: None)
        with patch('coarse_evidence.build_features_file', return_value=bank) as build:
            coarse.for_output(info, self.root).close()
            self.assertIs(build.call_args.kwargs['retain_pcm'], False)
            source = RegionalOnsetEvidence(coarse, self.mapping['native_clock_plan'])
            actual = source.for_output(info, self.root)
            self.assertIs(build.call_args.kwargs['retain_pcm'], True)
            self.assertEqual(build.call_count, 2)
            actual.close()
            source.close()


if __name__ == '__main__':
    unittest.main()
