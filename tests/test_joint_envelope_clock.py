"""Frozen coarse-envelope clocks need independent timing and rival evidence."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import joint_envelope_clock as observer
from coarse_features import build_features_array


_SR = 12000


def irregular_pair(seed=123, rate=.998, intercept=.065):
    """Aperiodic independent band dynamics with a known physical time map."""
    times = np.arange(32 * _SR) / _SR
    rng = np.random.default_rng(seed)
    grid = np.arange(-2., 35., .06)
    gains = rng.uniform(.04, 1., (5, len(grid)))

    def audio(query):
        result = np.zeros(len(query))
        for index, frequency in enumerate((250., 500., 1000., 2000., 3500.)):
            envelope = np.interp(query, grid, gains[index])
            result += envelope * np.sin(2 * np.pi * frequency * query + .31 * index)
        return (result * .06).astype(np.float32)

    return audio(times), audio(rate * times + intercept)


def periodic_pair():
    times = np.arange(32 * _SR) / _SR
    phases = np.array([.2, 1.1, .7, 2.3, 1.8])
    frequencies = np.array([250., 500., 1000., 2000., 3500.])

    def audio(query, phase):
        envelope = (.65 + .23 * np.sin(2 * np.pi * 5 * query[:, None] + phases)
                    + .12 * np.cos(2 * np.pi * 10 * query[:, None] - phases))
        return (.05 * np.sum(envelope * np.sin(2 * np.pi * query[:, None] * frequencies + phase), axis=1)).astype(np.float32)

    return audio(times, phases), audio(times - .03, phases + .83)


class JointEnvelopeClockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference, cls.target = irregular_pair()
        cls.reference.flags.writeable = False
        cls.target.flags.writeable = False
        cls.positive = observer.measure_coarse_clock(cls.reference, cls.target, _SR, 15., 15.03,
                                                     retain_evidence=True)

    def assert_never_authorized(self, result):
        self.assertIs(result['render_authorized'], False)
        self.assertIs(result['raw_clock_proven'], False)
        json.dumps(result.to_dict(), allow_nan=False)

    def test_known_affine_clock_uses_one_frozen_pair_and_reports_full_grid(self):
        result = self.positive
        self.assertEqual(result['status'], 'FROZEN_ENVELOPE_CLOCK_SUPPORTED')
        self.assertAlmostEqual(result['clock']['rate'], .998, places=6)
        self.assertAlmostEqual(result['clock']['offset_at_pivot'], .035, delta=.005)
        self.assertAlmostEqual(result['clock']['absolute_intercept'], .065, delta=.005)
        self.assertEqual(result['clock']['pivot'], 15.)
        self.assertEqual(result['protocol']['feasible_rate_bounds'], (.977, 1.023))
        self.assertEqual(result['protocol']['feasible_model_count'], 4773)
        self.assertEqual(result['protocol']['train_centers_local_sec'], (6., 12., 18., 24.))
        self.assertEqual(result['protocol']['hold_centers_local_sec'], (9., 15., 21., 27.))
        self.assertGreaterEqual(result['hold_rival_margin'], .06)
        self.assertEqual(result['uniqueness_scope'], 'TRAIN_SELECTED_VIEW_PAIR_AND_FIXED_LOCAL_SEARCH')
        self.assertEqual(result.evidence.train_curves.shape[:3], (4, 47, 101))
        self.assertEqual(result.evidence.hold_curves.shape[:3], (4, 47, 101))
        self.assertEqual(result.evidence.train_scores.shape[:2], (47, 201))
        self.assertEqual(np.count_nonzero(result.evidence.valid), 4773)
        self.assert_never_authorized(result)

    def test_high_ncc_repeated_motif_cannot_establish_unique_clock(self):
        reference, target = periodic_pair()
        result = observer.measure_coarse_clock(reference, target, _SR, 15., 15.)
        self.assertEqual(result['status'], 'UNRESOLVED_OR_REJECTED')
        self.assertGreater(result['train_mean'], .9)
        self.assertGreater(result['hold_frozen_mean'], .9)
        self.assertLess(result['hold_rival_margin'], .06)
        self.assert_never_authorized(result)

    def test_unrelated_and_silent_audio_fail_with_finite_unknowns(self):
        unrelated, _ = irregular_pair(seed=824)
        result = observer.measure_coarse_clock(self.reference, unrelated, _SR, 15., 15.)
        self.assertEqual(result['status'], 'UNRESOLVED_OR_REJECTED')
        self.assertLess(result['hold_frozen_mean'], .45)
        self.assert_never_authorized(result)
        silence = np.zeros_like(self.reference)
        result = observer.measure_coarse_clock(silence, silence, _SR, 15., 15.)
        self.assertEqual(result['status'], 'NO_ACTIVE_TRAIN_SIGNAL')
        for name in ('clock', 'locked_parameters', 'selected_views', 'train_mean', 'hold_frozen_mean', 'hold_best_diagnostic'):
            self.assertIsNone(result[name])
        self.assertIsNone(result.evidence)
        self.assert_never_authorized(result)

    def test_steady_tone_cannot_pass_variability_gate(self):
        times = np.arange(32 * _SR) / _SR
        reference = (.14 * np.sin(2 * np.pi * 1000 * times)).astype(np.float32)
        target = (.14 * np.sin(2 * np.pi * 1000 * times + 1.37)).astype(np.float32)
        result = observer.measure_coarse_clock(reference, target, _SR, 15., 15.)
        self.assertEqual(result['status'], 'UNRESOLVED_OR_REJECTED')
        self.assertEqual(result['train_mean'], -1.)
        self.assertEqual(result['hold_frozen_mean'], -1.)
        self.assert_never_authorized(result)

    def test_mutating_every_physical_hold_sample_leaves_train_exactly_unchanged(self):
        baseline = self.positive
        for role, seed in (('reference', 92712), ('target', 92713)):
            with self.subTest(role=role):
                source = self.reference if role == 'reference' else self.target
                changed = source.copy()
                rng = np.random.default_rng(seed)
                for first, last in baseline['footprints'][role + '_native_sample_intervals']['hold']:
                    changed[first:last] = rng.normal(0, .07, last - first)
                result = observer.measure_coarse_clock(
                    changed if role == 'reference' else self.reference,
                    changed if role == 'target' else self.target,
                    _SR, 15., 15.03, retain_evidence=True)
                self.assertEqual(result['normalization'], baseline['normalization'])
                self.assertEqual(result['locked_parameters'], baseline['locked_parameters'])
                self.assertEqual(result['selected_views'], baseline['selected_views'])
                self.assertEqual(result['train_mean'], baseline['train_mean'])
                np.testing.assert_array_equal(result.evidence.train_curves, baseline.evidence.train_curves)
                np.testing.assert_array_equal(result.evidence.train_scores, baseline.evidence.train_scores)
                self.assertFalse(np.array_equal(result.evidence.hold_curves, baseline.evidence.hold_curves))

    def test_full_footprints_are_disjoint_and_include_all_transform_support(self):
        fp = self.positive['footprints']
        self.assertAlmostEqual(fp['reference_halfwidth'], .3 * 1.08 + .25 + .5 + .01 + 512 / 24000)
        self.assertAlmostEqual(fp['target_halfwidth'], .3 + .5 + .01 + 512 / 24000)
        for role in ('reference', 'target'):
            self.assertTrue(fp[role + '_roles_disjoint'])
            for train in fp[role + '_train']:
                for hold in fp[role + '_hold']:
                    self.assertTrue(train[1] < hold[0] or hold[1] < train[0])
        sr = 44100
        expanded = observer._footprints(15., 15.03, sr)
        self.assertAlmostEqual(expanded['resampling_halfwidth_sec'], 10 / 12000)
        self.assertGreater(expanded['target_halfwidth'], fp['target_halfwidth'])

    def test_missing_boundaries_do_not_move_queries_or_start_feature_analysis(self):
        cases = ((self.reference[:27 * _SR], self.target, 15., 15.03),
                 (self.reference, self.target, 2., 2.03),
                 (self.reference, self.target, 15., 31.))
        with patch.object(observer, 'build_features_array', side_effect=AssertionError('No incomplete measurements.')):
            for reference, target, source_center, hint in cases:
                with self.subTest(source_center=source_center, hint=hint):
                    result = observer.measure_coarse_clock(reference, target, _SR, source_center, hint)
                    self.assertEqual(result['status'], 'INSUFFICIENT_CONTEXT')
                    self.assertEqual(result['protocol']['source_center_sec'], source_center)
                    self.assertIsNone(result['clock'])
                    self.assertTrue(result['missing_support'])
                    self.assert_never_authorized(result)

    def test_large_readonly_inputs_are_sliced_before_processing(self):
        reference = np.full(80 * _SR, np.nan, np.float32)
        target = reference.copy()
        reference[40 * _SR:72 * _SR] = self.reference
        target[40 * _SR:72 * _SR] = self.target
        reference.flags.writeable = target.flags.writeable = False
        reads = []

        def bounded(samples, *args, **kwargs):
            reads.append((len(samples), np.shares_memory(samples, reference) or np.shares_memory(samples, target)))
            return build_features_array(samples, *args, **kwargs)

        with patch.object(observer, 'build_features_array', side_effect=bounded):
            result = observer.measure_coarse_clock(reference, target, _SR, 55., 55.03)
        self.assertEqual(reads, [(32 * _SR, True), (32 * _SR, True)])
        self.assertEqual(result['clock']['rate'], self.positive['clock']['rate'])
        self.assertAlmostEqual(result['clock']['offset_at_pivot'], self.positive['clock']['offset_at_pivot'])
        self.assertEqual(result['protocol']['target_context_sec'], (40., 72.))
        self.assertTrue(np.isnan(reference[:40 * _SR]).all())
        np.testing.assert_array_equal(reference[40 * _SR:72 * _SR], self.reference)
        np.testing.assert_array_equal(target[40 * _SR:72 * _SR], self.target)

    def test_short_edge_context_is_usable_when_every_full_footprint_exists(self):
        # The last target HOLD footprint ends at32.831s. A forced full32s
        # context0..32 would wrongly reject it despite real input to32.9s.
        reference = np.zeros(round(33.2 * _SR), np.float32)
        target = np.zeros(round(32.9 * _SR), np.float32)
        reference[5 * _SR:] = self.reference[:len(reference) - 5 * _SR]
        target[5 * _SR:] = self.target[:len(target) - 5 * _SR]
        result = observer.measure_coarse_clock(reference, target, _SR, 20., 20.03)
        self.assertTrue(result['supported'])
        self.assertEqual(result['protocol']['target_context_sec'], (5., 32.9))
        self.assertEqual(result['protocol']['source_center_sec'], 20.)

    def test_unknown_channels_and_all_result_state_are_immutable(self):
        result = self.positive
        self.assertEqual(result['normalization']['reference']['views'], ('c0', 'energy_union'))
        self.assertEqual(result['selected_views']['reference'], 'c0')
        with self.assertRaises(TypeError):
            result['clock']['rate'] = 1.
        with self.assertRaises(TypeError):
            result['normalization']['reference']['scale'][0][0] = 0.
        with self.assertRaises(ValueError):
            result.evidence.train_curves[0, 0, 0, 0, 0] = 1.
        with self.assertRaises(ValueError):
            result.evidence.rates.flags.writeable = True
        summary = result.to_dict()
        summary['clock']['rate'] = 3.
        self.assertEqual(result['clock']['rate'], .998)
        self.assertFalse(self.reference.flags.writeable)
        self.assertFalse(self.target.flags.writeable)

    def test_opposed_physical_projections_are_reported_without_reselecting_on_hold(self):
        shift = round(.12 * _SR)
        delayed = np.r_[np.zeros(shift, np.float32), self.reference[:-shift]]
        reference = np.column_stack([self.reference, delayed])
        result = observer.measure_coarse_clock(reference, self.target, _SR, 15., 15.03,
                                               reference_layout=['music', 'delayed_music'])
        self.assertTrue(result['projection_conflict'])
        self.assertTrue(result['comparable_contradictory_train_projections'])
        conflict = result['comparable_contradictory_train_projections'][0]
        self.assertLessEqual(conflict['score_below_selected'], .02)
        self.assertGreaterEqual(conflict['max_frozen_mapping_displacement_sec'], .04)
        self.assertEqual(result['selected_views']['reference'], result['locked_parameters']['reference_view'])
        self.assert_never_authorized(result)

    def test_invalid_input_arguments_fail_explicitly(self):
        for sr, source, hint in ((0, 15., 15.), (12000.5, 15., 15.), (None, 15., 15.),
                                 (_SR, None, 15.), (_SR, float('nan'), 15.), (_SR, 15., float('inf'))):
            with self.subTest(sr=sr, source=source, hint=hint), self.assertRaises(ValueError):
                observer.measure_coarse_clock(self.reference, self.target, sr, source, hint)
        with self.assertRaises(ValueError):
            observer.measure_coarse_clock(self.reference.astype(complex), self.target, _SR, 15., 15.)
        with self.assertRaisesRegex(ValueError, 'at most 32'):
            observer.measure_coarse_clock(np.empty((1, 33), np.float32), self.target, _SR, 15., 15.)


if __name__ == '__main__':
    unittest.main()
