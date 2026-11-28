"""A limited clock certificate must not confuse NCC fit with musical integrity."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import hilbert

from musical_integrity import audit_sampling_plan
from pcm_core.blend import BlendMap, sample_map
from pcm_core.model import Piece, TimeMap
from pcm_core.recovery import RestoredMap


def patch_layer(rate=1., offset=.002, weight=1.):
    return {'reference': [1., 1.012, 2.988, 3.], 'weight': [0., weight, weight, 0.],
            'rate': rate, 'offset': offset}


class MusicalIntegrityTests(unittest.TestCase):
    def test_constant_shift_and_legitimate_fixed_rates_pass_without_an_audio_quality_claim(self):
        for rate in (1., .999, .96, 1.04):
            with self.subTest(rate=rate):
                report = audit_sampling_plan(TimeMap.affine(5252., rate=rate, offset=-.007))
                self.assertTrue(report['passed'], report)
                self.assertEqual(report['status'], 'STABLE_AFFINE_CLOCKS')
                self.assertAlmostEqual(report['per_piece_clock'][0]['rate'], rate, places=12)
                self.assertEqual(report['per_piece_clock'][0]['rate_variation'], 0.)
                self.assertFalse(report['alignment_verified'])
                self.assertFalse(report['ideal_audio_quality_guaranteed'])
                self.assertFalse(report['source_audio_quality_verified'])
                self.assertLessEqual(report['numeric_coordinates_checked'], 4)

    def test_different_piece_clocks_and_gaps_are_allowed_but_cuts_are_not_certified(self):
        mapping = TimeMap([Piece([0., 5.], [0., 5.]),
                           Piece([5., 10.], [9.8, 14.795]),
                           Piece([12., 16.], [14.795, 18.795])])
        report = audit_sampling_plan(mapping.to_dict())
        self.assertTrue(report['passed'], report)
        self.assertEqual(len(report['per_piece_clock']), 3)
        self.assertAlmostEqual(report['gaps'][0]['reference_gap_sec'], 4.8)
        self.assertAlmostEqual(report['gaps'][1]['target_gap_sec'], 2.)
        self.assertFalse(report['edit_boundaries_verified'])
        self.assertTrue(all(not gap['edit_boundary_verified'] for gap in report['gaps']))

    def test_sustained_tone_wow_is_rejected_even_though_the_map_passes_two_percent_rate_bound(self):
        duration, sr = 4., 12000
        knots = np.arange(0., duration + .00001, .0625)
        mapping = TimeMap([Piece(knots, knots + .001 * np.sin(2 * np.pi * 2 * knots))])
        mapping.validate(.02)
        time = np.arange(round(duration * sr)) / sr
        source = (.25 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        actual = sample_map(source, mapping, time, sr, 16)
        instantaneous = np.gradient(np.unwrap(np.angle(hilbert(actual.astype(float))))) * sr / (2 * np.pi)
        pick = (time >= .5) & (time < 3.5)
        cents = 1200 * np.log2(instantaneous[pick] / 440)
        self.assertGreater(np.percentile(cents, 95) - np.percentile(cents, 5), 30.)
        report = audit_sampling_plan(mapping)
        self.assertFalse(report['passed'])
        self.assertEqual(report['status'], 'UNVERIFIED_VARIABLE_CLOCK')
        self.assertGreater(report['per_piece_clock'][0]['rate_variation'], .02)

    def test_affine_linear_correction_is_certifiable(self):
        correction = {'target': [0., 10.], 'delta': [.002, .012],
                      'derivative': [.001, .001]}
        piece = Piece([0., 10.], [.002, 10.012], [correction])
        report = audit_sampling_plan(TimeMap([piece]).to_dict())
        self.assertTrue(report['passed'], report)
        self.assertAlmostEqual(report['per_piece_clock'][0]['rate'], 1.001)

    def test_linear_serialized_nodes_do_not_hide_nonlinear_hermite_between_them(self):
        correction = {'target': [0., 10.], 'delta': [0., 0.],
                      'derivative': [.002, -.002]}
        mapping = TimeMap([Piece([0., 10.], [0., 10.], [correction])])
        # Looking only at serialized endpoints would approve this bad clock.
        np.testing.assert_array_equal(mapping.pieces[0].reference, mapping.pieces[0].target)
        report = audit_sampling_plan(mapping)
        self.assertFalse(report['passed'])
        self.assertEqual(report['status'], 'UNVERIFIED_VARIABLE_CLOCK')
        self.assertGreater(report['per_piece_clock'][0]['rate_variation'], .003)

    def test_variable_piecewise_linear_bridge_is_rejected(self):
        mapping = {'pieces': [{'target': [0., 5., 5.1, 10.],
                               'reference': [0., 5., 9.9, 14.8]}]}
        report = audit_sampling_plan(mapping)
        self.assertFalse(report['passed'])
        self.assertEqual(report['status'], 'UNVERIFIED_VARIABLE_CLOCK')

    def test_different_position_overlap_is_unverified_not_declared_audibly_bad(self):
        mapping = BlendMap(TimeMap.affine(4.), [patch_layer()])
        for plan in (mapping, mapping.to_dict()):
            with self.subTest(serialized=isinstance(plan, dict)):
                report = audit_sampling_plan(plan)
                self.assertFalse(report['passed'])
                self.assertEqual(report['status'], 'UNVERIFIED_MULTI_POSITION')
                self.assertTrue(report['branching'])
                self.assertFalse(report['ideal_audio_quality_guaranteed'])

    def test_nested_overlap_restore_is_rejected_structurally_without_audio_sampling(self):
        base = TimeMap.affine(4.)
        old_style = RestoredMap(BlendMap(BlendMap(base, [patch_layer()]),
                                       [patch_layer(offset=-.001)]), base, [(1.5, 1.6)])
        with patch('pcm_core.blend.sample_map', side_effect=AssertionError('No waveform sampling')):
            report = audit_sampling_plan(old_style.to_dict())
        self.assertFalse(report['passed'])
        self.assertEqual(report['status'], 'UNVERIFIED_MULTI_POSITION')

    def test_nontrivial_overlap_over_variable_base_still_reports_multi_position(self):
        base = TimeMap([Piece([0., 2., 4.], [0., 2.01, 4.])])
        report = audit_sampling_plan(BlendMap(base, [patch_layer()]))
        self.assertEqual(report['status'], 'UNVERIFIED_MULTI_POSITION')
        self.assertTrue(report['branching'])
        self.assertEqual(report['underlying_status'], 'UNVERIFIED_VARIABLE_CLOCK')

    def test_empty_and_exact_zero_layers_are_provably_inert(self):
        for layers in ([], [patch_layer(weight=0.)]):
            report = audit_sampling_plan(BlendMap(TimeMap.affine(4.), layers))
            self.assertTrue(report['passed'], report)
            self.assertFalse(report['branching'])
            self.assertTrue(report['trivial_wrappers'])

    def test_nonzero_overlay_of_identical_affine_position_has_an_algebraic_proof(self):
        rate, offset = .999, .003
        base = TimeMap.affine(4., rate=rate, offset=offset)
        mapping = BlendMap(base, [patch_layer(rate=rate, offset=offset, weight=.5)])
        report = audit_sampling_plan(mapping.to_dict())
        self.assertTrue(report['passed'], report)
        self.assertFalse(report['branching'])
        self.assertEqual(report['trivial_wrappers'][0]['proof'], 'SAME_AFFINE_SOURCE_POSITION')

    def test_tiny_nonzero_different_position_weight_is_not_rounded_to_identity(self):
        report = audit_sampling_plan(BlendMap(TimeMap.affine(4.), [patch_layer(weight=1e-12)]))
        self.assertEqual(report['status'], 'UNVERIFIED_MULTI_POSITION')

    def test_empty_restore_or_exactly_identical_plans_are_provably_inert(self):
        base = TimeMap.affine(4., .999)
        inert = RestoredMap(base, base, [(1., 2.)])
        for plan in (inert, inert.to_dict(),
                     RestoredMap(base, TimeMap.affine(4., 1.001), [])):
            report = audit_sampling_plan(plan)
            self.assertTrue(report['passed'], report)
            self.assertFalse(report['branching'])

    def test_inert_wrapper_does_not_hide_variable_underlying_clock(self):
        mapping = TimeMap([Piece([0., 2., 4.], [0., 2.01, 4.])])
        report = audit_sampling_plan(BlendMap(mapping, []))
        self.assertFalse(report['passed'])
        self.assertEqual(report['status'], 'UNVERIFIED_VARIABLE_CLOCK')

    def test_coordinate_budget_is_bounded_by_plan_size_not_audio_duration(self):
        long_clock = TimeMap.affine(24 * 3600., .96)
        self.assertTrue(audit_sampling_plan(long_clock, max_nodes=4)['passed'])
        many = {'pieces': [{'target': list(np.arange(100.)), 'reference': list(np.arange(100.))}]}
        report = audit_sampling_plan(many, max_nodes=16)
        self.assertFalse(report['passed'])
        self.assertEqual(report['status'], 'UNVERIFIED_LIMIT')
        self.assertTrue(report['unsupported'])

    def test_invalid_or_unknown_plans_do_not_gain_a_certificate(self):
        plans = [None, {}, {'representation': 'external_warp', 'pieces': []},
                 {'pieces': []}, {'pieces': [{'target': [0., 1.], 'reference': [0., np.nan]}]},
                 {'pieces': [{'target': [0., 1.], 'reference': [0., 1.]},
                             {'target': [.5, 2.], 'reference': [1., 2.5]}]}]
        for plan in plans:
            with self.subTest(plan=plan):
                self.assertFalse(audit_sampling_plan(plan)['passed'])

    def test_audit_does_not_mutate_serialized_input(self):
        data = TimeMap.affine(4., .999).to_dict()
        original = copy.deepcopy(data)
        audit_sampling_plan(data)
        self.assertEqual(data, original)


if __name__ == '__main__':
    unittest.main()
