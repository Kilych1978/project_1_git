"""Stable clocks preserve phrases instead of fitting a different note clock."""
import copy
import json
import math
import unittest

import numpy as np

from stable_clock import fit_stable_clocks


def anchors(times, rate=1., intercept=.4, *, offset_change=None, uncertainty=.020):
    rows = []
    for i, t in enumerate(times):
        reference = rate * float(t) + intercept
        if offset_change is not None:
            reference += float(offset_change(float(t)))
        rows.append(dict(id=f'event-{i}', status='CONFIRMED', target_time=float(t),
                         reference_time=reference, uncertainty_sec=uncertainty, score=.9))
    return rows


class StableClockTests(unittest.TestCase):
    def test_constant_delay_and_real_frame_rate_changes_have_one_clock(self):
        times = np.linspace(8., 200., 35)
        for rate in (1., .999, .96, 1.04):
            for intercept in (.1, 3.4, -2.7):
                with self.subTest(rate=rate, intercept=intercept):
                    rows = anchors(times, rate, intercept)
                    result = fit_stable_clocks(rows, 208.)
                    self.assertEqual(result['status'], 'STABLE_CLOCKS_PROPOSED')
                    self.assertEqual(len(result['segments']), 1)
                    model = result['segments'][0]
                    self.assertAlmostEqual(model['rate'], rate, places=10)
                    self.assertAlmostEqual(model['intercept_sec'], intercept, places=9)
                    self.assertGreaterEqual(model['uncertainty_sec'], .020)
                    self.assertEqual(result['transitions'], [])
                    self.assertFalse(result['actual_render_verified'])
                    self.assertFalse(result['time_varying_rates_generated'])

    def test_positive_and_negative_edits_keep_separate_affine_branches(self):
        times = np.arange(8., 136., 2.)
        for jump in (.30, -.30, 4.8, -4.8):
            with self.subTest(jump=jump):
                # Negative edits need enough source material between retained
                # common events to keep the reference order physically valid.
                source_times = times if jump > -4. else times[(times < 64.) | (times > 72.)]
                rows = anchors(source_times, .999, .4, offset_change=lambda t: jump if t >= 64 else 0)
                result = fit_stable_clocks(rows, 140.)
                self.assertEqual(result['status'], 'STABLE_CLOCKS_PROPOSED')
                self.assertEqual(len(result['segments']), 2)
                self.assertEqual(len(result['transitions']), 1)
                left, right = result['segments']
                self.assertAlmostEqual(left['rate'], .999, places=10)
                self.assertAlmostEqual(right['rate'], .999, places=10)
                self.assertAlmostEqual(right['intercept_sec'] - left['intercept_sec'], jump, places=9)
                transition = result['transitions'][0]
                self.assertLess(*transition['source_bracket_sec'])
                self.assertEqual(transition['source_bracket_sec'],
                                 [left['source_end_sec'], right['source_start_sec']])
                self.assertFalse(transition['boundary_verified'])
                self.assertIsNone(transition['chosen_source_cut'])
                self.assertFalse(transition['interpolation_as_tempo_ramp_allowed'])
                self.assertEqual(transition['direction'], 'REFERENCE_GAP_CANDIDATE' if jump > 0 else 'TARGET_GAP_CANDIDATE')
                self.assertTrue(any(x['reason'] == 'UNRESOLVED_EDIT_BOUNDARY'
                                    for x in result['unsupported_intervals']))

    def test_one_isolated_false_anchor_is_retained_as_unsupported_evidence(self):
        rows = anchors(np.arange(8., 208., 8.), .999)
        rows[12]['reference_time'] += 1.7
        original = copy.deepcopy(rows)
        result = fit_stable_clocks(rows, 216.)
        self.assertEqual(rows, original)
        self.assertEqual(len(result['segments']), 1)
        self.assertEqual(result['transitions'], [])
        self.assertEqual(len(result['rejected_anchors']), 1)
        bad = result['rejected_anchors'][0]
        self.assertEqual(bad['train_ids'], ['event-12'])
        self.assertTrue(bad['still_requires_independent_validation'])
        self.assertNotIn('event-12', result['segments'][0]['train_ids'])
        self.assertTrue(any(x['start_sec'] <= rows[12]['target_time'] <= x['end_sec']
                            for x in result['unsupported_intervals']))
        self.assertAlmostEqual(result['segments'][0]['rate'], .999, places=10)

    def test_continuous_drift_is_not_a_sequence_of_musical_micro_clocks(self):
        times = np.arange(8., 248., 2.)
        for curve in (lambda t: .30 * math.sin(t / 40.),
                      lambda t: .000010 * t * t,
                      lambda t: .00000006 * t ** 3):
            with self.subTest(curve=curve):
                rows = anchors(times, offset_change=curve)
                result = fit_stable_clocks(rows, 256.)
                self.assertEqual(result['status'], 'UNVERIFIED')
                self.assertEqual(result['segments'], [])
                self.assertIn(result['reason'], ('RESIDUAL_DRIFT_OR_UNSUPPORTED_CLOCK_CHANGE',
                                                 'NO_SUPPORTED_STABLE_PARTITION'))
                self.assertFalse(result['time_varying_rates_generated'])

    def test_smooth_variation_below_declared_uncertainty_keeps_one_clock(self):
        times = np.arange(8., 248., 2.)
        rows = anchors(times, .999, offset_change=lambda t: .005 * math.sin(t / 13.))
        result = fit_stable_clocks(rows, 256.)
        self.assertEqual(len(result['segments']), 1)
        self.assertLessEqual(result['segments'][0]['max_residual_sec'], .020)
        self.assertGreaterEqual(result['segments'][0]['uncertainty_sec'], .020)

    def test_dense_observations_use_temporal_support_instead_of_fixed_point_count(self):
        times = np.arange(.5, 31.5, .1)
        rows = anchors(times, offset_change=lambda t: .30 if t >= 16 else 0.)
        result = fit_stable_clocks(rows, 32.)
        self.assertEqual(len(result['segments']), 2)
        self.assertTrue(all(model['source_end_sec'] - model['source_start_sec'] >= 6.
                            for model in result['segments']))
        self.assertEqual(sum(model['anchor_count'] for model in result['segments']), len(rows))
        for model in result['segments']:
            self.assertEqual(model['anchor_count'], len(model['train_ids']))

    def test_dense_isolated_false_event_does_not_become_a_short_new_clock(self):
        rows = anchors(np.arange(.5, 31.5, .1))
        rows[150]['reference_time'] += .8
        result = fit_stable_clocks(rows, 32.)
        self.assertEqual(len(result['segments']), 1)
        self.assertEqual(len(result['rejected_anchors']), 1)
        self.assertEqual(result['rejected_anchors'][0]['train_ids'], ['event-150'])

    def test_continuous_rate_change_is_not_fabricated_as_an_edit(self):
        times = np.arange(8., 112., 2.)
        rows = anchors(times, offset_change=lambda t: -.03*t if t < 60 else .03*t - 3.6)
        result = fit_stable_clocks(rows, 120.)
        self.assertEqual(result['status'], 'UNVERIFIED')
        self.assertEqual(result['transitions'], [])

    def test_smooth_sigmoid_inside_rate_bounds_stays_unverified(self):
        times = np.arange(8., 128., 4.)
        rows = anchors(times, offset_change=lambda t: .13 * math.tanh((t - 62.) / 1.7))
        # Its instantaneous extra slope peaks at .13/1.7 = .07647.
        result = fit_stable_clocks(rows, 136.)
        self.assertEqual(result['status'], 'UNVERIFIED')
        self.assertEqual(result['segments'], [])
        self.assertEqual(result['reason'], 'CONTINUOUS_TRANSITION_NOT_EXCLUDED')
        self.assertTrue(result.get('candidate_segments'))
        self.assertTrue(all(t['chosen_source_cut'] is None
                            for t in result.get('candidate_transitions', [])))

    def test_sparse_plateaus_need_more_data_before_assuming_a_jump(self):
        rows = anchors(np.arange(8., 200., 8.), offset_change=lambda t: .3 if t >= 100 else 0.)
        result = fit_stable_clocks(rows, 208.)
        self.assertEqual(result['status'], 'UNVERIFIED')
        self.assertEqual(result['segments'], [])
        self.assertEqual(result['reason'], 'CONTINUOUS_TRANSITION_NOT_EXCLUDED')

    def test_minimum_point_requirement_above_eight_is_not_lost_by_screening(self):
        rows = anchors(np.arange(8., 128., 2.), offset_change=lambda t: .6 if t >= 64 else 0.)
        result = fit_stable_clocks(rows, 136., min_points=9)
        self.assertEqual(len(result['segments']), 2)
        self.assertTrue(all(model['anchor_count'] >= 9 for model in result['segments']))

    def test_extreme_uncertainties_are_reported_invalid_instead_of_crashing(self):
        for uncertainty in (1e-200, 1e200):
            with self.subTest(uncertainty=uncertainty):
                result = fit_stable_clocks(anchors([8., 16., 24.], uncertainty=uncertainty), 32.)
                self.assertEqual(result['status'], 'UNVERIFIED')
                self.assertEqual(len(result['unverified_observations']), 3)
                json.dumps(result, allow_nan=False)

    def test_small_unresolved_shift_does_not_force_two_music_clocks(self):
        rows = anchors(np.arange(8., 208., 8.), offset_change=lambda t: .03 if t > 100 else 0.)
        result = fit_stable_clocks(rows, 216.)
        self.assertLessEqual(len(result['segments']), 1)
        self.assertEqual(result['transitions'], [])

    def test_multiple_real_offset_branches_keep_their_constant_rates(self):
        rows = anchors(np.arange(8., 208., 4.), .9994,
                       offset_change=lambda t: (.6 if t >= 64 else 0.) + (-.8 if t >= 136 else 0.))
        result = fit_stable_clocks(rows, 216.)
        self.assertEqual(len(result['segments']), 3)
        self.assertEqual(len(result['transitions']), 2)
        self.assertTrue(all(abs(model['rate'] - .9994) < 1e-10 for model in result['segments']))
        self.assertTrue(all(not transition['boundary_verified'] and transition['chosen_source_cut'] is None
                            for transition in result['transitions']))

    def test_unknown_and_ambiguous_events_do_not_become_zero_offset_votes(self):
        rows = anchors(np.arange(8., 208., 8.), .999, 2.7)
        rows[5].update(status='UNVERIFIABLE', source_event_time=None,
                       source_event_known=False, uncertainty_sec=None)
        rows[10].update(status='AMBIGUOUS', reference_time=rows[10]['reference_time'] + 7.)
        result = fit_stable_clocks(rows, 216.)
        self.assertEqual(len(result['segments']), 1)
        self.assertAlmostEqual(result['segments'][0]['intercept_sec'], 2.7, places=10)
        self.assertEqual(len(result['unverified_observations']), 2)
        missing = next(x for x in result['unverified_observations'] if x['id'] == 'event-5')
        self.assertIsNone(missing['source_time'])
        self.assertFalse(result['unknown_offsets_filled_with_zero'])
        self.assertNotIn('event-5', result['segments'][0]['train_ids'])
        self.assertNotIn('event-10', result['segments'][0]['train_ids'])

    def test_silence_or_too_few_anchors_never_proposes_a_clock(self):
        for rows in ([], [dict(status='UNVERIFIABLE', reference_time=20.)],
                     anchors([8., 16.]), anchors([8., 9., 10.])):
            with self.subTest(rows=rows):
                result = fit_stable_clocks(rows, 32.)
                self.assertEqual(result['status'], 'UNVERIFIED')
                self.assertEqual(result['segments'], [])
                self.assertFalse(result['actual_render_verified'])

    def test_exact_minimum_distinct_points_and_span(self):
        result = fit_stable_clocks(anchors([8., 11., 14.]), 32.)
        self.assertEqual(len(result['segments']), 1)
        self.assertEqual(result['segments'][0]['anchor_count'], 3)
        short = fit_stable_clocks(anchors([8., 11., 13.999]), 32.)
        self.assertEqual(short['status'], 'UNVERIFIED')

    def test_irregular_sparse_clock_does_not_certify_the_gaps_or_edges(self):
        rows = anchors([50., 81., 120., 340., 700.], .999)
        result = fit_stable_clocks(rows, 800.)
        self.assertEqual(len(result['segments']), 1)
        gaps = result['unsupported_intervals']
        self.assertTrue(any(x['reason'] == 'BEFORE_OBSERVED_SUPPORT' for x in gaps))
        self.assertTrue(any(x['reason'] == 'AFTER_OBSERVED_SUPPORT' for x in gaps))
        self.assertTrue(any(x['start_sec'] < 300. < x['end_sec'] for x in gaps))
        self.assertTrue(result['proposal_only'])

    def test_duplicate_source_times_are_not_additional_votes(self):
        rows = anchors([8., 11., 14.])
        rows.extend([{**row, 'id': row['id'] + '-duplicate'} for row in list(rows)])
        result = fit_stable_clocks(rows, 32.)
        self.assertEqual(result['distinct_confirmed_events'], 3)
        self.assertEqual(result['compatible_duplicate_count'], 3)
        self.assertEqual(result['segments'][0]['anchor_count'], 3)
        self.assertEqual(len(result['segments'][0]['train_ids']), 3)
        self.assertEqual(len(result['segments'][0]['duplicate_event_ids']), 3)
        two = anchors([8., 16.]) * 10
        self.assertEqual(fit_stable_clocks(two, 32.)['status'], 'UNVERIFIED')

    def test_conflicting_duplicates_remain_explicitly_ambiguous(self):
        rows = anchors(np.arange(8., 100., 8.))
        rows.append({**rows[4], 'id': 'conflict', 'reference_time': rows[4]['reference_time'] + .4})
        result = fit_stable_clocks(rows, 108.)
        self.assertEqual(len(result['segments']), 1)
        self.assertTrue(any(x['status'] == 'AMBIGUOUS' and x.get('source_time') == rows[4]['target_time']
                            for x in result['unverified_observations']))
        self.assertNotIn('event-4', result['segments'][0]['train_ids'])

    def test_reference_reordering_is_not_an_automatic_target_omission(self):
        rows = anchors(np.arange(8., 80., 2.), offset_change=lambda t: -12. if t >= 40 else 0.)
        result = fit_stable_clocks(rows, 88.)
        self.assertEqual(result['status'], 'UNVERIFIED')
        self.assertEqual(result['segments'], [])

    def test_endpoint_conflict_has_no_two_sided_outlier_certificate(self):
        rows = anchors(np.arange(8., 128., 8.))
        rows[0]['reference_time'] += .7
        result = fit_stable_clocks(rows, 136.)
        self.assertEqual(result['status'], 'UNVERIFIED')
        self.assertEqual(result['rejected_anchors'], [])

    def test_source_anchor_contract_and_offset_only_rows(self):
        rows = [dict(target_time=t, offset=.15 - .001*t, uncertainty_sec=.02,
                     accepted_for_tracking=True, correlation=.8) for t in [8., 30., 80.]]
        result = fit_stable_clocks(rows, 100.)
        self.assertEqual(len(result['segments']), 1)
        self.assertAlmostEqual(result['segments'][0]['rate'], .999, places=10)
        self.assertAlmostEqual(result['segments'][0]['intercept_sec'], .15, places=10)
        # A generic row lacking a positive status is not silently a confirmed event.
        self.assertEqual(fit_stable_clocks([dict(target_time=8., offset=0.)], 32.)['status'], 'UNVERIFIED')

    def test_invalid_data_is_explicit_and_never_produces_reversed_coverage(self):
        rows = anchors([8., 16., 24.])
        rows += [dict(status='CONFIRMED', target_time=-6., reference_time=2., uncertainty_sec=.02),
                 dict(status='CONFIRMED', target_time=100., reference_time=100., uncertainty_sec=.02),
                 dict(status='CONFIRMED', target_time=12., reference_time=12., offset=4., uncertainty_sec=.02),
                 dict(status='CONFIRMED', target_time=float('nan'), reference_time=12., uncertainty_sec=.02)]
        result = fit_stable_clocks(rows, 32.)
        self.assertEqual(len(result['unverified_observations']), 4)
        self.assertTrue(all(0 <= x['start_sec'] < x['end_sec'] <= 32.
                            for x in result['unsupported_intervals']))
        json.dumps(result, allow_nan=False)

    def test_input_order_permutations_keep_the_same_models_and_event_ids(self):
        rows = anchors(np.arange(8., 168., 4.), .999,
                       offset_change=lambda t: .5 if t >= 80 else 0.)
        expected = fit_stable_clocks(rows, 176.)
        actual = fit_stable_clocks(list(reversed(rows)), 176.)
        for key in ('status', 'reason', 'segments', 'transitions', 'unsupported_intervals'):
            if key == 'segments':
                # Input indices are an audit address, not a measurement parameter.
                a = [{k:v for k,v in m.items() if k != 'input_indices'} for m in actual[key]]
                b = [{k:v for k,v in m.items() if k != 'input_indices'} for m in expected[key]]
                self.assertEqual(a, b)
            else:
                self.assertEqual(actual[key], expected[key])

    def test_settings_bounds_and_capacity_fail_explicitly(self):
        for kwargs in (dict(window_sec=0), dict(max_rate_change=1), dict(min_points=2),
                       dict(min_span_sec=float('nan')), dict(min_span_sec=.1),
                       dict(default_uncertainty_sec=0),
                       dict(duration=-1)):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    fit_stable_clocks([], **kwargs)
        with self.assertRaises(ValueError):
            fit_stable_clocks([{}] * 2001)

    def test_two_thousand_consistent_events_use_one_constant_clock(self):
        times = np.linspace(8., 7200., 2000)
        result = fit_stable_clocks(anchors(times, .9994, .12), 7210.)
        self.assertEqual(len(result['segments']), 1)
        self.assertEqual(result['segments'][0]['anchor_count'], 2000)
        self.assertAlmostEqual(result['segments'][0]['rate'], .9994, places=10)


if __name__ == '__main__':
    unittest.main()
