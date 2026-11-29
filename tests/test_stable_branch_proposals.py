"""Local source-clock support never grants a montage boundary or render."""
import copy
import json
import math
import unittest

import numpy as np

from stable_clock import fit_stable_clocks


def events(times, change=lambda time: 0., uncertainty=.020):
    return [dict(id=f'event-{index}', status='CONFIRMED', source_event_time=float(time),
                 reference_time=float(time) + .4 + change(float(time)),
                 uncertainty_sec=uncertainty)
            for index, time in enumerate(times)]


class StableBranchProposalTests(unittest.TestCase):
    def assert_no_authorization(self, result):
        for name in ('actual_render_verified', 'boundary_verified', 'cut_authorized',
                     'render_authorized', 'multi_clock_ready', 'time_varying_rates_generated'):
            self.assertFalse(result[name], name)
        for transition in result['transitions'] + result['candidate_transitions']:
            self.assertEqual(transition['boundary_type'], 'UNKNOWN')
            self.assertFalse(transition['boundary_verified'])
            self.assertFalse(transition['cut_authorized'])
            self.assertFalse(transition['render_authorized'])
            self.assertIsNone(transition['chosen_source_cut'])
            self.assertFalse(transition['interpolation_as_tempo_ramp_allowed'])

    def assert_original_intervals(self, result, rows):
        by_id = {row['id']: row for row in rows}
        for model in result['segments'] + result['candidate_segments']:
            self.assertTrue(model['constant_rate'])
            for identifier in model['train_ids']:
                row = by_id[identifier]
                predicted = model['rate'] * row['source_event_time'] + model['intercept_sec']
                self.assertLessEqual(abs(predicted - row['reference_time']),
                                     row['uncertainty_sec'] + 1e-9)
                self.assertGreaterEqual(model['uncertainty_sec'], row['uncertainty_sec'])

    def test_one_affine_clock_is_distinguished_from_unresolved_branches(self):
        result = fit_stable_clocks(events(np.arange(8., 160., 4.)), 168.)
        self.assertEqual(result['status'], 'STABLE_CLOCKS_PROPOSED')
        self.assertEqual(result['proposal_kind'], 'ONE_AFFINE_CLOCK_PROPOSAL')
        self.assertTrue(result['all_confirmed_events_fit_one_clock'])
        self.assertTrue(result['all_retained_events_fit_one_clock'])
        self.assertEqual(result['candidate_segments'], [])
        self.assert_no_authorization(result)

    def test_close_jump_inside_rate_cone_remains_an_unresolved_branch_proposal(self):
        rows = events(np.arange(8., 200., 8.), lambda time: .3 if time >= 100. else 0.)
        original = copy.deepcopy(rows)
        result = fit_stable_clocks(rows, 208.)
        self.assertEqual(rows, original)
        self.assertEqual(result['status'], 'UNVERIFIED')
        self.assertEqual(result['segments'], [])
        self.assertEqual(result['proposal_kind'], 'CANDIDATE_BRANCHES_UNRESOLVED_TRANSITIONS')
        self.assertEqual(len(result['candidate_segments']), 2)
        self.assertTrue(result['all_retained_events_assigned_to_proposals'])
        self.assertFalse(result['all_confirmed_events_fit_one_clock'])
        transition = result['candidate_transitions'][0]
        self.assertFalse(transition['continuous_transition_excluded'])
        self.assertFalse(transition['continuous_rate_cone_violation'])
        self.assertTrue(any(interval['reason'] == 'UNRESOLVED_CLOCK_TRANSITION'
                            for interval in result['unsupported_intervals']))
        self.assert_original_intervals(result, rows)
        self.assert_no_authorization(result)

    def test_smooth_sigmoid_produces_no_ready_jump_or_midpoint(self):
        rows = events(np.arange(8., 128., 4.),
                      lambda time: .13 * math.tanh((time - 62.) / 1.7))
        result = fit_stable_clocks(rows, 136.)
        self.assertEqual(result['status'], 'UNVERIFIED')
        self.assertEqual(result['segments'], [])
        self.assertTrue(result['candidate_segments'])
        self.assertTrue(all(not transition['continuous_transition_excluded']
                            for transition in result['candidate_transitions']))
        self.assert_original_intervals(result, rows)
        self.assert_no_authorization(result)

    def test_many_known_conflicts_preserve_local_support_and_every_original_event(self):
        rows = events(np.arange(8., 328., 4.))
        for index in (10, 20, 30, 40, 50, 60, 70):
            rows[index]['reference_time'] += .8
        result = fit_stable_clocks(rows, 336.)
        self.assertEqual(result['status'], 'UNVERIFIED')
        self.assertEqual(result['segments'], [])
        self.assertTrue(result['candidate_segments'])
        self.assertEqual(result['rejected_anchors'], [])
        self.assertTrue(result['unassigned_confirmed_observations'])
        assigned = {identifier for model in result['candidate_segments']
                    for identifier in model['train_ids']}
        unassigned = {identifier for row in result['unassigned_confirmed_observations']
                      for identifier in row['train_ids']}
        self.assertEqual(assigned | unassigned, {row['id'] for row in rows})
        self.assertFalse(assigned & unassigned)
        for model in result['candidate_segments']:
            self.assertGreaterEqual(model['anchor_count'], 6)
            self.assertGreaterEqual(model['source_end_sec'] - model['source_start_sec'], 24.)
            for index, row in enumerate(rows):
                if model['source_start_sec'] <= row['source_event_time'] <= model['source_end_sec']:
                    self.assertIn(index, model['input_indices'])
        for row in result['unassigned_confirmed_observations']:
            self.assertTrue(any(interval['start_sec'] <= row['source_time'] <= interval['end_sec']
                                for interval in result['unsupported_intervals']))
        self.assert_original_intervals(result, rows)
        self.assert_no_authorization(result)
        json.dumps(result, allow_nan=False)

    def test_one_rejected_known_event_does_not_claim_all_confirmed_events_fit(self):
        rows = events(np.arange(8., 208., 8.))
        rows[12]['reference_time'] += 1.7
        result = fit_stable_clocks(rows, 216.)
        self.assertEqual(result['proposal_kind'], 'ONE_AFFINE_CLOCK_WITH_UNSUPPORTED_CONFLICTS')
        self.assertFalse(result['all_confirmed_events_fit_one_clock'])
        self.assertTrue(result['all_retained_events_fit_one_clock'])
        rejected = result['rejected_anchors'][0]
        self.assertEqual(rejected['input_indices'], [12])
        self.assertEqual(rejected['reference_interval_sec'],
                         [rows[12]['reference_time'] - .02, rows[12]['reference_time'] + .02])
        self.assert_no_authorization(result)

    def test_local_candidates_split_at_an_explicitly_rejected_known_event(self):
        rows = events(np.arange(8., 328., 4.))
        # The unsupported endpoint prevents a complete partition. The interior
        # event has two-sided evidence, but must remain a hole in local support.
        for index in (0, 25):
            rows[index]['reference_time'] += .8
        result = fit_stable_clocks(rows, 336.)
        self.assertEqual(result['status'], 'UNVERIFIED')
        self.assertEqual(len(result['rejected_anchors']), 1)
        rejected = result['rejected_anchors'][0]
        self.assertEqual(rejected['train_ids'], ['event-25'])
        self.assertEqual(len(result['candidate_segments']), 2)
        self.assertTrue(all(not (model['source_start_sec'] < rejected['source_time'] <
                                 model['source_end_sec']) for model in result['candidate_segments']))
        self.assert_original_intervals(result, rows)
        self.assert_no_authorization(result)

    def test_small_individual_interval_conflict_is_not_averaged_away(self):
        rows = events(np.arange(8., 208., 8.))
        # Its contribution to the mean squared residual is small, but every
        # declared interval must be feasible for a claimed whole-track clock.
        rows[12]['reference_time'] += .041
        result = fit_stable_clocks(rows, 216.)
        self.assertFalse(result['all_confirmed_events_fit_one_clock'])
        self.assertEqual(result['segments'], [])
        self.assert_original_intervals(result, rows)
        self.assert_no_authorization(result)

    def test_conflicting_duplicates_keep_each_declared_interval(self):
        rows = events(np.arange(8., 160., 8.))
        rows.append({**rows[5], 'id': 'contradiction',
                     'reference_time': rows[5]['reference_time'] + .4})
        result = fit_stable_clocks(rows, 168.)
        conflict = next(row for row in result['unverified_observations']
                        if row.get('observations'))
        self.assertEqual({row['ids'][0] for row in conflict['observations']},
                         {'event-5', 'contradiction'})
        self.assertFalse(result['all_confirmed_events_fit_one_clock'])
        self.assert_no_authorization(result)

    def test_true_edit_still_needs_boundary_proof_and_missing_events_stay_unknown(self):
        rows = events(np.arange(8., 136., 2.), lambda time: .8 if time >= 64. else 0.)
        rows[40].update(status='UNVERIFIABLE', source_event_time=None,
                        source_event_known=False, uncertainty_sec=None)
        result = fit_stable_clocks(rows, 144.)
        self.assertEqual(len(result['segments']), 2)
        self.assertEqual(result['proposal_kind'], 'AFFINE_BRANCHES_UNVERIFIED_BOUNDARIES')
        self.assertTrue(result['transitions'][0]['continuous_transition_excluded'])
        unknown = result['unverified_observations'][0]
        self.assertIsNone(unknown['source_time'])
        self.assertFalse(result['unknown_offsets_filled_with_zero'])
        self.assert_no_authorization(result)
        silence = fit_stable_clocks([dict(status='UNVERIFIABLE', reference_time=20.)], 40.)
        self.assertEqual(silence['candidate_segments'], [])
        self.assertEqual(silence['proposal_kind'], 'NO_SUPPORTED_CLOCK')
        self.assert_no_authorization(silence)


if __name__ == '__main__':
    unittest.main()
