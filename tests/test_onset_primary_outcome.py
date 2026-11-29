"""A declared onset grid owns coverage; known auxiliary events retain vetoes."""
import copy
import unittest

from sync_outcome import assess_sync_outcome, ONSET_PRIMARY_GRID


def primary_rows():
    rows = []
    for index in range(12):
        time = 30.+60.*index
        rows.append(dict(timing_grid=ONSET_PRIMARY_GRID, evidence_kind='onset_common_audio',
                         target_time=time-.005, source_event_time=time-.005,
                         source_event_known=True, reference_time=time,
                         before_selected_offset=.005, before_selected_correlation=.72,
                         before_error=.005, before_uncertainty_sec=.012,
                         after_offset=0., after_correlation=.71, after_error=0.,
                         bidir_status='CONFIRMED_MAP', bidir_consensus_offset=0.,
                         bidir_left_correlation=.71, bidir_right_correlation=.70,
                         bidir_disagreement=.001, feature_backend=True,
                         uncertainty_sec=.012, feature_actual_output=True,
                         feature_verification_lost=False, feature_map_event_omitted=False))
    return rows


def unknown_auxiliary():
    return [dict(reference_time=5.+10.*index, target_time=5.+10.*index,
                 evidence_kind='spectral_common_audio', feature_backend=True,
                 source_event_time=None, source_event_known=False,
                 before_selected_offset=None, before_selected_correlation=None,
                 bidir_status='UNRESOLVED', bidir_consensus_offset=None,
                 after_offset=None, after_error=None, uncertainty_sec=None)
            for index in range(72)]


def unknown(row):
    row.update(source_event_time=None, source_event_known=False,
               before_selected_offset=None, before_selected_correlation=None,
               after_offset=None, after_correlation=None, after_error=None,
               bidir_status='UNRESOLVED', bidir_consensus_offset=None,
               bidir_left_correlation=None, bidir_right_correlation=None,
               bidir_disagreement=None, uncertainty_sec=None)


class OnsetPrimaryOutcomeTests(unittest.TestCase):
    def assess(self, rows, **kwargs):
        return assess_sync_outcome(dict(validation_points=rows), duration=720.,
                                   output_created=True, **kwargs)

    def test_twelve_primary_controls_are_not_diluted_by_unknown_auxiliary_grids(self):
        rows = primary_rows()+unknown_auxiliary()
        saved = copy.deepcopy(rows)
        result = self.assess(rows)
        self.assertEqual(result['status'], 'SYNCHRONIZED')
        self.assertTrue(result['alignment_confirmed'])
        primary = result['primary_evidence']
        self.assertEqual(primary['scheduled_windows'], 12)
        self.assertEqual(primary['known_windows'], 12)
        self.assertEqual(primary['aligned_windows'], 12)
        self.assertEqual(primary['unknown_windows'], 0)
        self.assertEqual(primary['time_bins'], list(range(6)))
        self.assertEqual(primary['known_fraction'], 1.)
        self.assertEqual(result['auxiliary_evidence']['scheduled_windows'], 72)
        self.assertEqual(result['auxiliary_evidence']['unknown_source_windows'], 72)
        self.assertEqual(rows, saved)

    def test_every_unknown_primary_control_stays_in_the_seventy_percent_denominator(self):
        for indices, confirmed in (((1, 3, 5), True), ((1, 3, 5, 7), False)):
            with self.subTest(indices=indices):
                rows = primary_rows()
                for index in indices:
                    unknown(rows[index])
                result = self.assess(rows+unknown_auxiliary())
                self.assertEqual(result['alignment_confirmed'], confirmed)
                self.assertEqual(result['primary_evidence']['scheduled_windows'], 12)
                self.assertEqual(result['primary_evidence']['known_windows'], 12-len(indices))
                self.assertAlmostEqual(result['primary_evidence']['known_fraction'], (12-len(indices))/12)

    def test_known_controls_in_one_corner_do_not_establish_full_time_coverage(self):
        rows = primary_rows()
        for index, row in enumerate(rows):
            row['reference_time'] = float(index+1)
        result = self.assess(rows+unknown_auxiliary())
        self.assertEqual(result['status'], 'UNVERIFIED')
        self.assertFalse(result['alignment_confirmed'])
        self.assertEqual(result['primary_evidence']['time_bins'], [0])

    def test_a_known_auxiliary_pcm_discrepancy_vetoes_perfect_primary_controls(self):
        auxiliary = dict(reference_time=400., target_time=399.9, source_event_time=399.9,
                         source_event_known=True, evidence_kind='protected_first_channel_pcm',
                         feature_backend=False, before_selected_offset=.1,
                         before_selected_correlation=.96, after_error=.1, after_offset=.1,
                         bidir_status='CONFIRMED_DISCREPANCY', bidir_consensus_offset=.1,
                         bidir_left_correlation=.96, bidir_right_correlation=.96,
                         bidir_disagreement=.0001, uncertainty_sec=.0001)
        result = self.assess(primary_rows()+unknown_auxiliary()+[auxiliary])
        self.assertEqual(result['status'], 'NOT_SYNCHRONIZED')
        self.assertFalse(result['alignment_confirmed'])
        self.assertEqual(result['auxiliary_evidence']['known_event_veto_count'], 1)

    def test_a_lost_known_auxiliary_event_vetoes_even_without_an_after_measurement(self):
        for omitted in (False, True):
            with self.subTest(omitted=omitted):
                auxiliary = dict(reference_time=400., source_event_time=399.9,
                                 source_event_known=True, evidence_kind='protected_first_channel_pcm',
                                 feature_backend=False, before_selected_offset=.1,
                                 before_selected_correlation=.96, bidir_status='UNRESOLVED',
                                 after_error=None, after_offset=None,
                                 feature_verification_lost=not omitted, feature_map_event_omitted=omitted)
                result = self.assess(primary_rows()+[auxiliary])
                self.assertEqual(result['status'], 'NOT_SYNCHRONIZED')
                self.assertFalse(result['alignment_confirmed'])
                self.assertEqual(result['auxiliary_evidence']['known_event_loss_count'], 1)

    def test_known_auxiliary_feature_error_keeps_its_uncertainty_bound(self):
        for error, confirmed in ((.10, False), (.025, True)):
            with self.subTest(error=error):
                auxiliary = dict(reference_time=400., source_event_time=399.9,
                                 source_event_known=True, feature_backend=True,
                                 evidence_kind='spectral_common_audio', uncertainty_sec=.012,
                                 before_selected_offset=.1, before_selected_correlation=.8,
                                 after_error=error, bidir_status='UNRESOLVED')
                result = self.assess(primary_rows()+[auxiliary])
                self.assertEqual(result['alignment_confirmed'], confirmed)

    def test_output_only_matches_cannot_promote_unknown_original_controls(self):
        rows = primary_rows()
        for index in (1, 3, 5, 7):
            rows[index].update(source_event_known=False, source_event_time=None,
                               before_selected_offset=None, before_selected_correlation=None)
        result = self.assess(rows)
        self.assertFalse(result['alignment_confirmed'])
        self.assertEqual(result['primary_evidence']['unknown_windows'], 4)
        self.assertEqual(result['primary_evidence']['aligned_windows'], 8)

    def test_declared_primary_grid_is_not_replaced_with_a_better_pcm_grid(self):
        rows = primary_rows()
        for index in range(3, 12):
            unknown(rows[index])
        pcm = dict(actual_output_windows=[dict(status='VERIFIED', score=.99, residual_sec=0.,
                    reference_time=30.+60.*index) for index in range(12)])
        result = self.assess(rows, pcm_report=pcm)
        self.assertTrue(result['pcm_evidence']['sufficient'])
        self.assertFalse(result['primary_evidence']['sufficient'])
        self.assertEqual(result['status'], 'UNVERIFIED')

    def test_without_explicit_marker_the_existing_combined_coverage_is_preserved(self):
        rows = primary_rows()+unknown_auxiliary()
        for row in rows:
            row.pop('timing_grid', None)
        result = self.assess(rows)
        self.assertFalse(result['alignment_confirmed'])
        self.assertEqual(result['spectral_evidence']['scheduled_windows'], 84)
        self.assertNotIn('primary_evidence', result)
        self.assertNotIn('auxiliary_evidence', result)

    def test_marked_other_method_does_not_activate_or_join_the_primary_grid(self):
        rows = primary_rows()+unknown_auxiliary()
        for row in rows:
            row.update(timing_grid=ONSET_PRIMARY_GRID, evidence_kind='spectral_common_audio')
        result = self.assess(rows)
        self.assertFalse(result['alignment_confirmed'])
        self.assertNotIn('primary_evidence', result)
        self.assertEqual(result['spectral_evidence']['scheduled_windows'], 84)

        # The same mistagged auxiliary schedule cannot dilute a genuine
        # primary schedule, including its explicitly retained UNKNOWN rows.
        genuine = primary_rows()
        unknown(genuine[1])
        result = self.assess(genuine+rows)
        self.assertTrue(result['alignment_confirmed'])
        self.assertEqual(result['primary_evidence']['scheduled_windows'], 12)
        self.assertEqual(result['primary_evidence']['unknown_windows'], 1)
        self.assertEqual(result['auxiliary_evidence']['scheduled_windows'], 84)


if __name__ == '__main__':
    unittest.main()
