import copy
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from clock_plan import assemble_clock_plan, time_map_from_clock_plan
import confidence
import mapper
from source_clock_display import prepare_source_clock_display


class Progress:
    def stage(self, *args): pass
    def update(self, *args): pass
    def done(self, *args): pass


def candidate():
    """Reporting fixture with distinct measured primary contexts and errors."""
    plan = assemble_clock_plan([dict(rate=1.0001, intercept_sec=.011)], [], 720., 721.)
    proposal = dict(proposal_basis='REGIONAL_SOURCE_ONSETS', plan_candidate=plan,
                    eligibility=dict(eligible=True), regional_raw_protection=dict(passed=True),
                    training_observations=[], verification_observations=[], region_windows=[])
    for index, source in enumerate((15., 75., 135., 195., 255., 315., 435., 555.)):
        role = 'REGIONAL_TRAIN' if index in (0, 2, 4) else 'REGIONAL_VERIFY'
        context_id = role.lower()+':'+str(index)
        score, margin = .46+.031*index, .037+.002*index
        reference = 1.0001*source+.011+(.0005 if index % 2 else -.0002)
        event = dict(id=context_id, context_id=context_id, role=role, status='CONFIRMED',
                     source_event_known=True, source_event_time=source, target_time=source,
                     reference_time=reference, score=score, uncertainty_sec=.012,
                     window_index=4, window_role='HOLD', observer='onset',
                     proof=dict(context_id=context_id, independently_validated_protocol=True,
                                immutable_evidence_validated=True, selected_window_role='HOLD',
                                selected_window_index=4, observer='onset'))
        windows = [dict(role='TRAIN') for _ in range(4)]+[
            dict(role='HOLD', support='SUPPORTED', source_time=source,
                 frozen_reference_time=reference, frozen_score=score)]
        audit = dict(context_id=context_id, role=role, status='CONFIRMED', independent=True,
                     selected_hold_window_index=4,
                     attempts=[dict(observer='onset', protocol_valid=True, evidence_validated=True,
                                    positive_conflict=False, measurement=dict(supported=True,
                                    hold_rival_margin=margin, windows=windows))])
        key = 'training_observations' if role == 'REGIONAL_TRAIN' else 'verification_observations'
        proposal[key].append(event)
        proposal['region_windows'].append(audit)
    return proposal


class SourceClockDisplayTests(unittest.TestCase):
    def test_other_proposal_paths_are_unchanged(self):
        for proposal in (None, {}, dict(proposal_basis='RAW_PCM', plan_candidate={})):
            self.assertIsNone(prepare_source_clock_display(proposal, 720., 721.))

    def test_exact_plan_is_displayed_without_legacy_anchor_fit(self):
        proposal = candidate()
        before = copy.deepcopy(proposal)
        with patch('mapper.build_final_sync_map', side_effect=AssertionError('Legacy map called')), \
             patch('mapper.clean_anchor_points', side_effect=AssertionError('Legacy filters called')), \
             patch('confidence.build_confidence_aware_anchors', side_effect=AssertionError('Legacy confidence called')):
            result = prepare_source_clock_display(proposal, 720., 721.)
        self.assertEqual(proposal, before)
        sync_map, trusted, rows = result['map_result']['map'], result['trusted'], result['rows']
        self.assertIs(sync_map['native_clock_plan'], proposal['plan_candidate'])
        self.assertEqual((sync_map['target_time'][0], sync_map['target_time'][-1]), (0., 720.))
        np.testing.assert_allclose(np.diff(sync_map['target_time']), .25)
        np.testing.assert_allclose(sync_map['reference_time'], 1.0001*sync_map['target_time']+.011)
        self.assertEqual(len(rows), 8)
        self.assertEqual(list(trusted['roles']).count('REGIONAL_TRAIN'), 3)
        self.assertEqual(list(trusted['roles']).count('REGIONAL_VERIFY'), 5)
        self.assertTrue(np.all(trusted['keep']))
        self.assertTrue(np.all(trusted['classes'] == 'SOURCE_COARSE_CLOCK'))
        np.testing.assert_array_equal(trusted['confidence'], trusted['correlations'])
        np.testing.assert_array_equal(trusted['anchor_confidence'], trusted['correlations'])
        self.assertTrue(np.all(trusted['confidence'] < 1.))
        np.testing.assert_allclose(trusted['margins'], [.037+.002*i for i in range(8)])
        self.assertIn('CONTEXT_CLOCK_UNIQUENESS', trusted['margin_scope'])
        self.assertIn('not PCM correlation', rows[0]['margin_scope'])
        self.assertAlmostEqual(result['map_result']['metrics']['map_fit_max_error'], .0005)
        self.assertAlmostEqual(result['map_result']['metrics']['map_fit_mean_error'], .00035)

    def test_unknown_context_and_query_centers_never_become_anchors(self):
        proposal = candidate()
        proposal['training_observations'].append(dict(status='UNVERIFIABLE', source_event_known=False,
                                                    target_time=0., query_source_time=0.))
        proposal['training_observations'][0]['query_source_time'] = 999.
        result = prepare_source_clock_display(proposal, 720., 721.)
        self.assertEqual(len(result['rows']), 8)
        self.assertNotIn(0., result['trusted']['times'])
        self.assertNotIn(999., result['trusted']['times'])

    def test_missing_or_contradictory_primary_proof_fails_closed(self):
        mutations = [
            lambda p: p['eligibility'].update(eligible=False),
            lambda p: p['regional_raw_protection'].update(passed=False),
            lambda p: p.update(plan_candidate=None),
            lambda p: p['training_observations'][0].update(source_event_known=False),
            lambda p: p['training_observations'][0].pop('score'),
            lambda p: p['training_observations'][0].pop('proof'),
            lambda p: p['region_windows'][0]['attempts'][0]['measurement'].pop('hold_rival_margin'),
            lambda p: p['region_windows'][0]['attempts'][0].update(evidence_validated=False),
            lambda p: p['region_windows'][0]['attempts'][0]['measurement']['windows'][4].update(frozen_score=.99),
            lambda p: p['region_windows'][0].update(independent=False),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                proposal = candidate()
                mutate(proposal)
                with self.assertRaises(ValueError):
                    prepare_source_clock_display(proposal, 720., 721.)

    def test_wrong_durations_and_multiple_native_pieces_are_refused(self):
        with self.assertRaises(ValueError):
            prepare_source_clock_display(candidate(), 719., 721.)
        proposal = candidate()
        proposal['plan_candidate']['mapping']['pieces'] = [
            dict(target=[0., 360.], reference=[.011, 360.047]),
            dict(target=[360., 720.], reference=[360.047, 720.083])]
        self.assertEqual(len(time_map_from_clock_plan(proposal['plan_candidate']).pieces), 2)
        with self.assertRaises(ValueError):
            prepare_source_clock_display(proposal, 720., 721.)

    def test_changed_exact_clock_cannot_reuse_unrelated_primary_measurements(self):
        proposal = candidate()
        proposal['plan_candidate'] = assemble_clock_plan(
            [dict(rate=1.0001, intercept_sec=.511)], [], 720., 721.)
        with self.assertRaises(ValueError):
            prepare_source_clock_display(proposal, 720., 721.)

    def test_existing_mapper_and_confidence_report_contracts(self):
        result = prepare_source_clock_display(candidate(), 720., 721.)
        map_result, trusted = result['map_result'], result['trusted']
        sync_map = map_result['map']
        selected = SimpleNamespace(reference=SimpleNamespace(path=Path('reference.wav'), duration=721.),
                                   target=SimpleNamespace(path=Path('source.wav'), duration=720.))
        with tempfile.TemporaryDirectory() as tmp:
            directory, progress = Path(tmp), Progress()
            mapper.save_map_quality_jpeg(directory, map_result, progress)
            final = mapper.finalize_map_analysis(selected, directory, {}, map_result, progress)
            self.assertTrue(final['report_path'].exists())
            confidence.save_confidence_points_csv(directory, trusted, progress)
            confidence.save_confidence_map_csv(directory, sync_map, progress)
            confidence.save_confidence_map_jpeg(directory, sync_map, sync_map, trusted, progress)
            confidence.save_confidence_report(directory, trusted, sync_map, sync_map)
            with (directory/confidence.CONFIDENCE_POINTS_CSV).open(encoding='utf-8-sig') as stream:
                saved = list(csv.DictReader(stream, delimiter=';'))
            self.assertEqual(len(saved), 8)
            self.assertTrue(all(row['class'] == 'SOURCE_COARSE_CLOCK' and row['kept'] == 'YES' for row in saved))
            self.assertEqual(float(saved[0]['correlation']), .46)
            self.assertEqual(float(saved[0]['margin']), .037)


if __name__ == '__main__':
    unittest.main()
