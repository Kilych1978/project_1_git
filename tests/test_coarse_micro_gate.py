import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from coarse_micro_gate import maybe_refine_rendered_audio
from sync_outcome import assess_sync_outcome


def events(offset=2., uncertainty=.02, count=8):
    return [dict(target_time=float(t), source_event_time=float(t), source_event_known=True,
                 reference_time=float(t + offset), feature_backend=True, feature_status='CONFIRMED',
                 before_selected_offset=offset, before_error=abs(offset), after_error=abs(offset),
                 uncertainty_sec=uncertainty, bidir_status='CONFIRMED_DISCREPANCY',
                 bidir_consensus_offset=offset, bidir_left_correlation=.9,
                 bidir_right_correlation=.9, bidir_disagreement=0.)
            for t in np.linspace(10., 110., count)]


class CoarseMicroGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original = self.root / 'original.ac3'
        self.original.write_bytes(b'Original source must remain byte-identical.')
        self.selected = SimpleNamespace(target=SimpleNamespace(path=self.original, duration=120.))
        self.mapping = dict(target_time=np.array([0., 120.]), offset=np.array([0., 0.]))
        self.result = dict(output_path=self.original, copied_without_reencode=True,
                           fallback_to_baseline=True, codec_plan={'encoder': 'copy'})
        self.callback_result = (object(), object(), {'status': 'CALLBACK_SENTINEL'})
        self.callback = Mock(return_value=self.callback_result)

    def call(self, rows=None, *, analysis=None, result=None):
        self.evidence = Mock()
        self.evidence.validate.return_value = events() if rows is None else rows
        if analysis is None:
            analysis = {'coarse_evidence': self.evidence}
        with contextlib.redirect_stdout(io.StringIO()):
            value = maybe_refine_rendered_audio(self.selected, analysis, self.mapping,
                                                self.result if result is None else result,
                                                self.root / 'reports', self.callback)
        return value, analysis

    def test_proven_gross_offsets_skip_micro_without_creating_audio_or_success(self):
        rows = events()
        original_rows = copy.deepcopy(rows)
        before = self.original.read_bytes()
        (mapping, result, report), _ = self.call(rows)
        self.callback.assert_not_called()
        self.evidence.validate.assert_called_once_with(self.mapping, 120., interval_sec=60.)
        self.assertIs(mapping, self.mapping)
        self.assertIs(result, self.result)
        self.assertEqual(report['status'], 'SKIPPED_MACRO_UNALIGNED')
        for key in ('measurements', 'actual_output_windows', 'independent_windows'):
            self.assertEqual(report[key], [])
        self.assertFalse(report['output_created'])
        self.assertIsNone(report['output_file'])
        self.assertEqual(self.original.read_bytes(), before)
        self.assertEqual(rows, original_rows)
        self.assertEqual(sorted(path.name for path in (self.root / 'reports').iterdir()),
                         ['14_pcm_micro_validation.jpg', 'PCM_MICRO_REPORT.json', 'PCM_MICRO_REPORT_RU.txt'])
        self.assertFalse(list((self.root / 'reports').glob('*.wav')))
        persisted = json.loads((self.root / 'reports' / 'PCM_MICRO_REPORT.json').read_text())
        self.assertEqual(persisted['status'], report['status'])
        self.assertFalse(persisted['skip_evidence']['unknown_offsets_filled_with_zero'])
        outcome = assess_sync_outcome({'validation_points': rows}, report, output_created=False, duration=120.)
        self.assertEqual(outcome['status'], 'NOT_SYNCHRONIZED')
        self.assertFalse(outcome['alignment_confirmed'])

    def test_six_and_ten_ms_offsets_keep_the_existing_pcm_callback(self):
        for offset in (.006, -.010):
            with self.subTest(offset=offset):
                self.callback.reset_mock()
                value, analysis = self.call(events(offset))
                self.assertIs(value, self.callback_result)
                self.callback.assert_called_once_with(self.selected, analysis, self.mapping, self.result, self.root / 'reports')

    def test_legacy_without_feature_backend_keeps_callback_without_querying_evidence(self):
        value, analysis = self.call(analysis={})
        self.assertIs(value, self.callback_result)
        self.evidence.validate.assert_not_called()
        self.callback.assert_called_once_with(self.selected, analysis, self.mapping, self.result, self.root / 'reports')

    def test_a_newly_rendered_coarse_file_always_gets_the_existing_pcm_path(self):
        result = dict(self.result, copied_without_reencode=False, output_path=self.root / 'coarse.wav')
        value, analysis = self.call(result=result)
        self.assertIs(value, self.callback_result)
        self.evidence.validate.assert_not_called()
        self.callback.assert_called_once_with(self.selected, analysis, self.mapping, result, self.root / 'reports')

    def test_unknown_and_ambiguous_numeric_averages_are_not_gross_evidence(self):
        for status in ('UNVERIFIABLE', 'AMBIGUOUS'):
            with self.subTest(status=status):
                self.callback.reset_mock()
                rows = events(4.)
                for row in rows:
                    row.update(feature_status=status, source_event_known=False, source_event_time=None,
                               before_selected_offset=None, before_error=None, after_error=None)
                value, _ = self.call(rows)
                self.assertIs(value, self.callback_result)
                self.callback.assert_called_once()

    def test_uncertainty_is_subtracted_before_comparing_with_the_gross_threshold(self):
        value, _ = self.call(events(.30, uncertainty=.10))
        self.assertIs(value, self.callback_result)
        self.callback.assert_called_once()

    def test_too_few_or_concentrated_events_cannot_skip_the_pcm_path(self):
        for rows in (events(count=4), [dict(row, source_event_time=12.) for row in events()],
                     [dict(row, source_event_time=10.+i) for i, row in enumerate(events())]):
            self.callback.reset_mock()
            value, _ = self.call(rows)
            self.assertIs(value, self.callback_result)
            self.callback.assert_called_once()

    def test_large_offsets_in_a_minority_do_not_skip_near_aligned_evidence(self):
        rows = events()
        for row in rows[4:]:
            row.update(before_selected_offset=.006, before_error=.006, after_error=.006)
        value, _ = self.call(rows)
        self.assertIs(value, self.callback_result)
        self.callback.assert_called_once()

    def test_unavailable_evidence_is_not_reinterpreted_as_a_gross_offset(self):
        evidence = Mock()
        evidence.validate.side_effect = RuntimeError('Feature measurement unavailable.')
        value, _ = self.call(analysis={'coarse_evidence': evidence})
        self.assertIs(value, self.callback_result)
        self.callback.assert_called_once()


if __name__ == '__main__':
    unittest.main()
