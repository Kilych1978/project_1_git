"""A clock edit cannot pass by turning a known event into a missing number."""
import csv
from pathlib import Path
import tempfile
import unittest

from safety import assess_safe_validation, save_dense_safety_validation_csv


class LostSourceEvidenceTests(unittest.TestCase):
    def row(self, **extra):
        return dict(target_time=12., source_event_time=12., source_event_known=True,
                    before_error=.2, after_error=None, **extra)

    def test_omitted_known_event_vetoes_without_after_error(self):
        result = assess_safe_validation([self.row(feature_map_event_omitted=True)])
        self.assertFalse(result['passed'])
        self.assertEqual(result['verification_lost_count'], 1)
        self.assertEqual(result['total_points'], 1)
        self.assertTrue(result['verification_lost_points'][0]['source_event_omitted'])

    def test_lost_known_evidence_cannot_be_hidden_in_quarantine(self):
        result = assess_safe_validation([self.row(feature_verification_lost=True)],
                                        excluded_times=[12.])
        self.assertFalse(result['passed'])
        self.assertEqual(result['excluded_count'], 0)
        self.assertEqual(result['verification_lost_count'], 1)

    def test_unknown_source_is_not_a_proven_regression(self):
        row = self.row(feature_map_event_omitted=True)
        row['source_event_known'] = False
        result = assess_safe_validation([row])
        self.assertEqual(result['verification_lost_count'], 0)
        self.assertEqual(result['total_points'], 0)

    def test_known_loss_is_not_cancelled_by_another_improvement(self):
        rows = [self.row(feature_verification_lost=True),
                dict(target_time=20., before_error=.3, after_error=.001)]
        result = assess_safe_validation(rows)
        self.assertFalse(result['passed'])
        self.assertEqual(result['improved_count'], 1)
        self.assertEqual(result['considered_points'], 2)

    def test_dense_csv_preserves_absent_exact_coordinates_as_blank(self):
        row = self.row(feature_map_event_omitted=True, predicted_offset=None)
        with tempfile.TemporaryDirectory() as directory:
            path = save_dense_safety_validation_csv(Path(directory), [row], [row])
            with path.open(encoding='utf-8-sig', newline='') as stream:
                record = list(csv.DictReader(stream, delimiter=';'))[0]
        self.assertEqual(record['candidate_offset_sec'], '')
        self.assertEqual(record['safe_offset_sec'], '')
        self.assertEqual(record['candidate_after_error_sec'], '')
        self.assertEqual(record['before_error_sec'], '0.200000')


if __name__ == '__main__':
    unittest.main()
