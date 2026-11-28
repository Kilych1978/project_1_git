"""Source provenance, mmap lifetime and exact clock routing at the shell edge."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from clock_plan import assemble_clock_plan
from stable_alignment import prepare_stable_alignment, stable_candidate_map


class StableAlignmentTests(unittest.TestCase):
    def test_only_original_decoded_channels_feed_classic_clock_proposal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ref = np.arange(4800, dtype='<i2')
            target = ref[::-1].copy()
            ref.tofile(root / 'ref.pcm')
            target.tofile(root / 'target.pcm')
            inputs = []

            def propose(r, s, rate, observations, **kwargs):
                np.testing.assert_array_equal(r, ref)
                np.testing.assert_array_equal(s, target)
                self.assertEqual(rate, 48000)
                self.assertEqual(observations[0]['offset'], .006)
                inputs.extend((r, s))
                return {'status': 'UNVERIFIED', 'reason': 'Short source support.', 'plan_candidate': None}

            analysis = {'reference_pcm': root / 'ref.pcm', 'target_pcm': root / 'target.pcm'}
            with patch('stable_coarse_proposal.propose_stable_coarse', side_effect=propose):
                result = prepare_stable_alignment(analysis, {'local_results': [
                    {'target_time': .05, 'offset': .006, 'correlation': .99, 'margin': .2}]},
                    SimpleNamespace(target=SimpleNamespace(duration=.1)), root / 'report', None)
            self.assertEqual(result['status'], 'UNVERIFIED')
            self.assertTrue(all(array._mmap.closed for array in inputs))
            self.assertFalse(list((root / 'report').rglob('*.wav')))
            self.assertIsNone(json.loads((root / 'report' / 'STABLE_CLOCK_REPORT.json').read_text())['plan_candidate'])

    def test_failed_source_observer_does_not_leave_mmaps_or_grant_render_permission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.zeros(4800, dtype='<i2').tofile(root / 'channel.pcm')
            captured = []

            def unavailable(r, s, *args, **kwargs):
                captured.extend((r, s))
                raise ValueError('Independent raw evidence unavailable.')

            with patch('stable_coarse_proposal.propose_stable_coarse', side_effect=unavailable):
                report = prepare_stable_alignment(
                    {'reference_pcm': root / 'channel.pcm', 'target_pcm': root / 'channel.pcm'}, {},
                    SimpleNamespace(target=SimpleNamespace(duration=.1)), root / 'report', None)
            self.assertFalse(report['render_authorized'])
            self.assertIsNone(report['plan_candidate'])
            self.assertTrue(all(array._mmap.closed for array in captured))

    def test_exact_clock_retains_true_source_extent_and_fractional_offset(self):
        plan = assemble_clock_plan([{'rate': .999, 'intercept_sec': -.006123}], [], 90., 90.)
        previous = {'offset': np.zeros(100)}
        result = stable_candidate_map({'plan_candidate': plan}, previous)
        np.testing.assert_allclose(result['reference_time'], [.0-.006123, 90*.999-.006123], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(result['target_time'], [0., 90.])
        self.assertIs(result['native_clock_plan'], plan)
        self.assertIs(stable_candidate_map({'plan_candidate': None}, previous), previous)

    def test_unresolved_edit_cannot_become_a_renderable_curve(self):
        plan = assemble_clock_plan([{'rate': 1., 'intercept_sec': 0.},
                                    {'rate': 1., 'intercept_sec': 4.8}],
                                   [{'axis': 'source', 'interval_sec': [20., 20.2]}], 90., 95.)
        with self.assertRaises(ValueError):
            stable_candidate_map({'plan_candidate': plan}, {'offset': np.zeros(10)})


if __name__ == '__main__':
    unittest.main()
