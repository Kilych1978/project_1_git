"""Invalid time curves are refused before asking to create an audio file."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from preapply_guard import reject_unrenderable_preapply


class PreApplyGuardTests(unittest.TestCase):
    def setup_case(self, root):
        source = root/'original.ac3'
        source.write_bytes(b'Original source remains unchanged; no decoder is needed for this decision.')
        selected = SimpleNamespace(target=SimpleNamespace(path=source, duration=200.),
            reference=SimpleNamespace(path=root/'reference.dts', duration=200.))
        t = np.array([0.,100.,101.,200.])
        offset = np.array([0.,0.,.1,.1])
        curve = dict(target_time=t, reference_time=t+offset, offset=offset)
        return selected, curve

    def test_variable_plan_has_no_audio_and_retained_identity_is_canonical(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selected, curve = self.setup_case(root)
            before = selected.target.path.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                rejected = reject_unrenderable_preapply(selected, curve, [], root/'report')
            self.assertTrue(rejected)
            self.assertEqual(selected.target.path.read_bytes(), before)
            self.assertFalse(list((root/'report').rglob('*.wav')))
            saved = json.loads((root/'report'/'FINAL_SYNC_MAP.json').read_text())
            self.assertFalse(saved['output_created'])
            self.assertIsNone(saved['output_file'])
            self.assertEqual(saved['retained_file'], str(selected.target.path))
            self.assertEqual(saved['offset'], [0.,0.])
            self.assertEqual(saved['rejected_candidate']['offset'], curve['offset'].tolist())
            self.assertFalse(saved['synchronization_confirmed'])
            decision = json.loads((root/'report'/'PRE_APPLY_DECISION.json').read_text())
            self.assertEqual(decision['status'], 'REJECTED_BEFORE_PROMPT')
            self.assertEqual(decision['audio_render_attempts'], 0)

    def test_ordinary_affine_candidate_proceeds_without_writing_refusal_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selected, _ = self.setup_case(root)
            t = np.array([0.,200.]);r = .999*t+.2
            self.assertFalse(reject_unrenderable_preapply(
                selected, dict(target_time=t, reference_time=r, offset=r-t), [], root/'report'))
            self.assertFalse((root/'report').exists())

    def test_virtual_candidate_residual_is_not_used_for_retained_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selected, curve = self.setup_case(root)
            rows=[]
            for t in (10.,40.,80.,120.,150.,190.):
                rows.append(dict(target_time=t, reference_time=t+2., feature_backend=True,
                    source_event_time=t, source_event_known=True, feature_original_status='CONFIRMED',
                    feature_actual_output=False, before_selected_offset=2., before_selected_correlation=.9,
                    before_uncertainty_sec=.020, before_bidirectional_status='CONFIRMED_DISCREPANCY',
                    after_offset=0., after_error=0., bidir_status='CONFIRMED_MAP',
                    bidir_consensus_offset=0., bidir_left_correlation=.9, bidir_right_correlation=.9,
                    bidir_disagreement=.001, uncertainty_sec=.020))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(reject_unrenderable_preapply(selected, curve, rows, root/'report'))
            outcome=json.loads((root/'report'/'SYNC_OUTCOME.json').read_text())
            self.assertEqual(outcome['status'], 'NOT_SYNCHRONIZED')
            self.assertEqual(outcome['confirmed_mismatch_count'], 6)
            self.assertFalse(outcome['alignment_confirmed'])
            self.assertTrue(outcome['rejected_before_apply_prompt'])
            self.assertEqual(rows[0]['bidir_consensus_offset'], 0.)
            decision=json.loads((root/'report'/'PRE_APPLY_DECISION.json').read_text())
            self.assertEqual(decision['original_source_validation'][0]['after_offset'], 2.)
            self.assertFalse(decision['source_observations_are_output_measurements'])


if __name__ == '__main__':
    unittest.main()
