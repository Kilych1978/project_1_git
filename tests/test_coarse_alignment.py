import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from coarse_alignment import NoCommonAudio, classic_is_reliable, run_general_alignment_stage
from diagnostics import diagnostic_session, register_analysis_resource


class CoarseAlignmentTests(unittest.TestCase):
    def selected(self, duration=240.):
        return SimpleNamespace(reference=SimpleNamespace(duration=duration),
                               target=SimpleNamespace(duration=duration))

    def alignment(self, strong=True):
        return {'local_results': [dict(target_time=float(t), offset=.006,
            correlation=.95 if strong else .20, margin=.10) for t in range(10,210,20)]}

    def bank(self, path, duration=240.):
        values = np.memmap(path, mode='w+', dtype=np.float32, shape=(2, 2, 1))
        values[:] = 1.
        class Bank:
            hop_sec = .01
            parameters = {'physical_channels': ['FL', 'FR']}
            closed = 0
            def close(self):
                self.closed += 1
                if not self.values._mmap.closed:
                    self.values._mmap.close()
        bank = Bank()
        bank.values, bank.duration = values, duration
        return bank

    def test_reliable_first_channel_alignment_is_returned_unchanged(self):
        legacy=self.alignment()
        with tempfile.TemporaryDirectory() as tmp, \
             patch('coarse_alignment.aligner.run_alignment_stage',return_value=legacy), \
             patch('coarse_features.build_features_file',side_effect=AssertionError('Unexpected new analysis')) as feature:
            actual=run_general_alignment_stage(self.selected(),Path(tmp),{},None)
        self.assertIs(actual,legacy)
        feature.assert_not_called()

    def test_optional_feature_failure_preserves_existing_candidate_and_validation(self):
        legacy=self.alignment(False)
        analysis={'reference_pcm':'original_ref.pcm','target_pcm':'original_target.pcm'}
        with tempfile.TemporaryDirectory() as tmp, \
             patch('coarse_alignment.aligner.run_alignment_stage',return_value=legacy), \
             patch('coarse_features.build_features_file',side_effect=OSError('Analysis disk unavailable')), \
             contextlib.redirect_stdout(io.StringIO()):
            actual=run_general_alignment_stage(self.selected(),Path(tmp),analysis,None)
            report=json.loads((Path(tmp)/'COARSE_MATCH_REPORT.json').read_text())
        self.assertIs(actual,legacy)
        self.assertNotIn('coarse_evidence',analysis)
        self.assertEqual(report['mode'],'FEATURE_BACKEND_UNAVAILABLE')

    def test_short_audio_without_common_measurements_is_an_explicit_refusal(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch('coarse_features.build_features_file',side_effect=ValueError('No usable audio')), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(NoCommonAudio):
                run_general_alignment_stage(self.selected(8.),Path(tmp),{},None)

    def test_a_few_strong_points_do_not_certify_an_entire_weak_first_channel(self):
        mixed=self.alignment()
        mixed['local_results']+=self.alignment(False)['local_results']
        self.assertFalse(classic_is_reliable(mixed))
        self.assertTrue(classic_is_reliable(self.alignment()))

    def test_session_releases_analysis_handles_after_success_and_error(self):
        for fail in (False,True):
            closed=[]
            class Resource:
                def close(self):closed.append(True)
            @diagnostic_session
            def run():
                register_analysis_resource(Resource())
                if fail:raise RuntimeError('Deliberate interruption')
            with contextlib.redirect_stdout(io.StringIO()):
                if fail:
                    with self.assertRaises(RuntimeError):run()
                else:run()
            self.assertEqual(closed,[True])

    def test_weak_spectral_banks_and_original_observations_survive_legacy_fallback(self):
        legacy = self.alignment(False)
        observations = [dict(status='UNVERIFIABLE', target_time=15., offset=None,
                             reference_view='c1', target_view='c1')]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            banks = [self.bank(directory/'ref.bin'), self.bank(directory/'target.bin')]
            analysis = {'reference_pcm': 'original_ref.pcm', 'target_pcm': 'original_target.pcm'}
            @diagnostic_session
            def run():
                actual = run_general_alignment_stage(self.selected(), directory, analysis, None)
                self.assertIs(actual, legacy)
                evidence = analysis['coarse_evidence']
                self.assertIs(evidence.reference_bank, banks[0])
                self.assertIs(evidence.target_bank, banks[1])
                self.assertIs(analysis['coarse_source_observations'], observations)
                for bank in banks:
                    self.assertFalse(bank.values._mmap.closed)
                    self.assertEqual(bank.parameters['physical_channels'], ['FL', 'FR'])
                    self.assertEqual(float(bank.values[0, 1, 0]), 1.)
            with patch('coarse_alignment.aligner.run_alignment_stage', return_value=legacy), \
                 patch('coarse_features.build_features_file', side_effect=banks), \
                 patch('coarse_evidence.CoarseEvidence.observations', return_value=observations), \
                 patch('diagnostics.register_analysis_resource', wraps=register_analysis_resource) as register, \
                 contextlib.redirect_stdout(io.StringIO()):
                run()
            self.assertEqual(register.call_count, 1)
            for bank in banks:
                self.assertTrue(bank.values._mmap.closed)
                self.assertEqual(bank.closed, 1)

    def test_no_common_audio_retains_valid_banks_until_error_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            banks = [self.bank(directory/'ref.bin', 8.), self.bank(directory/'target.bin', 8.)]
            analysis = {'reference_pcm': 'original_ref.pcm', 'target_pcm': 'original_target.pcm'}
            @diagnostic_session
            def run():
                try:
                    run_general_alignment_stage(self.selected(8.), directory, analysis, None)
                except NoCommonAudio:
                    self.assertIs(analysis['coarse_evidence'].reference_bank, banks[0])
                    self.assertEqual(analysis['coarse_source_observations'], [])
                    self.assertFalse(banks[0].values._mmap.closed)
                    self.assertFalse(banks[1].values._mmap.closed)
                    raise
            with patch('coarse_features.build_features_file', side_effect=banks), \
                 patch('coarse_evidence.CoarseEvidence.observations', return_value=[]), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(NoCommonAudio):
                    run()
            for bank in banks:
                self.assertTrue(bank.values._mmap.closed)
                self.assertEqual(bank.closed, 1)

    def test_partial_feature_build_failure_closes_the_constructed_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            bank = self.bank(directory/'ref.bin', 8.)
            analysis = {'reference_pcm': 'original_ref.pcm', 'target_pcm': 'original_target.pcm'}
            with patch('coarse_features.build_features_file', side_effect=[bank, OSError('Target bank failed')]), \
                 patch('diagnostics.register_analysis_resource') as register, \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(NoCommonAudio):
                    run_general_alignment_stage(self.selected(8.), directory, analysis, None)
            register.assert_not_called()
            self.assertNotIn('coarse_evidence', analysis)
            self.assertTrue(bank.values._mmap.closed)
            self.assertEqual(bank.closed, 1)


if __name__=='__main__':unittest.main()
