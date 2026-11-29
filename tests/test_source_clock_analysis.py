"""The source-only helper is bound to one current run and exports no audio."""
import contextlib
import datetime
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

import analyze_source_clocks as helper
from coarse_features import FeatureBank, build_features_array


class SourceClockAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'current report'
        self.root.mkdir()
        self.metadata = {}
        initial = {}
        for role, channels in (('reference', 6), ('target', 2)):
            samples = np.random.default_rng(channels).normal(0., .01, (24000, channels)).astype('<f4')
            bank = build_features_array(samples, 12000,
                channel_layout='5.1(side)' if channels == 6 else 'stereo',
                directory=self.root / '_coarse_features' / role, retain_pcm=True)
            metadata = bank.metadata_path
            bank.close()
            data = json.loads(metadata.read_text(encoding='utf-8'))
            source = str(self.root.parent / ('original ' + role + '.dts'))
            data['parameters'].update(source_identity=dict(path=source, size_bytes=123456, mtime_ns=500),
                                      source_sample_rate=48000, source_stream_index=0)
            metadata.write_text(json.dumps(data), encoding='utf-8')
            self.metadata[role] = metadata
            initial[role] = dict(path=source, sample_rate=48000, stream_index=0,
                                 channels=channels, size_bytes=123456)
        self.initial = self.root / 'initial_metadata.json'
        self.initial.write_text(json.dumps(initial), encoding='utf-8')
        self.coarse = self.root / 'COARSE_MATCH_REPORT.json'
        self.hints = [dict(id='original-only', status='CONFIRMED', target_time=.5,
                           reference_time=.5, offset=0., uncertainty_sec=.02)]
        self.coarse.write_text(json.dumps(dict(mode='SPECTRAL_COMMON_AUDIO', observations=self.hints)), encoding='utf-8')
        # These must never be opened, parsed or used to choose a source clock.
        (self.root / 'FINAL_SYNC_MAP.json').write_text('NOT JSON', encoding='utf-8')
        (self.root / '_render_spectral_features').mkdir()
        (self.root / '_render_spectral_features' / 'FEATURES.json').write_text('NOT JSON', encoding='utf-8')
        self.proposal = dict(schema=1, status='UNVERIFIED', reason='TEST_ONLY', source_only=True,
            raw_clock_proven=False, render_authorized=False, actual_output_verified=False,
            output_map_consulted=False, source_duration_sec=2., reference_duration_sec=2.,
            sample_rate=12000, plan_candidate=None, training_schedule=dict(planned_count=1),
            verification_schedule=dict(planned_count=0), eligibility=dict(eligible=False),
            unknown_counts=dict(training=1), verification_coverage=dict(known_fraction=0.),
            region_windows=[dict(source_context_sec=[0., 2.], scores=[.1, .2])])
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.before = self.identity()

    def identity(self):
        return {path.relative_to(self.root).as_posix():
                (path.stat().st_size, path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in self.root.rglob('*') if path.is_file()
                and not any(part.startswith('ANALYSIS_CLOCKS_') for part in path.relative_to(self.root).parts)}

    def analyze(self, side_effect=None):
        with patch('regional_clock_proposal.propose_regional_clocks',
                   side_effect=side_effect, return_value=self.proposal) as proposer:
            output, summary = helper.analyze_source_clocks(self.root)
        return output, summary, proposer

    def assert_no_output(self):
        self.assertFalse(list(self.root.glob('ANALYSIS_CLOCKS_*')))
        self.assertFalse(list(self.root.rglob('*.tmp')))

    def test_current_original_banks_are_readonly_closed_and_zip_contains_no_audio(self):
        pcm_seen = []
        bank_seen = []
        original_load = FeatureBank.load
        def load(metadata):
            bank = original_load(metadata)
            self.assertTrue(metadata.is_relative_to(self.root / '_coarse_features'))
            self.assertFalse(bank.values.flags.writeable)
            self.assertFalse(bank.energy.flags.writeable)
            bank_seen.extend([bank.values, bank.energy])
            return bank
        def propose(reference, target, rate, observations, **kwargs):
            self.assertEqual(rate, 12000)
            self.assertEqual(observations, self.hints)
            self.assertEqual(reference.shape, (24000, 6))
            self.assertEqual(target.shape, (24000, 2))
            for pcm in (reference, target):
                self.assertIsInstance(pcm, np.memmap)
                self.assertEqual(pcm.mode, 'r')
                self.assertFalse(pcm.flags.writeable)
                pcm_seen.append(pcm)
            kwargs['progress'](dict(phase='regional_train', index=1, total=1,
                                    source_time=.5, status='UNVERIFIABLE'))
            return self.proposal
        with patch.object(FeatureBank, 'load', side_effect=load):
            output, summary, _ = self.analyze(propose)
        self.assertTrue(all(array._mmap.closed for array in pcm_seen + bank_seen))
        self.assertEqual(self.identity(), self.before)
        self.assertFalse(summary['audio_included'])
        self.assertTrue(summary['proposal_only'])
        self.assertFalse(summary['full_track_alignment_confirmed'])
        self.assertFalse(summary['render_authorized'])
        with zipfile.ZipFile(output / helper.ARCHIVE_NAME) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(set(archive.namelist()), set(helper._FILES) | {'SHA256.json'})
            self.assertTrue(all(Path(name).suffix in ('.json', '.txt') for name in archive.namelist()))
            self.assertEqual(json.loads(archive.read(helper.REPORT_NAME)), self.proposal)
            hashes = json.loads(archive.read('SHA256.json'))
            for name, digest in hashes.items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), digest)
            identities = json.loads(archive.read('SOURCE_IDENTITIES.json'))
            self.assertFalse(identities['native_source_files_opened'])
            self.assertEqual(identities['input_reports'][self.coarse.name]['sha256'],
                             hashlib.sha256(self.coarse.read_bytes()).hexdigest())
            for source in identities['sources'].values():
                self.assertEqual(source['analysis_frames'], 24000)
                self.assertEqual(len(source['cache_files']), 4)
        self.assertLess((output / helper.ARCHIVE_NAME).stat().st_size, 25 * 1024**2)

    def test_missing_or_mismatched_current_metadata_is_rejected_without_scanning(self):
        initial = json.loads(self.initial.read_text())
        for field, value in (('path', str(self.root / 'different.dts')),
                             ('sample_rate', 44100), ('stream_index', 1), ('channels', 1),
                             ('size_bytes', 123455), ('size_bytes', None)):
            changed = json.loads(json.dumps(initial))
            changed['target'][field] = value
            self.initial.write_text(json.dumps(changed))
            with self.subTest(field=field), patch('regional_clock_proposal.propose_regional_clocks') as proposer:
                with self.assertRaises(ValueError):
                    helper.analyze_source_clocks(self.root)
                proposer.assert_not_called()
            self.assert_no_output()
        self.initial.unlink()
        with self.assertRaises(ValueError):
            self.analyze()
        self.assert_no_output()

    def test_short_retained_banks_export_actual_unverified_proposal(self):
        output, summary = helper.analyze_source_clocks(self.root)
        report = json.loads((output / helper.REPORT_NAME).read_text(encoding='utf-8'))
        self.assertEqual(summary['status'], 'UNVERIFIED')
        self.assertIsNone(report['plan_candidate'])
        self.assertFalse(report['eligibility']['eligible'])
        self.assertEqual(report['source_duration_sec'], 2.)
        self.assertFalse(report['raw_clock_proven'])
        self.assertEqual(self.identity(), self.before)

    def test_missing_duplicate_and_external_original_cache_are_rejected(self):
        target = self.metadata['target']
        duplicate = target.parent.parent / 'coarse-features-duplicate'
        duplicate.mkdir()
        (duplicate / 'FEATURES.json').write_bytes(target.read_bytes())
        with self.assertRaisesRegex(ValueError, 'Несколько'):
            self.analyze()
        (duplicate / 'FEATURES.json').unlink()
        duplicate.rmdir()
        raw = target.parent / 'raw_channels.f32'
        outside = self.root.parent / 'outside.f32'
        raw.rename(outside)
        try:
            raw.symlink_to(outside)
        except OSError:
            self.skipTest('Symlinks unavailable')
        with self.assertRaises(ValueError):
            self.analyze()
        raw.unlink()
        with self.assertRaises(ValueError):
            self.analyze()
        self.assert_no_output()

    def test_root_link_and_coarse_report_link_are_rejected(self):
        alias = self.root.parent / 'alias'
        try:
            alias.symlink_to(self.root, target_is_directory=True)
        except OSError:
            self.skipTest('Symlinks unavailable')
        with self.assertRaises(ValueError):
            helper.analyze_source_clocks(alias)
        outside = self.root.parent / 'coarse.json'
        self.coarse.rename(outside)
        self.coarse.symlink_to(outside)
        with self.assertRaises(ValueError):
            self.analyze()
        self.assert_no_output()

    def test_non_original_or_malformed_coarse_report_is_not_used(self):
        invalid = [dict(mode='CLASSIC', observations=self.hints),
                   dict(mode='SPECTRAL_COMMON_AUDIO', observations={}),
                   dict(mode='SPECTRAL_COMMON_AUDIO', observations=self.hints, actual_output=True)]
        for report in invalid:
            self.coarse.write_text(json.dumps(report))
            with self.subTest(report=report), patch('regional_clock_proposal.propose_regional_clocks') as proposer:
                with self.assertRaises(ValueError):
                    helper.analyze_source_clocks(self.root)
                proposer.assert_not_called()
            self.assert_no_output()
        with patch.object(helper, 'MAX_INPUT_JSON_BYTES', 1):
            with self.assertRaisesRegex(ValueError, 'Слишком большой'):
                self.analyze()
        self.assert_no_output()

    def test_proposer_failure_closes_all_original_mappings(self):
        pcm_seen, banks_seen = [], []
        original_load = FeatureBank.load
        def load(metadata):
            bank = original_load(metadata)
            banks_seen.extend([bank.values, bank.energy])
            return bank
        def failure(reference, target, *args, **kwargs):
            pcm_seen.extend([reference, target])
            raise RuntimeError('injected observer failure')
        with patch.object(FeatureBank, 'load', side_effect=load):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                self.analyze(failure)
        self.assertTrue(all(array._mmap.closed for array in pcm_seen + banks_seen))
        self.assertEqual(self.identity(), self.before)
        self.assert_no_output()

    def test_input_change_during_scan_is_rejected(self):
        def mutate(*args, **kwargs):
            self.coarse.write_text(self.coarse.read_text() + '\n')
            return self.proposal
        with self.assertRaisesRegex(ValueError, 'изменил'):
            self.analyze(mutate)
        self.assert_no_output()

    def test_timestamp_collision_creates_new_directory_without_overwriting(self):
        class FixedDate(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 11, 29, 0, 0, 0, 123456)
        existing = self.root / 'ANALYSIS_CLOCKS_20261129_000000_123456'
        existing.mkdir()
        marker = existing / 'KEEP.txt'
        marker.write_bytes(b'keep existing output')
        with patch('analyze_source_clocks.datetime.datetime', FixedDate):
            output, _, _ = self.analyze()
        self.assertEqual(output.name, existing.name + '_001')
        self.assertEqual(marker.read_bytes(), b'keep existing output')
        self.assertEqual(self.identity(), self.before)

    def test_atomic_write_failure_removes_only_new_output(self):
        original_replace = Path.replace
        def fail_report(path, target):
            self.assertEqual(path.suffix, '.tmp')
            if path.name == helper.REPORT_NAME + '.tmp':
                self.assertFalse(Path(target).exists())
                raise OSError('injected atomic replacement failure')
            return original_replace(path, target)
        with patch.object(Path, 'replace', fail_report):
            with self.assertRaisesRegex(OSError, 'injected atomic'):
                self.analyze()
        self.assertEqual(self.identity(), self.before)
        self.assert_no_output()

    def test_report_and_archive_size_caps_remove_incomplete_output(self):
        self.proposal['large_numeric_profile'] = [float(i) for i in range(2000)]
        with patch.object(helper, 'MAX_REPORT_BYTES', 4096):
            with self.assertRaisesRegex(ValueError, 'слишком велик'):
                self.analyze()
        self.assert_no_output()
        with patch.object(helper, 'UPLOAD_LIMIT_BYTES', 100):
            with self.assertRaisesRegex(ValueError, '25 МиБ'):
                self.analyze()
        self.assert_no_output()
        with patch.object(helper, 'MAX_TOTAL_REPORT_BYTES', 100):
            with self.assertRaisesRegex(ValueError, 'Общий'):
                self.analyze()
        self.assert_no_output()
        self.assertEqual(self.identity(), self.before)

    def test_binary_arrays_nonfinite_values_and_scope_overclaims_are_rejected(self):
        for value in (np.zeros((2, 2), dtype=np.float32), b'PCM', float('nan')):
            self.proposal['bad_payload'] = value
            with self.subTest(type=type(value).__name__), self.assertRaises((TypeError, ValueError)):
                self.analyze()
            self.assert_no_output()
        self.proposal.pop('bad_payload')
        for key in ('source_only', 'raw_clock_proven', 'render_authorized', 'actual_output_verified', 'output_map_consulted'):
            old = self.proposal[key]
            self.proposal[key] = not old
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'область'):
                self.analyze()
            self.proposal[key] = old
            self.assert_no_output()

    def test_interactive_quotes_cancellation_and_cli_report_dir(self):
        with patch('builtins.input', return_value='  "' + str(self.root) + '"  '):
            self.assertEqual(helper._choose_report(), self.root)
        with patch('builtins.input', return_value=''):
            self.assertEqual(helper.main([]), 0)
        with patch.object(helper, 'analyze_source_clocks') as analyze:
            self.assertEqual(helper.main(['--report-dir', str(self.root)]), 0)
            analyze.assert_called_once_with(self.root)
        self.assert_no_output()


if __name__ == '__main__':
    unittest.main()
