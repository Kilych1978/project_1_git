"""Retained analysis export preserves sample payloads and never changes caches."""
import contextlib
import datetime
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

import collect_analysis_clips as collector
from coarse_features import build_features_array


class AnalysisClipCollectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rng = np.random.default_rng(2942)
        self.samples = {role: rng.normal(0,.05,(24000,count)).astype('<f4')
                        for role,count in [('reference',6),('target',2)]}
        self.metadata = {}
        for role,samples in self.samples.items():
            directory = self.root/'_coarse_features'/role
            bank = build_features_array(samples,12000,
                channel_layout='5.1(side)' if role=='reference' else 'stereo',
                directory=directory,retain_pcm=True)
            self.metadata[role] = bank.metadata_path
            bank.close()
        self.before = self.identity()
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def identity(self):
        return {p: (p.stat().st_mtime_ns,hashlib.sha256(p.read_bytes()).hexdigest())
                for p in (self.root/'_coarse_features').rglob('*') if p.is_file()}

    def collect(self, times=(.4,1.,1.6), **kwargs):
        return collector.collect_analysis_clips(self.root,times,window_sec=.4,**kwargs)

    def test_three_pair_float_wavs_are_exact_cache_samples_and_valid_archives(self):
        output,manifest = self.collect()
        self.assertEqual(len(manifest['archives']),3)
        self.assertFalse(manifest['native_source_files_opened'])
        self.assertFalse(manifest['time_map_applied'])
        self.assertFalse(manifest['alignment_confirmed'])
        self.assertFalse(manifest['cache_files_modified'])
        for clip,name in zip(manifest['clips'],manifest['archives']):
            with zipfile.ZipFile(output/name) as archive:
                self.assertIsNone(archive.testzip())
                hashes = json.loads(archive.read('SHA256.json'))
                for role,filename in clip['files'].items():
                    data = archive.read(filename)
                    self.assertEqual(data[:4],b'RIFF')
                    self.assertEqual(struct.unpack_from('<I',data,4)[0],len(data)-8)
                    self.assertEqual(struct.unpack_from('<H',data,20)[0],3)
                    self.assertEqual(data[48:52],b'data')
                    expected = self.samples[role][clip['start_frame']:clip['start_frame']+clip['frame_count']]
                    self.assertEqual(data[56:],expected.tobytes())
                    self.assertEqual(hashes[filename],hashlib.sha256(data).hexdigest())
                    self.assertEqual(clip['audio_files'][role]['channels'],expected.shape[1])
                exported=json.loads(archive.read('CLIPS.json'))
                self.assertEqual(exported['sample_rate'],12000)
                self.assertFalse(exported['native_quality'])
        self.assertEqual(self.identity(),self.before)

    def test_edges_shift_whole_window_inside_available_analysis(self):
        _,manifest = self.collect((0.,2.))
        self.assertEqual(manifest['clips'][0]['start_frame'],0)
        self.assertEqual(manifest['clips'][1]['start_frame'],24000-4800)
        self.assertEqual(self.identity(),self.before)

    def test_missing_raw_cache_gives_fallback_without_output_or_cache_changes(self):
        metadata=self.metadata['target']
        raw=metadata.parent/'raw_channels.f32'
        raw.unlink()
        before=self.identity()
        with self.assertRaisesRegex(ValueError,'COLLECT_SOURCE_CLIPS'):
            self.collect()
        self.assertEqual(self.identity(),before)
        self.assertFalse(list(self.root.glob('ANALYSIS_DIAGNOSTICS_*')))

    def test_ambiguous_source_banks_are_rejected_without_choosing_old_run(self):
        duplicate=self.metadata['reference'].parent.parent/'coarse-features-duplicate'
        duplicate.mkdir();(duplicate/'FEATURES.json').write_bytes(self.metadata['reference'].read_bytes())
        before=self.identity()
        with self.assertRaisesRegex(ValueError,'Несколько'):
            self.collect()
        self.assertEqual(self.identity(),before)

    def test_external_cache_symlink_is_not_followed(self):
        raw=self.metadata['target'].parent/'raw_channels.f32'
        outside=self.root/'outside.f32'
        raw.rename(outside)
        try:
            raw.symlink_to(outside)
        except OSError:
            self.skipTest('Symlinks unavailable')
        before=outside.read_bytes()
        with self.assertRaisesRegex(ValueError,'Ссылки'):
            self.collect()
        self.assertEqual(outside.read_bytes(),before)
        self.assertFalse(list(self.root.glob('ANALYSIS_DIAGNOSTICS_*')))

    def test_invalid_times_do_not_create_output(self):
        for times in ([],[-1.],[float('nan')],[True],[2.1],list(range(9))):
            with self.subTest(times=times),self.assertRaises(ValueError):
                self.collect(times)
        self.assertEqual(self.identity(),self.before)
        self.assertFalse(list(self.root.glob('ANALYSIS_DIAGNOSTICS_*')))

    def test_timestamp_collision_preserves_preexisting_diagnostic_directory(self):
        class FixedDate(datetime.datetime):
            @classmethod
            def now(cls,tz=None):
                return cls(2026,11,29,0,0,0,123456)
        existing=self.root/'ANALYSIS_DIAGNOSTICS_20261129_000000_123456'
        existing.mkdir();marker=existing/'KEEP.txt';marker.write_bytes(b'Existing diagnostic must survive.')
        with patch('collect_analysis_clips.datetime.datetime',FixedDate),self.assertRaises(FileExistsError):
            self.collect()
        self.assertEqual(marker.read_bytes(),b'Existing diagnostic must survive.')
        self.assertEqual(self.identity(),self.before)

    def test_incomplete_new_export_is_removed_without_touching_cache(self):
        with patch('collect_analysis_clips._write_float_wav',side_effect=OSError('test write failure')):
            with self.assertRaisesRegex(OSError,'test write failure'):
                self.collect()
        self.assertFalse(list(self.root.glob('ANALYSIS_DIAGNOSTICS_*')))
        self.assertEqual(self.identity(),self.before)


if __name__=='__main__':
    unittest.main()
