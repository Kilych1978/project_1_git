"""Terminal stage identities must describe actual work without changing analysis."""
import contextlib
import io
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

import aligner
from coarse_alignment import _print_channel_summary
from coarse_evidence import CoarseEvidence
from coarse_features import build_features_file


class ProgressRecorder:
    def __init__(self):
        self.stages = []
        self.updates = []
        self.completed = []

    def stage(self, title, percent=0.):
        self.stages.append(title)

    def update(self, percent, message='', processed_sec=None, total_sec=None, speed=None):
        self.updates.append((percent, message, processed_sec, total_sec))

    def done(self, percent, message=''):
        self.completed.append((percent, message))


class AnalysisProgressTests(unittest.TestCase):
    def test_feature_stages_distinguish_roles_and_all_channels_without_changing_values(self):
        rng = np.random.default_rng(182)
        recorder = ProgressRecorder()
        transcript = io.StringIO()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for role, channels, layout in [('Эталон', 6, '5.1(side)'),
                                           ('Исправляемая дорожка', 2, 'stereo')]:
                with self.subTest(role=role):
                    path = root / f'input_{channels}.wav'
                    samples = rng.integers(-4000, 4000, size=(16000, channels), dtype=np.int16)
                    wavfile.write(path, 48000, samples)
                    info = SimpleNamespace(path=path, channels=channels, channel_layout=layout,
                                           duration=len(samples) / 48000, stream_index=0,
                                           sample_rate=48000)
                    plain = build_features_file(info, root / 'plain')
                    with contextlib.redirect_stdout(transcript):
                        shown = build_features_file(info, root / 'shown', recorder, role=role)
                    try:
                        np.testing.assert_array_equal(shown.values, plain.values)
                        np.testing.assert_array_equal(shown.energy, plain.energy)
                        self.assertIn(f'{role}: спектральный анализ всех каналов', recorder.stages)
                        updates = [r for r in recorder.updates if r[1].startswith(role + ' |')]
                        self.assertTrue(updates)
                        self.assertTrue(all(f'все каналы: {channels}' in r[1] for r in updates))
                        self.assertEqual(updates[-1][0], 100.)
                    finally:
                        shown.close()
                        plain.close()
        self.assertIn('Каналы (6):', transcript.getvalue())
        self.assertIn('Каналы (2):', transcript.getvalue())
        self.assertIn('всех каналов одновременно', transcript.getvalue())
        self.assertIn('частотных полос: 25', transcript.getvalue())
        self.assertNotRegex(transcript.getvalue(), r'канал\s+\d+/\d+')

    def test_observation_progress_does_not_change_queries_or_measurements(self):
        simple_bank = SimpleNamespace(duration=80.)
        evidence = CoarseEvidence(simple_bank, simple_bank)
        known = {'status': 'CONFIRMED', 'offset': .123, 'payload': {'kept': True}}
        spy = ProgressRecorder()
        with patch.object(evidence, '_observe', return_value=known) as observe:
            baseline = evidence.observations(15., phase=.5)
            original_queries = observe.call_args_list
        with patch.object(evidence, '_observe', return_value=known) as observe:
            shown = evidence.observations(15., phase=.5, progress=spy)
            self.assertEqual(observe.call_args_list, original_queries)
        self.assertEqual(shown, baseline)
        self.assertEqual(len(spy.updates), len(shown))
        self.assertEqual(spy.updates[-1][0], 100.)
        self.assertIn(f'Окно {len(shown)}/{len(shown)}', spy.updates[-1][1])
        self.assertRegex(spy.updates[0][1], r'эталон \d{2}:\d{2}:\d{2}')
        self.assertIn('СПЕКТРАЛЬНОЕ СОПОСТАВЛЕНИЕ', spy.stages[0])
        shown[0]['payload']['kept'] = False
        self.assertTrue(known['payload']['kept'])

    def test_observation_callback_reports_counts_and_does_not_imply_extra_channel_passes(self):
        simple_bank = SimpleNamespace(duration=80.)
        evidence = CoarseEvidence(simple_bank, simple_bank)
        notifications = []
        with patch.object(evidence, '_observe', return_value={'status': 'UNVERIFIABLE'}):
            rows = evidence.observations(15., phase=.5,
                progress=lambda done, total: notifications.append((done, total)))
        self.assertEqual(notifications, [(i, len(rows)) for i in range(len(rows) + 1)])

    def test_local_matching_has_russian_clock_and_aligned_summary(self):
        recorder = ProgressRecorder()
        output = io.StringIO()
        result = {'offset': .006, 'correlation': .95, 'margin': .20}
        with patch.object(aligner, 'search_best_offset_bruteforce', side_effect=lambda *a: dict(result)), \
             contextlib.redirect_stdout(output):
            rows = aligner.build_local_anchor_table(np.zeros(10), np.zeros(10), 400., 0., recorder)
        self.assertTrue(rows)
        messages = [r[1] for r in recorder.updates]
        self.assertTrue(all('Local matching' not in text and 't=' not in text for text in messages))
        self.assertRegex(messages[0], r'Точка 1/\d+ \| \d{2}:\d{2}:\d{2}')
        self.assertIn('сдвиг +0.006 с', messages[0])
        self.assertIn('ост.', messages[0])
        summary = [line for line in output.getvalue().splitlines()
                   if line.startswith(('Всего точек', 'Принято точек', 'Минимальный сдвиг',
                                       'Медианный сдвиг', 'Максимальный сдвиг'))]
        self.assertEqual(len(summary), 5)
        self.assertEqual(len({line.index(':') for line in summary}), 1)
        self.assertTrue(all(row['offset'] == .006 and row['accepted_for_tracking'] for row in rows))

    def test_channel_summary_names_measured_choices_without_inventing_votes(self):
        observations = [dict(status='CONFIRMED', reference_view='c2', target_view='M', band='high'),
                        dict(status='UNVERIFIABLE', reference_view='c2', target_view='M', band='high')]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            _print_channel_summary(observations)
        text = out.getvalue()
        self.assertIn('Эталон: канал 3; дорожка: среднее L/R', text)
        self.assertIn('высокие частоты; окон: 1', text)
        self.assertNotIn('фильм', text.lower())


if __name__ == '__main__':
    unittest.main()
