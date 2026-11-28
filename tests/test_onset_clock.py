"""One stable attack clock needs unique events and independent held-out support."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import fftconvolve, firwin, resample_poly

import onset_clock as onset_module

from onset_clock import measure_onset_clock


_SR = 12000
_SECONDS = 32
_CENTERS = np.array([6., 9., 12., 15., 18., 21., 24., 27.])


def _eq(audio, low=None, high=None):
    if low is None:
        taps = firwin(63, high, fs=_SR)
    elif high is None:
        taps = firwin(63, low, pass_zero=False, fs=_SR)
    else:
        taps = firwin(63, [low, high], pass_zero=False, fs=_SR)
    return fftconvolve(audio, taps, mode='same').astype(np.float32)


def _events(seed, centers=_CENTERS):
    rng = np.random.default_rng(seed)
    audio = np.zeros(_SR*_SECONDS, np.float32)
    for center in centers:
        offsets = np.array([-.24, -.045, .23])+rng.uniform(-.04, .04, 3)
        for event in center+offsets:
            length = int(rng.uniform(.025, .075)*_SR)
            time = np.arange(length)/_SR
            envelope = np.minimum(time/.0018, 1.)*np.exp(-time/rng.uniform(.009, .025))
            noise = rng.normal(size=length)
            frequency = rng.uniform(350., 4800.)
            chirp = np.sin(2*np.pi*(frequency*time+rng.uniform(-4500, 4500)*time*time))
            attack = (noise*.6+chirp*.4)*envelope*rng.uniform(.6, 1.2)
            start = int(round(event*_SR))
            audio[start:start+length] += attack.astype(np.float32)
    return audio


def _physical(common, seed):
    rng = np.random.default_rng(seed)
    time = np.arange(len(common))/_SR
    voice = (.009*np.sin(2*np.pi*(190*time+1.1*np.sin(.7*time)))
             +.005*rng.normal(size=len(common))).astype(np.float32)
    different = _events(seed+991, _CENTERS+.17)
    return np.stack([
        common+voice*.15,
        -.7*_eq(common, 250, 5200)+voice*.2,
        voice+different*.15,
        _eq(common, high=180)*.5,
        different*.2+voice*.2,
        _eq(common, 1100, 5000)*.8+voice*.1,
    ], axis=1).astype(np.float32)


def _warp(audio, rate, intercept):
    time = np.arange(len(audio))/_SR
    return np.interp(rate*time+intercept, time, audio, left=0., right=0.).astype(np.float32)


def _dual_mono(audio):
    return np.repeat(audio[:, None], 2, axis=1).astype(np.float32)


def _positive():
    common = _events(34891)
    rate, intercept = 1.0021, .037
    target = -.63*_eq(_warp(common, rate, intercept), 400, 5100)
    target += np.random.default_rng(991).normal(0, .001, len(common)).astype(np.float32)
    return _physical(common, 992), _dual_mono(target), rate, intercept


class OnsetClockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference, cls.target, cls.rate, cls.intercept = _positive()
        cls.positive = measure_onset_clock(
            cls.reference, cls.target, _SR, 15., 15.,
            reference_layout=['FL', 'FR', 'FC', 'LFE', 'SL', 'SR'],
            target_layout=['FL', 'FR'], retain_evidence=True)

    def test_distinct_attacks_recover_one_affine_clock_through_eq_and_mix_changes(self):
        result = self.positive
        self.assertEqual(result['status'], 'FROZEN_ONSET_CLOCK_SUPPORTED')
        self.assertTrue(result['supported'])
        clock = result['clock']
        self.assertLess(abs(clock['rate']-self.rate), .0003)
        for source_time in (6., 9., 12., 15., 18., 21., 24., 27.):
            predicted = clock['reference_at_pivot']+clock['rate']*(source_time-clock['pivot'])
            expected = self.rate*source_time+self.intercept
            self.assertLess(abs(predicted-expected), .012)
        self.assertFalse(result['raw_clock_proven'])
        self.assertFalse(result['render_authorized'])
        self.assertEqual(result['normalization']['target']['duplicate_channels']['FR'], 'FL')
        self.assertEqual(tuple(result['normalization']['target']['kept_channels']), (0,))
        self.assertTrue(result['footprints']['reference_roles_disjoint'])
        self.assertTrue(result['footprints']['target_roles_disjoint'])

    def test_native_mono_contexts_keep_original_source_time_and_bound_feature_processing(self):
        native_rate = 48000
        source_origin, reference_origin = 17., 19.
        source_pivot, reference_hint = source_origin+15., reference_origin+15.
        rng = np.random.default_rng(78134)
        reference = rng.normal(0, .1, 70*native_rate).astype(np.float32)
        target = rng.normal(0, .1, 70*native_rate).astype(np.float32)
        reference_clip = resample_poly(self.reference[:, 0], 4, 1)
        target_clip = resample_poly(self.target[:, 0], 4, 1)
        rfirst = int(reference_origin*native_rate)
        tfirst = int(source_origin*native_rate)
        reference[rfirst:rfirst+len(reference_clip)] = reference_clip
        target[tfirst:tfirst+len(target_clip)] = target_clip
        # Values outside the selected contexts must never be scanned or cast.
        reference[0], reference[-1] = np.nan, np.inf
        target[0], target[-1] = -np.inf, np.nan
        reference[1] = np.finfo(np.float32).max
        target[-2] = -np.finfo(np.float32).max
        feature_calls = []
        original_features = onset_module._features

        def bounded_features(pcm, sample_rate, *args, **kwargs):
            self.assertEqual(sample_rate, native_rate)
            self.assertLessEqual(len(pcm), 32*native_rate)
            self.assertEqual(pcm.ndim, 1)
            role = 'reference' if np.shares_memory(pcm, reference) else 'target'
            feature_calls.append((role, len(pcm)/sample_rate))
            return original_features(pcm, sample_rate, *args, **kwargs)

        with patch.object(onset_module, '_features', side_effect=bounded_features):
            result = measure_onset_clock(reference, target, native_rate, source_pivot, reference_hint,
                                         reference_layout=['FC'])
        self.assertTrue(result['supported'])
        self.assertEqual(feature_calls, [('reference', 32.), ('target', 32.)])
        self.assertEqual(tuple(result['protocol']['reference_context_sec']), (19., 51.))
        self.assertEqual(tuple(result['protocol']['target_context_sec']), (17., 49.))
        self.assertEqual(result['selected_views']['reference'], 'FC')
        self.assertEqual(result['selected_views']['target'], 'c0')
        clock = result['clock']
        self.assertEqual(clock['pivot'], source_pivot)
        for local_time in _CENTERS:
            source_time = source_origin+local_time
            expected = reference_origin+self.rate*(source_time-source_origin)+self.intercept
            predicted = clock['reference_at_pivot']+clock['rate']*(source_time-clock['pivot'])
            self.assertLess(abs(predicted-expected), .012)
        self.assertLess(abs(clock['absolute_intercept']-
                            (reference_origin-self.rate*source_origin+self.intercept)), .012)
        self.assertFalse(result['raw_clock_proven'])
        self.assertFalse(result['render_authorized'])

    def test_periodic_and_repeated_attacks_do_not_establish_unique_timing(self):
        n = _SR*_SECONDS
        rng = np.random.default_rng(1299)
        motif_length = int(.2*_SR)
        motif = rng.normal(size=motif_length)*np.exp(-np.arange(motif_length)/_SR/.025)
        repeated = np.tile(motif, (n+motif_length-1)//motif_length)[:n].astype(np.float32)
        pulse_length = int(.1*_SR)
        time = np.arange(pulse_length)/_SR
        pulse = (np.exp(-time/.006)*np.sin(2*np.pi*1700*time)).astype(np.float32)
        periodic = np.tile(pulse, (n+pulse_length-1)//pulse_length)[:n]
        cases = [
            ('repeated_200ms', repeated, -.8*_eq(_warp(repeated, 1., .031), 300, 5200), 993),
            ('periodic_100ms', periodic, -.7*_warp(periodic, 1., -.017), 994),
        ]
        for name, reference, target, seed in cases:
            with self.subTest(name=name):
                result = measure_onset_clock(_physical(reference, seed), _dual_mono(target), _SR, 15., 15.)
                self.assertFalse(result['supported'])
                self.assertNotEqual(result['status'], 'FROZEN_ONSET_CLOCK_SUPPORTED')
                # Strong repeated attacks correlate well, but competing clocks
                # prevent them from supplying unique timing evidence.
                self.assertGreater(result['train_mean'], .45)
                self.assertLess(result['train_rival_margin'], .01)
                self.assertFalse(result['raw_clock_proven'])
                self.assertFalse(result['render_authorized'])

    def test_unrelated_events_and_silence_fail_closed(self):
        unrelated_reference = _events(7211)
        unrelated_target = _events(8822, _CENTERS+np.array([.08, -.14, .12, .18, -.16, .06, -.1, .15]))
        cases = [
            ('unrelated', _physical(unrelated_reference, 995), _dual_mono(unrelated_target)),
            ('silence', np.zeros_like(self.reference), np.zeros_like(self.target)),
        ]
        for name, reference, target in cases:
            with self.subTest(name=name):
                result = measure_onset_clock(reference, target, _SR, 15., 15.)
                self.assertFalse(result['supported'])
                self.assertNotEqual(result['status'], 'FROZEN_ONSET_CLOCK_SUPPORTED')
                self.assertFalse(result['raw_clock_proven'])
                self.assertFalse(result['render_authorized'])

    def test_destroying_all_hold_audio_cannot_retune_the_training_model(self):
        original = self.positive
        reference = self.reference.copy()
        target = self.target.copy()
        rng = np.random.default_rng(17234)
        for role, audio in [('reference', reference), ('target', target)]:
            for low, high in original['footprints'][role+'_hold']:
                first = max(0, int(np.floor(low*_SR)))
                last = min(len(audio), int(np.ceil(high*_SR))+1)
                audio[first:last] = rng.normal(0, 7., audio[first:last].shape).astype(np.float32)
        mutated = measure_onset_clock(reference, target, _SR, 15., 15.,
                                     reference_layout=['FL', 'FR', 'FC', 'LFE', 'SL', 'SR'],
                                     target_layout=['FL', 'FR'], retain_evidence=True)
        self.assertFalse(mutated['supported'])
        self.assertEqual(original.to_dict()['normalization'], mutated.to_dict()['normalization'])
        self.assertEqual(original.to_dict()['locked_parameters'], mutated.to_dict()['locked_parameters'])
        self.assertEqual(original.to_dict()['clock'], mutated.to_dict()['clock'])
        self.assertEqual(original.to_dict()['selected_views'], mutated.to_dict()['selected_views'])
        np.testing.assert_array_equal(original.evidence.train_curves, mutated.evidence.train_curves)
        np.testing.assert_array_equal(original.evidence.train_scores, mutated.evidence.train_scores)
        self.assertFalse(np.array_equal(original.evidence.hold_curves, mutated.evidence.hold_curves))

    def test_invalid_arguments_and_unrepresentable_bounded_pcm_fail_before_fft(self):
        bad_rates = (None, 12000+1j, -12000, 0, np.nan, np.inf, True)
        bad_pivots = (None, 15+1j, -1., np.nan, np.inf)
        with patch.object(onset_module, '_features', side_effect=AssertionError('Invalid input reached features.')):
            for sample_rate in bad_rates:
                with self.subTest(sample_rate=sample_rate):
                    with self.assertRaises(ValueError):
                        measure_onset_clock(self.reference, self.target, sample_rate, 15., 15.)
            for pivot in bad_pivots:
                for role in ('source', 'reference'):
                    with self.subTest(role=role, pivot=pivot):
                        source_center, reference_hint = (pivot, 15.) if role == 'source' else (15., pivot)
                        with self.assertRaises(ValueError):
                            measure_onset_clock(self.reference, self.target, _SR, source_center, reference_hint)
            with self.assertRaises(ValueError):
                measure_onset_clock(np.zeros((128, 33), np.float32), self.target, _SR, 15., 15.)
        extreme = self.reference[:, 0].astype(np.float64)
        extreme[6*_SR] = np.finfo(np.float64).max
        with patch.object(onset_module, 'stft', side_effect=AssertionError('Unrepresentable PCM reached FFT.')):
            with self.assertRaises(ValueError):
                measure_onset_clock(extreme, self.target, _SR, 15., 15.)

    def test_short_context_is_unknown_and_evidence_is_read_only(self):
        result = measure_onset_clock(self.reference[:8*_SR], self.target[:8*_SR], _SR, 4., 4.)
        self.assertEqual(result['status'], 'INSUFFICIENT_CONTEXT')
        self.assertFalse(result['supported'])
        self.assertIsNone(result['clock'])
        with self.assertRaises(TypeError):
            self.positive['supported'] = False
        for name in ('train_curves', 'hold_curves', 'train_scores', 'hold_scores', 'rates'):
            evidence = getattr(self.positive.evidence, name)
            self.assertFalse(evidence.flags.writeable)
            with self.assertRaises(ValueError):
                evidence.flat[0] = 0


if __name__ == '__main__':
    unittest.main()
