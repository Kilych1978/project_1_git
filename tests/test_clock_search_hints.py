"""TRAIN-only wide bootstrap priors cannot become correspondence proof."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import fftconvolve, firwin

import clock_search_hints as hints
from coarse_features import build_features_array
from coarse_matcher import _bands, _peak, _prepare

_SR = 12000


def irregular_audio(duration=60., seed=123):
    rng = np.random.default_rng(seed)
    times = np.arange(round(duration*_SR))/_SR
    grid = np.arange(-2., duration+3., .06)
    values = np.zeros(len(times))
    for i, frequency in enumerate((250., 500., 1000., 2000., 3500.)):
        gain = np.interp(times, grid, rng.uniform(.04, 1., len(grid)))
        values += gain*np.sin(2*np.pi*frequency*times+.31*i)
    return (values*.06).astype(np.float32)


def affine_pair(rate=.998, intercept=3.065, seed=123):
    reference = irregular_audio(seed=seed)
    source_times = np.arange(32*_SR)/_SR
    target = np.interp(rate*source_times+intercept,
                       np.arange(len(reference))/_SR, reference).astype(np.float32)
    return reference, target


def eq_music_pair():
    rng = np.random.default_rng(743)
    common = np.zeros(60*_SR, np.float32)
    for event in .4+np.cumsum(rng.uniform(.10, .34, 300)):
        if event > 59.5:
            break
        n = round(rng.uniform(.025, .075)*_SR)
        u = np.arange(n)/_SR
        attack = rng.normal(size=n)*np.minimum(u/.002, 1.)*np.exp(-u/.022)*rng.uniform(.04, .3)
        start = round(event*_SR)
        common[start:start+n] += attack.astype(np.float32)
    def eq(x, low, high):
        return fftconvolve(x, firwin(63, [low, high], pass_zero=False, fs=_SR), mode='same').astype(np.float32)
    different = irregular_audio(seed=444)
    reference = np.stack([different, -.7*eq(common, 250, 5200), different*.6,
                          different*.05, different*.3, eq(common, 1100, 5000)*.8], axis=1)
    times = np.arange(32*_SR)/_SR
    warped = np.interp(1.0013*times+4.071, np.arange(len(common))/_SR, common)
    mono = -.63*eq(warped, 400, 5100)
    mono += .0011*rng.normal(size=len(mono)).astype(np.float32)
    return reference, np.repeat(mono[:, None], 2, axis=1)


class ClockSearchHintsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference, cls.target = affine_pair()
        cls.reference.flags.writeable = cls.target.flags.writeable = False
        cls.positive = hints.propose_clock_search_hint(cls.reference, cls.target, _SR, 15.)

    def assert_search_only(self, report):
        for key in ('source_event_known', 'raw_clock_proven', 'render_authorized',
                    'actual_output_verified', 'output_map_consulted'):
            self.assertIs(report[key], False)
        self.assertNotEqual(report['status'], 'CONFIRMED')
        json.dumps(report.to_dict(), allow_nan=False)

    def test_known_one_clock_has_bounded_train_only_prior(self):
        report = self.positive
        self.assertEqual(report['status'], 'SEARCH_HINT')
        self.assertAlmostEqual(report['reference_time'], .998*15.+3.065, delta=.015)
        self.assertAlmostEqual(report['rate'], .998, delta=.0021)
        self.assertLessEqual(report['uncertainty_sec'], .25)
        self.assertEqual(report['train_centers_local_sec'], (6., 12., 18., 24.))
        self.assertGreaterEqual(report['joint_rival_margin'], .06)
        self.assertGreaterEqual(len(report['competing_solutions']), 2)
        self.assertEqual(report['raw_read_intervals'],
                         {'source': ((0., 32.),), 'reference': ((0., 43.),)})
        hints.validate_clock_search_hint(report, self.reference, self.target, _SR, 15.)
        self.assert_search_only(report)

    def test_multichannel_eq_dualmono_find_physical_music_clock(self):
        reference, target = eq_music_pair()
        report = hints.propose_clock_search_hint(reference, target, _SR, 15.,
                                                 reference_channels='5.1', target_channels='stereo')
        self.assertEqual(report['status'], 'SEARCH_HINT')
        self.assertIn(report['selected_reference_view'], ('FR', 'SR'))
        self.assertEqual(report['selected_target_view'], 'FL')
        self.assertAlmostEqual(report['reference_time'], 1.0013*15.+4.071, delta=.025)
        self.assertLessEqual(report['uncertainty_sec'], .25)
        self.assert_search_only(report)

    def test_complete_curves_combine_locally_ambiguous_windows(self):
        reference = irregular_audio(seed=891)
        target = reference[:32*_SR].copy()
        # Each exact TRAIN neighborhood also occurs at a different wrong
        # offset. None of these local rivals follows one common affine clock.
        for q, shift in zip(hints._TRAIN, (2.1, -3.2, 4.3, -4.4)):
            width = round(1.9*_SR)
            first = round((q-.95)*_SR)
            dest = round((q+shift-.95)*_SR)
            reference[dest:dest+width] = target[first:first+width]
        rb, tb = build_features_array(reference[:43*_SR], _SR), build_features_array(target, _SR)
        try:
            rp, tp = _prepare(rb, 0., 43.), _prepare(tb, 0., 32.)
            bands = _bands(rb, rp.values.shape[-1])[0][1]
            local = [_peak(rp, tp, 0, 0, bands, q, .8, 0., 10.) for q in hints._TRAIN]
            self.assertGreaterEqual(sum(p is not None and p['margin'] < .10 for p in local), 3)
        finally:
            rb.close(); tb.close()
        report = hints.propose_clock_search_hint(reference, target, _SR, 15.)
        self.assertEqual(report['status'], 'SEARCH_HINT')
        self.assertAlmostEqual(report['reference_time'], 15., delta=.025)
        self.assertGreater(report['joint_rival_margin'], .06)
        self.assert_search_only(report)

    def test_repeated_motif_with_high_ncc_retains_global_rivals(self):
        times = np.arange(43*_SR)/_SR
        phases = np.array([.2, 1.1, .7, 2.3, 1.8])
        frequencies = np.array([250., 500., 1000., 2000., 3500.])
        def audio(t):
            envelope = (.65+.23*np.sin(2*np.pi*5*t[:, None]+phases)
                        +.12*np.cos(2*np.pi*10*t[:, None]-phases))
            return (.05*np.sum(envelope*np.sin(2*np.pi*t[:, None]*frequencies+phases), axis=1)).astype(np.float32)
        report = hints.propose_clock_search_hint(audio(times), audio(times[:32*_SR]-.03), _SR, 15.)
        self.assertEqual(report['status'], 'UNVERIFIABLE')
        self.assertGreater(report['train_mean'], .90)
        self.assertLess(report['joint_rival_margin'], .06)
        self.assertGreaterEqual(len(report['competing_solutions']), 2)
        self.assertIsNone(report['reference_time'])
        self.assert_search_only(report)

    def test_silence_tone_unrelated_and_no_common_signal_stay_unknown(self):
        times = np.arange(43*_SR)/_SR
        tone = (.14*np.sin(2*np.pi*1000*times)).astype(np.float32)
        cases = [(np.zeros(43*_SR, np.float32), np.zeros(32*_SR, np.float32)),
                 (tone, tone[:32*_SR]),
                 (self.reference, irregular_audio(32., seed=883)),
                 (self.reference, np.zeros(32*_SR, np.float32))]
        for reference, target in cases:
            with self.subTest(kind=float(np.max(abs(target)))):
                report = hints.propose_clock_search_hint(reference, target, _SR, 15.)
                self.assertEqual(report['status'], 'UNVERIFIABLE')
                self.assertIsNone(report['reference_time'])
                self.assert_search_only(report)
                hints.validate_clock_search_hint(report, reference, target, _SR, 15.)

    def test_extended_rate_search_uses_same_bounded_reads(self):
        reference, target = affine_pair(rate=.96, intercept=4.065, seed=825)
        report = hints.propose_clock_search_hint(reference, target, _SR, 15.)
        self.assertEqual(report['status'], 'SEARCH_HINT')
        self.assertAlmostEqual(report['rate'], .96, delta=.0021)
        self.assertAlmostEqual(report['reference_time'], .96*15.+4.065, delta=.02)
        self.assertEqual(report['rate_search_bounds'], (.92, 1.08))
        self.assertEqual(report['raw_read_intervals']['reference'], ((0., 43.),))
        self.assert_search_only(report)

    def test_large_arrays_are_sliced_before_preprocessing_and_not_mutated(self):
        reference = np.full(160*_SR, np.nan, np.float32)
        target = reference.copy()
        reference[70*_SR:124*_SR] = self.reference[:54*_SR]
        target[81*_SR:113*_SR] = self.target
        reference.flags.writeable = target.flags.writeable = False
        reads = []
        def bounded(samples, *args, **kwargs):
            reads.append((len(samples), np.shares_memory(samples, reference) or np.shares_memory(samples, target)))
            return build_features_array(samples, *args, **kwargs)
        with patch.object(hints, 'build_features_array', side_effect=bounded):
            report = hints.propose_clock_search_hint(reference, target, _SR, 96.)
        self.assertEqual(reads, [(54*_SR, True), (32*_SR, True)])
        self.assertEqual(report['raw_read_intervals'],
                         {'source': ((81., 113.),), 'reference': ((70., 124.),)})
        self.assertTrue(np.isnan(reference[:70*_SR]).all())
        np.testing.assert_array_equal(target[81*_SR:113*_SR], self.target)
        self.assert_search_only(report)

    def test_read_planner_clips_edges_without_moving_or_exceeding_limits(self):
        early = hints.search_hint_read_intervals(15., _SR, 720., 720.)
        later = hints.search_hint_read_intervals(75., _SR, 720., 720.)
        self.assertEqual(early['reference'], [[0., 43.]])
        self.assertEqual(later['reference'], [[49., 103.]])
        fractional = hints.search_hint_read_intervals(96.19, _SR, 720., 720., 100.8)
        self.assertEqual(fractional['source'], [[81., 113.]])
        self.assertEqual(fractional['reference'], [[74., 128.]])
        self.assertLess(early['reference'][0][1], later['reference'][0][0])

    def test_report_grid_and_binding_are_immutable_and_fake_hints_fail(self):
        report = self.positive
        with self.assertRaises(TypeError):
            report['raw_read_intervals']['source'] = ((0., 31.),)
        for array in (report.evidence.rates, report.evidence.pivot_corrections,
                      report.evidence.joint_scores, report.evidence.valid):
            with self.assertRaises(ValueError):
                array.flags.writeable = True
        for wrong in (report.to_dict(), hints.ClockSearchHintReport(report.to_dict(), report.evidence)):
            with self.assertRaises(ValueError):
                hints.validate_clock_search_hint(wrong, self.reference, self.target, _SR, 15.)
        with self.assertRaises(ValueError):
            hints.validate_clock_search_hint(report, self.reference.copy(), self.target, _SR, 15.)
        with self.assertRaises(ValueError):
            hints.validate_clock_search_hint(report, self.reference, self.target, _SR, 16.)
        for key, value in (('source_time', 777.), ('reference_time', 500.), ('rate', 99.),
                           ('uncertainty_sec', .001), ('joint_rival_margin', .99)):
            altered = report.to_dict()
            altered[key] = value
            forged = hints.ClockSearchHintReport(altered, report.evidence, report._binding)
            with self.subTest(forged=key), self.assertRaises(ValueError):
                hints.validate_clock_search_hint(forged, self.reference, self.target, _SR, 15.)

    def test_bad_inputs_do_not_write_or_scan_unbounded_data(self):
        for sr in (0, -1, True, 12000.5):
            with self.subTest(sr=sr), self.assertRaises(ValueError):
                hints.propose_clock_search_hint(self.reference, self.target, sr, 15.)
        with self.assertRaises(ValueError):
            hints.propose_clock_search_hint(self.reference, self.target, _SR, float('nan'))
        with self.assertRaises(ValueError):
            hints.propose_clock_search_hint(self.reference.tolist(), self.target, _SR, 15.)


if __name__ == '__main__':
    unittest.main()
