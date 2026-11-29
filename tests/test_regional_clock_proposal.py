"""Regional proposals retain source coordinates and never grant render proof."""
from dataclasses import replace
import unittest

import numpy as np

import onset_clock
import joint_envelope_clock
from onset_clock import OnsetClockReport, measure_onset_clock
from joint_envelope_clock import measure_coarse_clock
from regional_clock_proposal import propose_regional_clocks, propose_regional_clocks_from_banks


SR = 12000


def pcm(duration):
    # Long orchestration tests do not allocate or scan a complete track.
    return np.broadcast_to(np.zeros((), dtype=np.int16), (round(duration * SR),))


def hints(duration):
    return [dict(id=f'original:{index}', status='CONFIRMED', target_time=float(source),
                 reference_time=float(source), rate=1., uncertainty_sec=.020,
                 rate_uncertainty=.00001, score=.9)
            for index, source in enumerate(np.arange(15., duration - 12., 30.))]


def attack_pair():
    rng = np.random.default_rng(31971)
    reference = np.zeros(32 * SR, np.float32)
    for center in (6., 9., 12., 15., 18., 21., 24., 27.):
        for event in center + np.array([-.24, -.045, .23]) + rng.uniform(-.035, .035, 3):
            length = round(rng.uniform(.03, .07) * SR)
            time = np.arange(length) / SR
            envelope = np.minimum(time / .0018, 1.) * np.exp(-time / .015)
            attack = rng.normal(size=length) * envelope
            start = round(event * SR)
            reference[start:start + length] += attack.astype(np.float32)
    return reference, -.7 * reference


class RecordingObserver:
    def __init__(self, supported=False):
        self.calls = []
        self.supported = supported

    def __call__(self, reference, target, sample_rate, source_center, reference_hint, **kwargs):
        self.calls.append((source_center, reference_hint, kwargs))
        if reference.flags.writeable or target.flags.writeable:
            raise AssertionError('Original PCM exposed as writable.')
        # An arbitrary mapping, even with a positive support claim, cannot
        # replace the observer's immutable full-grid protocol evidence.
        return dict(supported=self.supported, status='FROZEN_ONSET_CLOCK_SUPPORTED',
                    raw_clock_proven=True, render_authorized=True,
                    clock=dict(rate=1., pivot=source_center,
                               reference_at_pivot=reference_hint,
                               offset_at_pivot=reference_hint-source_center,
                               absolute_intercept=reference_hint-source_center))


class ShiftedProtocolObserver:
    """Reuse a genuine immutable likelihood bank at translated input origins.

    This tests orchestration protocol handling. The standalone onset tests
    independently exercise physical PCM extraction and observation quality.
    """
    def __init__(self, template):
        self.template = template
        self.module = onset_clock if isinstance(template, OnsetClockReport) else joint_envelope_clock

    def __call__(self, reference, target, sample_rate, source, hint, **kwargs):
        data = self.template.to_dict()
        source_shift, reference_shift = source-15., hint-15.
        data['protocol'].update(source_center_sec=source, reference_hint_sec=hint,
            target_context_sec=self.module._crop(target, sample_rate, source-15.)[2],
            reference_context_sec=self.module._crop(reference, sample_rate, hint-15.)[2])
        data['footprints'] = self.module._footprints(source, hint, sample_rate)
        for name in ('clock', 'locked_parameters'):
            data[name].update(pivot=source, reference_at_pivot=hint,
                offset_at_pivot=hint-source, absolute_intercept=hint-source)
        for window in data['windows']:
            window['source_time'] += source_shift
            window['frozen_reference_time'] += reference_shift
            window['frozen_delay'] += reference_shift-source_shift
            for match in window.get('matches', ()):
                match['source_time'] += source_shift
                match['reference_time'] += reference_shift
        return type(self.template)(data, self.template.evidence)


class RegionalClockProposalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference, cls.target = attack_pair()
        cls.positive = measure_onset_clock(cls.reference, cls.target, SR, 15., 15.,
                                          retain_evidence=True)
        if not cls.positive['supported']:
            raise AssertionError('Regional orchestration needs a genuine supported onset fixture.')
        cls.center_unknown_target = cls.target.copy()
        cls.center_unknown_target[round(14.5*SR):round(15.5*SR)] = 0.
        cls.center_unknown = measure_onset_clock(cls.reference, cls.center_unknown_target,
                                                SR, 15., 15., retain_evidence=True)
        cls.envelope = measure_coarse_clock(cls.reference, cls.target, SR, 15., 15.,
                                           retain_evidence=True)

    def run_short(self, report=None, target=None):
        return propose_regional_clocks(self.reference, self.target if target is None else target,
            SR, [dict(id='original', status='CONFIRMED', target_time=15.,
                      reference_time=15., uncertainty_sec=.02, rate=1.)],
            onset_observer=lambda *args, **kwargs: self.positive if report is None else report,
            envelope_observer=RecordingObserver())

    def test_short_real_onset_is_local_only_and_never_authorizes_full_track(self):
        result = self.run_short()
        self.assertIsNone(result['plan_candidate'])
        self.assertEqual(result['status'], 'LOCAL_CLOCK_ONLY')
        self.assertFalse(result['eligibility']['eligible'])
        self.assertFalse(result['raw_clock_proven'])
        self.assertFalse(result['render_authorized'])
        self.assertFalse(result['actual_output_verified'])
        self.assertEqual(len(result['training_observations']), 1)
        event = result['training_observations'][0]
        self.assertEqual(event['status'], 'CONFIRMED')
        self.assertEqual(event['source_event_time'], event['target_time'])
        self.assertAlmostEqual(event['reference_time'], event['target_time'])
        self.assertGreaterEqual(event['uncertainty_sec'], .012)
        self.assertNotEqual(event['evidence_kind'], 'raw_pcm_clock')
        self.assertEqual(result['verification_observations'], [])

    def test_supported_three_of_four_does_not_promote_unknown_pivot(self):
        self.assertTrue(self.center_unknown['supported'])
        pivot = [row for row in self.center_unknown['windows']
                 if row['role'] == 'HOLD' and row['source_time'] == 15.][0]
        self.assertEqual(pivot['support'], 'UNKNOWN')
        result = self.run_short(self.center_unknown, self.center_unknown_target)
        event = result['training_observations'][0]
        self.assertEqual(event['status'], 'CONFIRMED')
        self.assertEqual(event['target_time'], 9.)
        self.assertEqual(event['source_event_time'], 9.)
        self.assertGreaterEqual(event['uncertainty_sec'], .012)
        self.assertIsNone(result['plan_candidate'])

    def test_arbitrary_supported_mapping_cannot_supply_a_confirmed_event(self):
        observer = RecordingObserver(supported=True)
        result = propose_regional_clocks(pcm(80.), pcm(32.), SR, hints(32.),
                                         onset_observer=observer, envelope_observer=observer)
        self.assertTrue(observer.calls)
        self.assertTrue(all(event['status'] != 'CONFIRMED'
                            for event in result['training_observations']))
        self.assertIsNone(result['plan_candidate'])
        self.assertFalse(result['raw_clock_proven'])
        self.assertFalse(result['render_authorized'])

    def test_envelope_fallback_has_coarse_uncertainty_and_no_raw_proof(self):
        self.assertTrue(self.envelope['supported'])
        result = propose_regional_clocks(self.reference, self.target, SR,
            [dict(id='original', status='CONFIRMED', target_time=15., reference_time=15.,
                  uncertainty_sec=.02, rate=1.)],
            onset_observer=RecordingObserver(),
            envelope_observer=lambda *args, **kwargs: self.envelope)
        event = result['training_observations'][0]
        self.assertEqual(event['status'], 'CONFIRMED')
        self.assertGreaterEqual(event['uncertainty_sec'], .02)
        self.assertLessEqual(event['uncertainty_sec'], .04)
        self.assertNotEqual(event['evidence_kind'], 'raw_pcm_clock')
        self.assertFalse(result['raw_clock_proven'])
        self.assertFalse(result['render_authorized'])
        self.assertIsNone(result['plan_candidate'])

    def test_mutable_evidence_and_changed_protocol_cannot_grant_support(self):
        mutable = replace(self.positive.evidence, rates=self.positive.evidence.rates.copy())
        mutated_protocol = self.positive.to_dict()
        mutated_protocol['protocol']['target_context_sec'] = [1., 33.]
        reports = (OnsetClockReport(self.positive.to_dict(), mutable),
                   OnsetClockReport(mutated_protocol, self.positive.evidence))
        for report in reports:
            with self.subTest(report=type(report).__name__):
                result = self.run_short(report)
                self.assertTrue(all(event['status'] != 'CONFIRMED'
                                    for event in result['training_observations']))
                self.assertIsNone(result['plan_candidate'])

    def test_train_and_external_verification_grids_are_fixed_before_results(self):
        observed = []
        for supported in (False, True):
            onset, envelope = RecordingObserver(supported), RecordingObserver()
            result = propose_regional_clocks(pcm(750.), pcm(720.), SR, hints(720.),
                onset_observer=onset, envelope_observer=envelope)
            times = [call[0] for call in onset.calls]
            self.assertEqual(times[:6], [15., 135., 255., 375., 495., 615.])
            self.assertEqual(times[6:], [75., 195., 315., 435., 555., 675.])
            for verify in times[6:]:
                for train in times[:6]:
                    self.assertGreaterEqual(abs(verify-train), 32.)
            self.assertTrue(all(abs(source-reference) < 1e-7
                                for source, reference, _ in onset.calls))
            self.assertTrue(all(call[2].get('retain_evidence') is True for call in onset.calls))
            self.assertIsNone(result['plan_candidate'])
            observed.append(times)
        self.assertEqual(observed[0], observed[1])

    def test_independent_full_track_grid_can_propose_exactly_one_clock(self):
        result = propose_regional_clocks(pcm(750.), pcm(720.), SR, hints(720.),
            onset_observer=ShiftedProtocolObserver(self.positive), envelope_observer=RecordingObserver())
        self.assertEqual(result['status'], 'SINGLE_STABLE_CLOCK_CANDIDATE', result['reason'])
        self.assertTrue(result['eligibility']['eligible'])
        self.assertEqual(len(result['training_observations']), 6)
        self.assertEqual(len(result['verification_observations']), 6)
        plan = result['plan_candidate']
        self.assertEqual(len(plan['clocks']), 1)
        self.assertEqual(plan['boundary_decisions'], [])
        self.assertAlmostEqual(plan['clocks'][0]['rate'], 1.)
        self.assertAlmostEqual(plan['clocks'][0]['intercept_sec'], 0.)
        self.assertFalse(result['raw_clock_proven'])
        self.assertFalse(result['render_authorized'])

    def test_original_bounded_hints_skip_bootstrap_entirely(self):
        bootstrap_calls = []

        def bootstrap(*args, **kwargs):
            bootstrap_calls.append((args, kwargs))
            raise AssertionError('An existing original hint must not trigger bootstrap.')

        result = propose_regional_clocks(pcm(750.), pcm(720.), SR, hints(720.),
            onset_observer=ShiftedProtocolObserver(self.positive), envelope_observer=RecordingObserver(),
            bootstrap_observer=bootstrap)
        self.assertEqual(bootstrap_calls, [])
        self.assertEqual(result['status'], 'SINGLE_STABLE_CLOCK_CANDIDATE', result['reason'])

    def test_forged_bootstrap_search_hint_cannot_grant_an_observer_query(self):
        bootstrap_calls = []

        def bootstrap(reference, target, sample_rate, source, reference_center_guess=None, **kwargs):
            bootstrap_calls.append(source)
            return dict(status='SEARCH_HINT', supported=True, source_center_sec=source,
                        reference_hint_sec=source, rate_hint=1., uncertainty_sec=.02,
                        source_event_known=False, raw_clock_proven=False, render_authorized=False,
                        raw_read_intervals=dict(source=((0., 32.),), reference=((0., 32.),)))

        observer = RecordingObserver(supported=True)
        result = propose_regional_clocks(pcm(80.), pcm(32.), SR, [],
            onset_observer=observer, envelope_observer=observer, bootstrap_observer=bootstrap)
        self.assertEqual(bootstrap_calls, [15.])
        self.assertEqual(observer.calls, [])
        self.assertTrue(all(row['status'] != 'CONFIRMED' for row in result['training_observations']))
        self.assertIsNone(result['plan_candidate'])
        self.assertFalse(result['raw_clock_proven'])
        self.assertFalse(result['render_authorized'])

    def test_real_bootstrap_searches_finish_before_observers_and_only_supply_hints(self):
        from clock_search_hints import propose_clock_search_hint

        reference, target = np.zeros(750*SR, np.float32), np.zeros(720*SR, np.float32)
        bootstrap_centers = {15., 375.}
        for center in bootstrap_centers:
            start = round((center-15.)*SR)
            reference[start:start+len(self.reference)] = self.reference
            target[start:start+len(self.target)] = self.target
        observations = [row for row in hints(720.) if row['target_time'] >= 135.
                        and not 315. <= row['target_time'] <= 435.]
        chronology = []
        shifted = ShiftedProtocolObserver(self.positive)

        def bootstrap(*args, **kwargs):
            chronology.append(('bootstrap', args[3]))
            return propose_clock_search_hint(*args, **kwargs)

        def observer(*args, **kwargs):
            chronology.append(('onset', args[3]))
            if args[3] in bootstrap_centers:
                return measure_onset_clock(*args, **kwargs)
            return shifted(*args, **kwargs)

        result = propose_regional_clocks(reference, target, SR, observations,
            onset_observer=observer, envelope_observer=RecordingObserver(), bootstrap_observer=bootstrap)
        self.assertEqual(chronology[:2], [('bootstrap', 15.), ('bootstrap', 375.)])
        self.assertTrue(all(kind == 'onset' for kind, _ in chronology[2:]))
        self.assertEqual(result['status'], 'SINGLE_STABLE_CLOCK_CANDIDATE', result['reason'])
        rows = [row for row in result['training_audit'] if row['source_time'] in bootstrap_centers]
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row['hint_basis'], 'JOINT_ENVELOPE_SEARCH_HINT')
            self.assertTrue(row['bootstrap_report']['protocol_valid'])
            report = row['bootstrap_report']['report']
            self.assertEqual(report['status'], 'SEARCH_HINT')
            self.assertFalse(report['source_event_known'])
            self.assertFalse(report['raw_clock_proven'])
            self.assertFalse(report['render_authorized'])
        self.assertEqual(len(result['plan_candidate']['clocks']), 1)
        self.assertFalse(result['raw_clock_proven'])
        self.assertFalse(result['render_authorized'])

    def test_unknown_bootstrap_reads_still_exclude_external_verification(self):
        from clock_search_hints import propose_clock_search_hint

        reference, target = np.zeros(750*SR, np.float32), np.zeros(720*SR, np.float32)
        target[:len(self.target)] = self.target
        observations = [row for row in hints(720.) if row['target_time'] >= 75.]
        observations[0].update(reference_time=15., rate_uncertainty=.01)
        observer_calls = []
        shifted = ShiftedProtocolObserver(self.positive)

        def observer(*args, **kwargs):
            observer_calls.append(args[3])
            return shifted(*args, **kwargs)

        result = propose_regional_clocks(reference, target, SR, observations,
            onset_observer=observer, envelope_observer=RecordingObserver(),
            bootstrap_observer=propose_clock_search_hint)
        train = [row for row in result['training_audit'] if row['source_time'] == 15.][0]
        self.assertTrue(train['bootstrap_report']['protocol_valid'])
        self.assertNotEqual(train['bootstrap_report']['report']['status'], 'SEARCH_HINT')
        self.assertTrue(train['bootstrap_read_context']['reference'][1] > 0.)
        verify = [row for row in result['verification_audit'] if row['source_time'] == 75.][0]
        self.assertEqual(verify['skip_reason'], 'VERIFY_FULL_CONTEXT_OVERLAPS_TRAIN')
        self.assertNotIn(75., observer_calls)
        self.assertEqual(len(result['verification_observations']), 6)
        self.assertLess(result['verification_coverage']['known_fraction'], 1.)
        self.assertIsNone(result['plan_candidate'])

    def test_one_known_training_context_cannot_be_discarded_to_restore_a_clock(self):
        observations = hints(720.)
        for row in observations:
            if row['target_time'] == 135.:
                row['reference_time'] += .18
        result = propose_regional_clocks(pcm(750.), pcm(720.), SR, observations,
            onset_observer=ShiftedProtocolObserver(self.positive), envelope_observer=RecordingObserver())
        bad = [row for row in result['training_observations'] if row['target_time'] == 135.]
        self.assertEqual(len(bad), 1)
        self.assertEqual(bad[0]['status'], 'CONFIRMED')
        self.assertAlmostEqual(bad[0]['reference_time'], 135.18)
        self.assertIsNone(result['plan_candidate'])
        self.assertFalse(result['eligibility']['eligible'])

    def test_known_external_verification_contradiction_is_retained_and_vetoes_plan(self):
        observations = hints(720.)
        for row in observations:
            if row['target_time'] == 75.:
                row['reference_time'] += .18
        result = propose_regional_clocks(pcm(750.), pcm(720.), SR, observations,
            onset_observer=ShiftedProtocolObserver(self.positive), envelope_observer=RecordingObserver())
        bad = [row for row in result['verification_observations'] if row['target_time'] == 75.]
        self.assertEqual(len(bad), 1)
        self.assertEqual(bad[0]['status'], 'CONFIRMED')
        self.assertAlmostEqual(bad[0]['reference_time'], 75.18)
        self.assertIsNone(result['plan_candidate'])
        self.assertFalse(result['eligibility']['eligible'])

    def test_external_reference_read_cannot_reuse_any_complete_training_context(self):
        observations = hints(720.)
        for row in observations:
            if row['target_time'] == 75.:
                row['reference_time'] = 15.
        result = propose_regional_clocks(pcm(750.), pcm(720.), SR, observations,
            onset_observer=ShiftedProtocolObserver(self.positive), envelope_observer=RecordingObserver())
        excluded = [row for row in result['verification_observations']
                    if row['query_source_time'] == 75.]
        self.assertEqual(len(excluded), 1)
        self.assertNotEqual(excluded[0]['status'], 'CONFIRMED')
        self.assertEqual(len(result['verification_observations']), 6)
        self.assertLess(result['verification_coverage']['known_fraction'], 1.)
        # The complete contexts leave SOURCE32..120 without any observation.
        self.assertIsNone(result['plan_candidate'])
        self.assertIn('SOURCE_COVERAGE_GAP_EXCEEDS_60_SECONDS', result['eligibility']['reasons'])

    def test_one_unknown_verification_leaves_a_wide_unobserved_source_interval(self):
        def unknown_at_75(template):
            shifted = ShiftedProtocolObserver(template)

            def observer(*args, **kwargs):
                report = shifted(*args, **kwargs)
                if args[3] != 75.:
                    return report
                data = report.to_dict()
                data.update(supported=False, status='UNRESOLVED_OR_REJECTED',
                            reason='FIXED_CONTEXT_UNSUPPORTED')
                return type(report)(data, report.evidence)

            return observer

        result = propose_regional_clocks(pcm(750.), pcm(720.), SR, hints(720.),
            onset_observer=unknown_at_75(self.positive), envelope_observer=unknown_at_75(self.envelope))
        self.assertEqual(result['eligibility']['protocol_error_ids'], [])
        self.assertGreaterEqual(result['verification_coverage']['known_fraction'], .70)
        self.assertGreaterEqual(result['verification_coverage']['time_bin_fraction'], .80)
        self.assertIn('SOURCE_COVERAGE_GAP_EXCEEDS_60_SECONDS', result['eligibility']['reasons'])
        self.assertIsNone(result['plan_candidate'])

    def test_training_and_verification_query_counts_are_bounded_on_long_tracks(self):
        onset, envelope = RecordingObserver(), RecordingObserver()
        result = propose_regional_clocks(pcm(12030.), pcm(12000.), SR, hints(12000.),
                                         onset_observer=onset, envelope_observer=envelope)
        self.assertLessEqual(len(result['training_observations']), 64)
        self.assertLessEqual(len(result['verification_observations']), 64)
        self.assertLessEqual(len(onset.calls), 128)
        self.assertIsNone(result['plan_candidate'])

    def test_original_output_rows_are_not_reused_as_source_search_hints(self):
        observer = RecordingObserver()
        observations = hints(720.)
        for row in observations:
            row['feature_actual_output'] = True
        result = propose_regional_clocks(pcm(750.), pcm(720.), SR, observations,
                                         onset_observer=observer, envelope_observer=observer,
                                         bootstrap_observer=False)
        self.assertEqual(observer.calls, [])
        self.assertIsNone(result['plan_candidate'])
        self.assertTrue(result['output_map_consulted'] is False)

    def test_nearest_original_hint_has_bounded_distance_and_propagated_uncertainty(self):
        base = dict(id='original', status='CONFIRMED', source_event_time=15.,
                    target_time=999., reference_time=15., rate=1., uncertainty_sec=.02)
        for rate_uncertainty, expected in ((.001, [15., 75.]), (.01, [15.])):
            with self.subTest(rate_uncertainty=rate_uncertainty):
                observer = RecordingObserver()
                propose_regional_clocks(pcm(270.), pcm(240.), SR,
                    [{**base, 'rate_uncertainty': rate_uncertainty}],
                    onset_observer=observer, envelope_observer=RecordingObserver(),
                    bootstrap_observer=False)
                self.assertEqual([call[0] for call in observer.calls], expected)

    def test_missing_explicit_source_event_does_not_fall_back_to_display_time(self):
        observer = RecordingObserver()
        rows = [dict(id='unknown', status='CONFIRMED', source_event_time=None,
                     target_time=15., reference_time=15., uncertainty_sec=.02)]
        result = propose_regional_clocks(pcm(80.), pcm(32.), SR, rows,
                                         onset_observer=observer, envelope_observer=observer,
                                         bootstrap_observer=False)
        self.assertEqual(observer.calls, [])
        self.assertIsNone(result['plan_candidate'])

    def test_retained_bank_wrapper_requires_one_shared_native_sample_rate(self):
        class Bank:
            def __init__(self, sample_rate):
                self.parameters = dict(raw_pcm=dict(rate=sample_rate), physical_channels=['FC'])
                self.opened = False

            def open_pcm(self):
                self.opened = True
                return pcm(32.)

        reference, target = Bank(SR), Bank(SR//2)
        with self.assertRaises(ValueError):
            propose_regional_clocks_from_banks(reference, target, hints(32.))
        self.assertFalse(reference.opened)
        self.assertFalse(target.opened)


if __name__ == '__main__':
    unittest.main()
