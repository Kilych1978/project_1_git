"""A source-only coarse fallback preserves prior PCM proof and mmap ownership."""
import copy
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from clock_plan import assemble_clock_plan
from stable_alignment import (_attempt_regional, _combine_source_proposals,
                              prepare_stable_alignment, protect_raw_events, stable_candidate_map)


def regional(offset=.2):
    return dict(status='SINGLE_STABLE_CLOCK_CANDIDATE', reason='Test contract fixture.',
                plan_candidate=assemble_clock_plan([dict(rate=1.,intercept_sec=offset)],[],6.,6.),
                eligibility=dict(eligible=True), render_authorized=False, raw_clock_proven=False)


def raw_event(reference=2.2, uncertainty=.0002, **extra):
    return dict(id='raw:known',status='CONFIRMED',target_time=2.,source_event_time=2.,
                reference_time=reference,uncertainty_sec=uncertainty,source_event_known=True,**extra)


def raw_report(events=None, conflicts=None):
    return dict(status='UNVERIFIED',reason='No single raw clock.',plan_candidate=None,
                raw_observations=events or [],eligibility=dict(positive_raw_conflict_ids=conflicts or []),
                render_authorized=False)


class RegionalAlignmentRoutingTests(unittest.TestCase):
    def test_legacy_report_writers_do_not_invent_an_unmeasured_second_pcm_peak(self):
        from aligner import save_global_results_csv, save_local_anchor_csv
        row=dict(target_time=2.,offset=.2,correlation=.8,margin=.1,accepted_for_tracking=True,
                 evidence_kind='regional_source_coarse_clock')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            files=[save_global_results_csv(root,dict(results=[row])),save_local_anchor_csv(root,[row])]
            for path in files:
                with path.open(encoding='utf-8-sig',newline='') as stream:
                    saved=list(csv.DictReader(stream,delimiter=';'))[0]
                self.assertEqual(saved['second_correlation'],'')
                self.assertEqual(saved['correlation'],'0.800000')

    def test_same_raw_event_survives_coarse_fallback_without_becoming_raw_proof(self):
        raw, new = raw_report([raw_event()]),regional()
        before=copy.deepcopy(raw)
        result=_combine_source_proposals(raw,new,6.,6.)
        self.assertEqual(raw,before)
        self.assertEqual(result['proposal_basis'],'REGIONAL_SOURCE_ONSETS')
        self.assertTrue(result['regional_raw_protection']['passed'])
        self.assertFalse(result['raw_clock_proven'])
        self.assertFalse(result['render_authorized'])
        mapping=stable_candidate_map(result,{'offset':np.zeros(2)})
        self.assertEqual(mapping['evidence_kind'],'independent_regional_coarse_clock')
        np.testing.assert_allclose(mapping['offset'],[.2,.2])

    def test_known_raw_contradiction_vetoes_candidate_even_if_large_change_is_proposed(self):
        raw=raw_report([raw_event(reference=2.006)])
        result=_combine_source_proposals(raw,regional(.020),6.,6.)
        self.assertIsNone(result['plan_candidate'])
        self.assertFalse(result['regional_raw_protection']['passed'])
        self.assertTrue(result['regional_clock_report']['raw_protection_veto'])
        self.assertIsNotNone(result['regional_clock_report']['rejected_plan_candidate'])

    def test_coarse_uncertainty_cannot_dilute_precise_pcm_tolerance(self):
        new=regional(.206)
        new['coarse_timing_floor_sec']=[.02,.04]
        guard=protect_raw_events(new,raw_report([raw_event()]),6.,6.)
        self.assertFalse(guard['passed'])
        self.assertLess(guard['contradictions'][0]['tolerance_sec'],.002)

    def test_positive_raw_clock_conflict_cannot_be_rescued_by_a_different_projection(self):
        guard=protect_raw_events(regional(),raw_report(conflicts=['raw:conflict']),6.,6.)
        self.assertFalse(guard['passed'])
        self.assertEqual(guard['positive_raw_conflict_ids'],['raw:conflict'])

    def test_malformed_confirmed_raw_event_and_omitted_event_both_veto(self):
        invalid=raw_event();invalid['uncertainty_sec']=None
        self.assertFalse(protect_raw_events(regional(),raw_report([invalid]),6.,6.)['passed'])
        lost=raw_event(reference=0.);lost.update(target_time=0.,source_event_time=0.)
        guard=protect_raw_events(regional(-.2),raw_report([lost]),6.,6.)
        self.assertEqual(guard['contradictions'][0]['reason'],'CONFIRMED_RAW_SOURCE_EVENT_OMITTED')

    def test_optional_detector_error_keeps_the_raw_report(self):
        raw=raw_report([raw_event()]);before=copy.deepcopy(raw)
        def broken():raise ValueError('Detector unavailable.')
        result=_attempt_regional(raw,broken,6.,6.)
        self.assertEqual(raw,before)
        self.assertEqual(result['raw_observations'],raw['raw_observations'])
        self.assertIsNone(result['plan_candidate'])
        self.assertEqual(result['regional_clock_report']['error_type'],'ValueError')

    def test_ineligible_regional_plan_never_routes_to_native_sampling(self):
        proposal=regional();proposal.update(proposal_basis='REGIONAL_SOURCE_ONSETS')
        with self.assertRaises(ValueError):stable_candidate_map(proposal,{})

    def run_prepare(self, raw, regional_result):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=np.arange(6*48000,dtype='<i2')
            source.tofile(root/'reference.pcm');source[::-1].tofile(root/'target.pcm')
            analysis=dict(reference_pcm=root/'reference.pcm',target_pcm=root/'target.pcm')
            captured=[]
            def get_raw(r,t,*args,**kwargs):
                captured.extend((r,t));return copy.deepcopy(raw)
            def get_regions(r,t,*args,**kwargs):
                self.assertIs(r,captured[0]);self.assertIs(t,captured[1])
                self.assertFalse(r.flags.writeable);self.assertFalse(t.flags.writeable)
                return copy.deepcopy(regional_result)
            with patch('stable_coarse_proposal.propose_stable_coarse',side_effect=get_raw), \
                 patch('regional_clock_proposal.propose_regional_clocks',side_effect=get_regions) as fallback:
                result=prepare_stable_alignment(analysis,{},SimpleNamespace(target=SimpleNamespace(duration=6.)),
                                                 root/'report',None)
            self.assertTrue(all(a._mmap.closed for a in captured))
            saved=json.loads((root/'report/STABLE_CLOCK_REPORT.json').read_text())
            self.assertEqual(saved['status'],result['status'])
            self.assertFalse(list(root.rglob('*.wav')))
            return result,fallback.call_count

    def test_real_shell_edge_calls_regional_fallback_and_releases_original_pcm(self):
        result,count=self.run_prepare(raw_report(),regional())
        self.assertEqual(count,1)
        self.assertEqual(result['proposal_basis'],'REGIONAL_SOURCE_ONSETS')

    def test_already_proven_raw_clock_does_not_trigger_extra_region_scan(self):
        proven=regional();proven.update(raw_clock_proven=True)
        result,count=self.run_prepare(proven,regional())
        self.assertEqual(count,0)
        self.assertTrue(result['raw_clock_proven'])


if __name__=='__main__':unittest.main()
