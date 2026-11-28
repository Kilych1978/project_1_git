"""Prove clocks independently; return intervals rather than guessed cut points."""
import unittest
from pathlib import Path
import tempfile
import weakref

import numpy as np
from scipy.ndimage import gaussian_filter1d

from clock_edit_refinement import refine_edit_boundary


def make_edit(direction='source', silent=False, seed=177):
    rng = np.random.default_rng(seed)
    sr, duration, a, b, extra, event = 8000, 30., .999, .17, .35, 12.73
    time = np.arange(round(duration*sr))/sr
    common = gaussian_filter1d(rng.normal(size=len(time)), .7)*.08
    if silent:
        common[(time>event-2)&(time<event+2)] = 0.
    if direction == 'source':
        before, after = b, b-a*extra
        start, end = (event-before)/a, (event-after)/a
        source_time = np.arange(round((duration+extra)*sr))/sr
        target = gaussian_filter1d(rng.normal(size=len(source_time)), .7)*.07
        left, right = source_time<start, source_time>=end
        target[left] = np.interp(a*source_time[left]+before, time, common, left=0,right=0)
        target[right] = np.interp(a*source_time[right]+after, time, common, left=0,right=0)
        if silent:
            target[(source_time>start-1.7)&(source_time<end+1.7)] = 0.
        reference = common
        bracket = [start-.5,end+.5]
        boundary = event
    else:
        before, after = b, b+extra
        start, end = a*event+before, a*event+after
        reference_time = np.arange(round((duration+extra)*sr))/sr
        reference = gaussian_filter1d(rng.normal(size=len(reference_time)), .7)*.07
        left, right = reference_time<start, reference_time>=end
        reference[left] = np.interp((reference_time[left]-before)/a,time,common,left=0,right=0)
        reference[right] = np.interp((reference_time[right]-after)/a,time,common,left=0,right=0)
        target = common
        bracket = [event-.5,event+.5]
        boundary = event
    clocks = ({'rate':a,'offset':before},{'rate':a,'offset':after})
    return reference,target,sr,clocks,bracket,boundary,extra


class ClockEditRefinementTests(unittest.TestCase):
    def test_source_and_reference_extra_material_return_verified_intervals(self):
        for direction in ('source','reference'):
            with self.subTest(direction=direction):
                ref,tgt,sr,clocks,bracket,boundary,extra = make_edit(direction)
                proposal = refine_edit_boundary(ref,tgt,sr,*clocks,bracket)
                self.assertEqual(proposal['status'],'VERIFIED_EDIT_INTERVAL',proposal.get('reason'))
                self.assertEqual(proposal['direction'],direction.upper()+'_EXTRA')
                interval = proposal['boundary_interval']
                self.assertLessEqual(interval['start_sec'],boundary+.015)
                self.assertGreaterEqual(interval['end_sec'],boundary-.015)
                self.assertTrue(all(side['verified'] for side in proposal['verified_sides'].values()))
                self.assertIsNone(proposal['boundary_point'])
                self.assertNotIn('cut',proposal)
                gap = proposal['source_gap'] if direction=='source' else proposal['reference_gap']
                self.assertAlmostEqual(gap['duration_interval'][0],extra,delta=.002)
                self.assertAlmostEqual(gap['duration_interval'][1],extra,delta=.002)

    def test_stationary_clock_and_unrelated_or_periodic_audio_do_not_propose_a_cut(self):
        ref,tgt,sr,clocks,bracket,_,_ = make_edit()
        unchanged = refine_edit_boundary(ref,tgt,sr,clocks[0],clocks[0],bracket)
        self.assertEqual(unchanged['status'],'UNVERIFIED_TRANSITION')
        rng = np.random.default_rng(788)
        unrelated = gaussian_filter1d(rng.normal(size=len(tgt)), .7)*.08
        false = refine_edit_boundary(ref,unrelated,sr,*clocks,bracket)
        self.assertEqual(false['status'],'UNVERIFIED_TRANSITION')
        tone_ref = .08*np.sin(2*np.pi*400*np.arange(len(ref))/sr)
        tone_tgt = .08*np.sin(2*np.pi*400*np.arange(len(tgt))/sr)
        repeated = refine_edit_boundary(tone_ref,tone_tgt,sr,*clocks,bracket)
        self.assertEqual(repeated['status'],'UNVERIFIED_TRANSITION')
        for proposal in (unchanged,false,repeated):
            self.assertIsNone(proposal['boundary_interval'])
            self.assertIsNone(proposal['boundary_point'])
            self.assertNotIn('source_gap',proposal)

    def test_clock_uncertainty_is_kept_in_gap_endpoint_and_duration_intervals(self):
        for direction in ('source','reference'):
            with self.subTest(direction=direction):
                ref,tgt,sr,clocks,bracket,_,extra = make_edit(direction)
                uncertain = [{**clock,'uncertainty_sec':.003} for clock in clocks]
                proposal = refine_edit_boundary(ref,tgt,sr,*uncertain,bracket)
                self.assertEqual(proposal['status'],'VERIFIED_EDIT_INTERVAL',proposal.get('reason'))
                gap = proposal['source_gap'] if direction=='source' else proposal['reference_gap']
                duration = gap['duration_interval']
                self.assertLessEqual(duration[0],extra-.006+1e-12)
                self.assertGreaterEqual(duration[1],extra+.006-1e-12)
                self.assertEqual(proposal['uncertainty_axis'],'reference')
                self.assertIsNone(proposal['boundary_point'])

    def test_only_exact_multichannel_silence_certifies_equivalent_boundary_point(self):
        ref,tgt,sr,clocks,bracket,_,_ = make_edit(silent=True)
        proposal = refine_edit_boundary(ref,tgt,sr,*clocks,bracket)
        self.assertEqual(proposal['status'],'VERIFIED_EDIT_INTERVAL',proposal.get('reason'))
        self.assertTrue(proposal['digital_silence_output_equivalence'])
        self.assertEqual(proposal['boundary_point']['maximum_sample_difference'],0.)
        self.assertEqual(proposal['boundary_point']['basis'],'digital_silence_output_equivalence')
        # Quiet nonzero data is not proof that all possible edits are identical.
        quiet = tgt.copy()
        zeros = quiet==0.
        quiet[zeros] = 1e-8*np.sin(np.flatnonzero(zeros))
        weak = refine_edit_boundary(ref,quiet,sr,*clocks,bracket)
        self.assertIsNone(weak['boundary_point'])

    def test_absolute_origin_translation_does_not_change_the_observed_edit(self):
        ref,tgt,sr,clocks,bracket,_,_ = make_edit()
        base = refine_edit_boundary(ref,tgt,sr,*clocks,bracket)
        shifted_clocks = [{**clock,'source_origin_sec':100.,'reference_origin_sec':1000.} for clock in clocks]
        shifted = refine_edit_boundary(ref,tgt,sr,*shifted_clocks,np.asarray(bracket)+100.)
        self.assertEqual(base['status'],'VERIFIED_EDIT_INTERVAL')
        self.assertEqual(shifted['status'],base['status'])
        self.assertEqual(shifted['frozen_pair_band'],base['frozen_pair_band'])
        for key in ('start_sec','end_sec'):
            self.assertAlmostEqual(shifted['boundary_interval'][key]-1000.,base['boundary_interval'][key],delta=.002)
        for key in ('start_interval','end_interval'):
            np.testing.assert_allclose(np.asarray(shifted['source_gap'][key])-100.,base['source_gap'][key],atol=.002)

    def test_physical_channel_selection_is_proved_on_separate_holdouts(self):
        ref,tgt,sr,clocks,bracket,_,_ = make_edit()
        rng = np.random.default_rng(665)
        references = np.stack([rng.normal(0,.08,len(ref)),ref],axis=1)
        targets = np.stack([tgt,rng.normal(0,.08,len(tgt))],axis=1)
        proposal = refine_edit_boundary(references,targets,sr,*clocks,bracket)
        self.assertEqual(proposal['status'],'VERIFIED_EDIT_INTERVAL',proposal.get('reason'))
        self.assertEqual(proposal['frozen_pair_band']['reference_channel'],1)
        self.assertEqual(proposal['frozen_pair_band']['target_channel'],0)
        wrong = refine_edit_boundary(references,targets,sr,*clocks,bracket,
                                     channel_selection={'reference_channel':0,'target_channel':1})
        self.assertEqual(wrong['status'],'UNVERIFIED_TRANSITION')

    def test_inconsistent_origins_and_invalid_brackets_are_rejected(self):
        ref,tgt,sr,clocks,bracket,_,_ = make_edit()
        with self.assertRaises(ValueError):
            refine_edit_boundary(ref,tgt,sr,clocks[0],{**clocks[1],'source_origin_sec':1.},bracket)
        for invalid in ([2.,1.],[-1.,1.],[1.,float('nan')],[1.,100.]):
            with self.subTest(bracket=invalid),self.assertRaises(ValueError):
                refine_edit_boundary(ref,tgt,sr,*clocks,invalid)

    def test_finished_measurement_does_not_retain_caller_memmap_handles(self):
        ref,tgt,sr,clocks,bracket,_,_ = make_edit()
        rng=np.random.default_rng(410)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            np.asarray(ref,dtype='<f4').tofile(root/'reference.f32')
            rng.normal(0,.08,len(tgt)).astype('<f4').tofile(root/'target.f32')
            reference=np.memmap(root/'reference.f32',mode='r',dtype='<f4')
            target=np.memmap(root/'target.f32',mode='r',dtype='<f4')
            refs=weakref.ref(reference),weakref.ref(target)
            result=refine_edit_boundary(reference,target,sr,*clocks,bracket,
                                        channel_selection={'reference_channel':0,'target_channel':0,'band':'low_mid'})
            self.assertEqual(result['status'],'UNVERIFIED_TRANSITION')
            del reference,target
            self.assertIsNone(refs[0]())
            self.assertIsNone(refs[1]())


if __name__=='__main__':
    unittest.main()
