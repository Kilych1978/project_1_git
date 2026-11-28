"""Clock orchestration may propose stable timing, never invent an edit."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from stable_coarse_proposal import propose_stable_coarse, propose_stable_coarse_from_banks, _nearest_hint


SR = 4000


def pcm(duration, channels=1):
    # Virtual zeros make long-track scheduling tests cheap and ensure the
    # orchestration does not copy entire PCM banks into floating-point RAM.
    shape = (round(duration*SR),) if channels == 1 else (round(duration*SR),channels)
    return np.broadcast_to(np.zeros((),dtype='<i2'),shape)


def seeds(times=None, rate=1., intercept=.2):
    times = np.arange(15.,180.,30.) if times is None else times
    return [dict(id=f's{i}',status='CONFIRMED',target_time=float(t),
                 reference_time=rate*t+intercept,rate=rate,uncertainty_sec=.020,
                 score=.9,margin=.2,reference_view='FL',target_view='FL')
            for i,t in enumerate(times)]


class Observer:
    """Protocol fixture only; physical PCM evidence is tested separately."""
    def __init__(self, rate=1., intercept=.2, modify=None):
        self.rate,self.intercept,self.modify = rate,intercept,modify
        self.calls=[]

    def __call__(self, reference,target,sample_rate,source_time,reference_hint,**kwargs):
        from raw_clock_observer import measurement_protocol
        self.calls.append(dict(source=source_time,hint=reference_hint,**copy.deepcopy(kwargs)))
        if reference.flags.writeable or target.flags.writeable:
            raise AssertionError('The orchestration exposed writable source PCM.')
        rate = self.rate(source_time) if callable(self.rate) else self.rate
        intercept = self.intercept(source_time) if callable(self.intercept) else self.intercept
        reference_time=rate*source_time+intercept
        result=dict(status='CONFIRMED',target_time=source_time,reference_time=reference_time,
                    rate=rate,offset=reference_time-source_time,uncertainty_sec=.0002,
                    rate_uncertainty=.00001,score=.93,margin=.3,
                    frozen_pair_band=dict(reference_channel=0,target_channel=0,band='high'),
                    proof=dict(central_event=dict(target_time=source_time,reference_time=reference_time,
                                                   verified=True),
                               measurement_protocol=measurement_protocol(
                                   source_time,reference_hint,kwargs['rate_hint'],kwargs['window_sec'],
                                   kwargs['search_radius_sec'],min(.4,kwargs['window_sec']/15),sample_rate,
                                   len(target)/sample_rate,len(reference)/sample_rate)))
        return result if self.modify is None else self.modify(source_time,result,self.calls)


class StableCoarseProposalTests(unittest.TestCase):
    def run_clock(self, observer=None, observations=None, duration=180., **kwargs):
        return propose_stable_coarse(pcm(duration+30),pcm(duration),SR,
            seeds() if observations is None else observations,observer=observer or Observer(),**kwargs)

    def test_single_clock_has_raw_training_and_disjoint_verification(self):
        observed=Observer()
        result=self.run_clock(observed)
        self.assertEqual(result['status'],'SINGLE_STABLE_CLOCK_CANDIDATE',result['reason'])
        self.assertEqual(len(result['plan_candidate']['clocks']),1)
        self.assertFalse(result['render_authorized'])
        self.assertFalse(result['actual_output_verified'])
        self.assertEqual(result['plan_candidate']['boundary_decisions'],[])
        eligibility=result['eligibility']
        self.assertGreaterEqual(eligibility['independent_confirmed_verifications'],3)
        self.assertGreaterEqual(eligibility['verification_known_fraction'],.7)
        self.assertGreaterEqual(eligibility['verification_time_bin_fraction'],.8)
        train=[r['source_time'] for r in result['raw_audit'] if r.get('role')=='RAW_TRAIN']
        verify=[r for r in result['verification_audit'] if r.get('independent')]
        for i,row in enumerate(verify):
            self.assertTrue(all(abs(row['source_time']-s)>=6+2*(.25/.92+.25)-1e-9 for s in train))
            self.assertTrue(all(abs(row['reference_hint']-old['reference_hint'])>=7.-1e-9 for old in verify[:i]))
            if row['hint_basis']=='CONFIRMED_ORIGINAL_RAW_EVENT':
                self.assertEqual(row['candidate_pairs'],[dict(reference_channel=0,target_channel=0,band='high')])
            else:
                self.assertEqual(row['hint_basis'],'ORIGINAL_SPECTRAL_SOURCE_EVENT')
                self.assertIsNone(row['candidate_pairs'])
        self.assertEqual(len(observed.calls),len(train)+len(verify))
        self.assertTrue(all(r['evidence_kind']=='raw_pcm_clock' for r in result['raw_observations']))

    def test_distant_raw_match_cannot_disable_bounded_spectral_source_hint(self):
        raw=[dict(id='raw:far',status='CONFIRMED',target_time=1000.,reference_time=1000.2,
                  rate=1.,uncertainty_sec=.0002,rate_uncertainty=.00001,
                  frozen_pair_band=dict(reference_channel=0,target_channel=0,band='high'))]
        spectral=[dict(id='source:near',source_time=30.,reference_hint=30.2,rate_hint=1.,
                       uncertainty_sec=.020,rate_uncertainty=.001,candidate_pairs=[(1,0)],
                       hint_basis='ORIGINAL_SPECTRAL_SOURCE_EVENT')]
        hint,reason=_nearest_hint(35.,raw,spectral,.25,60.,6.)
        self.assertIsNone(reason)
        self.assertEqual(hint['id'],'source:near')
        self.assertAlmostEqual(hint['reference_hint'],35.2)
        self.assertEqual(hint['candidate_pairs'],[(1,0)])
        self.assertIsNone(hint['frozen_pair_band'])
        self.assertAlmostEqual(hint['hint_uncertainty_sec'],.025)

    def test_nearest_bounded_source_hint_avoids_extrapolating_raw_across_unknown_edit(self):
        raw=[dict(id='raw:left',status='CONFIRMED',target_time=10.,reference_time=10.2,
                  rate=1.,uncertainty_sec=.0002,rate_uncertainty=.00001,
                  frozen_pair_band=dict(reference_channel=0,target_channel=0,band='high'))]
        spectral=[dict(id='source:right',source_time=45.,reference_hint=50.0,rate_hint=1.,
                       uncertainty_sec=.020,rate_uncertainty=.001,candidate_pairs=[(1,0)],
                       hint_basis='ORIGINAL_SPECTRAL_SOURCE_EVENT')]
        hint,reason=_nearest_hint(40.,raw,spectral,.25,60.,6.)
        self.assertIsNone(reason)
        self.assertEqual(hint['hint_basis'],'ORIGINAL_SPECTRAL_SOURCE_EVENT')
        self.assertAlmostEqual(hint['reference_hint'],45.)
        self.assertIsNone(hint['frozen_pair_band'])

    def test_nearest_unbounded_hint_does_not_erase_other_bounded_original_evidence(self):
        raw=[dict(id='raw:uncertain',status='CONFIRMED',target_time=90.,reference_time=90.2,
                  rate=1.,uncertainty_sec=.24,rate_uncertainty=.01,frozen_pair_band={}),
             dict(id='raw:bounded',status='CONFIRMED',target_time=80.,reference_time=80.2,
                  rate=1.,uncertainty_sec=.001,rate_uncertainty=.001,
                  frozen_pair_band=dict(reference_channel=0,target_channel=0,band='high'))]
        hint,reason=_nearest_hint(100.,raw,[],.25,60.,6.)
        self.assertIsNone(reason)
        self.assertEqual(hint['id'],'raw:bounded')
        self.assertEqual(hint['frozen_pair_band']['band'],'high')
        self.assertAlmostEqual(hint['hint_uncertainty_sec'],.021)

    def test_raw_breaks_distance_tie_and_keeps_its_own_frozen_pair_only(self):
        raw=[dict(id='raw:same',status='CONFIRMED',target_time=30.,reference_time=30.2,
                  rate=1.,uncertainty_sec=.0002,rate_uncertainty=.00001,
                  frozen_pair_band=dict(reference_channel=0,target_channel=0,band='high'))]
        spectral=[dict(id='source:same',source_time=30.,reference_hint=30.22,rate_hint=1.,
                       uncertainty_sec=.020,rate_uncertainty=.001,candidate_pairs=[(1,0)],
                       hint_basis='ORIGINAL_SPECTRAL_SOURCE_EVENT')]
        hint,reason=_nearest_hint(35.,raw,spectral,.25,60.,6.)
        self.assertIsNone(reason)
        self.assertEqual(hint['id'],'raw:same')
        self.assertAlmostEqual(hint['reference_hint'],35.2)
        self.assertEqual(hint['frozen_pair_band']['reference_channel'],0)

    def test_pal_rate_hint_is_preserved_and_not_fitted_from_spectral_offsets(self):
        for rate in (.96,1.04):
            with self.subTest(rate=rate):
                observer=Observer(rate=rate)
                hints=seeds(rate=rate)
                for hint in hints:hint['reference_time']+=.03
                result=self.run_clock(observer,hints)
                self.assertEqual(result['status'],'SINGLE_STABLE_CLOCK_CANDIDATE',result['reason'])
                self.assertAlmostEqual(result['plan_candidate']['clocks'][0]['rate'],rate,places=8)
                self.assertAlmostEqual(result['plan_candidate']['clocks'][0]['intercept_sec'],.2,places=8)
                self.assertTrue(all(abs(call['rate_hint']-rate)<1e-8 for call in observer.calls))

    def test_one_confirmed_training_outlier_cannot_be_silently_discarded(self):
        def modify(source,result,calls):
            if source==75.:
                result['reference_time']+=.3
                result['proof']['central_event']['reference_time']+=.3
            return result
        result=self.run_clock(Observer(modify=modify),seeds(np.arange(15.,180.,20.)))
        self.assertIsNone(result['plan_candidate'])
        self.assertIn('CONFIRMED_RAW_TRAIN_ANCHOR_CANNOT_BE_DISCARDED',result['eligibility']['reasons'])
        bad=[r for r in result['raw_observations'] if r['target_time']==75. and r['role']=='RAW_TRAIN']
        self.assertEqual(len(bad),1)
        self.assertEqual(bad[0]['status'],'CONFIRMED')
        self.assertAlmostEqual(bad[0]['reference_time'],75.5)

    def test_confirmed_verification_disagreement_is_retained_and_blocks_auto_plan(self):
        train_times={r['target_time'] for r in seeds()}
        changed=[]
        def modify(source,result,calls):
            if source not in train_times and not changed:
                result['reference_time']+=.05
                result['proof']['central_event']['reference_time']+=.05
                changed.append(source)
            return result
        result=self.run_clock(Observer(modify=modify))
        self.assertIsNone(result['plan_candidate'])
        self.assertIn('CONFIRMED_RAW_EVENT_CONTRADICTS_PROPOSED_CLOCK',result['eligibility']['reasons'])
        rows=[r for r in result['raw_observations'] if r['role']=='RAW_VERIFY' and r['target_time'] in changed]
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['status'],'CONFIRMED')
        self.assertEqual(len(result['eligibility']['confirmed_raw_contradictions']),1)

    def test_unknown_verifications_remain_unknown_and_count_against_schedule(self):
        train_times={r['target_time'] for r in seeds()}
        def modify(source,result,calls):
            if source not in train_times:
                return dict(status='AMBIGUOUS',target_time=source,reference_time=None,
                            offset=None,rate=None,uncertainty_sec=None,reason='REPEATED_NOTES')
            return result
        result=self.run_clock(Observer(modify=modify))
        self.assertIsNone(result['plan_candidate'])
        self.assertEqual(result['eligibility']['verification_known_fraction'],0.)
        self.assertGreater(result['eligibility']['planned_verifications'],0)
        for row in result['raw_observations']:
            if row['role']=='RAW_VERIFY':
                self.assertEqual(row['status'],'AMBIGUOUS')
                self.assertIsNone(row['offset'])
                self.assertIsNone(row['reference_time'])
        self.assertFalse(result['unknown_offsets_filled_with_zero'])

    def test_training_coverage_cannot_substitute_for_verify_duration_bins(self):
        train_times={r['target_time'] for r in seeds()}
        def modify(source,result,calls):
            if source not in train_times and source>60.:
                return dict(status='UNVERIFIABLE',target_time=source,reason='NO_COMMON_EVENT')
            return result
        result=self.run_clock(Observer(modify=modify))
        self.assertEqual(result['eligibility']['time_bin_scope'],'DISJOINT_RAW_VERIFICATION_ONLY')
        self.assertLessEqual(result['eligibility']['verification_time_bin_fraction'],.5)
        self.assertIn('RAW_VERIFICATION_TIME_BINS_TOO_SPARSE',result['eligibility']['reasons'])
        self.assertIsNone(result['plan_candidate'])

    def test_small_clip_can_have_useful_clock_but_no_automatic_fulltrack_candidate(self):
        result=self.run_clock(observations=seeds([5.,10.,25.]),duration=32.)
        self.assertEqual(result['candidate_clock_proposal']['status'],'STABLE_CLOCKS_PROPOSED')
        self.assertIsNone(result['plan_candidate'])
        self.assertIn('INSUFFICIENT_DISJOINT_RAW_VERIFICATION_EVENTS',result['eligibility']['reasons'])

    def test_multiple_clocks_leave_actual_transition_undecided(self):
        times=np.arange(15.,180.,20.)
        intercept=lambda source:.2 if source<90. else 5.2
        hints=seeds(times)
        for hint in hints:hint['reference_time']=hint['target_time']+intercept(hint['target_time'])
        result=self.run_clock(Observer(intercept=intercept),hints)
        proposal=result['candidate_clock_proposal']
        self.assertEqual(proposal['status'],'STABLE_CLOCKS_PROPOSED',proposal)
        self.assertEqual(len(proposal['segments']),2)
        self.assertEqual(len(proposal['transitions']),1)
        self.assertIsNone(proposal['transitions'][0]['chosen_source_cut'])
        self.assertFalse(proposal['transitions'][0]['boundary_verified'])
        self.assertIsNone(result['plan_candidate'])

    def test_query_caps_are_uniform_across_track_not_prefix_only(self):
        duration=5400.
        observer=Observer()
        hints=seeds(np.arange(15.,duration,15.))
        result=self.run_clock(observer,hints,duration=duration,max_seed_queries=80,max_verification_queries=16)
        trained=[r['target_time'] for r in result['raw_observations'] if r['role']=='RAW_TRAIN']
        verified=[r['target_time'] for r in result['raw_observations'] if r['role']=='RAW_VERIFY']
        self.assertEqual(len(trained),80)
        self.assertLess(min(trained),duration*.05)
        self.assertGreater(max(trained),duration*.95)
        self.assertEqual(len(verified),16)
        self.assertLess(min(verified),duration*.05)
        self.assertGreater(max(verified),duration*.95)
        self.assertEqual(sum(r.get('reason')=='RAW_QUERY_BUDGET_SOURCE_STRATIFICATION' for r in result['raw_audit']),len(hints)-80)
        self.assertLessEqual(len(observer.calls),96)

    def test_source_only_schema_ignores_rendered_and_predicted_map_values(self):
        hints=seeds()
        expected=self.run_clock(observations=hints)
        altered=copy.deepcopy(hints)
        for row in altered:
            row.update(predicted_offset=600.,after_selected_offset=-42.,output_map={'bogus':True})
        altered.append(dict(status='CONFIRMED',target_time=30.,reference_time=100.,
                            feature_actual_output=True))
        actual=self.run_clock(observations=altered)
        self.assertEqual(expected['plan_candidate'],actual['plan_candidate'])
        self.assertEqual(expected['raw_observations'],actual['raw_observations'])
        self.assertFalse(actual['output_map_consulted'])

    def test_physical_pair_seed_then_frozen_band_but_composite_never_channel_index(self):
        observer=Observer()
        result=propose_stable_coarse(pcm(210.,2),pcm(180.,2),SR,seeds(),observer=observer,
                                    reference_channels=['FR','FL'],target_channels=['FL','FR'])
        self.assertEqual(result['status'],'SINGLE_STABLE_CLOCK_CANDIDATE',result['reason'])
        self.assertEqual(observer.calls[0]['candidate_pairs'],[(1,0)])
        observer=Observer()
        hints=seeds()
        for row in hints:row['reference_view']='energy_union'
        self.run_clock(observer,hints,reference_channels=['FL'],target_channels=['FL'])
        self.assertIsNone(observer.calls[0]['candidate_pairs'])

    def test_invalid_positive_raw_protocol_blocks_plan_and_observer_not_retried(self):
        def modify(source,result,calls):
            if source==75.:result['proof']['central_event']['verified']=False
            return result
        observer=Observer(modify=modify)
        result=self.run_clock(observer)
        self.assertIsNone(result['plan_candidate'])
        self.assertIn('RAW_OBSERVER_PROTOCOL_ERROR',result['eligibility']['reasons'])
        self.assertEqual(sum(call['source']==75. for call in observer.calls),1)
        self.assertEqual(len(result['eligibility']['protocol_error_ids']),1)

    def test_old_or_missing_full_footprint_proof_cannot_certify_new_raw_events(self):
        for mode in ('missing','old_six_seconds','false_flag','hidden_overlap'):
            with self.subTest(mode=mode):
                def modify(source,result,calls):
                    protocol=result['proof']['measurement_protocol']
                    if mode=='missing':result['proof'].pop('measurement_protocol')
                    elif mode=='old_six_seconds':protocol['window_sec']=6.
                    elif mode=='false_flag':protocol['event_measurements_disjoint']=False
                    else:protocol['events'][1]['source']=protocol['events'][0]['source'][:]
                    return result
                result=self.run_clock(Observer(modify=modify))
                self.assertIsNone(result['plan_candidate'])
                self.assertEqual(result['eligibility']['confirmed_raw_train'],0)
                self.assertIn('RAW_OBSERVER_PROTOCOL_ERROR',result['eligibility']['reasons'])

    def test_unknown_source_event_and_prediction_only_rows_are_never_raw_seeds(self):
        observer=Observer()
        hints=[dict(status='CONFIRMED',target_time=15.,source_event_time=None,reference_time=15.2),
               dict(status='CONFIRMED',target_time=45.,predicted_offset=.2)]
        result=self.run_clock(observer,hints)
        self.assertEqual(observer.calls,[])
        self.assertEqual(result['eligibility']['confirmed_raw_train'],0)
        self.assertTrue(all(row['reference_time'] is None for row in result['raw_observations']))

    def test_filter_and_inverse_search_contexts_are_independent_even_with_small_radius(self):
        hints=seeds()
        for row in hints:row['uncertainty_sec']=.005
        result=self.run_clock(observations=hints,search_radius_sec=.01)
        self.assertEqual(result['status'],'SINGLE_STABLE_CLOCK_CANDIDATE',result['reason'])
        contexts=[row['pcm_support_sec'] for row in result['raw_audit'] if row.get('role')=='RAW_TRAIN']
        for row in result['verification_audit']:
            if not row.get('independent'):continue
            current=row['pcm_support_sec']
            for prior in contexts:
                for axis in ('source','reference'):
                    overlap=min(current[axis][1],prior[axis][1])-max(current[axis][0],prior[axis][0])
                    self.assertLessEqual(overlap,1e-8)
            contexts.append(current)

    def test_capped_search_seed_conflict_cannot_be_hidden_by_uniform_sampling(self):
        hints=seeds(np.arange(15.,180.,15.))
        hints[1]['reference_time']+=.15
        observer=Observer()
        result=self.run_clock(observer,hints,max_seed_queries=6)
        self.assertNotIn(30.,[call['source'] for call in observer.calls[:6]])
        self.assertIsNone(result['plan_candidate'])
        self.assertEqual(result['eligibility']['unchecked_source_hint_count'],len(hints)-6)
        self.assertIn('UNCHECKED_SOURCE_HINT_CONFLICT_REQUIRES_RAW_MEASUREMENT',result['eligibility']['reasons'])
        self.assertEqual(len(result['eligibility']['unchecked_source_hint_conflicts']),1)

    def test_positive_raw_conflict_not_unknown_success_even_when_other_events_pass(self):
        def modify(source,result,calls):
            if source==75.:
                return dict(status='AMBIGUOUS',target_time=source,reason='PHYSICAL_TRAINING_PROPOSALS_DISAGREE')
            return result
        result=self.run_clock(Observer(modify=modify))
        self.assertIsNone(result['plan_candidate'])
        self.assertIn('POSITIVE_RAW_CLOCK_CONFLICT',result['eligibility']['reasons'])
        self.assertEqual(len(result['eligibility']['positive_raw_conflict_ids']),1)

    def test_actual_raw_audio_clock_uses_direct_centers_then_separate_pcm_grid(self):
        from scipy.signal import butter,sosfiltfilt
        sr,duration,rate,intercept=12000,180.,.999,.2
        rng=np.random.default_rng(1288)
        reference_time=np.arange(round((duration+30)*sr))/sr
        source_time=np.arange(round(duration*sr))/sr
        reference=(sosfiltfilt(butter(4,[160,4800],btype='bandpass',fs=sr,output='sos'),
                              rng.normal(size=len(reference_time)))*.075).astype('<f4')
        target=np.interp(rate*source_time+intercept,reference_time,reference).astype('<f4')
        hints=seeds(rate=rate,intercept=intercept+.01)
        result=propose_stable_coarse(reference,target,sr,hints,reference_channels=['FL'],target_channels=['FL'])
        self.assertEqual(result['status'],'SINGLE_STABLE_CLOCK_CANDIDATE',result['reason'])
        # Wider full PCM footprints consume the first bin's independent
        # material as TRAIN. Five VERIFY bins still exceed the unchanged 80%.
        self.assertEqual(result['eligibility']['verification_time_bins'],[1,2,3,4,5])
        self.assertGreaterEqual(result['eligibility']['verification_time_bin_fraction'],.8)
        clock=result['plan_candidate']['clocks'][0]
        self.assertAlmostEqual(clock['rate'],rate,delta=2e-6)
        self.assertAlmostEqual(clock['intercept_sec'],intercept,delta=.0002)
        for row in result['raw_observations']:
            if row['status']=='CONFIRMED':
                self.assertAlmostEqual(row['reference_time'],rate*row['target_time']+intercept,delta=.0003)

    def test_bank_wrapper_closes_owned_handles_and_preserves_caller_bank(self):
        class Bank:
            def __init__(self,path):
                self.path=path
                self.parameters={'raw_pcm':{'rate':SR},'physical_channels':['FL']}
                self.handles=[]
            def open_pcm(self):
                handle=np.memmap(self.path,mode='r',dtype='<i2')
                self.handles.append(handle)
                return handle
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'test.s16'
            np.zeros(210*SR,dtype='<i2').tofile(path)
            reference,target=Bank(path),Bank(path)
            result=propose_stable_coarse_from_banks(reference,target,seeds(),observer=Observer())
            self.assertTrue(all(h._mmap.closed for bank in (reference,target) for h in bank.handles))
            self.assertEqual(reference.parameters['physical_channels'],['FL'])
            self.assertIn('candidate_clock_proposal',result)

    def test_bank_wrapper_closes_first_mapping_if_second_open_fails(self):
        class Bank:
            parameters={'raw_pcm':{'rate':SR},'physical_channels':['FL']}
            def __init__(self,path=None):self.path,self.handle=path,None
            def open_pcm(self):
                if self.path is None:raise OSError('Missing target')
                self.handle=np.memmap(self.path,mode='r',dtype='<i2')
                return self.handle
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'test.s16'
            np.zeros(16,dtype='<i2').tofile(path)
            reference=Bank(path)
            with self.assertRaises(OSError):
                propose_stable_coarse_from_banks(reference,Bank(),seeds(),observer=Observer())
            self.assertTrue(reference.handle._mmap.closed)


if __name__=='__main__':
    unittest.main()
