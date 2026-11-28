"""Raw clocks need direct central evidence, not neighboring musical notes."""
from pathlib import Path
import itertools
import tempfile
import unittest
import weakref
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from raw_clock_observer import (measure_raw_clock, _peak, _training_model,
                                _training_support, _training_failure, measurement_protocol)
from clock_edit_refinement import _Audio


def audio(seed=188, rate=.999, overlay=False, channels=False, integer=False):
    rng=np.random.default_rng(seed)
    sr,duration=12000,16.
    times=np.arange(round(duration*sr))/sr
    common=sosfiltfilt(butter(4,[160,4800],btype='bandpass',fs=sr,output='sos'),rng.normal(size=len(times)))*.075
    envelope=np.interp(times,np.arange(1600)/100,np.exp(.3*gaussian_filter1d(rng.normal(size=1600),3)))
    common*=envelope
    target=np.interp(rate*times+.6,times,common,left=0,right=0)
    if overlay:
        voice=sosfiltfilt(butter(5,650,fs=sr,output='sos'),rng.normal(size=len(times)))
        target+=voice/voice.std()*.12
    reference=common
    if channels:
        reference=rng.normal(0,.08,(len(times),6))
        reference[:,2]=common
        target=np.stack([target,target],axis=1)
    if integer:
        reference=np.rint(np.clip(reference,-.99,.99)*32768).astype('<i2')
        target=np.rint(np.clip(target,-.99,.99)*32768).astype('<i2')
    return reference,target,sr,times,rate


class RawClockObserverTests(unittest.TestCase):
    def test_training_and_holdout_native_reads_are_disjoint_in_both_axes(self):
        reference,target,sr,_,rate=audio()
        protocol=measurement_protocol(8.,rate*8.+.6,rate,12.,.25,.4,sr,len(target)/sr,len(reference)/sr)
        events={(event['role'],event['index']):event for event in protocol['events']}
        active=[None]
        reads=[]
        post=[]
        original_window=_Audio.window
        def window(audio,begin,end,channel,band):
            axis='reference' if np.shares_memory(audio.data,reference) else 'source'
            first=max(0,int(np.floor((begin-.25)*sr)))
            last=min(len(audio.data),int(np.ceil((end+.25)*sr)))
            record=dict(role=active[0],axis=axis,interval=[first/sr,last/sr])
            (reads if active[0] is not None else post).append(record)
            return original_window(audio,begin,end,channel,band)
        def peak(source,search,query,hint,*args):
            # A reverse HOLD reads REF as its template; its source query is
            # the unchanged inverse-search hint, not the measured REF time.
            source_query=hint if np.shares_memory(source.data,reference) else query
            key=next(key for key,event in events.items() if abs(event['source_time']-source_query)<1e-8)
            active[0]=key
            try:return _peak(source,search,query,hint,*args)
            finally:active[0]=None
        with patch.object(_Audio,'window',window),patch('raw_clock_observer._peak',side_effect=peak):
            result=measure_raw_clock(reference,target,sr,8.,rate*8.+.6,rate_hint=rate,
                                      candidate_pairs=[(0,0,'low_mid')])
        self.assertEqual(result['status'],'CONFIRMED',result['reason'])
        declared=result['proof']['measurement_protocol']
        self.assertTrue(declared['event_measurements_disjoint'])
        self.assertEqual(declared['overlaps'],[])
        self.assertEqual(len({row['role'] for row in reads}),7)
        for row in reads:
            bounds=events[row['role']][row['axis']]
            self.assertGreaterEqual(row['interval'][0],bounds[0]-1e-10)
            self.assertLessEqual(row['interval'][1],bounds[1]+1e-10)
        for left,right in itertools.combinations(reads,2):
            if left['axis']!=right['axis'] or left['role']==right['role']:continue
            overlap=min(left['interval'][1],right['interval'][1])-max(left['interval'][0],right['interval'][0])
            self.assertLessEqual(overlap,1e-10)
        self.assertTrue(post,'The separate repeat veto is recorded outside event measurements.')
        veto=result['proof']['post_validation_uniqueness_veto']
        self.assertFalse(veto['adds_independent_evidence'])
        self.assertFalse(veto['retunes_model'])

    def test_short_context_and_large_radius_fail_closed_before_measurement(self):
        reference,target,sr,_,rate=audio()
        for support,radius in ((6.,.25),(12.,1.)):
            with self.subTest(support=support,radius=radius):
                with patch('raw_clock_observer._peak',side_effect=AssertionError('Unsafe measurements must not start.')):
                    result=measure_raw_clock(reference,target,sr,8.,8.6,rate_hint=rate,
                                              window_sec=support,search_radius_sec=radius,candidate_pairs=[(0,0)])
                self.assertEqual(result['status'],'UNVERIFIABLE')
                self.assertEqual(result['reason'],'RAW_EVENT_MEASUREMENT_FOOTPRINTS_OVERLAP')
                self.assertIsNone(result['reference_time'])
                proof=result['proof']['measurement_protocol']
                self.assertFalse(proof['event_measurements_disjoint'])
                self.assertTrue(proof['overlaps'])

    def test_nonoverlapping_forward_templates_do_not_hide_inverse_source_reads(self):
        support=6.4
        protocol=measurement_protocol(8.,8.6,1.,support,.25,.4,12000,16.,16.)
        train=next(x for x in protocol['events'] if x['role']=='TRAIN' and x['index']==1)
        center=next(x for x in protocol['events'] if x['role']=='HOLD' and x['index']==1)
        # Even filter-padded forward SOURCE templates are disjoint here.
        self.assertGreater(center['source_time']-.45,train['source_time']+.45)
        overlap=min(train['source'][1],center['source'][1])-max(train['source'][0],center['source'][0])
        self.assertGreater(overlap,.1)
        self.assertFalse(protocol['event_measurements_disjoint'])
        self.assertTrue(any(x['axis']=='source' for x in protocol['overlaps']))

    def test_reported_three_peaks_over_two_seconds_are_missing_support_not_conflict(self):
        # Numerical peak evidence from the failed full run. Every triplet
        # spans 2 s; the unchanged six-second protocol needs at least 2.7 s.
        cases=[
            (195.0307230209972,[(195.5307230209972,195.49985631213974),
                               (196.5307230209972,196.49821261946477),
                               (197.5307230209972,197.49797431732839)]),
            (1330.9233333333332,[(1331.4233333333332,1335.5018192783803),
                                (1332.4233333333332,1336.500778585959),
                                (1333.4233333333332,1337.4998453654782)]),
            (1390.9833333333331,[(1390.4833333333331,1394.4979920195801),
                                (1391.4833333333331,1395.4966597838743),
                                (1392.4833333333331,1396.4965814338557)]),
            (4423.3583998374515,[(4420.8583998374515,4422.510127783704),
                                (4421.8583998374515,4423.510367596331),
                                (4422.8583998374515,4424.493088698988)]),
            (3420.,[(3417.5,3421.2989154551865),(3418.5,3422.2979127909257),
                    (3419.5,3423.296917035099)])]
        for source_time,coordinates in cases:
            with self.subTest(source_time=source_time):
                records=[dict(target_time=s,reference_time=r,verified_peak=True,
                              score=.9,margin=.2,peak_uncertainty_sec=.0002) for s,r in coordinates]
                model=_training_model(records,source_time,6.)
                self.assertIsNone(model)
                result=_training_failure({'training':records,
                                          'training_support':_training_support(records,model,6.)},[])
                self.assertEqual(result['status'],'UNVERIFIABLE')
                self.assertEqual(result['reason'],'INSUFFICIENT_RAW_TRAINING_SPAN')
                self.assertIsNone(result.get('reference_time'))
                self.assertIsNone(result.get('rate'))
                support=result['proof']['training_support']
                self.assertEqual(support['unique_training_points'],3)
                self.assertEqual(support['unique_training_span_sec'],2.)
                self.assertEqual(support['required_training_span_sec'],2.7)
                self.assertFalse(support['model_established'])
                self.assertNotIn('contradictory_training_models',result['proof'])

    def test_supported_clock_with_a_strong_contrary_peak_remains_positive_conflict(self):
        pcm=np.broadcast_to(np.zeros((),dtype='<f4'),(16*4000,))
        def peak(_source,_reference,query,*args):
            return dict(target_time=query,reference_time=query+(.7 if query>12. else .2),
                        verified_peak=True,score=.9,margin=.2,peak_uncertainty_sec=.0002)
        with patch('raw_clock_observer._peak',side_effect=peak):
            result=measure_raw_clock(pcm,pcm,4000,8.,8.2,candidate_pairs=[(0,0,'low_mid')])
        self.assertEqual(result['status'],'AMBIGUOUS')
        self.assertEqual(result['reason'],'INCONSISTENT_RAW_TRAINING_CLOCKS')
        self.assertIsNone(result['reference_time'])
        models=result['proof']['contradictory_training_models']
        self.assertEqual(len(models),1)
        self.assertGreaterEqual(models[0]['training_model']['training_span_sec'],2.7)
        self.assertGreaterEqual(models[0]['training_model']['training_points'],3)
        self.assertEqual(models[0]['training_model']['contradictory_training_points'],1)

    def test_unfitted_widely_spaced_peaks_do_not_invent_an_opposing_clock(self):
        records=[dict(target_time=s,reference_time=s+offset,verified_peak=True,
                      score=.9,margin=.2,peak_uncertainty_sec=.0002)
                 for s,offset in ((5.5,.2),(7.5,.6),(10.5,-.2))]
        model=_training_model(records,8.,6.)
        self.assertIsNone(model)
        result=_training_failure({'training':records,
                                  'training_support':_training_support(records,model,6.)},[])
        self.assertEqual(result['status'],'UNVERIFIABLE')
        self.assertEqual(result['reason'],'NO_SUPPORTED_RAW_TRAINING_CLOCK')
        self.assertIsNone(result.get('reference_time'))
        self.assertNotIn('contradictory_training_models',result['proof'])

    def test_600ms_common_audio_with_translation_overlay_and_physical_channels(self):
        reference,target,sr,_,rate=audio(overlay=True,channels=True,integer=True)
        source_time=8.
        expected=rate*source_time+.6
        result=measure_raw_clock(reference,target,sr,source_time,expected+.01,rate_hint=rate)
        self.assertEqual(result['status'],'CONFIRMED',result['reason'])
        self.assertEqual(result['target_time'],source_time)
        self.assertAlmostEqual(result['reference_time'],expected,delta=.001)
        self.assertAlmostEqual(result['rate'],rate,delta=.0005)
        self.assertEqual(result['frozen_pair_band']['reference_channel'],2)
        self.assertIn(result['frozen_pair_band']['target_channel'],(0,1))
        self.assertLessEqual(result['proof']['training_model']['training_points'],4)
        self.assertEqual(len(result['proof']['holdouts']),3)
        central=result['proof']['central_event']
        self.assertTrue(central['verified'])
        self.assertEqual(result['reference_time'],central['reference_time'])
        self.assertLessEqual(abs(central['inverse_error_sec']),central['inverse_tolerance_sec'])
        self.assertGreaterEqual(result['uncertainty_sec'],1/min(sr,12000))
        self.assertGreaterEqual(result['score'],.55)
        self.assertGreaterEqual(result['margin'],.08)

    def test_consistent_neighbors_cannot_fill_an_unmeasurable_central_event(self):
        reference,target,sr,times,rate=audio()
        rng=np.random.default_rng(933)
        center=8.
        target[(times>center-.25)&(times<center+.25)]=rng.normal(0,.08,np.count_nonzero((times>center-.25)&(times<center+.25)))
        result=measure_raw_clock(reference,target,sr,center,rate*center+.6,rate_hint=rate,candidate_pairs=[(0,0)])
        self.assertNotEqual(result['status'],'CONFIRMED')
        self.assertIsNone(result['reference_time'])
        self.assertIn('CENTRAL_EVENT',result['reason'])
        self.assertGreaterEqual(result['proof']['training_model']['training_points'],3)

    def test_cut_or_nonconstant_local_clock_is_not_interpolated_across_the_center(self):
        reference,target,sr,times,rate=audio()
        changed=target.copy()
        changed[times>=8.]=np.interp(rate*times[times>=8.]+.9,times,reference,left=0,right=0)
        result=measure_raw_clock(reference,changed,sr,8.,rate*8.+.75,rate_hint=rate,
                                  search_radius_sec=.3,candidate_pairs=[(0,0)])
        self.assertNotEqual(result['status'],'CONFIRMED',result)
        self.assertIsNone(result['reference_time'])

    def test_unrelated_quiet_and_repeated_motifs_are_not_unique_clocks(self):
        reference,target,sr,times,rate=audio()
        rng=np.random.default_rng(611)
        cases=[(reference,rng.normal(0,.08,len(target))),
               (reference*1e-8,target*1e-8)]
        motif=reference[:sr//2]
        periodic=np.tile(motif,32)
        cases.append((periodic,np.interp(rate*times+.6,times,periodic,left=0,right=0)))
        for ref,source in cases:
            with self.subTest(quiet=np.max(abs(source))<1e-5):
                result=measure_raw_clock(ref,source,sr,8.,rate*8.+.6,rate_hint=rate,candidate_pairs=[(0,0)])
                self.assertNotEqual(result['status'],'CONFIRMED',result)
                self.assertIsNone(result['reference_time'])

    def test_one_known_rate_seed_supports_both_regular_and_pal_scale(self):
        for rate in (.999,.96):
            with self.subTest(rate=rate):
                reference,target,sr,_,_=audio(rate=rate)
                result=measure_raw_clock(reference,target,sr,8.,rate*8.+.6,rate_hint=rate,candidate_pairs=[(0,0)])
                self.assertEqual(result['status'],'CONFIRMED',result['reason'])
                self.assertAlmostEqual(result['rate'],rate,delta=.0005)

    def test_piano_harmonic_aliases_inside_eighty_ms_are_not_unique_events(self):
        sr=12000
        time=np.arange(16*sr)/sr
        for frequency in (247.,440.):
            with self.subTest(frequency=frequency):
                # Slowly changing amplitude does not make the carrier's many
                # 2--4 ms clock alternatives into a unique central raw event.
                envelope=.08*(1+.15*np.sin(2*np.pi*.37*time))
                reference=envelope*np.sin(2*np.pi*frequency*time)
                target=np.interp(time+.6,time,reference,left=0,right=0)
                result=measure_raw_clock(reference,target,sr,8.,8.6,
                                           candidate_pairs=[(0,0,'low_mid')])
                self.assertNotEqual(result['status'],'CONFIRMED',result)
                self.assertIsNone(result['reference_time'])

    def test_unique_note_envelope_does_not_hide_nearby_carrier_aliases(self):
        sr=12000
        time=np.arange(6*sr)/sr
        for frequency in (247.,440.):
            with self.subTest(frequency=frequency):
                reference=.1*np.exp(-.5*((time-3.)/.06)**2)*np.sin(2*np.pi*frequency*time)
                target=np.interp(time+.6,time,reference,left=0,right=0)
                peak=_peak(_Audio(target,sr),_Audio(reference,sr),2.4,3.,1.,.25,.4,0,0,(150.,1500.))
                self.assertIsNotNone(peak)
                self.assertGreater(peak['score'],.9)
                self.assertGreater(peak['far_margin'],.08)
                self.assertLess(peak['margin'],.08)
                self.assertLess(abs(peak['second_lobe_separation_sec']),.01)
                self.assertLess(peak['peak_uncertainty_sec'],.001)
                self.assertFalse(peak['verified_peak'])

    def test_translating_array_origins_preserves_the_measured_clock(self):
        reference,target,sr,_,rate=audio()
        original=measure_raw_clock(reference,target,sr,8.,rate*8.+.6,rate_hint=rate,candidate_pairs=[(0,0)])
        prefix=np.zeros(3*sr)
        shifted=measure_raw_clock(np.r_[prefix,reference],np.r_[prefix,target],sr,11.,rate*8.+.6+3.,
                                   rate_hint=rate,candidate_pairs=[(0,0)])
        self.assertEqual(original['status'],'CONFIRMED',original['reason'])
        self.assertEqual(shifted['status'],'CONFIRMED',shifted['reason'])
        self.assertAlmostEqual(shifted['reference_time']-3.,original['reference_time'],delta=.0002)
        self.assertAlmostEqual(shifted['rate'],original['rate'],delta=.0001)
        self.assertAlmostEqual(shifted['offset'],original['offset'],delta=.0002)

    def test_incorrect_or_empty_candidates_do_not_trigger_an_unrequested_search(self):
        reference,target,sr,_,rate=audio()
        result=measure_raw_clock(reference,target,sr,8.,rate*8.+.6,rate_hint=rate,candidate_pairs=[])
        self.assertNotEqual(result['status'],'CONFIRMED')
        with self.assertRaises(ValueError):
            measure_raw_clock(reference,target,sr,8.,8.6,candidate_pairs=[(7,0)])
        bad=measure_raw_clock(reference,target,sr,8.,8.6,rate_hint=.8,candidate_pairs=[(0,0)])
        self.assertNotEqual(bad['status'],'CONFIRMED')

    def test_bounded_observation_does_not_retain_caller_memmap_handles(self):
        reference,target,sr,_,rate=audio()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            reference.astype('<f4').tofile(root/'reference.f32')
            target.astype('<f4').tofile(root/'target.f32')
            ref=np.memmap(root/'reference.f32',mode='r',dtype='<f4')
            src=np.memmap(root/'target.f32',mode='r',dtype='<f4')
            refs=weakref.ref(ref),weakref.ref(src)
            result=measure_raw_clock(ref,src,sr,8.,rate*8.+.6,rate_hint=rate,candidate_pairs=[(0,0)])
            self.assertEqual(result['status'],'CONFIRMED',result['reason'])
            del ref,src
            self.assertIsNone(refs[0]())
            self.assertIsNone(refs[1]())


if __name__=='__main__':
    unittest.main()
