"""Raw clocks need direct central evidence, not neighboring musical notes."""
from pathlib import Path
import tempfile
import unittest
import weakref

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from raw_clock_observer import measure_raw_clock, _peak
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
        self.assertLessEqual(result['proof']['training_model']['training_points'],6)
        self.assertEqual(len(result['proof']['holdouts']),5)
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
