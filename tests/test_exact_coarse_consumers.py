"""Exact edit geometry must reach both spectral and protected PCM consumers."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np

from clock_plan import assemble_clock_plan
from coarse_evidence import CoarseEvidence, mapped_source_offset
from coarse_pcm_guard import PCMProtectedEvidence
from render_guard import compare_rendered_against_original
from safety import assess_safe_validation
from tests.helpers import SR,soundtrack
from tests.test_coarse_matcher import bank,latent


def decision(axis,point):
    return dict(axis=axis,point_sec=point,interval_sec=[point-.001,point+.001],
                independent_sides_verified=True,decision='RAW_UNIQUE_BOUNDARY')


def exact(axis='source',jump=2.,duration=10.,reference_duration=None,point=5.):
    plan=assemble_clock_plan([dict(rate=1.,intercept_sec=0.),
                              dict(rate=1.,intercept_sec=jump)],
                             [decision(axis,point)],duration,
                             reference_duration if reference_duration is not None else duration+max(jump,0.))
    # These legacy arrays deliberately describe a ramp and must be ignored.
    return dict(native_clock_plan=plan,target_time=np.array([0.,duration]),
                offset=np.array([0.,jump]))


def observed(source,reference,status='CONFIRMED'):
    known=status=='CONFIRMED'
    return dict(status=status,target_time=source if known else None,
                reference_time=reference,offset=reference-source if known else None,
                score=.95 if known else 0.,uncertainty_sec=.020,rate=1.,
                holdouts=[],probes=[],reference_view='REF',target_view='TGT',band='all',
                reverse_selection=dict(reference_view='TGT',target_view='REF',band='all'),
                normalization={'fixture':'frozen-before'},hit_boundary=False,
                comparison_key=f'reference:{reference:.9f}',reason='fixture source event')


class ExactSpectralConsumerTests(unittest.TestCase):
    def evidence(self,source_duration=10.,reference_duration=12.,source=None):
        return CoarseEvidence(SimpleNamespace(duration=reference_duration),
                              SimpleNamespace(duration=source_duration),_source=source)

    def test_exact_offsets_do_not_interpolate_a_reference_gap(self):
        mapping=exact()
        for time,offset in ((1.,0.),(4.999,0.),(5.,2.),(5.001,2.),(8.,2.)):
            with self.subTest(time=time):
                self.assertAlmostEqual(CoarseEvidence._mapped_offset(mapping,time),offset)
        self.assertNotEqual(mapped_source_offset(mapping,4.),np.interp(4.,[0.,10.],[0.,2.]))

    def test_source_omission_edges_and_output_crop_remain_unmapped(self):
        mapping=exact('reference',-2.,reference_duration=10.)
        for time in (5.,6.,np.nextafter(7.,0.)):
            with self.subTest(time=time):self.assertIsNone(mapped_source_offset(mapping,time))
        self.assertEqual(mapped_source_offset(mapping,7.),-2.)
        cropped=exact(reference_duration=10.)
        self.assertIsNone(mapped_source_offset(cropped,8.))  # R10 is outside the written [0,10).
        self.assertIsNone(mapped_source_offset(cropped,9.))

    def test_known_omitted_spectral_event_is_a_veto_even_if_actual_pattern_matches(self):
        mapping=exact('reference',-2.,reference_duration=10.)
        source=self.evidence(reference_duration=10.)
        baseline=observed(6.,6.)
        baseline['validation_scope']=dict(physical_train_holdout_independent=False,
                                          shared_preprocessing_support=True,render_authorized=False)
        actual=self.evidence(reference_duration=10.,source=source)
        with patch.object(source,'_observe',return_value=baseline), \
             patch.object(actual,'_observe',return_value=observed(6.,6.)):
            original=source._row(6.,dict(target_time=[0.,10.],offset=[0.,0.]))
            row=actual._row(6.,mapping)
        self.assertTrue(row['source_event_known'])
        self.assertEqual(row['source_event_time'],6.)
        self.assertEqual(row['comparison_key'],original['comparison_key'])
        self.assertEqual(row['before_error'],0.)
        for key in ('predicted_offset','after_offset','after_error','after_correlation'):
            self.assertIsNone(row[key],key)
        self.assertTrue(row['feature_map_event_omitted'])
        self.assertTrue(row['feature_verification_lost'])
        self.assertEqual(row['feature_observed_status'],'CONFIRMED')
        self.assertEqual(row['feature_validation_scope'],baseline['validation_scope'])
        row['feature_validation_scope']['physical_train_holdout_independent']=True
        self.assertFalse(baseline['validation_scope']['physical_train_holdout_independent'])
        self.assertFalse(compare_rendered_against_original([original],[row])['passed'])
        self.assertFalse(assess_safe_validation([row],excluded_times=[6.])['passed'])

    def test_unknown_source_has_no_zero_prediction_or_invented_omission_veto(self):
        source=self.evidence()
        with patch.object(source,'_observe',return_value=observed(0.,6.,'UNVERIFIABLE')):
            row=source._row(6.,exact())
        self.assertFalse(row['source_event_known'])
        self.assertIsNone(row['predicted_offset'])
        self.assertIsNone(row['after_error'])
        self.assertFalse(row['feature_map_event_omitted'])
        self.assertFalse(row['feature_verification_lost'])

    def test_invalid_native_plan_is_rejected_before_observation_without_array_fallback(self):
        source=self.evidence()
        mapping=exact()
        cases=[]
        unresolved=copy.deepcopy(mapping);unresolved['native_clock_plan']['unresolved_boundaries']=[{}];cases.append(unresolved)
        hidden=copy.deepcopy(mapping);hidden['native_clock_plan']['mapping']['representation']='unknown_wrapper';cases.append(hidden)
        wrong=copy.deepcopy(mapping);wrong['native_clock_plan']['source_duration_sec']=11.;cases.append(wrong)
        for bad in cases:
            with self.subTest(bad=bad),patch.object(source,'_observe',side_effect=AssertionError('No observations before plan validation.')):
                with self.assertRaises(ValueError):source.validate(bad,10.)

    def test_real_independent_feature_matches_use_piece_clock_on_both_sides(self):
        x=latent(seconds=48.,seed=1164)
        reference=np.concatenate([x[:2400],np.zeros((200,x.shape[1])),x[2400:]])
        source=CoarseEvidence(bank(reference),bank(x),search_radius=5.)
        mapping=exact(duration=48.,reference_duration=50.,point=24.)
        left=source._row(12.,mapping);right=source._row(38.,mapping)
        self.assertEqual(left['feature_status'],'CONFIRMED',left)
        self.assertEqual(right['feature_status'],'CONFIRMED',right)
        self.assertAlmostEqual(left['predicted_offset'],0.,places=10)
        self.assertAlmostEqual(right['predicted_offset'],2.,places=10)
        self.assertLess(left['after_error'],.035)
        self.assertLess(right['after_error'],.035)


class _NoSpectral:
    def __init__(self):self.validate=Mock(side_effect=lambda *args,**kwargs:[])
    def for_output(self,*args,**kwargs):return _NoSpectral()
    def close(self):pass


class ExactPCMConsumerTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
        self.root=Path(self.folder.name)
        self.samples=np.rint(soundtrack(10.,seed=1204)*12000).astype('<i2')
        self.samples.tofile(self.root/'source.pcm')
        self.samples.tofile(self.root/'reference.pcm')
        self.backend=_NoSpectral()
        self.guard=PCMProtectedEvidence(self.backend,self.root/'reference.pcm',self.root/'source.pcm')
        self.addCleanup(self.close_original)

    def close_original(self):
        for name in ('_reference','_target'):
            value=getattr(self.guard,name)
            if value is not None:value._mmap.close();setattr(self.guard,name,None)

    def test_six_ms_reference_gap_uses_exact_source_clock_not_legacy_ramp(self):
        reference=np.r_[self.samples[:5*SR],np.zeros(round(.006*SR),dtype='<i2'),self.samples[5*SR:]]
        reference.tofile(self.root/'reference.pcm')
        mapping=exact(jump=.006,reference_duration=10.006)
        rows=self.guard.validate(mapping,10.,interval_sec=2.)
        left=[r for r in rows if r['target_time']<5.]
        right=[r for r in rows if r['target_time']>5.]
        self.assertTrue(left);self.assertTrue(right)
        self.assertTrue(all(r['predicted_offset']==0. for r in left))
        self.assertTrue(all(abs(r['predicted_offset']-.006)<1e-10 for r in right))
        self.assertLess(max(r['after_error'] for r in rows),1/SR)

    def test_known_omitted_pcm_event_loses_verification_without_numeric_zero(self):
        identity=dict(target_time=[0.,10.],offset=[0.,0.])
        baseline=self.guard.validate(identity,10.,interval_sec=4.)
        mapping=exact('reference',-2.,reference_duration=10.)
        rows=self.guard.validate(mapping,10.,interval_sec=4.)
        row=next(r for r in rows if r['target_time']==6.)
        self.assertTrue(row['source_event_known'])
        self.assertLess(row['before_error'],1/SR)
        self.assertIsNone(row['predicted_offset'])
        self.assertIsNone(row['after_error'])
        self.assertTrue(row['feature_map_event_omitted'])
        self.assertTrue(row['feature_verification_lost'])
        self.assertFalse(compare_rendered_against_original(baseline,rows)['passed'])
        self.assertFalse(assess_safe_validation(rows)['passed'])

    def test_actual_matching_pcm_cannot_rescue_event_omitted_by_its_plan(self):
        identity=dict(target_time=[0.,10.],offset=[0.,0.])
        baseline=self.guard.validate(identity,10.,interval_sec=4.)
        actual=self.guard.for_output(None,self.root)
        actual.set_rendered_pcm(self.root/'reference.pcm')
        try:
            rows=actual.validate(exact('reference',-2.,reference_duration=10.),10.,interval_sec=4.)
        finally:actual.close()
        row=next(r for r in rows if r['target_time']==6.)
        self.assertTrue(row['feature_verification_lost'])
        self.assertIsNone(row['after_offset'])
        self.assertFalse(compare_rendered_against_original(baseline,rows)['passed'])

    def test_invalid_plan_is_refused_before_underlying_validation(self):
        mapping=exact(reference_duration=12.)  # Actual reference PCM is ten seconds.
        with self.assertRaises(ValueError):self.guard.validate(mapping,10.,interval_sec=4.)
        self.backend.validate.assert_not_called()
        original=(self.root/'source.pcm').read_bytes()
        self.assertEqual(original,self.samples.tobytes())


if __name__=='__main__':unittest.main()
