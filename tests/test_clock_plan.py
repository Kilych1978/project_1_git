import copy
import unittest

import numpy as np

from clock_plan import assemble_clock_plan, clock_plan_offset_at, time_map_from_clock_plan
from musical_integrity import audit_sampling_plan


def boundary(axis, point=2., **changes):
    value = dict(axis=axis, point_sec=point, interval_sec=[point-.001,point+.001],
                 independent_sides_verified=True, decision='RAW_UNIQUE_BOUNDARY')
    return {**value, **changes}


def mixed_plan():
    return assemble_clock_plan(
        [dict(rate=1.,intercept_sec=0.),dict(rate=1.,intercept_sec=.2),dict(rate=1.,intercept_sec=-.1)],
        [boundary('source',1.),boundary('reference',3.,interval_sec=[2.99,3.01])],5.1,5.)


def external_affine_composition(plan,rate,offset):
    """An external composer changes reference coordinates, not source routing."""
    result=copy.deepcopy(plan)
    for piece in result['mapping']['pieces']:
        piece['reference']=(rate*np.asarray(piece['reference'])+offset).tolist()
    for clock in result['clocks']:
        clock.update(rate=rate*clock['rate'],intercept_sec=rate*clock['intercept_sec']+offset)
    for value in result['boundary_decisions']:
        if value['axis']=='reference':
            value['point_sec']=rate*value['point_sec']+offset
            value['interval_sec']=[rate*x+offset for x in value['interval_sec']]
    for region in result['edit_regions']:
        for key in ('reference_begin_sec','reference_end_sec'):
            region[key]=rate*region[key]+offset
        region['reference_without_source_sec']*=rate
    pieces=result['mapping']['pieces']
    result['reference_prefix_without_source_sec']=max(0.,pieces[0]['reference'][0])
    result['reference_suffix_without_source_sec']=max(0.,result['reference_duration_sec']-pieces[-1]['reference'][-1])
    # A label is intentionally insufficient; preserved source-domain decision
    # geometry must validate the complete transformation independently.
    result['composed_residual_affine']=dict(rate=rate,intercept_sec=offset)
    return result


class ClockPlanTests(unittest.TestCase):
    def test_stable_global_clocks_do_not_get_zero_offset_edges(self):
        for rate, shift in ((1.,.006),(.999,3.31),(.96,-.7),(1.04,.4)):
            plan=assemble_clock_plan([dict(rate=rate,intercept_sec=shift)],[],80.,84.)
            mapping=time_map_from_clock_plan(plan)
            np.testing.assert_allclose(mapping.forward(np.array([0.,40.,80.])),
                                       np.array([0.,40.,80.])*rate+shift,atol=1e-12)
            self.assertTrue(audit_sampling_plan(mapping)['passed'])
            self.assertFalse(plan['actual_output_verified'])

    def test_missing_source_audio_produces_reference_gap_without_tempo_ramp(self):
        plan=assemble_clock_plan([dict(rate=1.,intercept_sec=0.),dict(rate=1.,intercept_sec=.4)],
                                 [boundary('source')],4.,4.4)
        mapping=time_map_from_clock_plan(plan)
        np.testing.assert_allclose(mapping.forward(np.array([1.5,2.5])),[1.5,2.9])
        self.assertTrue(np.isnan(mapping.inverse_with_rate(np.array([2.1,2.3]))[0]).all())
        self.assertTrue(all(np.allclose(piece.rate,1.,atol=1e-12,rtol=0.) for piece in mapping.pieces))
        self.assertAlmostEqual(plan['edit_regions'][0]['reference_without_source_sec'],.4)

    def test_extra_source_audio_is_omitted_instead_of_squeezing_neighbouring_notes(self):
        plan=assemble_clock_plan([dict(rate=1.,intercept_sec=0.),dict(rate=1.,intercept_sec=-.3)],
                                 [boundary('reference')],4.3,4.)
        mapping=time_map_from_clock_plan(plan)
        np.testing.assert_allclose(mapping.inverse_with_rate(np.array([1.5,2.5]))[0],[1.5,2.8])
        self.assertIsNone(clock_plan_offset_at(plan,2.1))
        self.assertAlmostEqual(clock_plan_offset_at(plan,3.),-.3)
        self.assertTrue(audit_sampling_plan(mapping)['passed'])

    def test_unresolved_or_wide_boundary_never_uses_a_midpoint(self):
        clocks=[dict(rate=1.,intercept_sec=0.),dict(rate=1.,intercept_sec=.4)]
        for value in (boundary('source',point_sec=None),
                      boundary('source',interval_sec=[1.8,2.2]),
                      boundary('source',independent_sides_verified=False)):
            plan=assemble_clock_plan(clocks,[value],4.,4.4)
            self.assertEqual(plan['status'],'NEEDS_BOUNDARY_REVIEW')
            self.assertIsNone(plan['mapping'])
            with self.assertRaises(ValueError):time_map_from_clock_plan(plan)

    def test_reviewed_or_exact_zero_decisions_require_a_traceable_certificate(self):
        clocks=[dict(rate=1.,intercept_sec=0.),dict(rate=1.,intercept_sec=.4)]
        for decision in ('EXACT_ZERO_EQUIVALENT','USER_REVIEWED_PREVIEW'):
            value=boundary('source',decision=decision,interval_sec=[1.8,2.2])
            self.assertIsNone(assemble_clock_plan(clocks,[value],4.,4.4)['mapping'])
            value['certificate_id']='test-fixture-proof'
            plan=assemble_clock_plan(clocks,[value],4.,4.4)
            self.assertEqual(plan['status'],'CLOCK_PLAN_PROPOSAL_READY')
            self.assertFalse(plan['actual_output_verified'])

    def test_invalid_axes_order_scope_and_hidden_curves_are_rejected(self):
        clocks=[dict(rate=1.,intercept_sec=0.),dict(rate=1.,intercept_sec=-.3)]
        with self.assertRaises(ValueError):assemble_clock_plan(clocks,[boundary('source')],4.,4.)
        with self.assertRaises(ValueError):assemble_clock_plan(clocks,[boundary('reference',point_sec=8.)],4.,4.)
        plan=assemble_clock_plan([clocks[0]],[],4.,4.)
        bad=copy.deepcopy(plan);bad['mapping']['pieces'][0]['target'][0]=1.
        with self.assertRaises(ValueError):time_map_from_clock_plan(bad)
        bad=copy.deepcopy(plan)
        bad['mapping']['pieces'][0]['corrections']=[dict(target=[0.,2.,4.],delta=[0.,.002,0.])]
        with self.assertRaises(ValueError):time_map_from_clock_plan(bad)

    def test_ready_status_does_not_erase_unresolved_or_malformed_boundary_state(self):
        plan=assemble_clock_plan([dict(rate=1.,intercept_sec=0.)],[],4.,4.)
        for unresolved in ([dict(interval_sec=[1.,2.])],None,{},''):
            with self.subTest(unresolved=unresolved):
                bad=copy.deepcopy(plan);bad['unresolved_boundaries']=unresolved
                with self.assertRaises(ValueError):time_map_from_clock_plan(bad)

    def test_serialized_wrappers_and_extra_sampling_instructions_cannot_be_discarded(self):
        plan=assemble_clock_plan([dict(rate=1.,intercept_sec=0.)],[],4.,4.)
        variants=[]
        for representation in ('unknown_future_sampler','pcm_overlap_add','pcm_window_restore'):
            bad=copy.deepcopy(plan)
            bad['mapping'].update(representation=representation,base=copy.deepcopy(plan['mapping']),
                sampling_layers=[dict(reference=[.5,1.,1.5],weight=[0.,1.,0.],rate=1.,offset=.1)])
            variants.append(bad)
        for key in ('sampling_layers','base','candidate','fallback'):
            bad=copy.deepcopy(plan);bad['mapping'][key]=[dict(offset=.1)]
            variants.append(bad)
        bad=copy.deepcopy(plan);bad['mapping']['pieces'][0]['sampling_layers']=[dict(offset=.1)]
        variants.append(bad)
        for bad in variants:
            with self.subTest(mapping=bad['mapping']),self.assertRaises(ValueError):
                time_map_from_clock_plan(bad)

    def test_tiny_displacement_cannot_hide_a_large_local_nonaffine_rate(self):
        plan=assemble_clock_plan([dict(rate=1.,intercept_sec=0.)],[],2.,2.)
        plan['mapping']['pieces'][0].update(target=[0.,1.,1.000001,2.],
                                          reference=[0.,1.,1.000001001,2.])
        with self.assertRaises(ValueError):time_map_from_clock_plan(plan)

    def test_every_actual_transition_needs_its_own_geometrically_correct_decision(self):
        plan=mixed_plan()
        for changes in ('missing','duplicate','wrong_axis','wrong_point','wrong_clock','false_regions'):
            bad=copy.deepcopy(plan)
            if changes=='missing':bad['boundary_decisions'].pop()
            elif changes=='duplicate':bad['boundary_decisions'][1]['index']=0
            elif changes=='wrong_axis':bad['boundary_decisions'][1]['axis']='source'
            elif changes=='wrong_point':bad['boundary_decisions'][1]['point_sec']+=.0005
            elif changes=='wrong_clock':bad['clocks'][1]['intercept_sec']+=.01
            else:bad['edit_regions'][1]['source_omitted_sec']=0.
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                time_map_from_clock_plan(bad)

    def test_arbitrary_simultaneous_source_and_reference_gaps_are_not_one_point_decision(self):
        plan=dict(schema=1,status='CLOCK_PLAN_PROPOSAL_READY',source_duration_sec=4.,reference_duration_sec=4.1,
                  unresolved_boundaries=[],mapping=dict(pieces=[dict(target=[0.,1.],reference=[0.,1.]),
                                                               dict(target=[1.2,4.],reference=[1.3,4.1])]))
        for axis in ('source','reference'):
            bad=copy.deepcopy(plan);bad['boundary_decisions']=[boundary(axis,1.)]
            with self.subTest(axis=axis),self.assertRaises(ValueError):time_map_from_clock_plan(bad)

    def test_explicit_historical_raw_fixtures_do_not_need_new_certificate_ids(self):
        plan=mixed_plan()
        for value in plan['boundary_decisions']:
            value.pop('boundary_authorization')
            self.assertNotIn('certificate_id',value)
        plan.pop('clocks')  # Actual serialized affine pieces remain authoritative.
        mapping=time_map_from_clock_plan(plan)
        self.assertEqual(len(mapping.pieces),3)
        np.testing.assert_allclose(mapping.forward(np.array([.5,2.,4.])),[.5,2.2,3.9])

    def test_redundant_plain_subdivisions_are_not_fictional_edits(self):
        plan=assemble_clock_plan([dict(rate=1.,intercept_sec=.1)],[],4.,4.1)
        plan['mapping']['pieces']=[dict(target=[0.,2.],reference=[.1,2.1]),
                                   dict(target=[2.,4.],reference=[2.1,4.1])]
        mapping=time_map_from_clock_plan(plan)
        self.assertEqual(len(mapping.pieces),2)

    def test_external_affine_composition_preserves_all_piece_boundaries_and_authorizations(self):
        plan=mixed_plan()
        original=time_map_from_clock_plan(plan)
        composed=external_affine_composition(plan,1.0002,-.006)
        composed=external_affine_composition(composed,1.0002,-.006)
        self.assertGreater(np.ptp(composed['boundary_decisions'][1]['interval_sec']),.020)
        actual=time_map_from_clock_plan(composed)
        samples=np.array([0.,.5,1.5,2.5,3.5,5.1])
        expected=1.0002*(1.0002*original.forward(samples)-.006)-.006
        np.testing.assert_allclose(actual.forward(samples),expected,atol=1e-12,rtol=0.)
        self.assertEqual(len(actual.pieces),3)
        self.assertFalse(composed['actual_output_verified'])

    def test_authorized_reference_edit_can_move_outside_the_final_crop_after_residual_shift(self):
        plan=assemble_clock_plan([dict(rate=1.,intercept_sec=0.),dict(rate=1.,intercept_sec=-.002)],
                                 [boundary('reference',.004)],1.002,1.)
        composed=external_affine_composition(plan,1.,-.006)
        self.assertLess(composed['boundary_decisions'][0]['point_sec'],0.)
        mapping=time_map_from_clock_plan(composed)
        self.assertEqual(len(mapping.pieces),2)
        self.assertAlmostEqual(mapping.inverse(np.array([0.]))[0],.008)
        # Without the preserved original geometry, an unmeasured negative
        # reference decision cannot authorize itself using READY alone.
        composed['boundary_decisions'][0].pop('boundary_authorization')
        with self.assertRaises(ValueError):time_map_from_clock_plan(composed)

    def test_preserved_authorization_is_verified_in_source_geometry_not_by_its_label(self):
        plan=assemble_clock_plan([dict(rate=1.,intercept_sec=0.),dict(rate=1.,intercept_sec=.4)],
                                 [boundary('source')],4.,4.4)
        bad=copy.deepcopy(plan)
        bad['mapping']['pieces'][0].update(target=[0.,2.1],reference=[0.,2.1])
        bad['mapping']['pieces'][1].update(target=[2.1,4.],reference=[2.5,4.4])
        bad['boundary_decisions'][0].update(point_sec=2.1,interval_sec=[2.099,2.101])
        bad.pop('edit_regions')
        with self.assertRaisesRegex(ValueError,'authorized source-domain geometry'):
            time_map_from_clock_plan(bad)
        bad=copy.deepcopy(plan)
        bad['boundary_decisions'][0]['boundary_authorization']['max_boundary_width_sec']=999.
        with self.assertRaises(ValueError):time_map_from_clock_plan(bad)

    def test_wide_ready_raw_label_without_authorization_cannot_skip_boundary_review(self):
        plan=mixed_plan()
        value=plan['boundary_decisions'][1]
        value.pop('boundary_authorization')
        value['interval_sec']=[2.8,3.2]
        with self.assertRaises(ValueError):time_map_from_clock_plan(plan)

    def test_native_exact_plan_path_cannot_rescue_bad_plan_with_legacy_arrays(self):
        from coarse_native_render import _mapping
        from pcm_core.config import Settings
        plan=mixed_plan();plan['unresolved_boundaries']=[dict(reason='not reviewed')]
        legacy=dict(target_time=[0.,5.1],reference_time=[0.,5.1],offset=[0.,0.],native_clock_plan=plan)
        with self.assertRaises(ValueError):_mapping(legacy,Settings(max_rate_change=.25))


if __name__=='__main__':unittest.main()
