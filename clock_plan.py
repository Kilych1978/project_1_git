"""Assemble stable clocks without turning an edit into a tempo ramp.

Clocks are proposals. An unresolved boundary is returned for review, never
replaced with its midpoint. The resulting exact plan must still pass source
event protection, musical integrity and actual-output verification.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from pcm_core.model import Piece, TimeMap


_DECISIONS = {'RAW_UNIQUE_BOUNDARY', 'EXACT_ZERO_EQUIVALENT', 'USER_REVIEWED_PREVIEW'}


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'Invalid {name}.') from error
    if not math.isfinite(result):
        raise ValueError(f'Invalid {name}.')
    return result


def _clock(value):
    if not isinstance(value, dict) or 'rate' not in value or 'intercept_sec' not in value:
        raise ValueError('A clock requires a rate and intercept.')
    rate = _finite(value['rate'], 'clock rate')
    intercept = _finite(value['intercept_sec'], 'clock intercept')
    if not .92 <= rate <= 1.08:
        raise ValueError('A stable clock must have a supported, constant rate.')
    return rate, intercept


def assemble_clock_plan(clocks, boundaries, source_duration, reference_duration,
                        *, max_boundary_width_sec=.020):
    """Return a ready proposal or a list of unresolved edit decisions.

    Each clock uses ``R = rate*S + intercept_sec``. A reference gap requires
    one source-axis boundary; omitted source material requires one
    reference-axis boundary. The boundary must carry an independently
    established point decision and its full uncertainty interval. A wide
    interval needs an explicit reviewed preview or exact-zero equivalence.
    This function does not infer or grant such certificates.
    """
    source_duration = _finite(source_duration, 'source duration')
    reference_duration = _finite(reference_duration, 'reference duration')
    max_width = _finite(max_boundary_width_sec, 'boundary width limit')
    if source_duration <= 0 or reference_duration <= 0 or max_width < 0:
        raise ValueError('Positive durations and a nonnegative width limit are required.')
    if max_width>.020+1e-12:
        raise ValueError('The automatic raw-boundary width limit may only be tightened; wider intervals need review.')
    if not isinstance(clocks, (list, tuple)) or not clocks:
        raise ValueError('At least one proposed clock is required.')
    if not isinstance(boundaries, (list, tuple)) or len(boundaries) != len(clocks) - 1:
        raise ValueError('Every clock transition needs its own explicit boundary.')
    models = [_clock(value) for value in clocks]
    unresolved, decisions = [], []
    for index, value in enumerate(boundaries):
        if not isinstance(value, dict):
            raise ValueError('An edit decision must be a mapping.')
        axis = value.get('axis')
        if axis not in {'source', 'reference'}:
            raise ValueError('An edit boundary needs an explicit source/reference axis.')
        interval = value.get('interval_sec')
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise ValueError('The complete boundary interval is required.')
        low, high = [_finite(x, 'boundary interval') for x in interval]
        if low < 0 or high < low or high > (source_duration if axis == 'source' else reference_duration):
            raise ValueError('The boundary interval is invalid.')
        point = value.get('point_sec')
        decision = value.get('decision')
        if (point is None or decision not in _DECISIONS
                or value.get('independent_sides_verified') is not True):
            unresolved.append(dict(index=index, axis=axis, interval_sec=[low, high],
                                   reason='A point and independent side evidence are not established.'))
            continue
        point = _finite(point, 'boundary point')
        if not low <= point <= high:
            raise ValueError('The selected boundary lies outside its measured interval.')
        if high - low > max_width + 1e-12 and decision == 'RAW_UNIQUE_BOUNDARY':
            unresolved.append(dict(index=index, axis=axis, interval_sec=[low, high],
                                   reason='Boundary uncertainty exceeds the automatic decision limit.'))
            continue
        if decision in {'EXACT_ZERO_EQUIVALENT', 'USER_REVIEWED_PREVIEW'} and not value.get('certificate_id'):
            unresolved.append(dict(index=index, axis=axis, interval_sec=[low, high],
                                   reason='A reviewed-preview or output-equivalence certificate is missing.'))
            continue
        decisions.append({**value, 'index': index, 'point_sec': point,
                          'interval_sec': [low, high]})
    result = dict(schema=1, status='NEEDS_BOUNDARY_REVIEW' if unresolved else 'CLOCK_PLAN_PROPOSAL_READY',
                  source_duration_sec=source_duration, reference_duration_sec=reference_duration,
                  clocks=[dict(rate=a, intercept_sec=b) for a, b in models],
                  unresolved_boundaries=unresolved, boundary_decisions=decisions,
                  actual_output_verified=False, mapping=None,
                  certificate_scope='Proposed constant clocks and explicit edit decisions only.')
    if unresolved:
        return result

    starts = [0.]
    ends, gaps = [], []
    for index, decision in enumerate(decisions):
        a_left, b_left = models[index]
        a_right, b_right = models[index + 1]
        point = decision['point_sec']
        if decision['axis'] == 'source':
            left_end = right_start = point
            reference_left = a_left * point + b_left
            reference_right = a_right * point + b_right
            if reference_right < reference_left - 1e-9:
                raise ValueError('This source-axis decision reverses reference time; use a reference-axis cut.')
        else:
            reference_left = reference_right = point
            left_end = (point - b_left) / a_left
            right_start = (point - b_right) / a_right
            if right_start < left_end - 1e-9:
                raise ValueError('This reference-axis decision overlaps source material; use a source-axis gap.')
        if not 0 < left_end <= right_start < source_duration:
            raise ValueError('An edit omits a boundary piece or lies outside source audio.')
        ends.append(left_end)
        starts.append(right_start)
        gaps.append(dict(source_begin_sec=left_end, source_end_sec=right_start,
                         reference_begin_sec=reference_left, reference_end_sec=reference_right,
                         source_omitted_sec=max(0., right_start-left_end),
                         reference_without_source_sec=max(0., reference_right-reference_left)))
        # Keep the original decision geometry when a legitimate residual
        # affine clock later changes reference coordinates. Source-domain
        # pullbacks remain invariant; a label saying "composed" is not proof.
        decision['boundary_authorization'] = dict(
            schema=1, axis=decision['axis'], point_sec=decision['point_sec'],
            interval_sec=list(decision['interval_sec']), decision=decision['decision'],
            independent_sides_verified=True, certificate_id=decision.get('certificate_id'),
            source_duration_sec=source_duration, reference_duration_sec=reference_duration,
            max_boundary_width_sec=max_width,
            clocks=[dict(rate=a_left,intercept_sec=b_left),dict(rate=a_right,intercept_sec=b_right)])
    ends.append(source_duration)
    pieces = []
    for (rate, intercept), start, end in zip(models, starts, ends):
        if end <= start:
            raise ValueError('Clock transitions overlap or reverse source order.')
        source = np.array([start, end], dtype=np.float64)
        pieces.append(Piece(source, rate * source + intercept))
    mapping = TimeMap(pieces, notes=['Stable clock proposal; no adaptive note-wise resampling.'])
    mapping.validate(.08)
    result.update(mapping=mapping.to_dict(), edit_regions=gaps,
                  reference_prefix_without_source_sec=max(0., pieces[0].reference[0]),
                  reference_suffix_without_source_sec=max(0., reference_duration-pieces[-1].reference[-1]))
    return result


def _plain_mapping(value):
    """Never let TimeMap.from_dict erase an unknown sampling representation."""
    if type(value) is not dict or set(value)-{'representation','convention','pieces','notes'}:
        raise ValueError('A clock plan requires plain serialized pieces, without sampling wrappers or layers.')
    if 'representation' in value and value['representation'] != 'TimeMap':
        raise ValueError('Unknown or wrapped clock-plan representation.')
    if 'convention' in value and value['convention'] != 'reference_time = target_time + offset':
        raise ValueError('Unsupported clock-plan time convention.')
    pieces = value.get('pieces')
    if not isinstance(pieces,(list,tuple)) or not pieces or len(pieces)>1024:
        raise ValueError('Invalid serialized clock pieces.')
    notes = value.get('notes',[])
    if not isinstance(notes,(list,tuple)) or not all(isinstance(note,str) for note in notes):
        raise ValueError('Clock-plan notes must be serialized text.')
    checked, nodes = [],0
    for piece in pieces:
        if type(piece) is not dict or set(piece)-{'target','reference','corrections'}:
            raise ValueError('A clock piece cannot hide additional sampling instructions.')
        curves = piece.get('corrections',[])
        if not isinstance(curves,(list,tuple)) or curves:
            raise ValueError('A stable clock plan cannot contain correction curves.')
        vectors=[]
        for name in ('target','reference'):
            values=piece.get(name)
            if not isinstance(values,(list,tuple,np.ndarray)):
                raise ValueError('Clock coordinates must be explicit numerical vectors.')
            try:
                nodes+=len(values)
            except TypeError as error:
                raise ValueError('Clock coordinates must be one-dimensional vectors.') from error
            if nodes>500000:
                raise ValueError('The serialized clock plan exceeds the structural audit limit.')
            array=np.asarray(values,dtype=np.float64)
            if array.ndim!=1 or len(array)<2 or not np.isfinite(array).all():
                raise ValueError('Invalid clock coordinate vector.')
            vectors.append(array)
        checked.append(Piece(*vectors))
    mapping=TimeMap(checked,notes=list(notes))
    mapping.validate(.08)
    for piece in mapping.pieces:
        rate=float((piece.reference[-1]-piece.reference[0])/(piece.target[-1]-piece.target[0]))
        if np.max(np.abs(piece.rate-rate))>1e-8*max(1.,abs(rate)):
            raise ValueError('A stable clock piece must have a constant affine rate.')
    return mapping


def _models(mapping):
    return [(float((p.reference[-1]-p.reference[0])/(p.target[-1]-p.target[0])),
             float(p.reference[0]-(p.reference[-1]-p.reference[0])/(p.target[-1]-p.target[0])*p.target[0]))
            for p in mapping.pieces]


def _decision(value, source_duration, reference_duration, *, width_limit=.020, outside_reference=False):
    if not isinstance(value,dict) or value.get('axis') not in {'source','reference'}:
        raise ValueError('Every clock transition requires an explicit boundary axis.')
    if value.get('decision') not in _DECISIONS or value.get('independent_sides_verified') is not True:
        raise ValueError('A boundary decision and independent-side evidence are required.')
    interval=value.get('interval_sec')
    if not isinstance(interval,(list,tuple)) or len(interval)!=2:
        raise ValueError('The complete measured boundary interval is required.')
    low,high=[_finite(x,'boundary interval') for x in interval]
    point=_finite(value.get('point_sec'),'boundary point')
    if low>high or not low<=point<=high:
        raise ValueError('The boundary point is outside its declared interval.')
    if value['axis']=='source' and not 0<=low<=high<=source_duration:
        raise ValueError('A source-axis boundary lies outside the source audio.')
    if value['axis']=='reference' and not outside_reference and not 0<=low<=high<=reference_duration:
        raise ValueError('A reference-axis boundary lies outside its measured reference audio.')
    if value['decision']=='RAW_UNIQUE_BOUNDARY' and high-low>width_limit+1e-12:
        raise ValueError('A wide raw boundary requires review or preserved affine authorization.')
    if value['decision'] in {'EXACT_ZERO_EQUIVALENT','USER_REVIEWED_PREVIEW'}:
        certificate=value.get('certificate_id')
        if not isinstance(certificate,str) or not certificate.strip():
            raise ValueError('A traceable reviewed-preview or exact-zero certificate is required.')
    return value['axis'],point,np.array([low,high],dtype=float)


def _source_geometry(axis,point,interval,models):
    if axis=='source':
        return np.array([point,point]),np.tile(interval,(2,1))
    endpoints=np.array([(point-b)/a for a,b in models])
    ranges=np.array([(interval-b)/a for a,b in models])
    return endpoints,ranges


def _check_authorization(value,models,source_duration,reference_duration):
    authorization=value.get('boundary_authorization')
    if authorization is None:
        return _decision(value,source_duration,reference_duration)
    if not isinstance(authorization,dict) or type(authorization.get('schema')) is not int or authorization['schema']!=1:
        raise ValueError('Invalid preserved boundary authorization.')
    old_duration=_finite(authorization.get('source_duration_sec'),'authorized source duration')
    old_reference=_finite(authorization.get('reference_duration_sec'),'authorized reference duration')
    limit=_finite(authorization.get('max_boundary_width_sec',.020),'authorized boundary width')
    if abs(old_duration-source_duration)>1e-8 or old_reference<=0 or not 0<=limit<=.020+1e-12:
        raise ValueError('Boundary authorization refers to incompatible input geometry.')
    old_clocks=authorization.get('clocks')
    if not isinstance(old_clocks,(list,tuple)) or len(old_clocks)!=2:
        raise ValueError('Boundary authorization must preserve both original clocks.')
    old_models=[_clock(c) for c in old_clocks]
    original=_decision(authorization,old_duration,old_reference,width_limit=limit)
    # A residual may move a previously measured reference point outside the
    # final output crop. It cannot move its original source endpoints.
    current=_decision(value,source_duration,reference_duration,width_limit=float('inf'),outside_reference=True)
    if current[0]!=original[0] or value.get('decision')!=authorization.get('decision') or value.get('certificate_id')!=authorization.get('certificate_id'):
        raise ValueError('A boundary cannot replace its preserved decision or certificate.')
    old_end,old_ranges=_source_geometry(*original,old_models)
    new_end,new_ranges=_source_geometry(*current,models)
    if not np.allclose(old_end,new_end,atol=1e-8,rtol=0.) or not np.allclose(old_ranges,new_ranges,atol=1e-8,rtol=0.):
        raise ValueError('The boundary does not preserve the authorized source-domain geometry.')
    outer=[(a/old_a,b-(a/old_a)*old_b) for (a,b),(old_a,old_b) in zip(models,old_models)]
    if not np.allclose(outer[0],outer[1],atol=1e-8,rtol=0.) or outer[0][0]<=0:
        raise ValueError('The two boundary clocks are not one legitimate affine composition.')
    return current


def _validate_transitions(plan,mapping,models,source_duration,reference_duration):
    transitions=[]
    for index,(left,right) in enumerate(zip(mapping.pieces[:-1],mapping.pieces[1:])):
        if (abs(right.target[0]-left.target[-1])>1e-8 or abs(right.reference[0]-left.reference[-1])>1e-8
                or abs(models[index+1][0]-models[index][0])>1e-8):
            transitions.append(index)
    decisions=plan.get('boundary_decisions',[])
    if not isinstance(decisions,(list,tuple)):
        raise ValueError('Invalid boundary-decision list.')
    if len(decisions)==len(mapping.pieces)-1:
        implied=list(range(len(mapping.pieces)-1))
    elif len(decisions)==len(transitions):
        implied=transitions
    else:
        raise ValueError('Every actual clock transition needs its own explicit point decision.')
    used=set()
    for position,value in zip(implied,decisions):
        if not isinstance(value,dict):
            raise ValueError('A boundary decision must be a serialized mapping.')
        index=value.get('index',position)
        if type(index) is not int or not 0<=index<len(mapping.pieces)-1 or index in used:
            raise ValueError('Boundary indices are invalid or duplicated.')
        used.add(index)
        axis,point,interval=_check_authorization(value,models[index:index+2],source_duration,reference_duration)
        left,right=mapping.pieces[index:index+2]
        if axis=='source':
            actual=[left.target[-1],right.target[0]]
        else:
            actual=[left.reference[-1],right.reference[0]]
        if not np.allclose(actual,[point,point],atol=1e-8,rtol=0.):
            raise ValueError('The declared boundary axis/point does not derive the actual piece endpoints.')
    if not set(transitions).issubset(used):
        raise ValueError('An actual clock transition has no explicit decision.')
    if 'edit_regions' in plan:
        regions=plan['edit_regions']
        gaps=[i for i,(left,right) in enumerate(zip(mapping.pieces[:-1],mapping.pieces[1:]))
              if right.target[0]-left.target[-1]>1e-8 or right.reference[0]-left.reference[-1]>1e-8]
        if not isinstance(regions,(list,tuple)):
            raise ValueError('Edit-region metadata does not describe the actual piece boundaries.')
        if len(regions)==len(mapping.pieces)-1:
            indices=range(len(mapping.pieces)-1)
        elif len(regions)==len(gaps):
            indices=gaps
        else:
            raise ValueError('Edit-region metadata does not describe the actual piece boundaries.')
        for value,index in zip(regions,indices):
            left,right=mapping.pieces[index:index+2]
            actual={'source_begin_sec':left.target[-1],'source_end_sec':right.target[0],
                    'reference_begin_sec':left.reference[-1],'reference_end_sec':right.reference[0],
                    'source_omitted_sec':max(0.,right.target[0]-left.target[-1]),
                    'reference_without_source_sec':max(0.,right.reference[0]-left.reference[-1])}
            if not isinstance(value,dict) or any(abs(_finite(value.get(k),'edit-region coordinate')-v)>1e-8 for k,v in actual.items()):
                raise ValueError('Claimed edit regions disagree with the actual mapping.')


def time_map_from_clock_plan(plan):
    """Compile an exact ready plan; an unresolved plan cannot be rendered."""
    if not isinstance(plan, dict) or type(plan.get('schema')) is not int or plan['schema'] != 1:
        raise ValueError('Unsupported stable clock plan.')
    if plan.get('status') != 'CLOCK_PLAN_PROPOSAL_READY' or plan.get('mapping') is None:
        raise ValueError('Unresolved clock boundaries cannot be rendered.')
    unresolved=plan.get('unresolved_boundaries',[])
    if not isinstance(unresolved,(list,tuple)) or unresolved:
        raise ValueError('Unresolved clock boundaries cannot be rendered, regardless of the status label.')
    mapping = _plain_mapping(plan['mapping'])
    models=_models(mapping)
    duration = _finite(plan.get('source_duration_sec'), 'source duration')
    if duration<=0 or _finite(plan.get('reference_duration_sec'), 'reference duration')<=0:
        raise ValueError('Clock plan durations must be positive.')
    if abs(mapping.pieces[0].target[0]) > 1e-8 or abs(mapping.pieces[-1].target[-1]-duration) > 1e-8:
        raise ValueError('The plan must describe the complete source extent.')
    if 'clocks' in plan:
        clocks=plan['clocks']
        if not isinstance(clocks,(list,tuple)) or not clocks:
            raise ValueError('Invalid declared clock list.')
        if len(clocks)==1 and all(np.allclose(model,models[0],atol=1e-8,rtol=0.) for model in models):
            clocks=list(clocks)*len(models)
        if len(clocks)!=len(models):
            raise ValueError('Declared clocks do not match the actual pieces.')
        for clock,piece in zip(clocks,mapping.pieces):
            rate,intercept=_clock(clock)
            if np.max(np.abs(rate*piece.target+intercept-piece.reference))>1e-8:
                raise ValueError('A declared clock does not derive its actual piece.')
    reference_duration=_finite(plan['reference_duration_sec'],'reference duration')
    _validate_transitions(plan,mapping,models,duration,reference_duration)
    for key,actual in [('reference_prefix_without_source_sec',max(0.,float(mapping.pieces[0].reference[0]))),
                       ('reference_suffix_without_source_sec',max(0.,reference_duration-float(mapping.pieces[-1].reference[-1])))]:
        if key in plan and abs(_finite(plan[key],key)-actual)>1e-8:
            raise ValueError('Claimed reference coverage disagrees with the actual mapping.')
    return mapping


def clock_map_reference_at(mapping, source_times, reference_duration):
    """Locate SOURCE events that actually survive the compiled sampling plan.

    Geometrical piece endpoints are useful for drawing a clock, but an event
    at a removed piece's exclusive end is not rendered. Likewise, a reference
    time outside the output extent is cropped. Use the same half-open domains
    and inverse sampling operation as the renderer, without interpolating
    across edits. Callers must compile/validate ``mapping`` before using it.
    """
    duration = _finite(reference_duration, 'reference duration')
    if duration <= 0 or type(mapping) is not TimeMap:
        raise ValueError('A compiled exact clock map and positive output duration are required.')
    source = np.asarray(source_times, dtype=np.float64)
    if not np.isfinite(source).all():
        raise ValueError('Source event times must be finite.')
    reference = np.full(source.shape, np.nan, dtype=np.float64)
    for piece in mapping.pieces:
        included = (source >= piece.target[0]) & (source < piece.target[-1])
        reference[included] = piece.reference_at(source[included])
    visible = np.isfinite(reference) & (reference >= 0.) & (reference < duration)
    reference[~visible] = np.nan
    if np.any(visible):
        recovered, _rates = mapping.inverse_with_rate(reference[visible])
        # This is only a floating-point consistency check of the very same
        # map, not an acoustic uncertainty or permission to move an event.
        scale = np.maximum(1., np.abs(source[visible]))
        tolerance = np.maximum(1e-9, 32*np.spacing(scale))
        survived = np.isfinite(recovered) & (np.abs(recovered-source[visible]) <= tolerance)
        values = reference[visible]
        values[~survived] = np.nan
        reference[visible] = values
    return reference


def clock_plan_offset_at(plan, source_time):
    """None means omitted/cropped source; never a zero timing error."""
    source_time = _finite(source_time, 'source event time')
    mapping = time_map_from_clock_plan(plan)
    reference = float(clock_map_reference_at(
        mapping, np.array([source_time]), plan['reference_duration_sec'])[0])
    return reference-source_time if math.isfinite(reference) else None
