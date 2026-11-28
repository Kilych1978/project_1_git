"""Source-only raw clock proposals with a separate, bounded verification grid.

Spectral correspondences are search hints, never clock-fitting observations.
Only directly confirmed RAW centers enter the affine fit. A verification grid
uses separate source/reference contexts and is not re-fitted or retried after
seeing its results. No output map or rendered audio is accepted by this API.
Even an eligible single clock is only a plan candidate, not render permission.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from clock_plan import assemble_clock_plan
from stable_clock import fit_stable_clocks


_MIN_TRAIN_EVENTS = 3
_MIN_VERIFICATION_EVENTS = 3
_MIN_VERIFICATION_KNOWN = .70
_MIN_VERIFICATION_BINS = .80
_TIME_BINS = 6
_CONFLICTS = {'PHYSICAL_TRAINING_PROPOSALS_DISAGREE', 'INCONSISTENT_RAW_TRAINING_CLOCKS',
              'CENTRAL_EVENT_CONTRADICTS_NEIGHBOR_CLOCK', 'STRONG_HOLDOUTS_CONTRADICT_ONE_AFFINE_CLOCK'}


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _pcm(value, name):
    value = np.asarray(value)
    if (value.ndim not in (1, 2) or len(value) < 2 or value.dtype.kind not in 'fiu'
            or value.ndim == 2 and not 1 <= value.shape[1] <= 32):
        raise ValueError(name + ' PCM requires nonempty numeric physical channels.')
    result = value.view()
    result.flags.writeable = False
    return result


def _timestamp(value):
    ms = max(0, round(float(value) * 1000))
    return f'{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}'


def _progress(progress, phase, index, total, source_time=None, reference_hint=None, status=None):
    if progress is None:
        return
    event = dict(phase=phase, index=index, total=total, source_time=source_time,
                 reference_hint=reference_hint, status=status)
    if callable(progress):
        progress(event)
        return
    titles = {'raw_train': 'УСТОЙЧИВЫЕ ЧАСЫ: ПРОВЕРКА ИСХОДНЫХ ОПОР ПО PCM',
              'raw_verify': 'УСТОЙЧИВЫЕ ЧАСЫ: ОТДЕЛЬНАЯ СЕТКА ПРОВЕРКИ PCM'}
    if index == 0:
        progress.stage(titles[phase], 0.)
    else:
        label = {'CONFIRMED':'подтверждено', 'UNVERIFIABLE':'нет данных',
                 'AMBIGUOUS':'неоднозначно', 'INVALID':'ошибка доказательства'}.get(status, str(status))
        progress.update(100. * index / max(1, total),
                        f'Исходник {_timestamp(source_time)} | эталон {_timestamp(reference_hint)} | '
                        f'{index}/{total} | {label}')
        if index == total:
            progress.done(100., 'Проверка исходных PCM-событий завершена')


def _seeds(observations, source_duration, reference_duration, radius, window, reference_channels, target_channels):
    candidates, audit = [], []
    for index, row in enumerate(observations):
        if not isinstance(row, dict):
            audit.append(dict(input_index=index, status='SKIPPED', reason='INVALID_SPECTRAL_HINT'))
            continue
        status = row.get('feature_status', row.get('status'))
        if status is None and row.get('accepted_for_tracking') is True:
            status = 'CONFIRMED'
        source = _number(row.get('source_event_time') if 'source_event_time' in row else row.get('target_time'))
        reference = _number(row.get('reference_time'))
        offset = _number(row.get('offset', row.get('before_selected_offset')))
        if reference is None and source is not None and offset is not None:
            reference = source + offset
        identifier = str(row.get('comparison_key', row.get('id', f'spectral:{index}')))
        item = dict(id=identifier, input_index=index, source_time=source, reference_hint=reference)
        reason = None
        if row.get('feature_actual_output') is True:
            reason = 'ACTUAL_OUTPUT_IS_NOT_SOURCE_HINT_EVIDENCE'
        elif status != 'CONFIRMED' or row.get('source_event_known') is False:
            reason = 'SPECTRAL_HINT_NOT_CONFIRMED'
        elif source is None or reference is None or not 0 <= source < source_duration or not 0 <= reference < reference_duration:
            reason = 'SPECTRAL_HINT_OUTSIDE_PCM_DOMAIN'
        elif offset is not None and abs(reference - source - offset) > 1e-6:
            reason = 'INCONSISTENT_SPECTRAL_TIME_COORDINATES'
        uncertainty = _number(row.get('uncertainty_sec', .020))
        rate = _number(row.get('rate', row.get('feature_rate', 1.)))
        if reason is None and (uncertainty is None or uncertainty < 0 or uncertainty > radius):
            reason = 'SPECTRAL_HINT_UNCERTAINTY_EXCEEDS_LOCAL_SEARCH'
        if reason is None and (rate is None or not .92 <= rate <= 1.08):
            reason = 'SPECTRAL_RATE_HINT_UNSUPPORTED'
        if reason is not None:
            audit.append({**item, 'status':'SKIPPED', 'reason':reason})
            continue
        pair = None
        rv, tv = row.get('reference_view'), row.get('target_view')
        # Composite projections are not physical PCM channels. No spatial
        # identities are invented when the caller has no canonical labels.
        if (reference_channels is not None and target_channels is not None
                and rv not in {'M','S','energy_union'} and tv not in {'M','S','energy_union'}
                and rv in reference_channels and tv in target_channels):
            pair = [(reference_channels.index(rv), target_channels.index(tv))]
        rate_uncertainty = _number(row.get('rate_uncertainty'))
        if rate_uncertainty is None or rate_uncertainty < 0:
            # These hints normally came from the six-second spectral fit.
            # A wider RAW protocol must not halve their rate uncertainty.
            rate_uncertainty = 2*uncertainty/min(window,6.)
        candidates.append({**item, 'rate_hint':rate, 'uncertainty_sec':uncertainty,
                           'rate_uncertainty':rate_uncertainty,
                           'candidate_pairs':pair, 'hint_basis':'ORIGINAL_SPECTRAL_SOURCE_EVENT',
                           'score':_number(row.get('score', row.get('correlation'))) or 0.})
    candidates.sort(key=lambda item:(item['source_time'],item['reference_hint'],item['id']))
    unique = []
    index = 0
    while index < len(candidates):
        end = index + 1
        while end < len(candidates) and abs(candidates[end]['source_time']-candidates[index]['source_time']) < 1e-9:
            end += 1
        group = candidates[index:end]
        low = max(item['reference_hint']-item['uncertainty_sec'] for item in group)
        high = min(item['reference_hint']+item['uncertainty_sec'] for item in group)
        if low > high + 1e-9:
            audit.extend({**item,'status':'SKIPPED','reason':'CONFLICTING_SOURCE_HINTS_FOR_ONE_EVENT'} for item in group)
        else:
            selected = min(group,key=lambda item:(-item['score'],item['id']))
            unique.append(selected)
            audit.extend({**item,'status':'SKIPPED','reason':'DUPLICATE_SPECTRAL_SOURCE_EVENT'}
                         for item in group if item is not selected)
        index = end
    return unique, audit


def _context(source, reference, rate, window, radius, sample_rate):
    # _Audio.window filters with 250 ms of surrounding PCM. Reverse holds
    # additionally search the source axis with radius / observed_rate.
    # Include those reads in independence, not just the displayed context.
    source_half = window/2+radius/.92+.25+1/sample_rate
    reference_half = window*max(1.,rate)/2+radius+.25+1/sample_rate
    return dict(source=[max(0.,source-source_half),source+source_half],
                reference=[max(0.,reference-reference_half),reference+reference_half])


def _overlap(first, second):
    return any(min(first[axis][1],second[axis][1])-max(first[axis][0],second[axis][0]) > 1e-9
               for axis in ('source','reference'))


def _observe(observer, reference, target, sr, source, hint, rate, radius, window, pairs, identifier, role):
    try:
        raw = observer(reference,target,sr,source,hint,rate_hint=rate,
                       search_radius_sec=radius,window_sec=window,candidate_pairs=pairs)
        if not isinstance(raw,dict):
            raise ValueError('Raw observer did not return an evidence mapping.')
        raw = copy.deepcopy(raw)
    except Exception as error:
        raw = dict(status='UNVERIFIABLE',target_time=source,reference_time=None,rate=None,
                   offset=None,uncertainty_sec=None,reason='RAW_OBSERVER_ERROR',
                   error_type=type(error).__name__,error=str(error))
    protocol = None
    if raw.get('status') == 'CONFIRMED':
        r, s, a, u = (_number(raw.get(key)) for key in ('reference_time','target_time','rate','uncertainty_sec'))
        pair = raw.get('frozen_pair_band')
        proof = raw.get('proof',{})
        center = proof.get('central_event',{}) if isinstance(proof,dict) else {}
        center_source = _number(center.get('target_time'))
        if (None in (r,s,a,u,center_source) or abs(s-source)>1e-7 or not 0<=r<len(reference)/sr
                or not .92<=a<=1.08 or not 0<u<=window
                or not isinstance(pair,dict) or center.get('verified') is not True
                or abs(center_source-source)>1e-7
                or _number(center.get('reference_time')) is None
                or abs(float(center['reference_time'])-r)>1e-7):
            protocol = 'CONFIRMED_RAW_CENTER_PROTOCOL_INVALID'
        if protocol is None:
            from raw_clock_observer import measurement_protocol
            expected = measurement_protocol(source,hint,rate,window,radius,min(.4,window/15),
                                            sr,len(target)/sr,len(reference)/sr)
            declared = proof.get('measurement_protocol')
            if (not expected['event_measurements_disjoint'] or not isinstance(declared,dict)
                    or declared.get('event_measurements_disjoint') is not True
                    or declared!=expected):
                protocol = 'CONFIRMED_RAW_FULL_FOOTPRINT_PROTOCOL_INVALID'
    status = raw.get('status','UNVERIFIABLE')
    confirmed = status == 'CONFIRMED' and protocol is None
    event = dict(id=identifier,status='CONFIRMED' if confirmed else 'INVALID' if protocol else status,
                 target_time=float(source),source_event_time=float(source),source_event_known=confirmed,
                 reference_time=float(raw['reference_time']) if confirmed else None,
                 rate=float(raw['rate']) if confirmed else None,
                 offset=float(raw['reference_time'])-source if confirmed else None,
                 uncertainty_sec=float(raw['uncertainty_sec']) if confirmed else None,
                 rate_uncertainty=_number(raw.get('rate_uncertainty')) if confirmed else None,
                 score=_number(raw.get('score')) if confirmed else None,
                 margin=_number(raw.get('margin')) if confirmed else None,
                 evidence_kind='raw_pcm_clock',role=role,
                 frozen_pair_band=copy.deepcopy(raw.get('frozen_pair_band')),
                 reason=protocol or raw.get('reason','UNKNOWN_RAW_RESULT'))
    return event, dict(id=identifier,source_time=source,reference_hint=hint,rate_hint=rate,
                       candidate_pairs=copy.deepcopy(pairs),status=event['status'],role=role,
                       protocol_error=protocol,measurement=raw)


def _grid(source_duration, train, interval, window, cap):
    if cap == 0:
        return [],dict(phase_sec=None,interval_sec=interval,excluded_overlap_count=0,available_count=0)
    half = window/2
    phases = {0.,interval/4,interval/2,3*interval/4}
    seed_phases = sorted({(item['source_time']+interval/2)%interval for item in train})
    # Phase choice only avoids already-used source material; it is independent
    # of verification outcomes and bounded even for thousands of source seeds.
    if len(seed_phases)>32:
        seed_phases=[seed_phases[i] for i in np.unique(np.rint(np.linspace(0,len(seed_phases)-1,32)).astype(int))]
    phases.update(seed_phases)
    train_times = np.asarray(sorted(item['source_time'] for item in train))
    best = None
    for phase in sorted(phases):
        first = math.ceil((half-phase)/interval)
        last = math.floor((source_duration-half-phase)/interval)
        all_times = phase+np.arange(first,last+1)*interval
        if len(train_times):
            nearest = np.searchsorted(train_times,all_times)
            before=train_times[np.clip(nearest-1,0,len(train_times)-1)]
            after=train_times[np.clip(nearest,0,len(train_times)-1)]
            distance=np.minimum(abs(all_times-before),abs(all_times-after))
            available = all_times[distance>=window-1e-9].tolist()
        else:
            available = all_times.tolist()
        quality = (len(available),-phase)
        if best is None or quality > best[0]:
            best = quality,available,phase,len(all_times)-len(available)
    available,phase,excluded = best[1:]
    original = len(available)
    if original > cap:
        available = [available[i] for i in np.unique(np.rint(np.linspace(0,original-1,cap)).astype(int))]
    return available,dict(phase_sec=phase,interval_sec=interval,excluded_overlap_count=excluded,
                          available_count=original,planned_count=len(available),
                          candidate_phases_tested=len(phases),
                          selection_basis='FIXED_SOURCE_GRID_PLANNED_WITHOUT_VERIFICATION_RESULTS')


def _nearest_hint(source, raw_train, spectral, radius, max_distance, window):
    raw_pool = []
    for item in raw_train:
        if item['status'] != 'CONFIRMED':
            continue
        raw_pool.append(dict(source_time=item['target_time'],reference_hint=item['reference_time'],
                         rate_hint=item['rate'],uncertainty_sec=item['uncertainty_sec'],
                         rate_uncertainty=item.get('rate_uncertainty') or 2*item['uncertainty_sec']/window,
                         frozen_pair_band=item['frozen_pair_band'],hint_basis='CONFIRMED_ORIGINAL_RAW_EVENT',id=item['id']))
    spectral_pool = [dict(item,frozen_pair_band=None) for item in spectral]
    if not raw_pool and not spectral_pool:
        return None,'NO_SOURCE_HINT'

    # One distant raw match must not disable original spectral hints throughout
    # the rest of a long track. Prefer the nearest bounded SOURCE event, with
    # raw evidence breaking distance ties. This also avoids extrapolating a
    # farther raw clock across an unknown edit when a nearer source cue exists.
    # A hint grants no correspondence: every query still needs independent raw
    # proof, and spectral hints never inherit a raw event's frozen channel/band.
    bounded = []
    for priority,pool in enumerate((raw_pool,spectral_pool)):
        for item in pool:
            ds = source-item['source_time']
            uncertainty = item['uncertainty_sec']+abs(ds)*item['rate_uncertainty']
            if abs(ds)<=max_distance and uncertainty<=radius:
                bounded.append((item,ds,uncertainty,priority))
    if bounded:
        chosen,ds,uncertainty,_ = min(bounded,key=lambda value:(
            abs(value[1]),value[3],value[0]['source_time'],value[0]['id']))
        return {**chosen,'reference_hint':chosen['reference_hint']+chosen['rate_hint']*ds,
                'hint_uncertainty_sec':uncertainty},None
    return None,'NO_BOUNDED_LOCAL_SOURCE_HINT'


def _consistent(event, proposal, sr, window):
    models = proposal.get('segments',[])
    if event['status'] != 'CONFIRMED' or not models:
        return dict(status='UNVERIFIED',consistent=None,reason='NO_CONFIRMED_MODEL_COMPARISON')
    source = event['target_time']
    contained = [m for m in models if m['source_start_sec']-1e-9<=source<=m['source_end_sec']+1e-9]
    if contained:
        candidates = contained
    else:
        left = [m for m in models if m['source_end_sec']<source]
        right = [m for m in models if m['source_start_sec']>source]
        candidates = ([left[-1]] if left else [])+([right[0]] if right else [])
    matches = []
    for model in candidates:
        distance = max(model['source_start_sec']-source,source-model['source_end_sec'],0.)
        rate_u = max(abs(model['rate']-a) for a in model['rate_interval'])
        tolerance = model['uncertainty_sec']+model['max_residual_sec']+distance*rate_u+event['uncertainty_sec']+2/sr
        error = abs(event['reference_time']-(model['rate']*source+model['intercept_sec']))
        observed_rate_u = event.get('rate_uncertainty')
        if observed_rate_u is None or observed_rate_u < 0:
            observed_rate_u = 2*event['uncertainty_sec']/window
        rate_error = abs(event['rate']-model['rate'])
        if error<=tolerance and rate_error<=rate_u+observed_rate_u+2/sr:
            matches.append(dict(segment_id=model['id'],error_sec=error,tolerance_sec=tolerance,
                                rate_error=rate_error,rate_tolerance=rate_u+observed_rate_u+2/sr))
    return dict(status='CONSISTENT' if matches else 'CONTRADICTORY_CONFIRMED_RAW',
                consistent=bool(matches),possible_clock_sides=matches,
                unresolved_transition=not contained and len(candidates)>1)


def propose_stable_coarse(reference_pcm,target_pcm,sample_rate,spectral_observations,*,progress=None,
                          observer=None,max_seed_queries=256,max_verification_queries=64,
                          verification_interval_sec=30.,window_sec=12.,search_radius_sec=.25,
                          max_hint_distance_sec=60.,reference_channels=None,target_channels=None):
    """Measure source clocks, then propose one guarded constant-clock plan.

    Callable progress receives one event dict; common.Progress is also accepted.
    PCM arrays remain caller-owned and are never written or copied in full.
    No returned plan authorises publication: musical and actual-output guards
    remain mandatory. Multi-clock transitions never acquire a cut decision here.
    """
    if (isinstance(sample_rate,bool) or not isinstance(sample_rate,(int,np.integer)) or sample_rate<4000
            or type(max_seed_queries) is not int or not 1<=max_seed_queries<=2000
            or type(max_verification_queries) is not int or not 0<=max_verification_queries<=512):
        raise ValueError('Invalid sample rate or bounded raw query budgets.')
    window_sec,search_radius_sec,verification_interval_sec,max_hint_distance_sec = map(float,
        (window_sec,search_radius_sec,verification_interval_sec,max_hint_distance_sec))
    if (not all(math.isfinite(v) for v in (window_sec,search_radius_sec,verification_interval_sec,max_hint_distance_sec))
            or not 3<=window_sec<=30 or not 0<search_radius_sec<=30
            or verification_interval_sec<=0 or max_hint_distance_sec<=0):
        raise ValueError('Invalid raw support, local radius or verification schedule.')
    reference,target = _pcm(reference_pcm,'Reference'),_pcm(target_pcm,'Source')
    sample_rate = int(sample_rate)
    source_duration,reference_duration = len(target)/sample_rate,len(reference)/sample_rate
    for labels,array in ((reference_channels,reference),(target_channels,target)):
        if labels is not None and (not isinstance(labels,(list,tuple)) or len(labels)!=(1 if array.ndim==1 else array.shape[1])
                                   or len(set(labels))!=len(labels)):
            raise ValueError('Physical channel labels must match the retained PCM.')
    reference_channels = None if reference_channels is None else list(reference_channels)
    target_channels = None if target_channels is None else list(target_channels)
    if observer is None:
        from raw_clock_observer import measure_raw_clock
        observer = measure_raw_clock
    spectral,audit = _seeds(list(spectral_observations),source_duration,reference_duration,search_radius_sec,
                            window_sec,reference_channels,target_channels)
    if len(spectral)>max_seed_queries:
        keep = set(np.unique(np.rint(np.linspace(0,len(spectral)-1,max_seed_queries)).astype(int)))
        audit.extend({**item,'status':'SKIPPED','reason':'RAW_QUERY_BUDGET_SOURCE_STRATIFICATION'}
                     for i,item in enumerate(spectral) if i not in keep)
        spectral = [item for i,item in enumerate(spectral) if i in keep]
    raw_train,contexts = [],[]
    _progress(progress,'raw_train',0,len(spectral))
    for i,seed in enumerate(spectral,1):
        event,entry = _observe(observer,reference,target,sample_rate,seed['source_time'],seed['reference_hint'],
                              seed['rate_hint'],search_radius_sec,window_sec,seed['candidate_pairs'],
                              f"raw:train:{seed['source_time']:.9f}",'RAW_TRAIN')
        raw_train.append(event);audit.append(entry)
        observed_rate = event['rate'] if event['status']=='CONFIRMED' else seed['rate_hint']
        contexts.append(_context(seed['source_time'],seed['reference_hint'],max(seed['rate_hint'],observed_rate),
                                 window_sec,search_radius_sec,sample_rate))
        entry['pcm_support_sec'] = copy.deepcopy(contexts[-1])
        _progress(progress,'raw_train',i,len(spectral),seed['source_time'],seed['reference_hint'],event['status'])
    proposal = fit_stable_clocks(raw_train,source_duration,window_sec=window_sec)
    interval = max(window_sec,min(verification_interval_sec,source_duration/12))
    source_support = window_sec+2*(search_radius_sec/.92+.25+1/sample_rate)
    times,schedule = _grid(source_duration,spectral,interval,source_support,max_verification_queries)
    verification,verification_audit,verification_contexts = [],[],[]
    _progress(progress,'raw_verify',0,len(times))
    for i,source in enumerate(times,1):
        hint,reason = _nearest_hint(source,raw_train,spectral,search_radius_sec,max_hint_distance_sec,window_sec)
        identifier = f'raw:verify:{source:.9f}'
        if hint is not None:
            context = _context(source,hint['reference_hint'],hint['rate_hint'],window_sec,search_radius_sec,sample_rate)
            if any(_overlap(context,old) for old in contexts+verification_contexts):
                reason = 'SOURCE_OR_REFERENCE_CONTEXT_OVERLAPS_PRIOR_RAW_WORK'
            elif not 0<=hint['reference_hint']<reference_duration:
                reason = 'REFERENCE_HINT_OUTSIDE_PCM'
        if reason is not None:
            event = dict(id=identifier,status='UNVERIFIABLE',target_time=source,source_event_time=source,
                         source_event_known=False,reference_time=None,rate=None,offset=None,uncertainty_sec=None,
                         score=None,margin=None,role='RAW_VERIFY',evidence_kind='raw_pcm_clock',reason=reason)
            entry = dict(id=identifier,source_time=source,reference_hint=None if hint is None else hint['reference_hint'],
                         status=event['status'],reason=reason,measurement=None,independent=False)
        else:
            frozen = hint['frozen_pair_band']
            pairs = [frozen] if frozen is not None else hint['candidate_pairs']
            event,entry = _observe(observer,reference,target,sample_rate,source,hint['reference_hint'],hint['rate_hint'],
                                  search_radius_sec,window_sec,pairs,identifier,'RAW_VERIFY')
            actual_rate = event['rate'] if event['status']=='CONFIRMED' else hint['rate_hint']
            context = _context(source,hint['reference_hint'],max(actual_rate,hint['rate_hint']),window_sec,search_radius_sec,sample_rate)
            independent = not any(_overlap(context,old) for old in contexts+verification_contexts)
            entry.update(hint_basis=hint['hint_basis'],hint_id=hint['id'],independent=independent,
                         hint_uncertainty_sec=hint['hint_uncertainty_sec'],pcm_support_sec=copy.deepcopy(context))
            verification_contexts.append(context)
        entry['model_comparison'] = _consistent(event,proposal,sample_rate,window_sec)
        verification.append(event);verification_audit.append(entry)
        _progress(progress,'raw_verify',i,len(times),source,entry.get('reference_hint') or source,event['status'])
    confirmed_train = [r for r in raw_train if r['status']=='CONFIRMED']
    confirmed_verify = [r for r,e in zip(verification,verification_audit) if r['status']=='CONFIRMED' and e.get('independent')]
    contradictions = [dict(id=r['id'],role=r['role'],comparison=_consistent(r,proposal,sample_rate,window_sec))
                      for r in raw_train+verification if r['status']=='CONFIRMED'
                      and _consistent(r,proposal,sample_rate,window_sec)['consistent'] is False]
    protocol_errors = [entry['id'] for entry in audit+verification_audit if entry.get('protocol_error')]
    conflicts = [r['id'] for r in raw_train+verification if r.get('reason') in _CONFLICTS]
    unchecked_hint_conflicts=[]
    if len(proposal.get('segments',[]))==1:
        model=proposal['segments'][0]
        rate_u=max(abs(model['rate']-a) for a in model['rate_interval'])
        for item in audit:
            if item.get('reason') not in {'RAW_QUERY_BUDGET_SOURCE_STRATIFICATION','CONFLICTING_SOURCE_HINTS_FOR_ONE_EVENT'}:
                continue
            source,reference_hint=item['source_time'],item['reference_hint']
            outside=max(model['source_start_sec']-source,source-model['source_end_sec'],0.)
            tolerance=model['uncertainty_sec']+model['max_residual_sec']+outside*rate_u+item['uncertainty_sec']+2/sample_rate
            error=abs(reference_hint-(model['rate']*source+model['intercept_sec']))
            if error>tolerance:
                unchecked_hint_conflicts.append(dict(id=item['id'],source_time=source,reference_hint=reference_hint,
                    error_sec=error,tolerance_sec=tolerance,reason='UNMEASURED_SOURCE_HINT_DISAGREES_WITH_RAW_CLOCK',
                    evidence_scope='Unmeasured spectral search hint; not a verified edit or fit observation.'))
    raw_known_fraction = len(confirmed_verify)/len(times) if times else 0.
    bins = sorted({min(_TIME_BINS-1,int(r['target_time']/source_duration*_TIME_BINS)) for r in confirmed_verify})
    all_times = sorted(r['target_time'] for r in confirmed_train+confirmed_verify)
    farthest = (max(all_times[0],source_duration-all_times[-1],
                    max((b-a)/2 for a,b in zip(all_times,all_times[1:])) if len(all_times)>1 else 0.)
                if all_times else source_duration)
    independent_train=[]
    for r in sorted(confirmed_train,key=lambda r:r['target_time']):
        if not independent_train or r['target_time']-independent_train[-1]['target_time']>=min(.4,window_sec/15)-1e-9:
            independent_train.append(r)
    reasons=[]
    if proposal['status']!='STABLE_CLOCKS_PROPOSED':reasons.append('STABLE_RAW_CLOCK_FIT_UNVERIFIED')
    if len(proposal.get('segments',[]))!=1:reasons.append('MULTIPLE_OR_MISSING_CLOCKS_REQUIRE_BOUNDARY_EVIDENCE')
    if proposal.get('rejected_anchors'):reasons.append('CONFIRMED_RAW_TRAIN_ANCHOR_CANNOT_BE_DISCARDED')
    if len(independent_train)<_MIN_TRAIN_EVENTS:reasons.append('INSUFFICIENT_INDEPENDENT_RAW_TRAIN_EVENTS')
    if len(confirmed_verify)<_MIN_VERIFICATION_EVENTS:reasons.append('INSUFFICIENT_DISJOINT_RAW_VERIFICATION_EVENTS')
    if raw_known_fraction<_MIN_VERIFICATION_KNOWN:reasons.append('RAW_VERIFICATION_KNOWN_FRACTION_TOO_LOW')
    if len(bins)/_TIME_BINS<_MIN_VERIFICATION_BINS:reasons.append('RAW_VERIFICATION_TIME_BINS_TOO_SPARSE')
    if contradictions:reasons.append('CONFIRMED_RAW_EVENT_CONTRADICTS_PROPOSED_CLOCK')
    if conflicts:reasons.append('POSITIVE_RAW_CLOCK_CONFLICT')
    if protocol_errors:reasons.append('RAW_OBSERVER_PROTOCOL_ERROR')
    if unchecked_hint_conflicts:reasons.append('UNCHECKED_SOURCE_HINT_CONFLICT_REQUIRES_RAW_MEASUREMENT')
    if farthest>max_hint_distance_sec:reasons.append('UNVERIFIED_WIDE_GAP_OR_EDGE_EXTRAPOLATION')
    plan = None
    if not reasons:
        plan=assemble_clock_plan(proposal['segments'],[],source_duration,reference_duration)
    return dict(schema=1,status='SINGLE_STABLE_CLOCK_CANDIDATE' if plan else 'UNVERIFIED',
                reason='SOURCE_RAW_TRAIN_AND_SEPARATE_GRID_SUPPORT_ONE_CLOCK' if plan else '; '.join(reasons),
                plan_candidate=plan,candidate_clock_proposal=proposal,
                raw_observations=raw_train+verification,raw_audit=audit,verification_audit=verification_audit,
                verification_schedule=schedule,source_duration_sec=source_duration,reference_duration_sec=reference_duration,
                sample_rate=sample_rate,render_authorized=False,actual_output_verified=False,
                source_only=True,output_map_consulted=False,unknown_offsets_filled_with_zero=False,
                all_confirmed_raw_events_retained=True,
                eligibility=dict(eligible=not reasons,reasons=reasons,confirmed_raw_train=len(confirmed_train),
                    independent_raw_train=len(independent_train),planned_verifications=len(times),
                    independent_confirmed_verifications=len(confirmed_verify),verification_known_fraction=raw_known_fraction,
                    verification_time_bins=bins,verification_time_bin_fraction=len(bins)/_TIME_BINS,
                    time_bin_scope='DISJOINT_RAW_VERIFICATION_ONLY',confirmed_raw_contradictions=contradictions,
                    positive_raw_conflict_ids=conflicts,protocol_error_ids=protocol_errors,
                    unchecked_source_hint_count=sum(row.get('reason')=='RAW_QUERY_BUDGET_SOURCE_STRATIFICATION' for row in audit),
                    unchecked_source_hint_conflicts=unchecked_hint_conflicts,
                    farthest_source_time_from_confirmed_raw_event_sec=farthest,
                    thresholds=dict(minimum_train_events=_MIN_TRAIN_EVENTS,minimum_verification_events=_MIN_VERIFICATION_EVENTS,
                        minimum_known_fraction=_MIN_VERIFICATION_KNOWN,minimum_time_bin_fraction=_MIN_VERIFICATION_BINS,
                        duration_bins=_TIME_BINS,max_hint_distance_sec=max_hint_distance_sec)))


def propose_stable_coarse_from_banks(reference_bank,target_bank,spectral_observations,**kwargs):
    """Open and close only the caller-owned raw mappings, never the banks."""
    reference=target=None
    try:
        rr=reference_bank.parameters.get('raw_pcm',{}).get('rate')
        tr=target_bank.parameters.get('raw_pcm',{}).get('rate')
        if type(rr) is not int or rr!=tr:
            raise ValueError('Retained physical PCM banks need one shared sample rate.')
        reference=reference_bank.open_pcm()
        target=target_bank.open_pcm()
        for name,bank in (('reference_channels',reference_bank),('target_channels',target_bank)):
            labels=bank.parameters.get('physical_channels')
            if name in kwargs and list(kwargs[name])!=labels:
                raise ValueError('Caller labels cannot replace retained PCM channel identities.')
            kwargs[name]=labels
        return propose_stable_coarse(reference,target,rr,spectral_observations,**kwargs)
    finally:
        for pcm in (target,reference):
            mmap=getattr(pcm,'_mmap',None)
            if mmap is not None and not mmap.closed:mmap.close()
