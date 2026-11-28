"""Independent local raw-PCM clocks; never a proposed output time map.

Times are local to the supplied arrays. The SOURCE query event stays fixed.
An independent spectral hint bounds the reference search; training chooses one
physical channel pair, band, and affine clock. Separate holdouts, including a
direct forward/reverse measurement of the central event, must confirm it.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.signal import correlate

from clock_edit_refinement import _Audio, _MIN_SCORE, _MIN_MARGIN, _MIN_ENERGY


_RAW_CONSENSUS_SEC = .012
_TRAIN_FRACTIONS = np.array([-.45,-.15,.15,.45])
_HOLD_FRACTIONS = np.array([-.30,0.,.30])
_FILTER_MARGIN_SEC = .25
_SUPPORTED_RATE_BOUNDS = (.92,1.08)


def _read_interval(center, half, sample_rate, duration):
    """Conservative native sample reads, including floor/ceil rounding."""
    frames = round(duration*sample_rate)
    first = max(0,min(frames,math.floor((center-half)*sample_rate)-1))
    last = max(first,min(frames,math.ceil((center+half)*sample_rate)+1))
    return [first/sample_rate,last/sample_rate]


def measurement_protocol(source_time, reference_hint, rate_hint, window_sec,
                         radius, width, sample_rate, source_duration, reference_duration):
    """Certify nonoverlapping event reads before choosing a pair or clock.

    Forward templates, full reference searches, inverse templates/searches,
    the 250 ms filter padding and native rounding are included. A separate
    post-validation repeat veto may reuse the source context; it adds no
    independent evidence and never selects or changes the fitted model.
    """
    low,high = _SUPPORTED_RATE_BOUNDS
    analysis_rate = min(sample_rate,12000)
    peak_rounding = high/analysis_rate
    events = []
    for role,fractions in (('TRAIN',_TRAIN_FRACTIONS),('HOLD',_HOLD_FRACTIONS)):
        for index,fraction in enumerate(fractions):
            source = float(source_time+window_sec*fraction)
            reference = float(reference_hint+rate_hint*(source-source_time))
            if role=='TRAIN':
                source_half = width/2+_FILTER_MARGIN_SEC
                reference_half = radius+rate_hint*width/2+_FILTER_MARGIN_SEC
            else:
                # The reverse source search has radius/rate and width/rate.
                # Its reference template can be centred anywhere in the full
                # forward search, including sub-sample peak interpolation.
                source_half = (radius+width/2)/low+_FILTER_MARGIN_SEC
                reference_half = radius+max(1.,high)*width/2+_FILTER_MARGIN_SEC+peak_rounding
            events.append(dict(role=role,index=index,source_time=source,reference_hint=reference,
                source=_read_interval(source,source_half,sample_rate,source_duration),
                reference=_read_interval(reference,reference_half,sample_rate,reference_duration)))
    overlaps = []
    for left,right in itertools.combinations(events,2):
        for axis in ('source','reference'):
            begin,end = max(left[axis][0],right[axis][0]),min(left[axis][1],right[axis][1])
            if end-begin>1e-10:
                overlaps.append(dict(axis=axis,left_role=left['role'],left_index=left['index'],
                    right_role=right['role'],right_index=right['index'],interval_sec=[begin,end]))
    return dict(version=2,window_sec=float(window_sec),template_window_sec=float(width),
                training_fractions=_TRAIN_FRACTIONS.tolist(),holdout_fractions=_HOLD_FRACTIONS.tolist(),
                filter_padding_sec=_FILTER_MARGIN_SEC,native_rounding_guard_samples=1,
                supported_forward_rate_bounds=list(_SUPPORTED_RATE_BOUNDS),
                forward_search_radius_sec=float(radius),inverse_source_search_radius_upper_sec=float(radius/low),
                event_measurements_disjoint=not overlaps,events=events,overlaps=overlaps,
                scope='TRAIN/HOLD event measurements only: all forward/inverse PCM reads including filtering and searches.')


def _training_support(points, model, window):
    usable = [row for row in points if row is not None and row['verified_peak']]
    span = float(np.ptp([row['target_time'] for row in usable])) if len(usable)>1 else 0.
    return dict(unique_training_points=len(usable),unique_training_span_sec=span,
                required_training_points=3,required_training_span_sec=window*.45,
                model_established=model is not None)


def _training_failure(proof, conflicts):
    """Missing support is never upgraded into evidence of a contrary clock."""
    support = proof.get('training_support',{})
    reason = 'NO_UNIQUE_COMMON_RAW_TRAINING_WINDOWS'
    if conflicts:
        proof = {**proof,'contradictory_training_models':conflicts}
        reason = 'INCONSISTENT_RAW_TRAINING_CLOCKS'
    elif support.get('unique_training_points',0)>=3:
        reason = ('INSUFFICIENT_RAW_TRAINING_SPAN'
                  if support['unique_training_span_sec']<support['required_training_span_sec']
                  else 'NO_SUPPORTED_RAW_TRAINING_CLOCK')
    return dict(status='AMBIGUOUS' if conflicts else 'UNVERIFIABLE',reason=reason,proof=proof)


def _peak(source, reference, source_time, reference_hint, rate, radius, width,
          source_channel, reference_channel, band):
    sr = source.analysis_rate
    n = max(16, round(width*sr))
    relative = (np.arange(n)-(n-1)/2)/sr
    if source_time-width/2 < 0 or source_time+width/2 >= source.duration:
        return None
    data, origin = source.window(source_time-width/2,source_time+width/2,source_channel,band)
    template = np.interp((source_time+relative-origin)*sr,np.arange(len(data)),data)
    if np.sqrt(np.mean(template**2)) < _MIN_ENERGY:
        return None
    template -= template.mean()
    energy = float(np.sum(template**2))
    lo = max(rate*width/2,reference_hint-radius)
    hi = min(reference.duration-rate*width/2-1/sr,reference_hint+radius)
    if hi <= lo or energy < n*1e-12:
        return None
    data, origin = reference.window(lo-rate*width/2,hi+rate*width/2,reference_channel,band)
    count = int((hi-lo)*sr/rate)+1
    times = lo+rate*relative[0]+np.arange(count+n-1)*rate/sr
    sequence = np.interp((times-origin)*sr,np.arange(len(data)),data)
    cross = correlate(sequence,template,mode='valid',method='fft')
    sums = np.r_[0.,np.cumsum(sequence)]
    squares = np.r_[0.,np.cumsum(sequence**2)]
    power = squares[n:]-squares[:-n]-(sums[n:]-sums[:-n])**2/n
    physical = (squares[n:]-squares[:-n])/n
    valid = (power>max(1e-12,float(np.max(power))*1e-12)) & (physical>=_MIN_ENERGY**2)
    if not np.any(valid):
        return None
    scores = np.divide(cross,np.sqrt(np.maximum(energy*power,0.)),out=np.zeros_like(cross),where=valid)
    scores = np.clip(np.abs(scores),0.,1.)
    scores[~valid] = -1.
    index = int(np.argmax(scores))
    centers = lo+np.arange(count)*rate/sr
    # Exclude ONE physical main lobe, never a fixed +/-80 ms neighbourhood:
    # a piano partial can have nearly equal rivals every 2--4 ms. The nearest
    # local minima delimit the chosen lobe; every other lobe must compete.
    lobe_left=lobe_right=index
    while lobe_left>0 and scores[lobe_left-1]<=scores[lobe_left]+1e-12:
        lobe_left-=1
    while lobe_right<len(scores)-1 and scores[lobe_right+1]<=scores[lobe_right]+1e-12:
        lobe_right+=1
    outside = valid & ((np.arange(count)<lobe_left) | (np.arange(count)>lobe_right))
    second = float(np.max(scores[outside])) if outside.any() else float(scores[index])
    second_index = int(np.argmax(np.where(outside,scores,-np.inf))) if outside.any() else index
    far = valid & (abs(centers-centers[index])>.08)
    far_second = float(np.max(scores[far])) if far.any() else float(scores[index])
    fraction = 0.
    if 0<index<len(scores)-1:
        a,b,c = scores[index-1:index+2]
        denominator = a-2*b+c
        if denominator < -1e-12:
            fraction = float(np.clip(.5*(a-c)/denominator,-.5,.5))
    support_left=support_right=index
    while support_left>lobe_left and scores[support_left-1]>=scores[index]-.05:
        support_left-=1
    while support_right<lobe_right and scores[support_right+1]>=scores[index]-.05:
        support_right+=1
    peak_width = max(rate/sr,float(centers[support_right]-centers[support_left]))
    observed = float(lo+(index+fraction)*rate/sr)
    score,margin = float(scores[index]),float(scores[index]-second)
    return {'target_time':float(source_time),'reference_time':observed,
            'score':score,'margin':margin,'peak_width_sec':peak_width,
            'far_margin':float(score-far_second),'second_lobe_score':second,
            'second_lobe_reference_time':float(centers[second_index]),
            'second_lobe_separation_sec':float(centers[second_index]-centers[index]),
            'main_lobe_interval_sec':[float(centers[lobe_left]),float(centers[lobe_right])],
            'connected_peak_interval_sec':[float(centers[support_left]),float(centers[support_right])],
            'peak_uncertainty_sec':max(rate/sr,peak_width/2),
            'hit_boundary':bool(index==0 or index==len(scores)-1),
            'verified_peak':bool(score>=_MIN_SCORE and margin>=_MIN_MARGIN and 0<index<len(scores)-1)}


def _training_model(points, source_time, support):
    usable = [p for p in points if p is not None and p['verified_peak']]
    if len(usable)<3:
        return None
    best = None
    minimum = max(3,math.ceil(.6*len(usable)))
    for first,last in itertools.combinations(usable,2):
        span = last['target_time']-first['target_time']
        if abs(span)<support*.3:
            continue
        rate = (last['reference_time']-first['reference_time'])/span
        if not .92<=rate<=1.08:
            continue
        center = first['reference_time']+rate*(source_time-first['target_time'])
        selected = [p for p in usable if abs(p['reference_time']-(center+rate*(p['target_time']-source_time)))<=_RAW_CONSENSUS_SEC]
        if len(selected)<minimum or np.ptp([p['target_time'] for p in selected])<support*.45:
            continue
        x = np.array([p['target_time']-source_time for p in selected])
        y = np.array([p['reference_time'] for p in selected])
        rate,center = np.polyfit(x,y,1,w=[p['score'] for p in selected])
        if not .92<=rate<=1.08:
            continue
        residuals = y-(center+rate*x)
        error = float(max(abs(residuals)))
        if error>_RAW_CONSENSUS_SEC:
            continue
        peak_uncertainty = max(p['peak_uncertainty_sec'] for p in selected)
        contradictions = [p for p in usable if abs(p['reference_time']-(center+rate*(p['target_time']-source_time)))
                          > _RAW_CONSENSUS_SEC+p['peak_uncertainty_sec']]
        quality = (len(selected),float(np.median([p['score'] for p in selected])),
                   float(np.median([p['margin'] for p in selected])),-error)
        model = {'rate':float(rate),'reference_at_source':float(center),
                 'training_error_sec':error,'uncertainty_sec':max(error,peak_uncertainty),
                 'training_points':len(selected),'training_span_sec':float(np.ptp(x)),
                 'training_score':quality[1],'training_margin':quality[2],
                 'contradictory_training_points':len(contradictions)}
        if best is None or quality>best[0]:
            best = quality,model
    return None if best is None else best[1]


def _source_repeat(source, source_time, support, channel, band):
    data,origin = source.window(source_time-support/2,source_time+support/2,channel,band)
    first = max(0,round((source_time-support/2-origin)*source.analysis_rate))
    last = min(len(data),round((source_time+support/2-origin)*source.analysis_rate))
    values = np.asarray(data[first:last],dtype=float)
    count = len(values)
    if count<64:
        return False
    lo = round(max(.4,support/12)*source.analysis_rate)
    hi = min(count//2,round(support/2*source.analysis_rate))
    lags = np.arange(lo,hi+1)
    if not len(lags):
        return False
    cross = correlate(values,values,mode='full',method='fft')[count-1+lags]
    sums = np.r_[0.,np.cumsum(values)]
    squares = np.r_[0.,np.cumsum(values**2)]
    size = count-lags
    left_sum,right_sum = sums[count-lags],sums[count]-sums[lags]
    left_power = squares[count-lags]-left_sum**2/size
    right_power = squares[count]-squares[lags]-right_sum**2/size
    covariance = cross-left_sum*right_sum/size
    denominator = np.sqrt(np.maximum(left_power*right_power,0.))
    score = np.divide(abs(covariance),denominator,out=np.zeros_like(covariance),where=denominator>1e-12)
    # Apply the same uniqueness margin to repeats outside the narrow hint.
    return bool(np.max(score)>1-_MIN_MARGIN)


def _candidates(candidate_pairs, reference, source):
    high = min(5500.,reference.analysis_rate*.45)
    bands = {'wide':(80.,high),'low_mid':(150.,min(1500.,high)),'high':(1500.,high)}
    bands = {name:band for name,band in bands.items() if band[1]>band[0]+100}
    if candidate_pairs is None:
        return [(r,s,name,band) for r in range(reference.channels) for s in range(source.channels) for name,band in bands.items()]
    if isinstance(candidate_pairs,dict):
        candidate_pairs = [candidate_pairs]
    result = []
    for pair in candidate_pairs:
        if isinstance(pair,dict):
            r,s,name = pair.get('reference_channel'),pair.get('target_channel'),pair.get('band')
        elif isinstance(pair,(list,tuple)) and len(pair) in (2,3):
            r,s = pair[:2]
            name = pair[2] if len(pair)==3 else None
        else:
            raise ValueError('candidate_pairs must identify numeric physical channels and optional bands.')
        if (isinstance(r,bool) or isinstance(s,bool) or not isinstance(r,(int,np.integer))
                or not isinstance(s,(int,np.integer)) or not 0<=r<reference.channels or not 0<=s<source.channels):
            raise ValueError('Invalid physical channel in candidate_pairs.')
        names = list(bands) if name is None else [name]
        if any(n not in bands for n in names):
            raise ValueError('Unsupported raw observer band.')
        result.extend((int(r),int(s),n,bands[n]) for n in names)
    return list(dict.fromkeys(result))


def measure_raw_clock(reference_pcm, target_pcm, sample_rate, source_time, reference_hint,
                      rate_hint=1., search_radius_sec=.25, window_sec=12., candidate_pairs=None):
    """Measure SOURCE S -> REFERENCE R without consulting an output map.

    candidate_pairs may contain (reference_channel,target_channel[,band]) or
    equivalent dictionaries. It restricts TRAIN work, never bypasses evidence.
    No pair, band or rate is re-selected after seeing holdouts or the center.
    """
    if isinstance(sample_rate,bool) or int(sample_rate)!=sample_rate or sample_rate<4000:
        raise ValueError('PCM sample rate must be an integer of at least 4000 Hz.')
    sample_rate = int(sample_rate)
    parameters = [source_time,reference_hint,rate_hint,search_radius_sec,window_sec]
    if not all(math.isfinite(float(v)) for v in parameters) or not 0<search_radius_sec<=30 or not 3<=window_sec<=30:
        raise ValueError('Finite local raw observer times, radius and support are required.')
    source_time,reference_hint,rate_hint = float(source_time),float(reference_hint),float(rate_hint)
    result = {'status':'UNVERIFIABLE','target_time':source_time,'reference_time':None,
              'rate':None,'offset':None,'uncertainty_sec':None,'score':0.,'margin':0.,
              'frozen_pair_band':None,'proof':{},'evidence_kind':'raw_pcm_clock',
              'reason':'Insufficient independent common raw PCM.'}
    if not .92<=rate_hint<=1.08:
        return {**result,'reason':'RATE_HINT_OUTSIDE_RAW_CLOCK_RANGE'}
    reference,source = _Audio(reference_pcm,sample_rate),_Audio(target_pcm,sample_rate)
    candidates = _candidates(candidate_pairs,reference,source)
    width = min(.4,window_sec/15)
    protocol = measurement_protocol(source_time,reference_hint,rate_hint,window_sec,search_radius_sec,
                                    width,sample_rate,source.duration,reference.duration)
    result['proof']['measurement_protocol'] = protocol
    if not protocol['event_measurements_disjoint']:
        return {**result,'reason':'RAW_EVENT_MEASUREMENT_FOOTPRINTS_OVERLAP'}
    train_times = source_time+window_sec*_TRAIN_FRACTIONS
    hold_times = source_time+window_sec*_HOLD_FRACTIONS
    proposals = []
    conflicts = []
    diagnostic = None
    for rc,tc,name,band in candidates:
        records = [_peak(source,reference,float(s),reference_hint+rate_hint*(s-source_time),rate_hint,
                         search_radius_sec,width,tc,rc,band) for s in train_times]
        model = _training_model(records,source_time,window_sec)
        usable = [r for r in records if r is not None and r['verified_peak']]
        measured = [r for r in records if r is not None]
        quality = (len(usable),sum(r['score']>=_MIN_SCORE for r in measured),
                   float(np.median([r['score'] for r in measured])) if measured else 0.)
        if diagnostic is None or quality>diagnostic[0]:
            diagnostic = (quality,{'training':records,'training_source_times':train_times.tolist(),
                'training_diagnostic_pair_band':{'reference_channel':rc,'target_channel':tc,'band':name,
                                                  'frequency_range_hz':list(band)},
                'source_time_fixed':source_time,'reference_hint_independent':reference_hint,
                'measurement_protocol':protocol,
                'training_support':_training_support(records,model,window_sec)})
        if model is None:
            # Passing three local peak gates does not establish a clock when
            # their temporal support is too short. No fitted opposing clock
            # exists here, so this is missing evidence, not a global veto.
            continue
        if model['contradictory_training_points']:
            conflicts.append({'training_model':model,'training':records,
                              'reference_channel':rc,'target_channel':tc,'band':name})
            continue
        proposals.append((model,rc,tc,name,band,records))
    if not proposals:
        proof = {'measurement_protocol':protocol} if diagnostic is None else diagnostic[1]
        return {**result,**_training_failure(proof,conflicts)}
    proposals.sort(key=lambda p:(p[0]['training_points'],p[0]['training_score'],p[0]['training_margin']),reverse=True)
    model,rc,tc,name,band,training = proposals[0]
    frozen = {'reference_channel':rc,'target_channel':tc,'band':name,
              'frequency_range_hz':list(band),'analysis_sample_rate':source.analysis_rate}
    result['frozen_pair_band'] = frozen
    result['proof'] = {'training':training,'training_model':model,'source_time_fixed':source_time,
                       'training_source_times':train_times.tolist(),
                       'reference_hint_independent':reference_hint,'window_sec':window_sec,
                       'template_window_sec':width,'pair_and_band_selected_on':'TRAIN_ONLY',
                       'measurement_protocol':protocol}
    for rival,*_ in proposals[1:]:
        tolerance = model['uncertainty_sec']+rival['uncertainty_sec']+_RAW_CONSENSUS_SEC
        disagreement = abs(rival['reference_at_source']-model['reference_at_source'])+window_sec/2*abs(rival['rate']-model['rate'])
        if rival['training_points']>=model['training_points'] and rival['training_score']>=model['training_score']-.05 and disagreement>tolerance:
            return {**result,'status':'AMBIGUOUS','reason':'PHYSICAL_TRAINING_PROPOSALS_DISAGREE'}
    holds=[]
    for s in hold_times:
        row = _peak(source,reference,float(s),reference_hint+rate_hint*(s-source_time),model['rate'],
                    search_radius_sec,width,tc,rc,band)
        if row is None:
            holds.append({'target_time':float(s),'verified':False,'reason':'NO_ENERGETIC_RAW_EVENT'})
            continue
        expected = model['reference_at_source']+model['rate']*(s-source_time)
        row['prediction_error_sec'] = row['reference_time']-expected
        allowance = model['uncertainty_sec']+row['peak_uncertainty_sec']+1/source.analysis_rate
        row['prediction_tolerance_sec'] = allowance
        row['verified'] = bool(row['verified_peak'] and abs(row['prediction_error_sec'])<=allowance)
        if row['verified']:
            back = _peak(reference,source,row['reference_time'],float(s),1/model['rate'],
                         search_radius_sec/model['rate'],width,rc,tc,band)
            tolerance = max(2/sample_rate,row['peak_uncertainty_sec']/model['rate']
                            +(0. if back is None else back['peak_uncertainty_sec']))
            error = None if back is None else back['reference_time']-s
            row.update(inverse=back,inverse_error_sec=error,inverse_tolerance_sec=tolerance)
            row['verified'] = bool(back is not None and back['verified_peak'] and abs(error)<=tolerance)
        holds.append(row)
    result['proof']['holdouts'] = holds
    center = holds[1]
    result['proof']['central_event'] = center
    if 'score' in center:
        result.update(score=float(center['score']),margin=float(center['margin']))
    if not center['verified']:
        contradictory = center.get('verified_peak',False) and abs(center.get('prediction_error_sec',0.))>center.get('prediction_tolerance_sec',float('inf'))
        return {**result,'status':'AMBIGUOUS' if contradictory else 'UNVERIFIABLE',
                'reason':'CENTRAL_EVENT_CONTRADICTS_NEIGHBOR_CLOCK' if contradictory else 'CENTRAL_EVENT_NOT_DIRECTLY_VERIFIED'}
    accepted = [h for h in holds if h['verified']]
    noncentral = [h for h in accepted if h is not center]
    if len(noncentral)<2 or np.ptp([h['target_time'] for h in accepted])<window_sec*.25:
        return {**result,'reason':'INSUFFICIENT_DISJOINT_FORWARD_INVERSE_HOLDOUTS'}
    bad = [h for h in holds if h.get('verified_peak') and abs(h.get('prediction_error_sec',0.))
           >max(_RAW_CONSENSUS_SEC,h.get('prediction_tolerance_sec',0.))]
    if bad:
        return {**result,'status':'AMBIGUOUS','reason':'STRONG_HOLDOUTS_CONTRADICT_ONE_AFFINE_CLOCK'}
    result['proof']['post_validation_uniqueness_veto'] = dict(
        reads_full_source_context=True,adds_independent_evidence=False,retunes_model=False)
    if _source_repeat(source,source_time,window_sec,tc,band):
        return {**result,'status':'AMBIGUOUS','reason':'REPEATING_SOURCE_WINDOW_IS_NOT_A_UNIQUE_CLOCK'}
    uncertainty = max(1/source.analysis_rate,model['uncertainty_sec'],
                      max(abs(h['prediction_error_sec']) for h in accepted),
                      max(h['peak_uncertainty_sec'] for h in accepted),
                      max(abs(h['inverse_error_sec'])*model['rate'] for h in accepted))
    observed = center['reference_time']
    return {**result,'status':'CONFIRMED','reason':'CENTRAL_RAW_EVENT_AND_DISJOINT_AFFINE_HOLDOUTS_VERIFIED',
            'reference_time':observed,'rate':model['rate'],'offset':observed-source_time,
            'uncertainty_sec':float(uncertainty),
            'rate_uncertainty':float(2*uncertainty/max(model['training_span_sec'],1e-9)),
            'score':float(min(model['training_score'],np.median([h['score'] for h in accepted]),center['score'])),
            'margin':float(min(model['training_margin'],np.median([h['margin'] for h in accepted]),center['margin'])),
            'reference_interval_sec':[observed-uncertainty,observed+uncertainty],
            'uncertainty_basis':'observed affine/holdout/reverse deviations and raw peak support; not sample-exact confidence'}
