"""Conservative raw-PCM evidence for ONE transition between stable clocks.

Each clock is a dict with ``rate`` and ``offset``: array-local reference time
``r = rate * s + offset``. Optional ``source_origin_sec`` and
``reference_origin_sec`` locate the two arrays on their absolute clocks; both
clock dictionaries must declare the same origins. ``source_bracket`` and all
returned endpoint intervals use those absolute clocks.
Optional clock ``uncertainty_sec`` is measured on the reference clock. The
reported uncertainty also retains analysis resolution and observed raw errors;
it is an evidence scale, not a claim of physical sample-exact confidence.

The routine proposes intervals, never renders, fades, or invents a cut point.
Physical channels and a frequency range are selected on outer training audio;
disjoint forward/inverse holdouts must independently confirm both clocks.
Only two frozen clock hypotheses are compared inside the transition bracket.
"""
from __future__ import annotations

from collections import OrderedDict
import math

import numpy as np
from scipy.signal import butter, correlate, resample_poly, sosfiltfilt


_MIN_SCORE = .55
_MIN_MARGIN = .08
_MIN_ENERGY = 1e-5
_WINDOW_SEC = .4
_OUTER_SUPPORT_SEC = 12.


def _clock(value):
    if not isinstance(value, dict):
        raise ValueError('Clocks must identify rate, offset, and array origins.')
    try:
        result = {key: float(value.get(key, default)) for key, default in (
            ('rate', float('nan')), ('offset', float('nan')),
            ('source_origin_sec', 0.), ('reference_origin_sec', 0.), ('uncertainty_sec', 0.))}
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Clock parameters must be finite numbers.') from error
    if (not all(math.isfinite(v) for v in result.values())
            or not .75 <= result['rate'] <= 1.25 or result['uncertainty_sec'] < 0):
        raise ValueError('Invalid clock parameters.')
    return result


class _Audio:
    """Small filtered windows from an array or memmap; no full-film float copy."""
    def __init__(self, data, rate):
        array = np.asarray(data)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2 or array.shape[0] < 2 or not 1 <= array.shape[1] <= 32:
            raise ValueError('PCM must have shape [samples, physical channels].')
        if array.dtype.kind not in 'fiu':
            raise ValueError('PCM must be numeric.')
        self.data, self.rate = array, rate
        self.analysis_rate = min(rate, 12000)
        self.duration = len(array) / rate
        self.channels = array.shape[1]
        self._windows = OrderedDict()
        if array.dtype.kind in 'iu':
            self.scale = float(2 ** (8 * array.dtype.itemsize - 1))
            self.bias = self.scale if array.dtype.kind == 'u' else 0.
        else:
            self.scale, self.bias = 1., 0.

    def window(self, begin, end, channel, band):
        key=(begin,end,channel,band)
        if key in self._windows:
            result=self._windows.pop(key)
            self._windows[key]=result
            return result
        margin = .25
        first = max(0, math.floor((begin-margin)*self.rate))
        last = min(len(self.data), math.ceil((end+margin)*self.rate))
        if last <= first:
            return np.empty(0), 0.
        values = (np.asarray(self.data[first:last, channel], dtype=np.float64)-self.bias)/self.scale
        if not np.isfinite(values).all():
            raise ValueError('Non-finite PCM data.')
        divisor = math.gcd(self.rate, self.analysis_rate)
        if self.rate != self.analysis_rate:
            values = resample_poly(values, self.analysis_rate//divisor, self.rate//divisor)
        lo, hi = band
        values = sosfiltfilt(butter(4, [lo, hi], btype='bandpass', fs=self.analysis_rate, output='sos'), values)
        result=values, first/self.rate
        self._windows[key]=result
        if len(self._windows)>8:
            self._windows.popitem(last=False)
        return result

    def max_abs(self, begin, end):
        first = max(0, math.floor(begin*self.rate))
        last = min(len(self.data), math.ceil(end*self.rate))
        if first >= last:
            return float('inf')
        # Bound temporary conversion even when the allowed interval is broad.
        level = 0.
        for start in range(first, last, 16384):
            block = (np.asarray(self.data[start:min(last,start+16384)], dtype=float)-self.bias)/self.scale
            if not np.isfinite(block).all():
                raise ValueError('Non-finite PCM data.')
            level = max(level, float(np.max(np.abs(block))))
        return level


def _interpolate(window, origin, rate, times):
    return np.interp((np.asarray(times)-origin)*rate, np.arange(len(window)), window, left=0., right=0.)


def _measure(template_audio, search_audio, query, expected, rate, template_channel,
             search_channel, band, radius, width=_WINDOW_SEC):
    sr = template_audio.analysis_rate
    half = width/2
    if query-half < 0 or query+half >= template_audio.duration:
        return None
    count = max(16, round(width*sr))
    relative = (np.arange(count)-(count-1)/2)/sr
    data, origin = template_audio.window(query-half, query+half, template_channel, band)
    if len(data) < 16:
        return None
    template = _interpolate(data, origin, sr, query+relative)
    if np.sqrt(np.mean(template**2)) < _MIN_ENERGY:
        return None
    template -= template.mean()
    energy = float(np.sum(template**2))
    lo = max(rate*half, expected-radius)
    hi = min(search_audio.duration-rate*half-1/sr, expected+radius)
    if hi <= lo or energy < count*1e-12:
        return None
    data, origin = search_audio.window(lo-rate*half, hi+rate*half, search_channel, band)
    candidates = int((hi-lo)/(rate/sr))+1
    grid = lo+rate*relative[0]+np.arange(candidates+count-1)*rate/sr
    sequence = _interpolate(data, origin, sr, grid)
    cross = correlate(sequence, template, mode='valid', method='fft')
    sums = np.r_[0., np.cumsum(sequence)]
    squares = np.r_[0., np.cumsum(sequence**2)]
    power = squares[count:]-squares[:-count]-(sums[count:]-sums[:-count])**2/count
    rolling_energy = (squares[count:]-squares[:-count])/count
    valid = ((power > max(1e-12, float(np.max(power))*1e-12))
             & (rolling_energy >= _MIN_ENERGY**2))
    if not np.any(valid):
        return None
    scores = np.divide(cross, np.sqrt(np.maximum(energy*power, 0.)),
                       out=np.zeros_like(cross), where=valid)
    scores = np.clip(np.abs(scores), 0., 1.)
    scores[~valid] = -1.
    index = int(np.argmax(scores))
    outside = valid & (np.abs(np.arange(len(scores))-index)*rate/sr > .08)
    second = float(np.max(scores[outside])) if outside.any() else float(scores[index])
    fraction = 0.
    if 0 < index < len(scores)-1:
        a, b, c = scores[index-1:index+2]
        denominator = a-2*b+c
        if denominator < -1e-12:
            fraction = float(np.clip(.5*(a-c)/denominator, -.5, .5))
    measured = lo+(index+fraction)*rate/sr
    score, margin = float(scores[index]), float(scores[index]-second)
    return {'query_time': float(query), 'matched_time': float(measured), 'score': score,
            'margin': margin, 'expected_time': float(expected),
            'error_sec': float(measured-expected),
            'verified': bool(score >= _MIN_SCORE and margin >= _MIN_MARGIN
                             and index > 0 and index < len(scores)-1)}


def _schedule(source, reference, bracket, clock, side):
    lo, hi = bracket
    if side == 'left':
        begin, end = max(.5, lo-_OUTER_SUPPORT_SEC), lo-.6
    else:
        begin, end = hi+.6, min(source.duration-.5, hi+_OUTER_SUPPORT_SEC)
    if end-begin < 3.:
        return [], []
    spacing = max(.5,_WINDOW_SEC*max(clock['rate'],1/clock['rate'])+.05)
    number = min(24, math.floor((end-begin)/spacing)+1)
    points = np.linspace(begin, end, number)
    points = [float(s) for s in points if .5 <= clock['rate']*s+clock['offset'] <= reference.duration-.5]
    return points[::2], points[1::2]


def _proof(source, reference, clock, times, selection, band, radius, inverse=False):
    rc, tc = selection
    rows = []
    tolerance = max(.012, 3*clock['uncertainty_sec'])
    for s in times:
        expected = clock['rate']*s+clock['offset']
        row = _measure(source, reference, s, expected, clock['rate'], tc, rc, band, radius)
        if row is None:
            rows.append({'source_time':s,'query_time':s,'matched_time':None,
                         'expected_time':float(expected),'error_sec':None,
                         'score':0.,'margin':0.,'verified':False,
                         'reason':'NO_ENERGETIC_TEMPLATE_OR_SEARCH_WINDOW'})
            continue
        row['source_time'] = s
        row['verified'] = bool(row['verified'] and abs(row['error_sec']) <= tolerance)
        if inverse and row['verified']:
            back = _measure(reference, source, row['matched_time'], s, 1/clock['rate'], rc, tc, band, radius)
            roundtrip = None if back is None else back['matched_time']-s
            row['inverse'] = back
            row['roundtrip_error_sec'] = roundtrip
            row['verified'] = bool(back is not None and back['verified'] and abs(roundtrip) <= tolerance/clock['rate'])
        rows.append(row)
    return rows


def _strong(rows, minimum):
    verified = [r for r in rows if r['verified']]
    return (len(verified) >= minimum and
            np.ptp([r['source_time'] for r in verified]) >= 1.5 and
            len(verified)/max(1,len(rows)) >= .5)


def _unverified(reason, **evidence):
    return {'status': 'UNVERIFIED_TRANSITION', 'reason': reason,
            'boundary_interval': None, 'boundary_point': None, **evidence}


def _score_hypothesis(common, other, query, width, rate, offset, common_channel,
                      other_channel, band, uncertainty):
    # This radius is the already measured clock uncertainty, not a new broad
    # search for an unrelated musical note. It never becomes a new time map.
    return _measure(common, other, query, rate*query+offset, rate, common_channel,
                    other_channel, band, max(uncertainty, 1/common.analysis_rate), width)


def _gap_intervals(axis, interval, left, right, uncertainty):
    lo, hi = interval
    s0, r0 = left['source_origin_sec'], left['reference_origin_sec']
    if axis == 'reference':
        before = [(x-left['offset'])/left['rate']+s0 for x in (lo,hi)]
        after = [(x-right['offset'])/right['rate']+s0 for x in (lo,hi)]
        durations = np.asarray(after)-before
        left_error, right_error = uncertainty/left['rate'], uncertainty/right['rate']
        before = [before[0]-left_error,before[1]+left_error]
        after = [after[0]-right_error,after[1]+right_error]
        reference = [lo+r0, hi+r0]
        return ({'start_interval': before, 'end_interval': after,
                 'duration_interval': [max(0.,float(min(durations)-left_error-right_error)),
                                       float(max(durations)+left_error+right_error)]},
                {'start_interval': reference, 'end_interval': reference, 'duration_interval': [0.,0.]})
    before = [left['rate']*x+left['offset']+r0 for x in (lo,hi)]
    after = [right['rate']*x+right['offset']+r0 for x in (lo,hi)]
    durations = np.asarray(after)-before
    before = [before[0]-uncertainty,before[1]+uncertainty]
    after = [after[0]-uncertainty,after[1]+uncertainty]
    source = [lo+s0, hi+s0]
    return ({'start_interval': source, 'end_interval': source, 'duration_interval': [0.,0.]},
            {'start_interval': before, 'end_interval': after,
             'duration_interval': [max(0.,float(min(durations)-2*uncertainty)),
                                   float(max(durations)+2*uncertainty)]})


def refine_edit_boundary(reference_pcm, target_pcm, sample_rate, left_clock, right_clock,
                         source_bracket, channel_selection=None):
    """Return a proved edit interval or an explicit unverified transition.

    ``channel_selection`` may restrict selection with reference_channel,
    target_channel and/or band (wide/low_mid/high); it never bypasses proof.
    All TRAIN/HOLDOUT windows are outside the supplied source bracket.
    """
    if isinstance(sample_rate, bool) or int(sample_rate) != sample_rate or sample_rate < 4000:
        raise ValueError('A native PCM sample rate of at least 4000 Hz is required.')
    sample_rate = int(sample_rate)
    left, right = _clock(left_clock), _clock(right_clock)
    for key in ('source_origin_sec','reference_origin_sec'):
        if left[key] != right[key]:
            raise ValueError('Both clocks must describe the same input array origins.')
    bracket = np.asarray(source_bracket, dtype=float)
    if bracket.shape != (2,) or not np.isfinite(bracket).all() or bracket[1] <= bracket[0]:
        raise ValueError('source_bracket must be a finite increasing absolute source interval.')
    bracket = bracket-left['source_origin_sec']
    reference, source = _Audio(reference_pcm,sample_rate), _Audio(target_pcm,sample_rate)
    if bracket[0] < 0 or bracket[1] > source.duration:
        raise ValueError('The source bracket lies outside the target PCM array.')
    if np.ptp(bracket) > 60.:
        return _unverified('BRACKET_TOO_WIDE_FOR_ONE_TRANSITION')
    differences = [(right['rate']-left['rate'])*s+right['offset']-left['offset'] for s in bracket]
    min_jump = max(2/sample_rate, 2*(left['uncertainty_sec']+right['uncertainty_sec']))
    if max(abs(x) for x in differences) <= min_jump:
        return _unverified('NO_RESOLVABLE_CLOCK_DISCONTINUITY')
    if differences[0]*differences[1] <= 0:
        return _unverified('CLOCKS_CROSS_INSIDE_BRACKET')
    direction = 'SOURCE_EXTRA' if differences[0] < 0 else 'REFERENCE_EXTRA'
    band_options = {'wide': (80.,min(5500.,reference.analysis_rate*.45)),
                    'low_mid': (150.,min(1500.,reference.analysis_rate*.45)),
                    'high': (1500.,min(5500.,reference.analysis_rate*.45))}
    band_options = {k:v for k,v in band_options.items() if v[1]>v[0]+100}
    selection = channel_selection or {}
    if not isinstance(selection, dict):
        raise ValueError('channel_selection must identify physical channels and a named band.')
    rcs = [selection['reference_channel']] if 'reference_channel' in selection else range(reference.channels)
    tcs = [selection['target_channel']] if 'target_channel' in selection else range(source.channels)
    for indices,count in ((rcs,reference.channels),(tcs,source.channels)):
        if any(isinstance(i,bool) or not isinstance(i,(int,np.integer)) or not 0<=i<count for i in indices):
            raise ValueError('Invalid physical channel selection.')
    if 'band' in selection:
        if selection['band'] not in band_options:
            raise ValueError('Unavailable frequency band.')
        band_options = {selection['band']:band_options[selection['band']]}
    schedules = {side:_schedule(source,reference,bracket,clock,side)
                 for side,clock in (('left',left),('right',right))}
    if any(len(train)<3 or len(hold)<2 for train,hold in schedules.values()):
        return _unverified('INSUFFICIENT_OUTER_TRAIN_AND_HOLDOUT_AUDIO')
    radius = min(10.,max(1.5,2*max(abs(x) for x in differences)+.5))
    candidates = []
    diagnostics = []
    for name,band in band_options.items():
        for rc in rcs:
            for tc in tcs:
                training = {side:_proof(source,reference,clock,schedules[side][0],(rc,tc),band,radius)
                            for side,clock in (('left',left),('right',right))}
                diagnostics.append({'reference_channel':int(rc),'target_channel':int(tc),'band':name,
                    'sides':{side:{'verified':sum(r['verified'] for r in rows),'scheduled':len(rows)}
                             for side,rows in training.items()}})
                if all(_strong(rows,3) for rows in training.values()):
                    quality = min(float(np.median([r['score']*r['margin'] for r in rows if r['verified']]))
                                  for rows in training.values())
                    candidates.append((quality,rc,tc,name,band,training))
    if not candidates:
        diagnostics.sort(key=lambda row:(min(s['verified'] for s in row['sides'].values()),
                                        sum(s['verified'] for s in row['sides'].values())),reverse=True)
        return _unverified('NO_UNIQUE_COMMON_RAW_AUDIO_ON_BOTH_TRAINING_SIDES',training_diagnostics=diagnostics[:3])
    _,rc,tc,name,band,training = max(candidates,key=lambda x:x[0])
    holds = {side:_proof(source,reference,clock,schedules[side][1],(rc,tc),band,radius,inverse=True)
             for side,clock in (('left',left),('right',right))}
    frozen = {'reference_channel':int(rc),'target_channel':int(tc),'band':name,
              'frequency_range_hz':list(band),'analysis_sample_rate':reference.analysis_rate}
    verified_sides = {side:{'training':training[side],'holdouts':holds[side],
                            'verified':_strong(holds[side],2)} for side in ('left','right')}
    evidence = {'direction':direction,'frozen_pair_band':frozen,'verified_sides':verified_sides,
                'clock_convention':'array-local r=rate*s+offset; returned intervals use declared absolute origins',
                'left_clock':left,'right_clock':right}
    if not all(v['verified'] for v in verified_sides.values()):
        return _unverified('INDEPENDENT_FORWARD_INVERSE_HOLDOUT_FAILED',**evidence)
    measured_errors = [abs(r['error_sec']) for rows in [*training.values(),*holds.values()]
                       for r in rows if r['verified']]
    uncertainty = max(1/reference.analysis_rate,float(np.quantile(measured_errors,.95)),
                      left['uncertainty_sec'],right['uncertainty_sec'])
    if min(abs(x) for x in differences) <= 2*uncertainty:
        return _unverified('CLOCK_CHANGE_SMALLER_THAN_MEASURED_UNCERTAINTY',
                           uncertainty_sec=uncertainty,**evidence)
    if direction == 'SOURCE_EXTRA':
        axis='reference';common,other=reference,source;cc,oc=rc,tc
        hypotheses=[(1/c['rate'],-c['offset']/c['rate'],uncertainty/c['rate']) for c in (left,right)]
        common_uncertainty=uncertainty
        interval=[max(c['rate']*bracket[0]+c['offset'] for c in (left,right)),
                  min(c['rate']*bracket[1]+c['offset'] for c in (left,right))]
    else:
        axis='source';common,other=source,reference;cc,oc=tc,rc
        hypotheses=[(c['rate'],c['offset'],uncertainty) for c in (left,right)]
        common_uncertainty=uncertainty/min(left['rate'],right['rate'])
        interval=bracket.tolist()
    interval=[max(0.,interval[0]),min(common.duration,interval[1])]
    if interval[1] <= interval[0]:
        return _unverified('BRACKET_INCOMPATIBLE_WITH_PROVED_CLOCKS',**evidence)
    source_error=uncertainty/min(left['rate'],right['rate'])
    source_coverage = [bracket[0]-source_error,bracket[1]+source_error]
    reference_coverage = [min(left['rate']*bracket[0]+left['offset'],right['rate']*bracket[0]+right['offset'])-uncertainty,
                          max(left['rate']*bracket[1]+left['offset'],right['rate']*bracket[1]+right['offset'])+uncertainty]
    digital_silence = (source.max_abs(*source_coverage)==0. and reference.max_abs(*reference_coverage)==0.)
    footprints = []
    if not digital_silence:
        intervals=[]
        for width in (.04,.08,.16):
            begin=max(interval[0],width/2);end=min(interval[1],common.duration-width/2)
            step=max(.002,(end-begin)/1000)
            if end<=begin:
                continue
            before=[];after=[];ambiguous=0
            for q in np.arange(begin,end+step*.1,step):
                scores=[_score_hypothesis(common,other,float(q),width,a,b,cc,oc,band,u)
                        for a,b,u in hypotheses]
                if any(s is None for s in scores):
                    continue
                a,b=[s['score'] for s in scores]
                if a>=.65 and a-b>=.15:
                    before.append(float(q))
                elif b>=.65 and b-a>=.15:
                    after.append(float(q))
                else:
                    ambiguous+=1
            record={'window_sec':width,'before_windows':len(before),'after_windows':len(after),
                    'ambiguous_windows':ambiguous}
            if before and after:
                bounds=[max(before)-width/2-common_uncertainty,min(after)+width/2+common_uncertainty]
                record['interval_local_sec']=bounds
                if bounds[0]>bounds[1]:
                    return _unverified('CONTRADICTORY_BOUNDARY_EVIDENCE',uncertainty_sec=uncertainty,
                                       multiscale_footprints=footprints+[record],**evidence)
                intervals.append(bounds)
            footprints.append(record)
        if len(intervals)<2:
            return _unverified('BOUNDARY_NOT_LOCALIZED_BY_MULTISCALE_RAW_EVIDENCE',
                               uncertainty_sec=uncertainty,multiscale_footprints=footprints,**evidence)
        interval=[max(interval[0],max(i[0] for i in intervals)),min(interval[1],min(i[1] for i in intervals))]
        if interval[0]>interval[1]:
            return _unverified('MULTISCALE_BOUNDARY_INTERVALS_DISAGREE',uncertainty_sec=uncertainty,
                               multiscale_footprints=footprints,**evidence)
    source_gap,reference_gap=_gap_intervals(axis,interval,left,right,uncertainty)
    origin=left['reference_origin_sec'] if axis=='reference' else left['source_origin_sec']
    boundary={'axis':axis,'start_sec':interval[0]+origin,'end_sec':interval[1]+origin,
              'width_sec':interval[1]-interval[0]}
    # A deterministic endpoint is allowed only when all admissible placements
    # are mathematically output-equivalent digital silence in every channel.
    point=({'time_sec':boundary['start_sec'],'axis':axis,'basis':'digital_silence_output_equivalence',
            'maximum_sample_difference':0.,
            'scope':'all admissible placements under the supplied clock hypotheses'} if digital_silence else None)
    return {'status':'VERIFIED_EDIT_INTERVAL','reason':'BOTH_CLOCKS_AND_BOUNDARY_INTERVAL_VERIFIED',
            'boundary_interval':boundary,'boundary_point':point,'source_gap':source_gap,
            'reference_gap':reference_gap,'uncertainty_sec':uncertainty,
            'uncertainty_axis':'reference','boundary_clock_uncertainty_sec':common_uncertainty,
            'digital_silence_output_equivalence':digital_silence,
            'multiscale_footprints':footprints,'requires_boundary_review':point is None,**evidence}
