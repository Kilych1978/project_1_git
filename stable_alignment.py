"""Connect source-only stable-clock proposals to the established terminal shell.

An accepted proposal contains one affine clock, independent source verification
and an exact sampling plan. Regional onset evidence retains its coarse scope
and cannot override known raw PCM events. Source-event and actual-written-file
guards still apply. Ambiguous montage proposals remain diagnostics.
"""
from __future__ import annotations

import json
import copy
import math
from pathlib import Path

import numpy as np


def _finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def protect_raw_events(regional, raw, source_duration, reference_duration):
    """A coarser detector cannot overrule an already measured PCM event.

    This is a veto on a frozen candidate, not a refit with old verification
    observations. Missing PCM evidence stays unknown; actual-output and native
    musical checks remain mandatory after this source-only comparison.
    """
    from clock_plan import clock_map_reference_at, time_map_from_clock_plan
    plan = regional.get('plan_candidate')
    audit = dict(passed=False, applied=plan is not None, checked_events=0,
                 contradictions=[], positive_raw_conflict_ids=list(
                     (raw.get('eligibility') or {}).get('positive_raw_conflict_ids', [])),
                 raw_evidence_used_for='VETO_ONLY; candidate not refitted',
                 render_authorized=False)
    if plan is None:
        audit['reason'] = 'NO_REGIONAL_PLAN_CANDIDATE'
        return audit
    try:
        mapping = time_map_from_clock_plan(plan)
        if (len(mapping.pieces) != 1
                or abs(float(plan['source_duration_sec'])-float(source_duration)) > .001
                or abs(float(plan['reference_duration_sec'])-float(reference_duration)) > .001):
            raise ValueError('The independently verified candidate must describe one complete source clock.')
    except (ValueError, TypeError, KeyError) as error:
        audit['reason'] = 'REGIONAL_PLAN_GEOMETRY_INVALID'
        audit['error'] = str(error)
        return audit
    for event in raw.get('raw_observations', []):
        if event.get('status') != 'CONFIRMED':
            continue
        source = _finite(event.get('source_event_time', event.get('target_time')))
        reference = _finite(event.get('reference_time'))
        uncertainty = _finite(event.get('uncertainty_sec'))
        audit['checked_events'] += 1
        record = dict(id=event.get('id'), source_time=source, reference_time=reference)
        if (source is None or reference is None or uncertainty is None or uncertainty <= 0
                or event.get('source_event_known') is False):
            audit['contradictions'].append({**record, 'reason':'MALFORMED_CONFIRMED_RAW_EVENT'})
            continue
        predicted = float(clock_map_reference_at(mapping, np.array([source]), reference_duration)[0])
        if not math.isfinite(predicted):
            audit['contradictions'].append({**record, 'reason':'CONFIRMED_RAW_SOURCE_EVENT_OMITTED'})
            continue
        error, before = abs(predicted-reference), abs(reference-source)
        # Do not add the coarser onset uncertainty to the PCM allowance: doing
        # so would permit a measurable small PCM error to become a larger one.
        tolerance = .0015 + 2*uncertainty
        if error > tolerance or error > before+tolerance:
            audit['contradictions'].append({**record, 'reason':'COARSE_CLOCK_CONTRADICTS_KNOWN_RAW_EVENT',
                'predicted_reference_time':predicted, 'after_error_sec':error,
                'before_error_sec':before, 'tolerance_sec':tolerance})
    audit['passed'] = not audit['positive_raw_conflict_ids'] and not audit['contradictions']
    audit['reason'] = ('CONFIRMED_RAW_EVENTS_PRESERVED' if audit['passed']
                       else 'KNOWN_RAW_EVIDENCE_VETOES_COARSE_CLOCK')
    return audit


def _combine_source_proposals(raw, regional, source_duration, reference_duration):
    """Keep raw proof intact; a regional candidate carries its own scope."""
    guard = protect_raw_events(regional, raw, source_duration, reference_duration)
    result = copy.deepcopy(raw)
    result.update(proposal_basis='RAW_PCM', regional_clock_report=regional,
                  regional_raw_protection=guard)
    if regional.get('plan_candidate') is None:
        return result
    if not (regional.get('eligibility') or {}).get('eligible') or not guard['passed']:
        result['regional_clock_report'] = copy.deepcopy(regional)
        result['regional_clock_report']['rejected_plan_candidate'] = result['regional_clock_report'].pop('plan_candidate')
        result['regional_clock_report']['plan_candidate'] = None
        result['regional_clock_report']['raw_protection_veto'] = not guard['passed']
        return result
    result = copy.deepcopy(regional)
    result.update(raw_clock_report=raw, regional_raw_protection=guard,
                  proposal_basis='REGIONAL_SOURCE_ONSETS', raw_clock_proven=False,
                  raw_observations=copy.deepcopy(raw.get('raw_observations', [])),
                  render_authorized=False, actual_output_verified=False)
    result['plan_candidate']['source_clock_basis'] = 'INDEPENDENT_REGIONAL_COARSE_CLOCK'
    result['plan_candidate']['raw_clock_proven'] = False
    return result


def _attempt_regional(raw, observe, source_duration, reference_duration):
    """A failed optional detector must not erase previous source evidence."""
    try:
        regional = observe()
        return _combine_source_proposals(raw, regional, source_duration, reference_duration)
    except Exception as error:
        result = copy.deepcopy(raw)
        result['regional_clock_report'] = dict(status='UNVERIFIED', plan_candidate=None,
            reason='REGIONAL_OBSERVER_UNAVAILABLE', error_type=type(error).__name__,
            error=str(error), render_authorized=False)
        return result


def _classic_seeds(alignment, duration):
    from coarse_clock import fit_global_clock
    rows = [row for row in alignment.get('local_results', [])
            if row.get('offset') is not None
            and float(row.get('correlation', 0.)) >= .65
            and float(row.get('margin', 0.)) >= .025]
    hint = fit_global_clock(rows, duration)
    return [dict(status='CONFIRMED', target_time=float(row['target_time']),
                 reference_time=float(row['target_time'] + row['offset']),
                 offset=float(row['offset']), rate=float((hint or {}).get('rate', 1.)),
                 reference_view='c0', target_view='c0', correlation=row['correlation'])
            for row in rows]


def prepare_stable_alignment(analysis, alignment, selected, output_dir, progress):
    """Return a proposal report; failure creates no audio and grants no clock."""
    from stable_coarse_proposal import propose_stable_coarse, propose_stable_coarse_from_banks
    from regional_clock_proposal import propose_regional_clocks, propose_regional_clocks_from_banks

    opened = []
    try:
        evidence = analysis.get('coarse_evidence')
        if evidence is not None:
            proposal = propose_stable_coarse_from_banks(
                evidence.reference_bank, evidence.target_bank,
                analysis.get('coarse_source_observations', []), progress=progress)
            if proposal.get('plan_candidate') is None:
                proposal = _attempt_regional(proposal, lambda: propose_regional_clocks_from_banks(
                    evidence.reference_bank, evidence.target_bank,
                    analysis.get('coarse_source_observations', []), progress=progress),
                    evidence.target_bank.duration, evidence.reference_bank.duration)
        else:
            # These are decoded original physical first channels, not a
            # rendered candidate and not a previous run's directory.
            for key in ('reference_pcm', 'target_pcm'):
                path = Path(analysis[key])
                if path.stat().st_size < 4 or path.stat().st_size % 2:
                    raise ValueError('Некорректный исходный первый канал PCM.')
                opened.append(np.memmap(path, mode='r', dtype='<i2'))
            proposal = propose_stable_coarse(
                opened[0], opened[1], 48000,
                _classic_seeds(alignment, selected.target.duration), progress=progress)
            if proposal.get('plan_candidate') is None:
                proposal = _attempt_regional(proposal, lambda: propose_regional_clocks(
                    opened[0], opened[1], 48000,
                    _classic_seeds(alignment, selected.target.duration), progress=progress),
                    len(opened[1])/48000, len(opened[0])/48000)
    except Exception as error:
        proposal = dict(status='UNVERIFIED', reason='Проверка устойчивых часов недоступна: ' + str(error),
                        plan_candidate=None, error_type=type(error).__name__, render_authorized=False)
    finally:
        for array in opened:
            array._mmap.close()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'STABLE_CLOCK_REPORT.json').write_text(
        json.dumps(proposal, ensure_ascii=False, indent=2, default=float) + '\n', encoding='utf-8')
    analysis['stable_clock_proposal'] = proposal
    print('\nПроверка постоянной скорости и задержки:', flush=True)
    if proposal.get('plan_candidate') is not None:
        if proposal.get('proposal_basis') == 'REGIONAL_SOURCE_ONSETS':
            print('Постоянная скорость и задержка подтверждены отдельной сеткой общих звуков. '
                  'Это крупное выравнивание; готовый файл и точность PCM проверяются отдельно.', flush=True)
        else:
            print('Единый временной масштаб подтверждён исходными PCM-окнами. '
                  'Готовый файл проверяется отдельно.', flush=True)
    else:
        print('Единый временной масштаб не подтверждён. '
              'Подробности: STABLE_CLOCK_REPORT.json.', flush=True)
        if proposal.get('regional_raw_protection', {}).get('applied'):
            print('Новая крупная карта не заменяет ранее подтверждённые PCM-события.', flush=True)
        print('Новая карта по неподтверждённым монтажным границам не создаётся.', flush=True)
    return proposal


def stable_candidate_map(proposal, previous_map):
    """Keep exact source-domain clocks; never serialize a jump as one ramp."""
    plan = (proposal or {}).get('plan_candidate')
    if plan is None:
        return previous_map
    if proposal.get('proposal_basis') == 'REGIONAL_SOURCE_ONSETS' and (
            (proposal.get('eligibility') or {}).get('eligible') is not True
            or (proposal.get('regional_raw_protection') or {}).get('passed') is not True):
        raise ValueError('Региональная карта не прошла независимую проверку или защиту PCM-событий.')
    from clock_plan import time_map_from_clock_plan
    from musical_integrity import audit_sampling_plan
    mapping = time_map_from_clock_plan(plan)
    if len(mapping.pieces) != 1 or not audit_sampling_plan(mapping)['passed']:
        raise ValueError('Автоматический кандидат требует одного подтверждённого устойчивого clock.')
    piece = mapping.pieces[0]
    target, reference = piece.target.copy(), piece.reference.copy()
    return dict(target_time=target, reference_time=reference, offset=reference-target,
                confidence=np.ones_like(target), native_clock_plan=plan,
                evidence_kind=('independent_regional_coarse_clock'
                    if proposal.get('proposal_basis') == 'REGIONAL_SOURCE_ONSETS'
                    else 'independent_raw_stable_clock'))
