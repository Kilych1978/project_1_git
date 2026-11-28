"""Connect source-only stable-clock proposals to the established terminal shell.

An accepted proposal contains one affine clock, independent raw verification,
and an exact sampling plan. It still needs the ordinary source-event and
actual-written-file guards. Ambiguous montage proposals remain diagnostics.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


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

    opened = []
    try:
        evidence = analysis.get('coarse_evidence')
        if evidence is not None:
            proposal = propose_stable_coarse_from_banks(
                evidence.reference_bank, evidence.target_bank,
                analysis.get('coarse_source_observations', []), progress=progress)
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
        print('Единый временной масштаб подтверждён исходными PCM-окнами. '
              'Готовый файл проверяется отдельно.', flush=True)
    else:
        print('Единый временной масштаб не подтверждён. '
              'Подробности: STABLE_CLOCK_REPORT.json.', flush=True)
        print('Новая карта по неподтверждённым монтажным границам не создаётся.', flush=True)
    return proposal


def stable_candidate_map(proposal, previous_map):
    """Keep exact source-domain clocks; never serialize a jump as one ramp."""
    plan = (proposal or {}).get('plan_candidate')
    if plan is None:
        return previous_map
    from clock_plan import time_map_from_clock_plan
    from musical_integrity import audit_sampling_plan
    mapping = time_map_from_clock_plan(plan)
    if len(mapping.pieces) != 1 or not audit_sampling_plan(mapping)['passed']:
        raise ValueError('Автоматический кандидат требует одного подтверждённого устойчивого clock.')
    piece = mapping.pieces[0]
    target, reference = piece.target.copy(), piece.reference.copy()
    return dict(target_time=target, reference_time=reference, offset=reference-target,
                confidence=np.ones_like(target), native_clock_plan=plan,
                evidence_kind='independent_raw_stable_clock')
