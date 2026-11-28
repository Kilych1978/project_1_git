"""Refuse an unrenderable clock before offering to create an audio file.

Source observations can describe the retained original. They must never be
presented as measurements of an output that was not rendered.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _source_spectral_rows(rows):
    """Restore original evidence coordinates, preserving UNKNOWN and its count."""
    result = []
    for original in rows:
        if not original.get('feature_backend') or original.get('feature_actual_output'):
            continue
        row = copy.deepcopy(original)
        before = _number(row.get('before_selected_offset'))
        known = (row.get('source_event_known') is True
                 and row.get('feature_original_status') == 'CONFIRMED' and before is not None)
        score = row.get('before_selected_correlation') if known else None
        row.update(predicted_offset=0., after_offset=before if known else None,
                   after_error=abs(before) if known else None, after_correlation=score,
                   raw_after_offset=before if known else None, raw_after_correlation=score,
                   bidir_consensus_offset=before if known else None,
                   bidir_status=row.get('before_bidirectional_status', 'UNRESOLVED') if known else 'UNRESOLVED',
                   uncertainty_sec=row.get('before_uncertainty_sec'),
                   feature_status='CONFIRMED' if known else 'UNVERIFIABLE',
                   feature_verification_lost=False, evidence_scope='retained_original_source')
        # The original virtual-map observer already measured these left/right
        # scores. Do not invent new reciprocal checks for legacy PCM rows.
        result.append(row)
    return result


def reject_unrenderable_preapply(selected, sync_map, source_candidate_rows, output_dir):
    """Return True after reporting a structural refusal, without any audio I/O."""
    from render_guard import _audit_pre_render_plan
    from diagnostics import register_sync_outcome
    from sync_outcome import assess_sync_outcome, save_sync_outcome

    _mapping, audit = _audit_pre_render_plan(sync_map, selected)
    if audit['passed']:
        return False
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    reason = ('Карта не допущена к применению: ' + audit['reason'] +
              ' Запись не запускалась; исходная дорожка сохранена без изменений.')
    rows = _source_spectral_rows(source_candidate_rows)
    outcome = assess_sync_outcome({'validation_points': rows}, output_created=False,
                                 duration=selected.reference.duration)
    # A structural refusal cannot certify a new result, even if some original
    # source events happen to be close enough to the reference.
    if outcome['alignment_confirmed']:
        outcome.update(status='UNVERIFIED', headline_ru='НОВЫЙ РЕЗУЛЬТАТ НЕ СОЗДАН',
                       alignment_confirmed=False)
    outcome['message_ru'] = reason + ' Новый аудиофайл не создан.'
    outcome.update(reason_code='INVALID_COARSE_SAMPLING_PLAN', evidence_scope='retained_original_source',
                   rejected_before_apply_prompt=True)
    save_sync_outcome(directory, outcome)
    register_sync_outcome(outcome)

    def save(name, value):
        (directory/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=float)+'\n', encoding='utf-8')

    save('MUSICAL_INTEGRITY.json', audit)
    save('PRE_APPLY_DECISION.json', dict(status='REJECTED_BEFORE_PROMPT', reason=reason,
         musical_integrity=audit, output_created=False, audio_render_attempts=0,
         skipped_stages=[11,12], original_source_validation=rows,
         source_observations_are_output_measurements=False))
    save('RENDER_AWARE_NON_REGRESSION.json', dict(passed=False, processing_rejected=True,
         musical_integrity_rejected=True, musical_integrity=audit, passes=0,
         audio_render_attempts=0, output_created=False, fallback_to_baseline=True,
         render_output=str(selected.target.path), reason=reason))
    save('PCM_MICRO_REPORT.json', dict(status='SKIPPED_INVALID_COARSE_PLAN', reason=reason,
         output_created=False, output_file=None, retained_file=str(selected.target.path),
         measurements=[], actual_output_windows=[], independent_windows=[],
         actual_output_candidate_accepted=False, unknown_offsets_filled_with_zero=False))
    duration = float(selected.target.duration)
    times = [0., duration]
    rejected = {key: sync_map.get(key) for key in ('target_time','reference_time','offset','native_clock_plan')}
    rejected = {key: (value.tolist() if isinstance(value, np.ndarray) else value)
                for key, value in rejected.items() if value is not None}
    save('FINAL_SYNC_MAP.json', dict(reference_file=str(selected.reference.path),
         target_file=str(selected.target.path), output_file=None, retained_file=str(selected.target.path),
         output_created=False, audio_rendered=False, result_status='REJECTED_INVALID_COARSE_PLAN',
         synchronization_status=outcome['status'], synchronization_confirmed=False,
         target_time=times, reference_time=times, offset=[0.,0.],
         reference_time_definition='Retained original identity clock; rejected candidate is separate.',
         rejected_candidate=rejected, musical_integrity=audit, synchronization_outcome=outcome))
    for name in ('PCM_MICRO_REPORT_RU.txt','PRE_APPLY_DECISION_RU.txt'):
        (directory/name).write_text(reason+'\nНовый аудиофайл не создан.\n', encoding='utf-8-sig')
    print('\n'+'='*78)
    print('КАРТА НЕ ДОПУЩЕНА К ПРИМЕНЕНИЮ')
    print('='*78)
    print(reason)
    print('Предложение создать файл пропущено: эта карта не может быть применена.')
    print('Шаги 11 и 12 пропущены: запись и проверка нового файла не выполнялись.')
    print('Исходная дорожка:', selected.target.path)
    print('Отчёты:', directory)
    return True
