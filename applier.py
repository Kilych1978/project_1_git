# ============================================================
# UNIVERSAL AUDIO WAVEFORM SYNC — MODULAR COMPONENT
# MODULE: applier.py
# ============================================================
# Manual diagnostics, APPLY map construction and pre-apply reporting.
#
# This module is part of the modular version of the project.
# Do not run it directly; start the pipeline with start_sync.py.
# ============================================================

from __future__ import annotations

import csv
import copy
import json
import math

from config import *
from common import *
from mapper import *
from validator import *

MANUAL_CHECK_RADIUS_SEC = 5.0


# Насколько можно корректировать карту
# при подавлении одиночного validation выброса.
#
# 0.0 = полностью доверяем исходной карте
# 1.0 = полностью заменяем локальным прогнозом
#
# Для безопасности используем середину.
OUTLIER_REPAIR_STRENGTH = 0.75


# Шаг итоговой карты, которая будет использоваться
# будущим APPLY.
#
# 0.25 секунды — достаточно подробно для формирования
# локальной скорости, но не создаёт десятки тысяч
# лишних atempo-сегментов.
APPLY_MAP_STEP_SEC = 0.25


# Минимальная длительность одного сегмента.
#
# Слишком короткие atempo-сегменты нам не нужны.
MIN_APPLY_SEGMENT_SEC = 2.0


# Максимально допустимое изменение скорости
# на одном сегменте.
#
# Если карта потребует чего-то экстремального,
# APPLY будет остановлен.
MAX_APPLY_TEMPO = 1.20
MIN_APPLY_TEMPO = 0.80

# ============================================================
# НАСТРОЙКИ BIDIRECTIONAL VALIDATION
# ============================================================

# Независимая проверка делит validation-окно на две половины:
# левую и правую. Истинное совпадение должно вести себя
# устойчиво сразу в обеих половинах, а одиночный ложный пик
# обычно не выдерживает такую проверку.
BIDIR_SIDE_WINDOW_SEC = 10.0
BIDIR_MAX_DISAGREEMENT_SEC = 0.080
BIDIR_MAX_PREDICTION_ERROR_SEC = 0.150
BIDIR_MIN_CORRELATION = 0.30
BIDIR_STRONG_CORRELATION = 0.45

# ============================================================
# НАСТРОЙКИ RENDER / APPLY
# ============================================================

RENDER_MAX_MAPPING_ERROR_SEC = 0.002
RENDER_MIN_SEGMENT_SEC = 1.0
RENDER_MAX_SEGMENT_SEC = 30.0
RENDER_OUTPUT_SUFFIX = "_SYNCED"
RENDER_PLAN_JSON = "RENDER_PLAN.json"
RENDER_REPORT = "RENDER_REPORT.txt"
FINAL_RENDER_VALIDATION_REPORT = "FINAL_RENDER_VALIDATION_REPORT.txt"
FINAL_RENDER_VALIDATION_JSON = "FINAL_RENDER_VALIDATION.json"


# Выходные файлы.

PRE_APPLY_MAP_CSV = (
    "pre_apply_sync_map.csv"
)

PRE_APPLY_REPORT = (
    "PRE_APPLY_REPORT.txt"
)

MANUAL_OUTLIER_REPORT = (
    "MANUAL_AUDACITY_CHECK.txt"
)

APPLY_PLAN_JSON = (
    "apply_plan.json"
)

APPLY_PLAN_JPEG = (
    "12_APPLY_PLAN.jpg"
)


# ============================================================
# ФОРМАТ ВРЕМЕНИ С МИЛЛИСЕКУНДАМИ
# ============================================================

def format_time_millis(
    seconds,
):
    """
    Например:

        317.42
        ->
        00:05:17.420
    """

    try:
        seconds = float(
            seconds
        )
    except Exception:
        return "--:--:--.---"

    if not math.isfinite(seconds):
        return "--:--:--.---"

    seconds = max(
        0.0,
        seconds,
    )

    total_ms = int(
        round(
            seconds * 1000.0
        )
    )

    hours = (
        total_ms
        // 3_600_000
    )

    minutes = (
        total_ms
        % 3_600_000
    ) // 60_000

    secs = (
        total_ms
        % 60_000
    ) // 1000

    millis = (
        total_ms
        % 1000
    )

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{secs:02d}."
        f"{millis:03d}"
    )


# ============================================================
# ПОЛУЧЕНИЕ HARD OUTLIERS
# ============================================================

def extract_manual_review_candidates(
    validation_results,
    map_result,
):
    """Все HARD-кандидаты для диагностики."""
    outliers=find_validation_outliers(validation_results)
    hard=[item for item in outliers if item.get("severity")=="HARD"]
    hard.sort(key=lambda item:item["target_time"])
    return hard


def extract_manual_review_points(
    validation_results,
    map_result,
):
    """Только HARD-точки, подтверждённые bidirectional validation."""
    return [
        item for item in extract_manual_review_candidates(validation_results,map_result)
        if item.get("bidir_status")=="CONFIRMED_DISCREPANCY"
    ]


# ============================================================
# ОТЧЁТ ДЛЯ MANUAL AUDACITY CHECK
# ============================================================

def save_manual_audacity_report(
    output_dir,
    validation_results,
    map_result,
):
    """Подтверждённые HARD и неоднозначные HARD-кандидаты разделены."""
    candidates=extract_manual_review_candidates(validation_results,map_result)
    confirmed=[item for item in candidates if item.get("bidir_status")=="CONFIRMED_DISCREPANCY"]
    ambiguous=[item for item in candidates if item.get("bidir_status")!="CONFIRMED_DISCREPANCY"]
    path=output_dir/MANUAL_OUTLIER_REPORT
    lines=["MANUAL AUDACITY CHECK","="*78,"",f"CONFIRMED HARD DISCREPANCIES: {len(confirmed)}",f"AMBIGUOUS HARD CANDIDATES: {len(ambiguous)}",""]
    if not confirmed:
        lines += ["No HARD validation point was confirmed as a real map discrepancy by bidirectional validation.",""]
    def add_item(title,index,item):
        actual="N/A" if item.get("actual_offset") is None else f"{float(item['actual_offset']):+.6f} sec"
        lines.extend(["-"*78,f"{title} #{index}","",f"Target time: {format_time_millis(item['target_time'])}",f"  {float(item['target_time']):.3f} sec","","Audacity inspection window:",f"  {format_time_millis(max(0.0,float(item['target_time'])-MANUAL_CHECK_RADIUS_SEC))} -> {format_time_millis(float(item['target_time'])+MANUAL_CHECK_RADIUS_SEC)}","",f"Predicted offset: {float(item['predicted_offset']):+.6f} sec",f"Independent actual offset: {actual}",f"Residual: {float(item['residual']):.6f} sec",f"Correlation: {float(item['correlation']):.6f}",f"Bidirectional verification: {item.get('bidir_status','UNRESOLVED')}",""])
    for i,item in enumerate(confirmed,1): add_item("CONFIRMED DISCREPANCY",i,item)
    for i,item in enumerate(ambiguous,1): add_item("AMBIGUOUS CANDIDATE",i,item)
    lines += ["="*78,"","INTERPRETATION:","CONFIRMED DISCREPANCY means both validation sides independently support a deviation from the map.","AMBIGUOUS CANDIDATE means the waveform search did not provide enough independent evidence to confirm a map failure.","Ambiguous candidates do not modify the synchronization map and are diagnostic only."]
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return path, confirmed


# ============================================================
# ВОССТАНОВЛЕНИЕ ЛОКАЛЬНОГО OFFSET
# ============================================================

def repair_map_using_validation(
    sync_map,
    validation_results,
):
    """
    Очень осторожная защита карты.

    Мы НЕ заменяем карту validation-точками.

    Для каждого HARD/подозрительного участка:

        validation actual
              +
        соседний тренд карты
              ↓
        мягкая коррекция

    Только если validation действительно
    показывает систематическое отклонение.
    """

    target_time = np.asarray(
        sync_map[
            "target_time"
        ],
        dtype=np.float64,
    )

    original_offset = np.asarray(
        sync_map[
            "offset"
        ],
        dtype=np.float64,
    )

    repaired = (
        original_offset.copy()
    )

    hard_points = [
        result
        for result in validation_results
        if (
            result[
                "after_error"
            ] is not None
            and
            abs(
                result[
                    "after_error"
                ]
            )
            >= FINAL_VALIDATION_HARD_OUTLIER_SEC
        )
    ]

    if not hard_points:
        return {
            **sync_map,
            "offset":
                repaired,
            "original_offset":
                original_offset,
            "repaired_points":
                0,
        }

    for item in hard_points:

        time_sec = float(
            item[
                "target_time"
            ]
        )

        actual = item[
            "after_offset"
        ]

        if actual is None:
            continue

        actual = float(
            actual
        )

        index = int(
            np.argmin(
                np.abs(
                    target_time
                    - time_sec
                )
            )
        )

        # ----------------------------------------------------
        # Коррекция применяется не к одной точке,
        # а к мягкому локальному диапазону.
        # ----------------------------------------------------

        sigma = 45.0

        distance = (
            target_time
            - time_sec
        )

        influence = np.exp(
            -0.5
            * (
                distance
                / sigma
            )
            ** 2
        )

        current = (
            repaired[index]
        )

        correction = (
            actual
            - current
        )

        correction *= (
            OUTLIER_REPAIR_STRENGTH
        )

        repaired += (
            influence
            * correction
        )

    # --------------------------------------------------------
    # После коррекции ещё раз проверяем Reference timeline.
    # --------------------------------------------------------

    reference_time = (
        target_time
        + repaired
    )

    differences = np.diff(
        reference_time
    )

    if np.any(
        differences <= 0
    ):

        raise RuntimeError(
            "Защищённая карта после repair "
            "нарушает монотонность времени."
        )

    result = dict(
        sync_map
    )

    result[
        "original_offset"
    ] = original_offset

    result[
        "offset"
    ] = repaired

    result[
        "reference_time"
    ] = reference_time

    result[
        "repaired_points"
    ] = len(
        hard_points
    )

    return result


# ============================================================
# СОЗДАНИЕ РАВНОМЕРНОЙ APPLY MAP
# ============================================================

def _json_report_value(value):
    """Use JSON null for an absent source event, never a fabricated zero."""
    if isinstance(value, np.ndarray):
        return [_json_report_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_report_value(value.item())
    if isinstance(value, dict):
        return {key: _json_report_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_report_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _exact_source_queries(plan, source_times):
    from clock_plan import clock_map_reference_at, time_map_from_clock_plan
    mapping = time_map_from_clock_plan(plan)
    source = np.asarray(source_times, dtype=np.float64)
    if source.ndim != 1 or not len(source) or not np.isfinite(source).all():
        raise ValueError('Source event queries must be a finite one-dimensional array.')
    reference = clock_map_reference_at(mapping, source, float(plan['reference_duration_sec']))
    piece_index = np.full(len(source), -1, dtype=np.int64)
    for index, piece in enumerate(mapping.pieces):
        # SOURCE events are half open, as are frames written by the renderer.
        inside = (source >= piece.target[0]) & (source < piece.target[-1])
        piece_index[inside] = index
    status = np.full(len(source), 'SOURCE_OMITTED', dtype=object)
    status[piece_index >= 0] = 'SOURCE_CROPPED_AT_OUTPUT'
    status[np.isfinite(reference)] = 'MAPPED_SOURCE_EVENT'
    end = float(plan['source_duration_sec'])
    status[source == end] = 'SOURCE_END_LIMIT'
    status[(source < 0.) | (source > end)] = 'OUTSIDE_SOURCE_DOMAIN'
    return mapping, source, reference, piece_index, status


def source_map_report_coordinates(sync_map, *, source_times=None):
    """Serialize exact SOURCE-event queries without connecting separate clocks.

    Arrays are samples for inspection, not an interpolable replacement for
    ``native_clock_plan.mapping``. Omitted/cropped events and the exclusive
    source end retain null coordinates. No confidence is invented for a new
    report grid; the actual evidence remains in its independent reports.
    """
    if 'native_clock_plan' not in sync_map:
        return {name: [float(value) for value in sync_map[name]]
                for name in ('target_time', 'reference_time', 'offset', 'confidence')
                if name in sync_map}
    plan = sync_map['native_clock_plan']
    times = sync_map.get('target_time') if source_times is None else source_times
    if times is None:
        times = [0., float(plan['source_duration_sec'])]
    _, source, reference, piece_index, status = _exact_source_queries(plan, times)
    return dict(target_time=source.tolist(), reference_time=_json_report_value(reference),
                offset=_json_report_value(reference-source), confidence=[None] * len(source),
                source_event_piece_index=[int(index) if index >= 0 else None for index in piece_index],
                source_event_status=status.tolist(),
                coordinate_array_usage='SOURCE_EVENT_QUERY_SAMPLES_ONLY; DO_NOT_INTERPOLATE_ACROSS_PIECES',
                confidence_definition='NOT_ESTIMATED_FOR_REPORT_GRID; see independent source evidence',
                native_clock_plan=_json_report_value(copy.deepcopy(plan)))


def _build_exact_apply_map(sync_map, target_duration, progress):
    from clock_plan import time_map_from_clock_plan
    plan = sync_map['native_clock_plan']
    mapping = time_map_from_clock_plan(plan)
    duration = float(target_duration)
    if (not math.isfinite(duration) or duration <= 0.
            or abs(duration-float(plan['source_duration_sec'])) > .001):
        raise ValueError('Exact sampling plan belongs to another source duration.')
    grid = build_exact_time_grid(0., float(plan['source_duration_sec']), APPLY_MAP_STEP_SEC)
    boundaries = np.array([value for piece in mapping.pieces
                           for value in (piece.target[0], piece.target[-1])], dtype=np.float64)
    grid = np.unique(np.r_[grid, boundaries])
    mapping, source, reference, piece_index, status = _exact_source_queries(plan, grid)
    tempo = np.full(len(source)-1, np.nan, dtype=np.float64)
    segments = []
    for index, piece in enumerate(mapping.pieces):
        rate = float((piece.reference[-1]-piece.reference[0])/(piece.target[-1]-piece.target[0]))
        local_tempo = 1. / rate
        inside = ((piece_index[:-1] == index) & (piece_index[1:] == index)
                  & np.isfinite(reference[:-1]) & np.isfinite(reference[1:]))
        tempo[inside] = local_tempo
        segments.append(dict(piece_index=index, source_begin_sec=float(piece.target[0]),
                             source_end_sec=float(piece.target[-1]),
                             reference_begin_sec=float(piece.reference[0]),
                             reference_end_sec=float(piece.reference[-1]),
                             clock_rate=rate, tempo=local_tempo,
                             endpoint_semantics='GEOMETRIC_LIMITS; SOURCE_END_IS_EXCLUSIVE'))
    source_gaps = [dict(source_begin_sec=float(left.target[-1]), source_end_sec=float(right.target[0]))
                   for left, right in zip(mapping.pieces[:-1], mapping.pieces[1:])
                   if right.target[0] > left.target[-1]]
    reference_gaps, cursor = [], 0.
    reference_duration = float(plan['reference_duration_sec'])
    source_crops = []
    for piece in mapping.pieces:
        source_begin, source_end = float(piece.target[0]), float(piece.target[-1])
        rate = float((piece.reference[-1]-piece.reference[0])/(source_end-source_begin))
        intercept = float(piece.reference[0]-rate*source_begin)
        visible_begin = max(source_begin, -intercept/rate)
        visible_end = min(source_end, (reference_duration-intercept)/rate)
        if visible_end <= visible_begin:
            source_crops.append(dict(source_begin_sec=source_begin, source_end_sec=source_end))
        else:
            if source_begin < visible_begin:
                source_crops.append(dict(source_begin_sec=source_begin, source_end_sec=visible_begin))
            if visible_end < source_end:
                source_crops.append(dict(source_begin_sec=visible_end, source_end_sec=source_end))
        begin, end = max(0., float(piece.reference[0])), min(reference_duration, float(piece.reference[-1]))
        if end <= begin:
            continue
        if begin > cursor:
            reference_gaps.append(dict(reference_begin_sec=cursor, reference_end_sec=begin))
        cursor = max(cursor, end)
    if cursor < reference_duration:
        reference_gaps.append(dict(reference_begin_sec=cursor, reference_end_sec=reference_duration))
    tempos = [segment['tempo'] for segment in segments]
    progress.done(100., 'Точный Piece-план подготовлен; монтажные границы не интерполируются')
    return dict(target_time=source, reference_time=reference, offset=reference-source, tempo=tempo,
                min_tempo=min(tempos), max_tempo=max(tempos),
                source_event_piece_index=piece_index, source_event_status=status,
                exact_segments=segments, source_regions_omitted=source_gaps,
                source_regions_cropped_by_output=source_crops,
                source_omission_definition='Internal edit gaps; output crops are listed separately.',
                reference_regions_without_source=reference_gaps,
                clock_start_offset_sec=float(mapping.pieces[0].reference[0]-mapping.pieces[0].target[0]),
                clock_end_offset_sec=float(mapping.pieces[-1].reference[-1]-mapping.pieces[-1].target[-1]),
                native_clock_plan=copy.deepcopy(plan),
                coordinate_array_usage='SOURCE_EVENT_QUERY_SAMPLES_ONLY; DO_NOT_INTERPOLATE_ACROSS_PIECES',
                legacy_segmented_apply_allowed=False)


def build_apply_map(
    sync_map,
    target_duration,
    progress,
):
    """
    Приводим карту к равномерной сетке.

    На выходе:

        target_time
        reference_time
        offset
    """

    progress.stage(
        "ПОДГОТОВКА APPLY MAP",
        0.0,
    )

    if 'native_clock_plan' in sync_map:
        return _build_exact_apply_map(sync_map, target_duration, progress)

    original_time = np.asarray(
        sync_map[
            "target_time"
        ],
        dtype=np.float64,
    )

    original_offset = np.asarray(
        sync_map[
            "offset"
        ],
        dtype=np.float64,
    )

    # --------------------------------------------------------
    # Делаем полную карту от 0 до Target duration.
    #
    # Вне диапазона измерений используем ближайший
    # достоверный offset.
    #
    # Таким образом начало и конец аудио тоже получают
    # определённое положение.
    # --------------------------------------------------------

    if len(
        original_time
    ) < 2:

        raise RuntimeError(
            "Недостаточно точек "
            "для APPLY MAP."
        )

    full_time = build_exact_time_grid(
        0.0,
        target_duration,
        APPLY_MAP_STEP_SEC,
    )

    full_offset = np.interp(
        full_time,
        original_time,
        original_offset,
    )

    full_reference = (
        full_time
        + full_offset
    )

    # --------------------------------------------------------
    # Проверяем монотонность.
    # --------------------------------------------------------

    differences = np.diff(
        full_reference
    )

    if np.any(
        differences <= 0
    ):

        raise RuntimeError(
            "Apply map нарушает "
            "монотонность reference timeline."
        )

    progress.update(
        60.0,
        (
            f"Apply points: "
            f"{len(full_time):,}"
        ),
    )

    progress.update(
        90.0,
        "Проверка локальной скорости",
    )

    # --------------------------------------------------------
    # Локальный tempo.
    #
    # Входной Target interval:
    #
    #     dt_target
    #
    # должен стать:
    #
    #     dt_reference
    #
    # поэтому:
    #
    #     tempo =
    #     dt_target / dt_reference
    #
    # --------------------------------------------------------

    target_delta = np.diff(
        full_time
    )

    reference_delta = np.diff(
        full_reference
    )

    tempo = (
        target_delta
        / reference_delta
    )

    min_tempo = float(
        np.min(
            tempo
        )
    )

    max_tempo = float(
        np.max(
            tempo
        )
    )

    progress.done(
        100.0,
        "Apply map подготовлена",
    )

    return {
        "target_time":
            full_time,

        "offset":
            full_offset,

        "reference_time":
            full_reference,

        "tempo":
            tempo,

        "min_tempo":
            min_tempo,

        "max_tempo":
            max_tempo,
    }


# ============================================================
# ПРОВЕРКА APPLY MAP
# ============================================================

def validate_apply_map_limits(
    apply_map,
):
    """
    Проверяем, не требует ли карта
    экстремального изменения скорости.
    """

    if 'native_clock_plan' in apply_map:
        from clock_plan import time_map_from_clock_plan
        mapping = time_map_from_clock_plan(apply_map['native_clock_plan'])
        tempo = np.array([float((piece.target[-1]-piece.target[0]) /
                                (piece.reference[-1]-piece.reference[0])) for piece in mapping.pieces])
    else:
        tempo = apply_map["tempo"]

    if len(tempo) == 0:
        raise RuntimeError(
            "Apply map не содержит tempo."
        )

    min_tempo = float(
        np.min(
            tempo
        )
    )

    max_tempo = float(
        np.max(
            tempo
        )
    )

    if (
        min_tempo
        < MIN_APPLY_TEMPO
    ):

        raise RuntimeError(
            (
                "Карта требует слишком "
                f"медленного участка: "
                f"tempo={min_tempo:.4f}"
            )
        )

    if (
        max_tempo
        > MAX_APPLY_TEMPO
    ):

        raise RuntimeError(
            (
                "Карта требует слишком "
                f"быстрого участка: "
                f"tempo={max_tempo:.4f}"
            )
        )


# ============================================================
# СОХРАНЕНИЕ APPLY MAP
# ============================================================

def save_pre_apply_map_csv(
    output_dir,
    apply_map,
    progress,
):
    """
    Сохраняет карту именно в том виде,
    в котором она пойдёт в будущий APPLY.
    """

    progress.stage(
        "СОХРАНЕНИЕ PRE-APPLY MAP",
        0.0,
    )

    path = (
        output_dir
        / PRE_APPLY_MAP_CSV
    )

    if 'native_clock_plan' in apply_map:
        from clock_plan import time_map_from_clock_plan
        time_map_from_clock_plan(apply_map['native_clock_plan'])
        with path.open('w', newline='', encoding='utf-8-sig') as file:
            writer = csv.writer(file, delimiter=';')
            writer.writerow(['target_time_sec', 'offset_sec', 'reference_time_sec',
                             'tempo_to_reference', 'piece_index', 'source_event_status'])
            for index, source in enumerate(apply_map['target_time']):
                reference = apply_map['reference_time'][index]
                offset = apply_map['offset'][index]
                tempo = apply_map['tempo'][index] if index < len(apply_map['tempo']) else np.nan
                piece = int(apply_map['source_event_piece_index'][index])
                writer.writerow([f'{source:.9f}',
                                 f'{offset:.9f}' if math.isfinite(offset) else '',
                                 f'{reference:.9f}' if math.isfinite(reference) else '',
                                 f'{tempo:.12f}' if math.isfinite(tempo) else '',
                                 piece if piece >= 0 else '',
                                 apply_map['source_event_status'][index]])
        progress.done(100., 'Точные SOURCE-события сохранены; отсутствующие координаты оставлены пустыми')
        return path

    target_time = (
        apply_map[
            "target_time"
        ]
    )

    offset = (
        apply_map[
            "offset"
        ]
    )

    reference_time = (
        apply_map[
            "reference_time"
        ]
    )

    tempo = (
        apply_map[
            "tempo"
        ]
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.writer(
            file,
            delimiter=";",
        )

        writer.writerow(
            [
                "target_time_sec",
                "offset_sec",
                "reference_time_sec",
                "tempo_to_reference",
            ]
        )

        for index in range(
            len(target_time)
        ):

            if (
                index
                < len(tempo)
            ):
                tempo_value = (
                    tempo[index]
                )
            elif len(tempo):
                tempo_value = (
                    tempo[-1]
                )
            else:
                tempo_value = 1.0

            writer.writerow(
                [
                    f"{target_time[index]:.6f}",
                    f"{offset[index]:.6f}",
                    f"{reference_time[index]:.6f}",
                    f"{tempo_value:.9f}",
                ]
            )

            if (
                index % 5000 == 0
                or
                index
                == len(target_time) - 1
            ):

                progress.update(
                    index
                    / max(
                        1,
                        len(target_time) - 1,
                    )
                    * 100.0,
                    "Запись pre_apply_sync_map.csv",
                )

    progress.done(
        100.0,
        "Pre-apply map сохранена",
    )

    return path


# ============================================================
# СОХРАНЕНИЕ APPLY PLAN
# ============================================================

def save_apply_plan_json(
    output_dir,
    apply_map,
    robust_result,
    progress,
):
    """
    Сохраняет параметры будущего применения.
    """

    path = (
        output_dir
        / APPLY_PLAN_JSON
    )

    data = {
        "status":
            "PREPARED_NOT_APPLIED",

        "points":
            int(
                len(
                    apply_map[
                        "target_time"
                    ]
                )
            ),

        "min_tempo":
            float(
                apply_map[
                    "min_tempo"
                ]
            ),

        "max_tempo":
            float(
                apply_map[
                    "max_tempo"
                ]
            ),

        "repaired_validation_points":
            int(
                robust_result[
                    "quality"
                ].get(
                    "repaired_points",
                    0,
                )
            ),

        "robust_verdict":
            robust_result[
                "quality"
            ][
                "verdict"
            ],

        "robust_score":
            float(
                robust_result[
                    "quality"
                ][
                    "score"
                ]
            ),
    }

    if 'native_clock_plan' in apply_map:
        from clock_plan import time_map_from_clock_plan
        time_map_from_clock_plan(apply_map['native_clock_plan'])
        data.update(status=apply_map.get('application_status', 'PREPARED_NOT_APPLIED'),
                    sampling_representation='EXACT_NATIVE_PIECES',
                    native_clock_plan=apply_map['native_clock_plan'],
                    exact_segments=apply_map['exact_segments'],
                    source_regions_omitted=apply_map['source_regions_omitted'],
                    source_regions_cropped_by_output=apply_map['source_regions_cropped_by_output'],
                    source_omission_definition=apply_map['source_omission_definition'],
                    reference_regions_without_source=apply_map['reference_regions_without_source'],
                    coordinate_array_usage=apply_map['coordinate_array_usage'],
                    source_event_queries={
                        'target_time': apply_map['target_time'],
                        'reference_time': apply_map['reference_time'],
                        'offset': apply_map['offset'],
                        'piece_index': [int(index) if index >= 0 else None
                                        for index in apply_map['source_event_piece_index']],
                        'status': apply_map['source_event_status']},
                    tempo_definition='Analytic reciprocal rate within each Piece; no tempo assigned across edits.',
                    legacy_segmented_apply_allowed=False)

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        if 'native_clock_plan' in apply_map:
            json.dump(_json_report_value(data), file, ensure_ascii=False, indent=2, allow_nan=False)
        else:
            json.dump(data, file, ensure_ascii=False, indent=2)

    progress.update(
        100.0,
        "Apply plan сохранён",
    )

    return path


# ============================================================
# ГРАФИК APPLY MAP
# ============================================================

def save_apply_plan_jpeg(
    output_dir,
    apply_map,
    progress,
):
    """
    Показывает:

        offset
        reference timeline
        tempo

    в одной визуальной отчётности.
    """

    import matplotlib.pyplot as plt

    progress.stage(
        "ГРАФИК APPLY PLAN",
        0.0,
    )

    path = (
        output_dir
        / APPLY_PLAN_JPEG
    )

    time_axis = (
        apply_map[
            "target_time"
        ]
    )

    offset = (
        apply_map[
            "offset"
        ]
    )

    tempo = (
        apply_map[
            "tempo"
        ]
    )

    fig = plt.figure(
        figsize=(18, 10),
        dpi=150,
    )

    ax = fig.add_subplot(
        1,
        1,
        1,
    )

    if 'native_clock_plan' in apply_map:
        from clock_plan import time_map_from_clock_plan
        mapping = time_map_from_clock_plan(apply_map['native_clock_plan'])
        for index, piece in enumerate(mapping.pieces):
            source, reference = piece.target, piece.reference
            local_tempo = float((source[-1]-source[0]) / (reference[-1]-reference[0]))
            ax.plot(source, reference-source, linewidth=1.8, color='tab:blue',
                    label='Смещение отдельного Piece' if index == 0 else None)
            ax.plot(source, np.full(len(source), local_tempo), linewidth=1., alpha=.65,
                    color='tab:orange', label='Постоянный tempo Piece' if index == 0 else None)
        for index, gap in enumerate(apply_map['source_regions_omitted']):
            ax.axvspan(gap['source_begin_sec'], gap['source_end_sec'], color='grey', alpha=.15,
                       label='Пропущенный исходный материал' if index == 0 else None)
    else:
        ax.plot(time_axis, offset, linewidth=1.8, label='Offset')
        ax.plot(time_axis[:-1], tempo, linewidth=1., alpha=.65, label='Local tempo')

    ax.axhline(
        0.0,
        linestyle="--",
        linewidth=1.0,
    )

    ax.set_title(
        "Pre-Apply Synchronization Map"
    )

    ax.set_xlabel(
        "Target time, seconds"
    )

    ax.set_ylabel(
        "Offset / tempo"
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        path,
        format="jpg",
        dpi=150,
    )

    plt.close(
        fig
    )

    progress.done(
        100.0,
        "Apply plan график готов",
    )

    return path


# ============================================================
# PRE-APPLY ОТЧЁТ
# ============================================================

def save_pre_apply_report(
    output_dir,
    selected,
    robust_result,
    apply_map,
    hard_points,
):
    """
    Общий текстовый отчёт перед APPLY.
    """

    path = (
        output_dir
        / PRE_APPLY_REPORT
    )

    quality = (
        robust_result[
            "quality"
        ]
    )

    lines = []

    lines.append(
        "PRE-APPLY SYNCHRONIZATION REPORT"
    )

    lines.append(
        "=" * 78
    )

    lines.append(
        ""
    )

    lines.append(
        "REFERENCE:"
    )

    lines.append(
        str(
            selected.reference.path
        )
    )

    lines.append(
        ""
    )

    lines.append(
        "TARGET:"
    )

    lines.append(
        str(
            selected.target.path
        )
    )

    lines.append(
        ""
    )

    lines.append(
        "ROBUST MAP VERDICT:"
    )

    lines.append(
        f"  {quality['verdict']}"
    )

    lines.append(
        f"  Score: "
        f"{quality['score']:.2f}/100"
    )

    lines.append(
        ""
    )

    metrics = quality[
        "metrics"
    ]

    lines.append(
        f"Median residual: "
        f"{metrics['median']:.6f} s"
    )

    lines.append(
        f"P90 residual: "
        f"{metrics['p90']:.6f} s"
    )

    lines.append(
        f"P95 residual: "
        f"{metrics['p95']:.6f} s"
    )

    lines.append(
        f"Max residual: "
        f"{metrics['max']:.6f} s"
    )

    lines.append(
        f"<=50ms: "
        f"{metrics['good_ratio'] * 100:.2f}%"
    )

    lines.append(
        ""
    )

    lines.append(
        "APPLY MAP:"
    )

    lines.append(
        f"  points: "
        f"{len(apply_map['target_time'])}"
    )

    lines.append(
        f"  min tempo: "
        f"{apply_map['min_tempo']:.9f}"
    )

    lines.append(
        f"  max tempo: "
        f"{apply_map['max_tempo']:.9f}"
    )

    if 'native_clock_plan' in apply_map:
        lines += ['', 'EXACT SAMPLING REPRESENTATION: NATIVE PIECES',
                  'Coordinate arrays are SOURCE-event query samples, not an interpolable render map.',
                  'Omitted/cropped SOURCE events have no rendered reference coordinate.',
                  f"Piece clocks: {len(apply_map['exact_segments'])}",
                  'Tempo is defined only inside a Piece; it is not computed across a cut or a gap.',
                  'Endpoint coordinates in exact_segments are geometric limits, not extra audio frames.',
                  'Omitted source regions: ' + json.dumps(apply_map['source_regions_omitted']),
                  'Source regions cropped by output extent: ' + json.dumps(apply_map['source_regions_cropped_by_output']),
                  'Reference regions without source: ' + json.dumps(apply_map['reference_regions_without_source'])]

    lines.append(
        ""
    )

    lines.append(
        "HARD OUTLIERS:"
    )

    if hard_points:

        for index, item in enumerate(
            hard_points,
            start=1,
        ):

            lines.append(
                (
                    f"  #{index}: "
                    f"{item['target_time_human']} "
                    f"residual="
                    f"{item['residual']:.3f}s"
                )
            )

    else:

        lines.append(
            "  none"
        )

    lines.append(
        ""
    )

    lines.append(
        "IMPORTANT:"
    )

    lines.append(
        "  Source TARGET has NOT been modified."
    )

    if 'native_clock_plan' in apply_map:
        application = apply_map.get('application_status', 'PREPARED_NOT_APPLIED')
        if application == 'RENDERED':
            lines += ['  The exact native plan has been rendered to a separate output.',
                      '  Actual-output verification is recorded in the final render reports.']
        elif application == 'NOT_APPLIED_ORIGINAL_RETAINED':
            lines.append('  No new audio was created; the original source was retained.')
        else:
            lines.append('  This exact plan is prepared; this report alone does not certify an audio render.')
    else:
        lines += ['  Audio rendering has NOT been performed.',
                  '  The next stage will create a new file.']

    lines.append(
        ""
    )

    lines.append(
        "=" * 78
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "\n".join(
                lines
            )
        )

    return path

# ============================================================
# UNIVERSAL AUDIO WAVEFORM SYNC
#
# ЧАСТЬ 10
#
# CONFIDENCE-AWARE NONLINEAR TRACKING
#
# Задача:
#
#   НЕ ПОЗВОЛЯТЬ слабым waveform-совпадениям
#   ломать правильную траекторию.
#
# ============================================================


# ============================================================
# НАСТРОЙКИ НОВОЙ СИСТЕМЫ ДОВЕРИЯ
# ============================================================

# Сильная корреляция.
