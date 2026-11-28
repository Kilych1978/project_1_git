"""Exact render plans cannot be replaced by interpolated reporting grids."""
import copy
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from applier import (build_apply_map, validate_apply_map_limits, save_apply_plan_json,
                     save_apply_plan_jpeg, save_pre_apply_map_csv,
                     source_map_report_coordinates)
from clock_plan import assemble_clock_plan
from renderer import build_render_segments, render_target_with_sync_map


class Progress:
    def stage(self, *args, **kwargs):
        pass

    def update(self, *args, **kwargs):
        pass

    def done(self, *args, **kwargs):
        pass


def boundary(axis, point):
    return dict(axis=axis, point_sec=point, interval_sec=[point-.001, point+.001],
                independent_sides_verified=True, decision='RAW_UNIQUE_BOUNDARY')


def gap_plan():
    return assemble_clock_plan([dict(rate=1., intercept_sec=0.), dict(rate=1., intercept_sec=1.)],
                               [boundary('source', 5.)], 10., 11.)


def omission_plan():
    return assemble_clock_plan([dict(rate=1., intercept_sec=0.), dict(rate=1., intercept_sec=-2.)],
                               [boundary('reference', 5.)], 10., 8.)


def stale_arrays(plan):
    # This old display map would interpolate a completely fictional 250-ms
    # correction. The native plan is the only permitted clock definition.
    return dict(target_time=np.array([0., 10.]), reference_time=np.array([.25, 10.25]),
                offset=np.array([.25, .25]), confidence=np.ones(2), native_clock_plan=plan)


def query_index(apply, time):
    indices = np.flatnonzero(np.isclose(apply['target_time'], time, atol=1e-12, rtol=0.))
    assert len(indices) == 1
    return int(indices[0])


class ExactApplyReportingTests(unittest.TestCase):
    def test_reference_gap_retains_separate_clocks_without_tempo_ramp(self):
        plan = gap_plan()
        original = copy.deepcopy(plan)
        apply = build_apply_map(stale_arrays(plan), 10., Progress())
        self.assertEqual(plan, original)
        before, cut = query_index(apply, 4.75), query_index(apply, 5.)
        self.assertEqual(apply['reference_time'][before], 4.75)
        self.assertEqual(apply['reference_time'][cut], 6.)
        self.assertTrue(np.isnan(apply['tempo'][before]))
        np.testing.assert_array_equal(apply['tempo'][np.isfinite(apply['tempo'])], 1.)
        self.assertEqual((apply['min_tempo'], apply['max_tempo']), (1., 1.))
        self.assertEqual(apply['exact_segments'][0]['reference_end_sec'], 5.)
        self.assertEqual(apply['exact_segments'][1]['reference_begin_sec'], 6.)
        self.assertEqual(apply['reference_regions_without_source'],
                         [dict(reference_begin_sec=5., reference_end_sec=6.)])
        self.assertFalse(apply['legacy_segmented_apply_allowed'])
        validate_apply_map_limits(apply)

    def test_omitted_source_event_has_no_reference_and_cannot_be_zero_error(self):
        apply = build_apply_map(stale_arrays(omission_plan()), 10., Progress())
        for time in (5., 5.25, 6., 6.75):
            index = query_index(apply, time)
            self.assertTrue(np.isnan(apply['reference_time'][index]))
            self.assertTrue(np.isnan(apply['offset'][index]))
            self.assertEqual(apply['source_event_status'][index], 'SOURCE_OMITTED')
            self.assertEqual(apply['source_event_piece_index'][index], -1)
        self.assertEqual(apply['reference_time'][query_index(apply, 7.)], 5.)
        self.assertEqual(apply['source_regions_omitted'],
                         [dict(source_begin_sec=5., source_end_sec=7.)])
        self.assertTrue(np.isnan(apply['reference_time'][-1]))
        self.assertEqual(apply['source_event_status'][-1], 'SOURCE_END_LIMIT')

    def test_crop_and_exclusive_output_end_are_not_reported_as_rendered_events(self):
        plan = assemble_clock_plan([dict(rate=1., intercept_sec=-.5)], [], 10., 9.)
        report = source_map_report_coordinates(stale_arrays(plan), source_times=[0., .5, 9.25, 9.5, 10.])
        self.assertEqual(report['reference_time'], [None, 0., 8.75, None, None])
        self.assertEqual(report['source_event_status'], ['SOURCE_CROPPED_AT_OUTPUT', 'MAPPED_SOURCE_EVENT',
                         'MAPPED_SOURCE_EVENT', 'SOURCE_CROPPED_AT_OUTPUT', 'SOURCE_END_LIMIT'])
        self.assertEqual(report['confidence'], [None] * 5)
        json.dumps(report, allow_nan=False)
        apply = build_apply_map(stale_arrays(plan), 10., Progress())
        self.assertEqual(apply['source_regions_omitted'], [])
        self.assertEqual(apply['source_regions_cropped_by_output'], [
            dict(source_begin_sec=0., source_end_sec=.5), dict(source_begin_sec=9.5, source_end_sec=10.)])

    def test_exact_json_and_csv_preserve_null_omissions_and_piece_geometry(self):
        apply = build_apply_map(stale_arrays(omission_plan()), 10., Progress())
        apply['application_status'] = 'RENDERED'
        robust = {'quality': {'verdict': 'TEST', 'score': 80.}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            saved_json = save_apply_plan_json(root, apply, robust, Progress())
            encoded = saved_json.read_text(encoding='utf-8')
            self.assertNotIn('NaN', encoded)
            saved = json.loads(encoded)
            self.assertEqual(saved['status'], 'RENDERED')
            self.assertEqual(saved['native_clock_plan'], apply['native_clock_plan'])
            index = query_index(apply, 6.)
            self.assertIsNone(saved['source_event_queries']['reference_time'][index])
            self.assertIsNone(saved['source_event_queries']['offset'][index])
            self.assertEqual(saved['exact_segments'][0]['source_end_sec'], 5.)
            self.assertEqual(saved['exact_segments'][1]['source_begin_sec'], 7.)
            csv_path = save_pre_apply_map_csv(root, apply, Progress())
            with csv_path.open(encoding='utf-8-sig', newline='') as file:
                rows = list(csv.DictReader(file, delimiter=';'))
            self.assertEqual(rows[index]['reference_time_sec'], '')
            self.assertEqual(rows[index]['offset_sec'], '')
            self.assertEqual(rows[index]['tempo_to_reference'], '')
            self.assertEqual(rows[index]['source_event_status'], 'SOURCE_OMITTED')
            self.assertEqual(rows[query_index(apply, 7.)]['reference_time_sec'], '5.000000000')
            path = save_apply_plan_jpeg(root, apply, Progress())
            self.assertGreater(path.stat().st_size, 1000)

    def test_tempo_statistics_include_every_piece_and_never_cross_an_edit(self):
        plan = assemble_clock_plan([dict(rate=.99, intercept_sec=0.), dict(rate=1.01, intercept_sec=.9)],
                                   [boundary('source', 5.)], 10., 11.)
        apply = build_apply_map(stale_arrays(plan), 10., Progress())
        self.assertAlmostEqual(apply['min_tempo'], 1./1.01)
        self.assertAlmostEqual(apply['max_tempo'], 1./.99)
        tempo = apply['tempo'][np.isfinite(apply['tempo'])]
        self.assertTrue(all(min(abs(value-1./.99), abs(value-1./1.01)) < 1e-12 for value in tempo))
        validate_apply_map_limits(apply)

    def test_report_graph_does_not_draw_a_line_through_omitted_source(self):
        from matplotlib.axes import Axes
        apply = build_apply_map(stale_arrays(omission_plan()), 10., Progress())
        original_plot = Axes.plot
        drawn = []

        def record(axis, x, y, *args, **kwargs):
            drawn.append(np.asarray(x).copy())
            return original_plot(axis, x, y, *args, **kwargs)

        with tempfile.TemporaryDirectory() as temporary, patch.object(Axes, 'plot', new=record):
            save_apply_plan_jpeg(Path(temporary), apply, Progress())
        self.assertEqual(len(drawn), 4)
        self.assertTrue(all(np.max(x) <= 5. or np.min(x) >= 7. for x in drawn))

    def test_invalid_or_wrong_duration_native_plan_does_not_fall_back_to_arrays(self):
        for plan in (None, {}, {**gap_plan(), 'status': 'NEEDS_BOUNDARY_REVIEW'}):
            with self.subTest(plan=plan), self.assertRaises((ValueError, TypeError, KeyError)):
                build_apply_map(stale_arrays(plan), 10., Progress())
        with self.assertRaises(ValueError):
            build_apply_map(stale_arrays(gap_plan()), 11., Progress())

    def test_segmented_renderer_refuses_exact_plan_before_deleting_existing_output(self):
        apply = build_apply_map(stale_arrays(gap_plan()), 10., Progress())
        with self.assertRaises(ValueError):
            build_render_segments(apply)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / 'source_SYNCED.wav'
            old.write_bytes(b'Keep this existing output untouched.')
            with self.assertRaises(ValueError):
                render_target_with_sync_map(SimpleNamespace(), apply, root, Progress())
            self.assertEqual(old.read_bytes(), b'Keep this existing output untouched.')

    def test_ordinary_array_path_keeps_its_established_interpolation_contract(self):
        source = np.array([0., 1., 2.])
        offsets = np.array([.003, .004, .005])
        mapping = dict(target_time=source, reference_time=source+offsets, offset=offsets,
                       confidence=np.array([.9, .8, .95]))
        apply = build_apply_map(mapping, 2., Progress())
        np.testing.assert_array_equal(apply['offset'], np.interp(apply['target_time'], source, offsets))
        np.testing.assert_array_equal(apply['reference_time'], apply['target_time']+apply['offset'])
        self.assertNotIn('native_clock_plan', apply)
        self.assertEqual(source_map_report_coordinates(mapping)['confidence'], [.9, .8, .95])
        self.assertNotIn('native_clock_plan', source_map_report_coordinates(mapping))
        self.assertTrue(build_render_segments(apply))


if __name__ == '__main__':
    unittest.main()
