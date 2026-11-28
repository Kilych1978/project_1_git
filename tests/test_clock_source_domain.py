"""Source-event evidence must describe samples that survive actual rendering."""
import unittest

import numpy as np

from clock_plan import (assemble_clock_plan, clock_map_reference_at,
                        clock_plan_offset_at, time_map_from_clock_plan)


class ClockSourceDomainTests(unittest.TestCase):
    def omission_plan(self):
        return assemble_clock_plan(
            [dict(rate=1., intercept_sec=0.), dict(rate=1., intercept_sec=-2.)],
            [dict(axis='reference', interval_sec=[5.,5.], point_sec=5.,
                  decision='RAW_UNIQUE_BOUNDARY', independent_sides_verified=True)], 10., 8.)

    def test_source_omission_is_half_open_and_roundtrips(self):
        plan = self.omission_plan()
        mapping = time_map_from_clock_plan(plan)
        source = np.array([0., 4.999, 5., 6., 6.999, 7., 9.999, 10.])
        actual = clock_map_reference_at(mapping, source, 8.)
        expected = [0., 4.999, np.nan, np.nan, np.nan, 5., 7.999, np.nan]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertIsNone(clock_plan_offset_at(plan, 5.))
        self.assertEqual(clock_plan_offset_at(plan, 7.), -2.)
        self.assertIsNone(clock_plan_offset_at(plan, 10.))

    def test_reference_gap_selects_right_clock_at_shared_source_cut(self):
        plan = assemble_clock_plan(
            [dict(rate=1., intercept_sec=0.), dict(rate=1., intercept_sec=2.)],
            [dict(axis='source', interval_sec=[5.,5.], point_sec=5.,
                  decision='RAW_UNIQUE_BOUNDARY', independent_sides_verified=True)], 10., 12.)
        self.assertEqual(clock_plan_offset_at(plan, 5.), 2.)
        mapping = time_map_from_clock_plan(plan)
        np.testing.assert_allclose(clock_map_reference_at(mapping, [4.999,5.,5.001],12.),
                                   [4.999,7.,7.001], atol=1e-12)

    def test_reference_crop_cannot_preserve_an_event_outside_written_output(self):
        plan = assemble_clock_plan([dict(rate=1., intercept_sec=-2.)], [], 10., 7.)
        mapping = time_map_from_clock_plan(plan)
        np.testing.assert_allclose(clock_map_reference_at(mapping, [0.,1.999,2.,8.999,9.,10.],7.),
                                   [np.nan,np.nan,0.,6.999,np.nan,np.nan],atol=1e-12)

    def test_invalid_event_times_rejected(self):
        mapping = time_map_from_clock_plan(self.omission_plan())
        for values in ([float('nan')], [float('inf')]):
            with self.assertRaises(ValueError):
                clock_map_reference_at(mapping, values, 8.)


if __name__ == '__main__':
    unittest.main()
