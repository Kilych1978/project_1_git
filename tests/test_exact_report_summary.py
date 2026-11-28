"""Pre-apply summaries must agree with the compiled clock, not a stale plot."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from clock_plan import assemble_clock_plan
from reports import _map_offset_summary, prompt_before_apply, save_sync_effectiveness_report


class ExactReportSummaryTests(unittest.TestCase):
    def mapping(self):
        plan = assemble_clock_plan(
            [dict(rate=1., intercept_sec=0.),dict(rate=1.,intercept_sec=1.)],
            [dict(axis='source',interval_sec=[5.,5.],point_sec=5.,
                  decision='RAW_UNIQUE_BOUNDARY',independent_sides_verified=True)],10.,11.)
        return dict(native_clock_plan=plan, offset=np.array([.25,.25]))

    def test_native_summary_ignores_stale_nominal_offsets(self):
        self.assertEqual(_map_offset_summary(self.mapping()),(1.,0.,1.))
        with self.assertRaises(ValueError):
            _map_offset_summary(dict(native_clock_plan=None,offset=np.array([.25,.25])))

    def test_written_and_console_summaries_share_exact_geometry(self):
        selected=SimpleNamespace(reference=SimpleNamespace(path='reference.wav'),
                                 target=SimpleNamespace(path='source.wav',codec_name='pcm_s16le'))
        with tempfile.TemporaryDirectory() as directory:
            path=save_sync_effectiveness_report(Path(directory),selected,{},self.mapping())
            report=path.read_text()
        self.assertIn('Maximum absolute map correction: 1.000000 s',report)
        self.assertIn('End map offset: +1.000000 s',report)
        console=io.StringIO()
        with contextlib.redirect_stdout(console), patch('builtins.input',return_value='n'):
            self.assertFalse(prompt_before_apply(selected,self.mapping(),{},dict(encoder='pcm_s16le')))
        self.assertIn('1000.0 мс',console.getvalue())
        self.assertIn('+1.000000 s',console.getvalue())


if __name__=='__main__':
    unittest.main()
