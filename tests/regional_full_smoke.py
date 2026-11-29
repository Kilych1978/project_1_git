"""Manual 12-stage regional-fallback routing smoke using generated audio only.

Run: python -m tests.regional_full_smoke /workspace/audio-sync-review/regional-full-smoke-20261129
Only input choices and the OLD raw-clock proposal are mocked. All regional
observers, fitting, source guards, native rendering and file checks are real.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
from scipy.signal import fftconvolve, firwin

from .helpers import read_audio, write_audio
from .test_onset_native_integration import _event_lag


RATE = 12000
DURATION = 720.
CLOCK_RATE = 1.0013
INTERCEPT = .071


def _hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    stat = path.stat()
    return dict(sha256=digest.hexdigest(), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _eq(samples, low=None, high=None):
    cut = high if low is None else low if high is None else [low, high]
    return fftconvolve(samples, firwin(63, cut, pass_zero=low is None, fs=RATE), mode='same').astype(np.float32)


def _events(seed):
    rng = np.random.default_rng(seed)
    samples = np.zeros(round(DURATION * RATE), np.float32)
    events = .5 + np.cumsum(rng.uniform(.11, .38, 4000))
    events = events[events < DURATION - .5]
    for event in events:
        length = round(rng.uniform(.025, .075) * RATE)
        time_axis = np.arange(length) / RATE
        envelope = np.minimum(time_axis / .0018, 1.) * np.exp(-time_axis / rng.uniform(.009, .025))
        frequency = rng.uniform(350., 4800.)
        chirp = np.sin(2 * np.pi * (frequency * time_axis + rng.uniform(-4500, 4500) * time_axis ** 2))
        attack = (.6 * rng.normal(size=length) + .4 * chirp) * envelope * rng.uniform(.05, .30)
        start = round(event * RATE)
        samples[start:start + length] += attack.astype(np.float32)
    return samples, events


def _generate(directory):
    common, events = _events(34891)
    different, _ = _events(78124)
    t = np.arange(len(common)) / RATE
    rng = np.random.default_rng(992)
    voice = (.006 * np.sin(2 * np.pi * (190 * t + 1.1 * np.sin(.7 * t)))
             + .003 * rng.normal(size=len(t))).astype(np.float32)
    # FL intentionally has no shared event waveform: real channel search must
    # find the common EQ music in FR/SR, as in differing dialogue mixes.
    reference = np.stack([
        different * .5 + voice,
        -.7 * _eq(common, 250, 5200) + voice * .2,
        voice + different * .15,
        _eq(common, high=180) * .5,
        different * .2 + voice * .2,
        _eq(common, 1100, 5000) * .8 + voice * .1,
    ], axis=1).astype(np.float32)
    rp, tp = directory / '01_reference.wav', directory / '02_source.wav'
    write_audio(rp, reference, rate=RATE, layout='5.1')
    del reference
    warped = np.interp(CLOCK_RATE * t + INTERCEPT, t, common, left=0., right=0.).astype(np.float32)
    mono = -.63 * _eq(warped, 400, 5100)
    mono += (.0011 * rng.normal(size=len(t))
             + .002 * np.sin(2 * np.pi * (241 * t + .7 * np.cos(.9 * t)))).astype(np.float32)
    write_audio(tp, np.repeat(mono[:, None], 2, axis=1), rate=RATE, layout='stereo')
    common.tofile(directory / 'fixture_common.f32')
    return rp, tp, events


def main():
    directory = Path(sys.argv[1]).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    print('GENERATING720: physical 5.1 REF and stereo SOURCE; all synthetic', flush=True)
    if '--reuse-inputs' in sys.argv:
        inputs_directory=Path(sys.argv[sys.argv.index('--reuse-inputs')+1]).resolve()
        previous=json.loads((inputs_directory/'FIXTURE.json').read_text())
        assert previous['true_clock']==dict(rate=CLOCK_RATE,intercept_sec=INTERCEPT)
        for name in ('01_reference.wav','02_source.wav','fixture_common.f32'):
            os.link(inputs_directory/name,directory/name)
        rp,tp=directory/'01_reference.wav',directory/'02_source.wav'
        events=np.asarray(previous['independent_reference_events_sec'],dtype=float)
    else:
        rp, tp, events = _generate(directory)
    identities = {str(path): _hash(path) for path in (rp, tp)}
    fixture = dict(duration_sec=DURATION, sample_rate=RATE, source_channels=2, reference_channels=6,
                   source_codec='pcm_f32le', reference_codec='pcm_f32le',
                   true_clock=dict(rate=CLOCK_RATE, intercept_sec=INTERCEPT), source_identities=identities,
                   independent_reference_events_sec=events.tolist(), user_audio_used=False)
    (directory / 'FIXTURE.json').write_text(json.dumps(fixture, indent=2) + '\n')
    old_refusal = dict(status='UNVERIFIED', reason='SMOKE_ROUTING_FORCE_OLD_RAW_REFUSAL',
                       plan_candidate=None, raw_observations=[], render_authorized=False,
                       actual_output_verified=False, eligibility=dict(eligible=False, reasons=['FORCED_OLD_PATH_REFUSAL']))
    import scanner
    import launcher
    error = None
    summary = dict(passed=False, smoke_scope='FULL_MAIN_REGIONAL_FALLBACK_WITH_OLD_RAW_FORCED_UNKNOWN',
                   forced_old_raw_refusal=True, all_new_dsp_and_guards_real=True)
    try:
        print('RUNNING_REAL_MAIN: new regional fallback must be selected from original inputs', flush=True)
        with patch.object(scanner, 'BASE_DIR', directory), \
             patch('builtins.input', side_effect=['1', '1', 'y', 'y']), \
             patch('stable_coarse_proposal.propose_stable_coarse', return_value=old_refusal) as old_mono, \
             patch('stable_coarse_proposal.propose_stable_coarse_from_banks', return_value=old_refusal) as old_banks:
            launcher.main()
        summary['forced_old_calls'] = dict(mono=old_mono.call_count, physical_banks=old_banks.call_count)
        finals = list(directory.glob('*_WAVEFORM_SYNC*/FINAL_SYNC_MAP.json'))
        assert len(finals) == 1, 'Real main did not finish all stages/save FINAL_SYNC_MAP.json'
        final_path = finals[0]
        report = json.loads(final_path.read_text())
        summary['final_report'] = str(final_path)
        proposal = json.loads((final_path.parent / 'STABLE_CLOCK_REPORT.json').read_text())
        summary['regional_status'] = proposal['status']
        summary['regional_eligibility'] = proposal.get('eligibility')
        assert proposal['proposal_basis'] == 'REGIONAL_SOURCE_ONSETS', proposal.get('reason')
        assert report['source_clock_proposal_basis'] == 'REGIONAL_SOURCE_ONSETS', report['source_clock_proposal_basis']
        assert report['source_clock_is_raw_proof'] is False
        assert report['output_created'], 'All actual-file guards must accept the written output'
        plan = report['native_clock_plan']
        assert len(plan['clocks']) == 1 and len(plan['mapping']['pieces']) == 1
        assert not plan['unresolved_boundaries']
        comparison = report['render_aware_non_regression']['final_comparison']
        assert comparison['passed'] and comparison['regression_count'] == 0, comparison
        assert comparison['improvement_count'] >= 10, comparison['improvement_count']
        assert report['synchronization_status']=='SYNCHRONIZED',report['synchronization_status']
        assert report['final_render_duration_check']
        output = Path(report['output_file'])
        info, actual = read_audio(output)
        assert (info.codec, info.sample_rate, info.channels) == ('pcm_f32le', RATE, 2)
        assert actual.shape == (round(DURATION * RATE), 2)
        np.testing.assert_array_equal(actual[:, 0], actual[:, 1])
        peak = float(np.max(abs(actual)))
        assert peak < .9, peak
        common = np.memmap(directory / 'fixture_common.f32', mode='r', dtype='<f4')
        try:
            probes = np.linspace(20., DURATION - 20., 15)
            lags = [_event_lag(common, actual[:, 0], min(events, key=lambda value: abs(value - query)))
                    for query in probes]
        finally:
            common._mmap.close()
        assert max(abs(value) for value in lags) <= .012, lags
        summary.update(passed=True, output_file=str(output), source_clock_proposal_basis=proposal['proposal_basis'],
                       exact_clock=plan['clocks'][0], fixed_reference_compared_points=comparison['considered_points'],
                       actual_improvements=comparison['improvement_count'], actual_regressions=comparison['regression_count'],
                       output_peak=peak, independent_event_lags_sec=lags, synchronization_status=report['synchronization_status'])
    except BaseException as caught:
        error = caught
        summary.update(error_type=type(caught).__name__, error=str(caught), traceback=traceback.format_exc())
        print('SMOKE_STOPPED:', type(caught).__name__, str(caught), flush=True)
    finally:
        summary['source_identities_unchanged'] = identities == {str(path): _hash(path) for path in (rp, tp)}
        summary['elapsed_sec'] = time.monotonic() - started
        stable = list(directory.glob('*_WAVEFORM_SYNC*/STABLE_CLOCK_REPORT.json'))
        if stable:
            report = json.loads(stable[0].read_text())
            summary['source_proposal_report'] = str(stable[0])
            summary['source_proposal_status'] = report.get('status')
            summary['source_proposal_basis'] = report.get('proposal_basis')
            summary['source_proposal_reason'] = report.get('reason')
            summary['source_proposal_eligibility'] = report.get('eligibility')
            summary['regional_report'] = report.get('regional_clock_report')
        (directory / 'REGIONAL_FULL_SMOKE_SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
        print('SMOKE_SUMMARY:', json.dumps({k: v for k, v in summary.items() if k not in {'regional_report', 'traceback'}}, ensure_ascii=False), flush=True)
    assert summary['source_identities_unchanged'], 'Source identity changed'
    if error:
        raise error
    assert summary['passed']


if __name__ == '__main__':
    main()
