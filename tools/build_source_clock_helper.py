"""Build the isolated diagnostic helper; never bundle audio or render code."""
import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
NAME = 'WaveSync_Source_Clock_Analysis_20261129'
FILES = (
    'ANALYZE_SOURCE_CLOCKS.cmd', 'analyze_source_clocks.py', 'collect_analysis_clips.py',
    'regional_clock_proposal.py', 'clock_search_hints.py', 'onset_clock.py',
    'joint_envelope_clock.py', 'coarse_features.py', 'coarse_matcher.py',
    'clock_plan.py', 'stable_clock.py', 'common.py', 'config.py',
    'progress_display.py', 'console_ru.py', 'pcm_core/__init__.py', 'pcm_core/model.py',
)


def main():
    contents = {name: (ROOT/name).read_bytes() for name in FILES}
    contents['START_HERE_RU.txt'] = (ROOT/'docs/ANALYZE_SOURCE_CLOCKS_RU.md').read_bytes()
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    contents['MANIFEST_SHA256.json'] = (json.dumps(manifest, ensure_ascii=False, indent=2)+'\n').encode()
    directory=ROOT/'releases'
    directory.mkdir(exist_ok=True)
    destination=directory/(NAME+'.zip')
    temporary=destination.with_suffix('.zip.tmp')
    try:
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
            for name,data in sorted(contents.items()):
                info=zipfile.ZipInfo(NAME+'/'+name,(2026,11,29,0,0,0))
                info.compress_type=zipfile.ZIP_DEFLATED
                info.external_attr=0o100644<<16
                archive.writestr(info,data)
        with zipfile.ZipFile(temporary) as archive:
            assert archive.testzip() is None
            for name,digest in manifest.items():
                assert hashlib.sha256(archive.read(NAME+'/'+name)).hexdigest()==digest
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    digest=hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix('.zip.sha256').write_text(digest+'  '+destination.name+'\n')
    print(destination.name,destination.stat().st_size,'bytes',digest)


if __name__=='__main__':
    main()
