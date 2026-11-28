"""Build the reproducible three-file drop-in collector; never bundle audio."""
from __future__ import annotations

import hashlib
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
NAME = 'PIANO_QUALITY_COLLECTOR_v1.zip'
FILES = (
    ('COLLECT_PIANO_QUALITY.cmd', 'COLLECT_PIANO_QUALITY.cmd'),
    ('collect_piano_quality.py', 'collect_piano_quality.py'),
    ('docs/PIANO_QUALITY_COLLECTOR_RU.md', 'PIANO_QUALITY_COLLECTOR_RU.md'),
)


def build(root=ROOT):
    root = Path(root)
    payloads = {name: (root / source).read_bytes() for source, name in FILES}
    directory = root / 'releases'
    directory.mkdir(exist_ok=True)
    destination = directory / NAME
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, payload in sorted(payloads.items()):
            item = zipfile.ZipInfo(name, (2026, 11, 28, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, payload, compresslevel=9)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(payloads):
            raise RuntimeError('Collector archive CRC or file list verification failed.')
        for name, payload in payloads.items():
            if hashlib.sha256(archive.read(name)).digest() != hashlib.sha256(payload).digest():
                raise RuntimeError('Collector archive hash mismatch: ' + name)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix('.zip.sha256').write_text(digest + '  ' + destination.name + '\n', encoding='ascii')
    print(destination.name, destination.stat().st_size, 'bytes', digest)
    return destination, digest


if __name__ == '__main__':
    build()
