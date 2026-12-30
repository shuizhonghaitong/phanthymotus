"""Stage immutable language buckets on the device's local model volume."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def stage(source, target, manifest):
    records = json.loads(manifest.read_text())
    languages = set('zh en ja th ru de fr es'.split())
    if set(records) != languages:
        raise ValueError('The manifest must cover all eight languages')
    if target.exists():
        raise FileExistsError('Use a fresh destination for each revision')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        bundle = Path(tmp) / 'b312'
        for lang in sorted(languages):
            dst = bundle / lang
            dst.mkdir(parents=True)
            files = records[lang]['sha256']
            if set(files) not in ({'encoder.pt', 'head.pt'}, {'encoder.pt', 'head.pt', 'ngram.bin'}):
                raise ValueError('Unexpected language assets')
            for name, expected in files.items():
                src = source / lang / name
                if src.is_symlink() or not src.is_file():
                    raise ValueError('Missing or linked model asset')
                shutil.copyfile(src, dst / name)
                if digest(dst / name) != expected:
                    raise ValueError(f'Checksum mismatch for {lang}/{name}')
            size = int(subprocess.check_output(['du', '-sb', str(dst)]).split()[0])
            if size > 104857600:
                raise ValueError(f'{lang} exceeds 100 MiB')
            print(lang, size)
        bundle.rename(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('source', 'target', 'manifest'):
        parser.add_argument(key, type=Path)
    stage(**vars(parser.parse_args()))
