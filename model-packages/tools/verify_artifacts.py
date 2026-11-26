"""Ensure installed payload matches the generated source, including late edits."""
from pathlib import Path
import hashlib
import json
import tarfile
import zipfile
ROOT=Path(__file__).resolve().parents[1]
for project in sorted((ROOT/'packages').iterdir()):
    name=project.name.replace('-','_')
    wheel=next((ROOT/'dist').glob(name+'-*.whl'))
    with zipfile.ZipFile(wheel) as archive:
        for path in (project/'src'/name).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                rel=path.relative_to(project/'src').as_posix()
                assert archive.read(rel)==path.read_bytes(),(wheel.name,rel)
    sdist=next((ROOT/'dist').glob(name+'-*.tar.gz'))
    with tarfile.open(sdist) as archive:
        members={m.name.partition('/')[2]:m for m in archive.getmembers() if m.isfile()}
        for rel in ['pyproject.toml','README.md','INSTALL.md','LICENSE','NOTICE','extraction-manifest.json','tests/test_install.py']:
            assert archive.extractfile(members[rel]).read()==(project/rel).read_bytes(),(sdist.name,rel)
    manifest=json.loads((project/'extraction-manifest.json').read_text())
    for rel,expected in manifest['generated'].items():
        assert hashlib.sha256((project/rel).read_bytes()).hexdigest()==expected,(project.name,rel)
    print(project.name,'wheel, sdist and manifest match')
