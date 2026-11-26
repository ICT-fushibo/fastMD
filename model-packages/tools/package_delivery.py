"""Bundle independent projects and reproducibility files, without model weights."""
from pathlib import Path
import hashlib
import json
import zipfile
ROOT=Path(__file__).resolve().parents[1]
target=ROOT/'fastmd-seven-packages.zip'
roots=['packages','dist','tools','templates','qiwu','reference']
files=[]
for name in roots:
    for path in (ROOT/name).rglob('*'):
        if not path.is_file():continue
        rel=path.relative_to(ROOT)
        if any(part in ('__pycache__','build','.pytest_cache') or part.endswith('.egg-info') for part in rel.parts):continue
        files.append(path)
for name in ['README.md','PLAN.md','REPORT.md','SOURCE.json','reference-sha256.json','dist-manifest.json','packages.json']:
    if (ROOT/name).exists():files.append(ROOT/name)
manifest={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}
(ROOT/'delivery-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for path in sorted(set(files)):
        archive.write(path,arcname='fastmd-seven-packages/'+path.relative_to(ROOT).as_posix())
    archive.write(ROOT/'delivery-manifest.json',arcname='fastmd-seven-packages/delivery-manifest.json')
with zipfile.ZipFile(target) as archive:
    assert archive.testzip() is None
    for name,expected in manifest.items():assert hashlib.sha256(archive.read('fastmd-seven-packages/'+name)).hexdigest()==expected,name
result=dict(file=target.name,bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),files=len(manifest))
(ROOT/'delivery.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
