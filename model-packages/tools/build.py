"""Build each project's wheel and sdist without importing its runtime."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
(ROOT/'dist').mkdir(exist_ok=True);(ROOT/'build-logs').mkdir(exist_ok=True)
artifacts=[]
for project in sorted((ROOT/'packages').iterdir()):
    with (ROOT/'build-logs'/(project.name+'.log')).open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-m','pip','wheel','--no-cache-dir','--no-deps','--no-build-isolation',str(project),'-w',str(ROOT/'dist')],stdout=log,stderr=log,check=True)
        subprocess.run([sys.executable,'-c','from setuptools.build_meta import build_sdist; build_sdist('+repr(str(ROOT/'dist'))+')'],cwd=project,stdout=log,stderr=log,check=True)
    print(project.name,'built',flush=True)
for p in sorted((ROOT/'dist').iterdir()):
    # setuptools' temporary sdist can carry restrictive Windows ACLs. Recreate
    # identical bytes under the output directory's inherited ACL for delivery.
    if sys.platform=='win32' and p.name.endswith('.tar.gz'):
        temporary=p.with_name(p.name+'.readable');temporary.write_bytes(p.read_bytes());temporary.replace(p)
    if p.is_file():artifacts.append(dict(file=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(ROOT/'dist-manifest.json').write_text(json.dumps(artifacts,indent=2)+'\n')
