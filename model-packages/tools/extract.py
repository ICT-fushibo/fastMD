"""Reproducibly extract single-family distributions without a fastmd dependency."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_SOURCE=ROOT.parent
FAMILIES={
    'matris':dict(default='matris_10m_oam',deps=[],module='matris.adapter',loader='load_matris'),
    'mace':dict(default='mace_mpa_0',deps=['mace-torch==0.3.16'],module='mace',loader='load_mace'),
    'sevennet':dict(default='sevennet_0',deps=['sevenn==0.13.0'],module='sevennet',loader='load_sevennet'),
    'orb':dict(default='orb_v3',deps=['orb-models==0.5.4','dm-tree==0.1.8','cached-path==1.8.10'],module='orb',loader='load_orb'),
    'chgnet':dict(default='chgnet_0_3_0',deps=['chgnet==0.4.2'],module='chgnet',loader='load_chgnet'),
    'nequip':dict(default='nequip',deps=['nequip==0.14.0'],module='nequip',loader='load_nequip'),
    # fairchem 1.10's metadata pins torch 2.4, whereas the inherited tested
    # compatibility runtime uses 2.6. Install that external backend explicitly
    # with --no-deps; do not publish an unsatisfiable dependency graph.
    'esen':dict(default='esen',deps=[],module='esen',loader='load_esen'),
}

def sha(data):return hashlib.sha256(data).hexdigest()
def put(path,text):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8',newline='\n')

def specialize_registry(text,family,default):
    tree=ast.parse(text)
    for node in tree.body:
        if isinstance(node,ast.Assign):
            names=[x.id for x in node.targets if isinstance(x,ast.Name)]
            if 'MODELS' in names:
                node.value.elts=[e for e in node.value.elts if e.args[0].value==family]
                assert len(node.value.elts)==1
            elif 'DEFAULT' in names:node.value=ast.Constant(family)
            elif 'PLAN_RECORDERS' in names and family!='matris':node.value=ast.Tuple(elts=[],ctx=ast.Load())
        elif isinstance(node,ast.FunctionDef):
            if node.name=='_is_adapter' and family!='matris':
                node.body=[s for s in node.body if not (isinstance(s,ast.If) and isinstance(s.test,ast.Call) and s.test.func.id=='isinstance' and len(s.test.args)>1 and isinstance(s.test.args[1],ast.Call))]
            if node.name=='as_adapter' and family!='matris':
                node.body=ast.parse('''
if _is_adapter(model):
    return model
raise TypeError("Pass this package's load() adapter; implicit MatRIS wrapping is unavailable in a single-family package")
''').body
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'

def included(rel,family):
    parts=rel.parts
    if '__pycache__' in parts or rel.suffix not in ('.py','.json','.npz','.npy','.pt','.txt','.cuh'):return False
    if parts[0]=='models':
        name=parts[1]
        if name=='__init__.py' or name=='matris':return True  # shared engine kernels retain their original attribution
        if name=='operator_rewrites.py':return family in ('orb','esen')
        if name in (family+'.py',family+'_ops'):return True
        return family=='orb' and name=='orb_graph.py'
    if parts[0]=='adapters' and rel.stem in (*FAMILIES,'orb_graph','m3gnet'):
        return rel.stem==family or (family=='orb' and rel.stem=='orb_graph')
    if parts[0]=='ops' and rel.stem.startswith(('orb_','esen_','triton_esen')):
        return (family=='orb' and rel.stem.startswith('orb_')) or (family=='esen' and 'esen' in rel.stem)
    return True

def extract(source,family,package_version='0.1.3'):
    spec=FAMILIES[family];name='fastmd_'+family;namespace=name+'._runtime';dist='fastmd-'+family
    dest=ROOT/'packages'/dist
    previous=dest/'extraction-manifest.json'
    if previous.exists():
        # Only overwrite files still equal to our previous generated snapshot.
        for rel,old in json.loads(previous.read_text(encoding='utf-8')).get('generated',{}).items():
            path=dest/rel
            if path.exists() and sha(path.read_bytes())!=old:raise RuntimeError('Edited generated file: '+str(path))
    manifest={};generated={}
    for path in sorted((source/'fastmd').rglob('*')):
        if not path.is_file():continue
        rel=path.relative_to(source/'fastmd')
        if not included(rel,family):continue
        data=path.read_bytes();manifest[str(rel).replace('\\','/')]=sha(data)
        output=dest/'src'/name/'_runtime'/rel
        if path.suffix=='.py':
            text=data.decode('utf-8-sig')
            if rel.as_posix()=='models/__init__.py':text=specialize_registry(text,family,spec['default'])
            if rel.as_posix()=='models/operator_rewrites.py':
                tree=ast.parse(text)
                tree.body=[x for x in tree.body if not (isinstance(x,ast.FunctionDef) and x.name in ('install_orb','install_esen') and x.name!='install_'+family)]
                text=ast.unparse(tree)+'\n'
            if rel.as_posix()=='__init__.py' and family!='matris':
                text='\n'.join(line for line in text.splitlines() if '"MatRIS":' not in line)+'\n'
            if rel.parts[0]=='interfaces' or rel.as_posix()=='models/__init__.py':
                text=text.replace('"matris_10m_oam"',repr(spec['default'])).replace("'matris_10m_oam'",repr(spec['default']))
                if rel.as_posix()=='interfaces/neb.py':text=text.replace("model='matris'",'model='+repr(spec['default']))
            text=re.sub(r'\bfastmd\b',namespace,text)
            # Import namespaces are private; public wire-format identifiers
            # must remain compatible with existing FastMD restart/report files.
            for wire in ('distributed.md/1','engine_plan/1','op_selection/2','layered_precision/1'):
                text=text.replace(namespace+'.'+wire,'fastmd.'+wire)
            ast.parse(text)
            put(output,text)
        else:output.parent.mkdir(parents=True,exist_ok=True);output.write_bytes(data)
    # A stable, model-specific public API. No import-time torch/model dependency.
    public=(ROOT/'templates/public_init.py').read_text(encoding='utf-8').replace('@FAMILY@',family).replace('@DEFAULT@',spec['default']).replace('@VERSION@',package_version)
    put(dest/'src'/name/'__init__.py',public)
    for filename in ('api.py','cli.py'):
        put(dest/'src'/name/filename,(ROOT/'templates'/filename).read_text(encoding='utf-8'))
    base=['ase>=3.23','numpy>=1.26','pymatgen>=2024.9.10']
    base+=['torch>=2.8,<2.10'] if family=='nequip' else ['torch>=2.6,<2.7'] if family=='esen' else ['torch>=2.6']
    base+=spec['deps']
    gpu=['nvalchemi-toolkit-ops>=0.4.1,<0.5','warp-lang>=1.13']
    if family!='esen':gpu+=['torch>=2.8']
    pyproject=f'''[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"
[project]
name = "{dist}"
version = "{package_version}"
description = "Independent FastMD {family} inference, MD, relaxation and NEB"
readme = "README.md"
requires-python = ">=3.10"
license = {{file = "LICENSE"}}
dependencies = {json.dumps(base)}
[project.optional-dependencies]
gpu = {json.dumps(gpu)}
test = ["pytest>=8"]
[project.scripts]
{dist} = "{name}.cli:main"
[tool.setuptools.packages.find]
where = ["src"]
include = ["{name}*"]
[tool.setuptools]
license-files = ["LICENSE", "NOTICE", "licenses/*.txt"]
[tool.setuptools.package-data]
"*" = ["*.json", "*.npz", "*.npy", "*.pt", "*.txt", "*.cuh"]
'''
    put(dest/'pyproject.toml',pyproject)
    for filename in ('LICENSE','NOTICE'):
        shutil.copy2(source/filename,dest/filename)
    for path in (source/'licenses').glob('*'):
        (dest/'licenses').mkdir(exist_ok=True);shutil.copy2(path,dest/'licenses'/path.name)
    readme=(ROOT/'templates/README.md').read_text(encoding='utf-8').replace('@FAMILY@',family).replace('@DIST@',dist).replace('@IMPORT@',name).replace('@DEFAULT@',spec['default'])
    if family=='chgnet':readme=readme.replace("model_path='checkpoint', ",'')
    if family in ('mace','sevennet') and package_version=='0.1.0':
        readme=readme.replace("InferenceConfig(execution='whole_step', optimization_profile='generic')","InferenceConfig(execution='whole_step', optimization_profile='generic')")
    if family=='nequip':
        readme=readme.replace("result = fm.md(atoms, model_path='checkpoint', device='cuda', steps=100,\n               ensemble='nve', timestep=0.25,\n               config=fm.InferenceConfig(execution='whole_step', optimization_profile='generic'))", "adapter = fm.load(model_path='checkpoint', device='cuda', fixed_shape=True, kernel='upstream')\ntry:\n    result = fm.md(atoms, model=adapter, device='cuda', steps=100,\n                   ensemble='nvt_nhc', timestep=0.25,\n                   config=fm.InferenceConfig(execution='whole_step', optimization_profile='generic'))\nfinally:\n    adapter.close()")
    if family=='nequip':
        readme=readme.replace("result = fm.neb(images, model_path='checkpoint', device='cuda', climb=True,", "adapter = fm.load(model_path='checkpoint', device='cuda', fixed_shape=True, kernel='upstream')\nresult = fm.neb(images, model=adapter, device='cuda', climb=True,")
        readme=readme.replace('print(result.converged, result.barrier_forward, result.barrier_reverse)', 'print(result.converged, result.barrier_forward, result.barrier_reverse)\nadapter.close()')
        start=readme.index('result = fm.neb(images, model=adapter')
        end=readme.index('adapter.close()',start)
        body=readme[start:end]
        readme=readme[:start]+'try:\n'+''.join('    '+line+'\n' for line in body.rstrip().splitlines())+'finally:\n    adapter.close()'+readme[end+len('adapter.close()'):]
    put(dest/'README.md',readme)
    install=(ROOT/'qiwu/INSTALL.md').read_text(encoding='utf-8')
    install=install.replace('本目录脚本使用新前缀', '总交付目录中的 qiwu/ 脚本使用新前缀')
    install=install.replace('使用提供的 `job.sh`：', '以下命令在总交付根目录执行，使用其中的 `qiwu/job.sh`；单独分发本包时请把应用脚本放入自己的 Slurm 作业：')
    put(dest/'INSTALL.md',install)
    put(dest/'MANIFEST.in','include LICENSE NOTICE README.md INSTALL.md extraction-manifest.json\nrecursive-include licenses *.txt\nrecursive-include examples *.py\nrecursive-include tests *.py\n')
    put(dest/'examples/smoke.py',(ROOT/'templates/example.py').read_text(encoding='utf-8').replace('@IMPORT@',name))
    put(dest/'tests/test_install.py',(ROOT/'templates/test_install.py').read_text(encoding='utf-8').replace('@IMPORT@',name).replace('@FAMILY@',family))
    for p in dest.rglob('*'):
        if p.is_file() and p!=previous and not any(x in p.parts for x in ('__pycache__','build','dist')) and '.egg-info' not in str(p):generated[p.relative_to(dest).as_posix()]=sha(p.read_bytes())
    put(previous,json.dumps(dict(family=family,namespace=namespace,source_files=manifest,generated=generated),indent=2)+'\n')
    return dict(family=family,distribution=dist,import_name=name,files=len(manifest),project=str(dest))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=DEFAULT_SOURCE);p.add_argument('--family',choices=list(FAMILIES));p.add_argument('--package-version',default='0.1.3');a=p.parse_args()
    print(json.dumps([extract(a.source,f,package_version=a.package_version) for f in ([a.family] if a.family else FAMILIES)],indent=2))
