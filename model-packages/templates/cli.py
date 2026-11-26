"""Read-only installation diagnostics, without downloading weights."""
import argparse
import importlib.metadata
import json
from . import FAMILY,DEFAULT_MODEL,__version__

def main():
    p=argparse.ArgumentParser(prog='fastmd-'+FAMILY)
    p.add_argument('command',choices=['doctor','models'])
    p.add_argument('--require-gpu',action='store_true')
    a=p.parse_args()
    if a.command=='models':
        print(json.dumps(dict(family=FAMILY,default_model=DEFAULT_MODEL,checkpoint='Use a supported upstream checkpoint; see README.md'),indent=2));return 0
    names=['torch','numpy','ase','pymatgen']
    model={'matris':None,'mace':'mace-torch','sevennet':'sevenn','orb':'orb-models','chgnet':'chgnet','nequip':'nequip','esen':'fairchem-core'}[FAMILY]
    if model:names.append(model)
    data=dict(package=__package__,version=__version__,family=FAMILY,dependencies={});ok=True
    for name in names:
        try:data['dependencies'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:data['dependencies'][name]=None;ok=False
    if a.require_gpu:
        try:
            import torch
            data['cuda_available']=torch.cuda.is_available();ok &= data['cuda_available']
            if data['cuda_available']:data['gpu']=torch.cuda.get_device_name()
            for name in ('warp-lang','nvalchemi-toolkit-ops'):data['dependencies'][name]=importlib.metadata.version(name)
        except Exception as error:data['gpu_error']=str(error);ok=False
    data['ok']=bool(ok);print(json.dumps(data,indent=2));return 0 if ok else 1

if __name__=='__main__':raise SystemExit(main())
