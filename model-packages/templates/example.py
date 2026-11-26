"""Usage: python smoke.py structure.cif --checkpoint /path/to/weights --device cuda"""
import argparse
from ase.io import read
import @IMPORT@ as fm
p=argparse.ArgumentParser();p.add_argument('structure');p.add_argument('--checkpoint');p.add_argument('--device',default='cuda');a=p.parse_args()
atoms=read(a.structure)
with fm.calc(model_path=a.checkpoint,device=a.device,config=fm.InferenceConfig(execution='eager')) as calc:
    atoms.calc=calc
    print('energy_eV',atoms.get_potential_energy());print('forces_eV_A',atoms.get_forces())
