"""Small convenience API over the extracted simulation implementation."""
from dataclasses import dataclass
from . import DEFAULT_MODEL,FAMILY

def load(model=DEFAULT_MODEL,**kwargs):
    """Load this family's adapter; close it after its last user finishes."""
    if (FAMILY=='nequip' and any(k in kwargs for k in ('fixed_shape','kernel'))) or (FAMILY=='sevennet' and 'modal' in kwargs):
        from importlib import import_module
        loader=getattr(import_module('._runtime.models.'+FAMILY,__package__),'load_'+FAMILY)
        return loader(model,**kwargs)
    from ._runtime import load_adapter
    return load_adapter(model,**kwargs)

def calc(**kwargs):
    """Return an ASE calculator (also a context manager)."""
    from ._runtime import MLIPCalculator
    kwargs.setdefault('model',DEFAULT_MODEL)
    return MLIPCalculator(**kwargs)

@dataclass
class MDResult:
    atoms: object
    steps: int
    energy_eV: object
    forces: object

def _atoms(value):
    if isinstance(value,(str,bytes)) or hasattr(value,'__fspath__'):
        from ase.io import read
        return read(value)
    return value.copy()

def md(atoms,*,steps,**kwargs):
    """Run GPU MD on a copy; return final CPU data after releasing the runner."""
    from ._runtime import GPUResidentMolecularDynamics,InferenceConfig
    atoms=_atoms(atoms);kwargs.setdefault('model',DEFAULT_MODEL)
    kwargs.setdefault('task','ef');kwargs.setdefault('ensemble','nve')
    kwargs.setdefault('config',InferenceConfig(execution='whole_step'))
    with GPUResidentMolecularDynamics(atoms,**kwargs) as runner:
        state=runner.run(steps)
        atoms.set_positions(state.positions.detach().cpu().numpy())
        atoms.set_momenta(state.momenta.detach().cpu().numpy())
        energy=None if state.potential_energy is None else float(state.potential_energy.detach().cpu())
        forces=None if state.forces is None else state.forces.detach().cpu().numpy().copy()
        return MDResult(atoms,int(runner.nsteps),energy,forces)

def relax(atoms,*,fmax=.05,steps=250,relax_cell=False,optimizer_options=None,**kwargs):
    """Relax a structure; extra kwargs configure StructOptimizer."""
    from ._runtime import StructOptimizer
    kwargs.setdefault('model',DEFAULT_MODEL)
    with StructOptimizer(**kwargs) as optimizer:
        return optimizer.relax(_atoms(atoms),fmax=fmax,steps=steps,relax_cell=relax_cell,**(optimizer_options or {}))

def neb(images,*,fmax=.05,steps=250,record=False,**kwargs):
    """Optimize an already interpolated fixed-cell band; returns NEBResult."""
    from ._runtime import NEBOptimizer
    kwargs.setdefault('model',DEFAULT_MODEL)
    with NEBOptimizer(**kwargs) as optimizer:return optimizer.run(images,fmax=fmax,steps=steps,record=record)
