"""Independent FastMD @FAMILY@ runtime. Importing this module does not load torch."""
from importlib import import_module
__version__ = '@VERSION@'
FAMILY = '@FAMILY@'
DEFAULT_MODEL = '@DEFAULT@'
_QUICK = {'load','calc','md','relax','neb','MDResult'}
_RUNTIME = {'InferenceConfig','CapacityConfig','MLIPCalculator','GPUResidentMolecularDynamics',
            'MolecularDynamics','StructOptimizer','NEBOptimizer','NEBResult','load_adapter',
            'ReplicaMolecularDynamics','MultiSystemMolecularDynamics','MultiSystemRelaxation'}
if FAMILY=='matris':_RUNTIME.add('MatRIS')
__all__ = sorted(_QUICK | _RUNTIME | {'FAMILY','DEFAULT_MODEL','__version__'})
def __getattr__(name):
    if name not in _QUICK|_RUNTIME:raise AttributeError(name)
    module=import_module('.api' if name in _QUICK else '._runtime',__name__)
    value=getattr(module,name);globals()[name]=value;return value
def __dir__():return sorted(set(globals())|set(__all__))
