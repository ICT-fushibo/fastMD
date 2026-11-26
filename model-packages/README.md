# Independent model packages

Generate seven independently installable Python projects from this FastMD checkout:

| Family | Distribution | Import |
|---|---|---|
| MatRIS | fastmd-matris | fastmd_matris |
| MACE | fastmd-mace | fastmd_mace |
| SevenNet | fastmd-sevennet | fastmd_sevennet |
| ORB | fastmd-orb | fastmd_orb |
| CHGNet | fastmd-chgnet | fastmd_chgnet |
| NequIP | fastmd-nequip | fastmd_nequip |
| eSEN | fastmd-esen | fastmd_esen |

Each project owns its runtime and imports independently of `fastmd` and the other
six packages. It exports `load`, `calc`, `md`, `relax`, `neb`, and the long-lived
`MLIPCalculator`, `GPUResidentMolecularDynamics`, `StructOptimizer`, `NEBOptimizer`
interfaces. `fastmd-mace` packages FastMD's MACE adapter; it is not upstream FastMACE.

## Build version 0.1.3

From the FastMD checkout root, with Python, setuptools and wheel available:

```bash
python model-packages/tools/extract.py --source . --package-version 0.1.3
python model-packages/tools/build.py
python model-packages/tools/verify_artifacts.py
```

`model-packages/packages/` contains seven portable source projects with their own
README, installation guide, license, examples and tests. `model-packages/dist/`
contains wheel and source distributions. Install the wheel for the model family
you need in its compatible environment; see [environment setup](qiwu/INSTALL.md).
Generated projects, wheels, caches and model weights are not committed to FastMD.
The recipes and templates are versioned alongside the source to keep releases reproducible.

## Use the task interfaces

```python
import fastmd_chgnet as fm
from ase.io import read

atoms = read("input.extxyz")
config = fm.InferenceConfig(optimization_profile="generic")
relaxed = fm.relax(atoms, device="cuda", relax_cell=False, steps=250,
                   engine="auto", config=config)

md_result = fm.md(atoms, device="cuda", steps=100, ensemble="nve", timestep=0.5,
                  config=fm.InferenceConfig(execution="whole_step", optimization_profile="generic"))

images = read("initial_band.traj", ":")
neb_result = fm.neb(images, device="cuda", climb=True, k=0.1, steps=250,
                    config=fm.InferenceConfig(execution="whole_step", optimization_profile="generic"))
```

Supply the model family's supported local checkpoint where required. Prepare MD
momenta and the interpolated NEB band before invoking the helpers. `relax_cell=True`
enables variable-cell relaxation; NEB always uses a fixed cell. NequIP NEB requires
an explicitly loaded `fixed_shape=True` adapter, and its FP64-geometry MD uses NHC.
The generated family README gives the exact loading examples and return values.

The helpers release their runners and work on copied input structures. For
segmented MD, trajectory logging and manual lifetime management, use the long-lived
context-manager APIs instead. Model weights are not included. These artifacts are
locally buildable; this workflow does not publish them to PyPI.
