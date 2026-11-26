# GPU NEB usage

Install FastMD and the extra for your model in a compatible CUDA environment.
Weights are provided separately. The NEB interface supports MatRIS, MACE, SevenNet,
ORB, CHGNet, eSEN and audited fixed-shape NequIP adapters.

## Prepare one band

Use endpoints with the same atom ordering, cell and three-dimensional PBC, with no
atomic constraints. All coordinates, including the two endpoints, are copied by FastMD.

```python
from ase.io import read, write
from ase.mep import NEB

initial, final = read("initial.extxyz"), read("final.extxyz")
images = [initial] + [initial.copy() for _ in range(9)] + [final]
NEB(images, method="improvedtangent").interpolate(method="idpp", mic=True)
write("initial_band.traj", images)
```

Endpoint preparation and interpolation are explicit CPU operations. An interpolation
error should be resolved before starting the optimizer.

## Run and save results

```python
from fastmd import InferenceConfig, NEBOptimizer

with NEBOptimizer(
    "matris_10m_oam", model_path="MatRIS_10M_OAM.pth.tar", device="cuda",
    config=InferenceConfig(execution="whole_step", optimization_profile="generic"),
    k=0.1, climb=True, method="improvedtangent", steps_per_launch=1,
) as optimizer:
    result = optimizer.run(images, fmax=0.05, steps=250, record=True)

write("final_band.traj", result.images)
print(result.status, result.steps, result.fmax)
print(result.energies)       # Total energy of each image, eV.
print(result.forces.shape)   # Physical forces, images x atoms x 3, eV/Angstrom.
print(result.neb_forces.shape)  # NEB forces for internal images.
print(result.barrier_forward, result.barrier_reverse)
print(result.stats)
```

`result.converged` is true only when every internal atom's NEB force norm is below
`fmax`, including the climbing image. `imax` selects the highest internal image;
exact ties select the largest image index. Barriers use the maximum total energy
over the whole band relative to each endpoint. A `max_steps` or failed result is
not a converged migration barrier.

`record=True` saves accepted per-step states in `result.trajectory` and requires
`steps_per_launch=1`. For larger launch windows, use `record=False` and, for example,
`steps_per_launch=5`. Converged bands stop moving within a window. Use
`execution="eager"` to execute without whole-step capture.

NEB uses FP64 geometry, projection and FIRE state, with the model's existing FP32
inference and TF32 disabled. Unsupported inputs, capture errors and OOM are explicit;
NEB does not silently use ASE or split the image batch. Use a context manager or
call `close()` to release resources. Caller-supplied adapters remain caller-owned.

## Other model families

Pass the corresponding registered model and supported local checkpoint. CHGNet can
use `model="chgnet_0_3_0"` without `model_path`. Keep MACE and eSEN in their own
compatible environments. See [eSEN and NequIP loading](neb_extra_models.md) for the
explicit fixed-shape NequIP setup and NEB-private adapter behavior.

Each independently installable [model package](../model-packages/README.md) also
exports `NEBOptimizer`, `NEBResult` and the convenience function `neb(...)`.
