# Fixed-cell GPU Li migration NEB

The `reference/matris_li_neb_simple` directory preserves the supplied example
verbatim. Its five CIFs, endpoint selection, rattle seeds and endpoint energy
gates are reused. The acceptance harness freezes one set of converged endpoints
and one IDPP path for every comparison; `mic=True` is explicit for interpolation.
The original script's automatic interpolation fallback is not used.

## Python API

```python
from ase.io import read
from fastmd import NEBOptimizer, InferenceConfig

images = read("initial.traj", ":")  # endpoints plus already-interpolated images
with NEBOptimizer(
    model="matris_4m", model_path="MatRIS_4M_MPA_Prune_compliant.pth.tar",
    config=InferenceConfig(execution="whole_step", optimization_profile="generic"),
    k=0.1, climb=True, method="improvedtangent", steps_per_launch=1,
) as optimizer:
    result = optimizer.run(images, fmax=0.05, steps=250, record=True)
print(result.status, result.fmax, result.barrier_forward, result.barrier_reverse)
```

`NEBOptimizer` copies the input structures. All images share one fixed nonsingular
cell, atom ordering and fully periodic boundary conditions. Atomic constraints,
variable cells, multiple bands and NEB methods other than `improvedtangent` are
not supported. An explicit unsupported configuration raises an error; there is
no ASE or batch-splitting fallback. `execution="eager"` uses the same GPU numerical
implementation without graph capture. Inference configuration controls the
existing model kernels; NEB uses IEEE FP32 inference and FP64 geometry/FIRE.

All image energies are **total eV**, and forces are eV/Angstrom. The two barriers
use the highest energy over the entire band minus the corresponding endpoint.
`imax` instead selects the highest **internal** image for climbing, choosing the
largest internal index on exact ties. `fmax` includes climbing-image NEB forces.
`status` is `converged`, `max_steps`, or `failed`; a nonconverged barrier is only an
estimate. Input endpoint coordinates remain fixed exactly.

`record=True` requires `steps_per_launch=1` and records every accepted state,
including the initial state. It intentionally transfers state to the CPU and is
for correctness checks, not performance measurement. Without recording, multi-step
windows stop advancing inside the graph as soon as the band terminates.

## Independent replay

```python
from fastmd.accuracy.neb import replay_trace

audit = replay_trace(images, result.trajectory, fmax=0.05, steps=250)
```

Replay supplies the exact stored E/F to ASE `SinglePointCalculator`, evaluates
ASE NEB, and takes ASE FIRE steps from the stored optimizer state. It never calls
the model again. The validation-only ASE state patch sets exact-energy tie
selection to the documented largest-index policy; all other calculations use
stock ASE. This helper is not thread-safe. Model-native versus fastMD inference
differences must be reported separately from these replay results.

## Example workflow

Run from the repository root, with the native MatRIS package available for endpoint
preparation and native comparisons. Supply the original 4M compliant checkpoint.

```bash
python examples/li_neb/run.py build --work /path/to/work
python examples/li_neb/run.py relax --work /path/to/work --checkpoint /path/to/weights --structure CIF_STEM
# Repeat relax for each of the five structures.
python examples/li_neb/run.py freeze --work /path/to/work
python examples/li_neb/run.py run --work /path/to/work --checkpoint /path/to/weights \
  --band /path/to/work/bands/CIF_STEM/path_0/initial.traj \
  --arm whole_step --output /path/to/results/whole_step
# Use --arm native or --arm eager for the corresponding controls.
# Use --timing to omit step traces and replay. --window 5 is allowed with --timing.
```

The manifest includes every generated path, including endpoint gates, unconverged
endpoints and interpolation failures. The 11-image CI-NEB uses `k=0.1`, FIRE,
`fmax=0.05`, and 250 steps, matching the supplied optimization settings with an
explicit ASE 3.29 `improvedtangent` method. `nform` is descriptive, not a pass gate.

Outputs include final `neb.traj`, `result.json`, dense unrounded `trace.npz` and
`replay.json` for instrumented GPU runs. Raw reference inputs and outcomes remain
separate from the frozen shared bands. Timing reports must exclude instrumentation
and disclose convergence, iteration count and competing GPU processes.

## Tests

```bash
python -m unittest tests.test_neb -v
python -m unittest tests.test_neb_gpu -v  # idle CUDA device; no ML checkpoint needed
```

The GPU tests cover whole-band FIRE, capture windows, convergence/step-limit masks,
union evaluation, small neighbor skins, capacity growth, and transactional rollback.
