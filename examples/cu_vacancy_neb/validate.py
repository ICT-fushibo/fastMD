"""Run the actual FastMD NEB/FIRE implementation with Cu EMT E/F on CPU.

This checks the NEB algorithm on a physical vacancy path; it does not claim to
test a neural adapter, GPU batching or CUDA Graph execution.
"""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from ase.calculators.emt import EMT
from ase.io import read, write
from fastmd.execution.neb import BandFIRE
from fastmd.accuracy.neb import replay_trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    images = read(args.reference/'initial.traj', ':')
    for atoms in images:
        atoms.calc = EMT()
    state = BandFIRE(np.stack([a.positions for a in images]), images[0].cell,
                     fmax=.01, steps=500, k=.1, climb=True, device='cpu')
    trace = []
    while True:
        energies, forces = [], []
        for atoms, positions in zip(images, state.data['q'].numpy()):
            atoms.positions[:] = positions
            energies.append(atoms.get_potential_energy())
            forces.append(atoms.get_forces())
        state.step_post_force(torch.tensor(np.array(forces)), torch.tensor(energies, dtype=torch.float64))
        trace.append(state.record())
        if int(state.data['phase']) != 0:
            break
        state.step_pre_force()
    assert int(state.data['phase']) == 1, 'Band did not converge'
    replay = replay_trace(images, trace, fmax=.01, steps=500)
    with np.load(args.reference/'reference-trace.npz') as ref:
        assert ref['q'].shape[0] == len(trace)
        comparisons = {}
        for key in ('q', 'energy', 'f', 'g'):
            actual = np.stack([frame[key] for frame in trace])
            expected = ref[key]
            if key == 'g':
                expected = expected.reshape(actual.shape)
            comparisons[key] = float(np.max(np.abs(actual - expected)))
            np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-8)
    energy = trace[-1]['energy']
    result = dict(passed=True, scope='FastMD NEB/FIRE on CPU with real Cu EMT E/F; not GPU/model-adapter validation',
        steps=int(state.data['steps']), fmax=float(state.data['fmax']), imax=int(state.data['imax']),
        barrier_forward_eV=float(energy.max()-energy[0]), barrier_reverse_eV=float(energy.max()-energy[-1]),
        independent_ase_trajectory_max_errors=comparisons, same_ef_replay=replay)
    write(args.output/'final.traj', images)
    np.savez_compressed(args.output/'trace.npz', **{k:np.stack([x[k] for x in trace]) for k in trace[0]})
    (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
