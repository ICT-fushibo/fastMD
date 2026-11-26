"""A reproducible physical NEB example: nearest-neighbour vacancy hop in fcc Cu.

ASE EMT is a lightweight reference for this example, not a DFT truth value or
a replacement for per-model endpoint relaxation in ML acceptance campaigns.
"""
from pathlib import Path
import argparse
import hashlib
import json

import ase
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import write
from ase.mep import NEB
from ase.optimize import FIRE
import numpy as np


def endpoints(a=3.6, repeat=3):
    crystal = bulk('Cu', 'fcc', a=a, cubic=True).repeat((repeat,) * 3)
    # Use an interior site and a neighbour inside the same cell. Keep the atom
    # row mapping unchanged: only that neighbour moves into the vacancy.
    vacancy = int(np.argmin(np.linalg.norm(crystal.positions - np.diag(crystal.cell)/2, axis=1)))
    distances = crystal.get_distances(vacancy, range(len(crystal)), mic=True)
    nearest = np.flatnonzero(np.isclose(distances, a / np.sqrt(2), atol=1e-8))
    neighbour = next(int(i) for i in nearest if np.isclose(
        np.linalg.norm(crystal.positions[i] - crystal.positions[vacancy]), a / np.sqrt(2)))
    target = crystal.positions[vacancy].copy()
    start = crystal.copy()
    del start[vacancy]
    moving = neighbour - int(neighbour > vacancy)
    end = start.copy()
    end.positions[moving] = target
    return start, end, dict(vacancy_parent_index=vacancy, neighbour_parent_index=neighbour,
                           moving_atom_index=moving, hop_distance_A=a/np.sqrt(2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lattice', type=float, default=3.6)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    start, end, mapping = endpoints(args.lattice)
    records = []
    for label, atoms in [('start', start), ('end', end)]:
        atoms.calc = EMT()
        opt = FIRE(atoms, logfile=str(out/(label+'-relax.log')))
        opt.run(fmax=1e-3, steps=500)
        maximum = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
        record = dict(name=label, converged=maximum < 1e-3, steps=opt.nsteps,
                      fmax=maximum, energy_eV=atoms.get_potential_energy())
        records.append(record)
        if not record['converged']:
            raise RuntimeError(f'Endpoint did not converge: {record}')
    images = [start] + [start.copy() for _ in range(9)] + [end]
    neb = NEB(images, k=.1, climb=True, method='improvedtangent')
    neb.interpolate(method='idpp', mic=True)
    for atoms in images:
        atoms.calc = EMT()
    write(out/'initial.traj', images)
    write(out/'endpoints.traj', [start, end])
    frozen = np.stack([start.positions.copy(), end.positions.copy()])
    # Inspect the full NEB force, including CI. ASE residual alone can omit it.
    optimizer = FIRE(neb, logfile=None, dt=.1, maxstep=.2, dtmax=1., Nmin=5,
                     finc=1.1, fdec=.5, astart=.1, fa=.99, a=.1)
    trace = []
    for step in range(501):
        g = neb.get_forces()
        force_max = float(np.linalg.norm(g, axis=1).max())
        trace.append(dict(q=np.stack([a.positions for a in images]),
                          energy=np.array([a.get_potential_energy() for a in images]),
                          f=np.stack([a.get_forces() for a in images]), g=g.copy()))
        if not np.isfinite(force_max):
            raise RuntimeError('Nonfinite NEB force')
        if force_max < .01 or step == 500:
            break
        optimizer.step(g)
    np.testing.assert_array_equal(np.stack([images[0].positions, images[-1].positions]), frozen)
    energy = trace[-1]['energy']
    imax = int(np.argmax(energy))
    forward, reverse = float(energy.max()-energy[0]), float(energy.max()-energy[-1])
    checks = dict(endpoints_converged=all(x['converged'] for x in records),
                  endpoint_energy_equal=bool(abs(energy[0]-energy[-1]) < 1e-6),
                  band_converged=force_max < .01, endpoints_fixed=True,
                  interior_peak=0 < imax < len(images)-1,
                  positive_barriers=min(forward, reverse) > .05,
                  symmetric_profile=float(np.max(np.abs(energy-energy[::-1]))) < 1e-5)
    write(out/'final.traj', images)
    np.savez_compressed(out/'reference-trace.npz', **{k:np.stack([x[k] for x in trace]) for k in trace[0]})
    result = dict(case='fcc-Cu nearest-neighbour monovacancy migration',
        calculator='ASE EMT; not DFT and not a FastMD GPU acceptance result',
        ase_version=ase.__version__, atoms=len(start), images=len(images), lattice_A=args.lattice,
        cell_A=start.cell.array.tolist(), pbc=start.pbc.tolist(), mapping=mapping,
        endpoints=records, steps=step, fmax_eV_A=force_max, imax=imax,
        barrier_forward_eV=forward, barrier_reverse_eV=reverse,
        relative_energy_eV=(energy-energy[0]).tolist(), checks=checks,
        passed=all(checks.values()), input_sha256=hashlib.sha256((out/'initial.traj').read_bytes()).hexdigest())
    (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
    if not result['passed']:
        raise RuntimeError('Reference physical-case checks failed; see result.json')


if __name__ == '__main__':
    main()
