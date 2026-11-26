"""Reproducible Li example: prepare once, then run native or GPU NEB on frozen bands.

Run subcommands in fresh processes. No downloads; --checkpoint is mandatory for
model operations. The supplied reference scripts are retained verbatim.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import math

import numpy as np

REFERENCE = Path(__file__).parent / 'reference' / 'matris_li_neb_simple'


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def finite_json(value):
        if isinstance(value, dict): return {k: finite_json(v) for k, v in value.items()}
        if isinstance(value, list): return [finite_json(v) for v in value]
        return None if isinstance(value, float) and not math.isfinite(value) else value
    path.write_text(json.dumps(finite_json(data), indent=2, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_module(checkpoint, out):
    os.environ.update(CKPT=str(checkpoint), STEM='reference_loader', RESROOT=str(out))
    spec = importlib.util.spec_from_file_location('li_reference', REFERENCE / 'run_neb_v2.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.patch_loader()
    return module


def build(args):
    env = {**os.environ, 'GLOB': str(REFERENCE / 'cif' / '*.cif'), 'OUTROOT': str(args.work / 'endpoints'),
           'MIG': 'Li', 'RCUT': '4.5', 'MAXAT': '200'}
    subprocess.run([sys.executable, str(REFERENCE / 'build_endpoints_v2.py')], env=env, check=True)


def relax(args):
    env = {**os.environ, 'STEM': args.structure, 'CKPT': str(args.checkpoint),
           'OUTROOT': str(args.work / 'endpoints'), 'RESROOT': str(args.work / 'relaxed'),
           'ASYM_POLICY': 'repro', 'RELAX_ONLY': '1', 'SAVE_TRAJ': '0'}
    # Explicit numeric policy, even when invoked outside the campaign controller.
    code = ('import torch,runpy; torch.backends.cuda.matmul.allow_tf32=False; '
            'torch.backends.cudnn.allow_tf32=False; '
            'runpy.run_path(' + repr(str(REFERENCE / 'run_neb_v2.py')) + ',run_name="__main__")')
    subprocess.run([sys.executable, '-c', code], env=env, check=True)


def freeze(args):
    from ase.io import read, write
    from ase.mep import NEB
    rows = []
    for source in sorted((args.work / 'endpoints').glob('*/paths_summary.json')):
        structure = source.parent.name
        metadata = json.loads(source.read_text())
        for path in metadata['paths']:
            pid = int(path['path_id'])
            out = args.work / 'relaxed' / structure / f'path_{pid}'
            row = dict(structure=structure, path_id=pid, sites_equivalent=path.get('sites_equivalent'))
            terminal, ready = out / 'result.json', out / 'relax.json'
            if terminal.exists():
                r = json.loads(terminal.read_text())
                row.update(status=r['status'], reference_result=r)
            elif not ready.exists():
                row.update(status='endpoint_missing')
            else:
                r = json.loads(ready.read_text())
                row['reference_result'] = r
                if not (r['relax_conv_start'] and r['relax_conv_end']):
                    row.update(status='endpoint_unconverged')
                else:
                    try:
                        start = read(out.parent / 'start_relaxed.vasp')
                        end = read(out / 'end_relaxed.vasp')
                        images = [start.copy() for _ in range(10)] + [end.copy()]
                        neb = NEB(images, method='improvedtangent', climb=True, k=.1)
                        neb.interpolate(method='idpp', mic=True)
                        target = args.work / 'bands' / structure / f'path_{pid}' / 'initial.traj'
                        target.parent.mkdir(parents=True, exist_ok=True)
                        write(target, images)
                        row.update(status='ready', atoms=len(start), band=str(target), band_sha256=sha(target))
                    except Exception:
                        row.update(status='interpolation_failed', error=traceback.format_exc())
            rows.append(row)
    rows.sort(key=lambda r: (r.get('atoms', 10**9), r['structure'], r['path_id']))
    save(args.work / 'manifest.json', rows)
    print(json.dumps([{k: v for k, v in r.items() if k != 'reference_result'} for r in rows]), flush=True)


def run(args):
    import torch
    from ase.io import read, write
    from ase.mep import NEB
    from ase.optimize import FIRE
    from fastmd import NEBOptimizer, InferenceConfig
    from fastmd.accuracy.neb import replay_trace
    from fastmd.execution.neb import BandFIREParameters
    from dataclasses import asdict

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    images = read(args.band, ':')
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    traces = None
    if args.arm == 'native':
        reference_module(args.checkpoint, args.output)
        from matris.applications import MatRISCalculator
        for a in images:
            a.calc = MatRISCalculator(model='matris_4m', task='ef', device='cuda')
        # Warm the model before measuring the solve; keep loading separate.
        for a in images: a.get_forces()
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - start
        neb = NEB(images, method='improvedtangent', climb=True, k=.1)
        optimizer = FIRE(neb, logfile=str(args.output / 'neb.log'), **asdict(BandFIREParameters()))
        history = []
        def observe():
            if not args.timing:
                history.append(dict(q=np.stack([a.positions for a in images]),
                                    energy=np.array([a.get_potential_energy() for a in images]),
                                    f=np.stack([a.get_forces() for a in images]),
                                    g=neb.get_forces().reshape(-1, len(images[0]), 3)))
        optimizer.attach(observe)
        tic = time.perf_counter()
        converged = bool(optimizer.run(fmax=args.fmax, steps=args.steps))
        torch.cuda.synchronize()
        duration = time.perf_counter() - tic
        energies = np.array([a.get_potential_energy() for a in images])
        force = neb.get_forces().reshape(-1, len(images[0]), 3)
        result = dict(status='converged' if converged else 'max_steps', converged=converged,
                      steps=optimizer.nsteps, fmax=float(np.linalg.norm(force, axis=-1).max()),
                      stats=dict(run_seconds=duration, peak_allocated=torch.cuda.max_memory_allocated(),
                                 peak_reserved=torch.cuda.max_memory_reserved()), load_seconds=load_seconds)
        if history:
            np.savez_compressed(args.output / 'trace.npz', **{k: np.stack([x[k] for x in history]) for k in history[0]})
    else:
        with NEBOptimizer(model='matris_4m', model_path=str(args.checkpoint),
                          config=InferenceConfig(execution=args.arm, optimization_profile='generic'),
                          steps_per_launch=args.window) as optimizer:
            torch.cuda.synchronize()
            load_seconds = time.perf_counter() - start
            answer = optimizer.run(images, fmax=args.fmax, steps=args.steps, record=not args.timing)
        result = dict(status=answer.status, converged=answer.converged, steps=answer.steps, fmax=answer.fmax,
                      stats=answer.stats, load_seconds=load_seconds)
        energies, final = answer.energies, answer.images
        if answer.trajectory:
            traces = answer.trajectory
            np.savez_compressed(args.output / 'trace.npz', **{k: np.stack([x[k] for x in traces]) for k in traces[0]})
            audit = replay_trace(images, traces, fmax=args.fmax, steps=args.steps)
            save(args.output / 'replay.json', audit)
        images = final
    write(args.output / 'neb.traj', images)
    peak = float(energies.max())
    result.update(energies=energies.tolist(), Ea_fwd_eV=peak-float(energies[0]),
                  Ea_rev_eV=peak-float(energies[-1]), barrier_eV=peak-min(float(energies[0]), float(energies[-1])),
                  dE_end_eV=float(energies[-1]-energies[0]),
                  nform=bool(0 < energies.argmax() < len(energies)-1 and abs(energies[-1]-energies[0]) <= .1
                             and peak-max(energies[0], energies[-1]) >= .05),
                  barrier_is_estimate=not result['converged'], arm=args.arm, band_sha256=sha(args.band),
                  weight_sha256=sha(args.checkpoint), model_error_is_neb_gate=False)
    save(args.output / 'result.json', result)
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('command', choices=['build', 'relax', 'freeze', 'run'])
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--structure')
    p.add_argument('--band', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--arm', choices=['native', 'eager', 'whole_step'], default='whole_step')
    p.add_argument('--steps', type=int, default=250)
    p.add_argument('--fmax', type=float, default=.05)
    p.add_argument('--window', type=int, default=1)
    p.add_argument('--timing', action='store_true')
    args = p.parse_args()
    if args.command in ('relax', 'run') and args.checkpoint is None: p.error('--checkpoint is required')
    if args.command == 'run' and (args.band is None or args.output is None): p.error('--band and --output required')
    if args.command == 'relax' and args.structure is None: p.error('--structure is required')
    try:
        globals()[args.command](args)
    except Exception as error:
        if args.output is not None:
            save(args.output / 'failure.json', dict(status='failed', error=repr(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__': main()
