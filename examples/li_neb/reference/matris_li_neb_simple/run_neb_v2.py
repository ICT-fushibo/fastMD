"""
MatRIS NEB with an ENDPOINT-ENERGY GATE: relax first, look at the energies, and only then
decide whether the path is worth an NEB.  Built on run_neb_test.py (robust checkpoint
loading, separate RESROOT per model, MODEL_TAG) -- physics parameters unchanged.

Why: in the first round many bands were not N-shaped because img 0 and img 10 ended at
different energies.  There are two different causes and they need different handling:

  * the two sites are NOT symmetry-equivalent (sites_equivalent=False, from
    build_endpoints_v2.py) -> the hop is genuinely asymmetric.  If |E_end - E_start|
    > DE_MAX (0.1 eV, the N-shape definition) the band cannot be N-shaped: status
    "asymmetric", NEB skipped (ASYM_POLICY=run to run it anyway, flagged).

  * the two sites ARE equivalent, yet the relaxed energies differ by > DE_SYM (0.05 eV)
    -> one endpoint fell into a different basin, e.g. the Na4Zr5O12 START that sat on a
    symmetric saddle 2 eV above the true minimum.  The END is re-relaxed from a fresh
    rattle and the lower result kept; if the mismatch survives, status
    "endpoint_mismatch" (with which side is higher) and NEB skipped.

To keep endpoints out of symmetric saddles in the first place, every endpoint is
rattled by RATTLE (0.02 A, fixed seed) before relaxation, and START -- shared by every
path -- is relaxed START_TRIES times from different rattles, keeping the lowest.

After the NEB, result.json records nform (interior maximum, |dE| <= DE_MAX, peak at least
PEAK_MIN above the higher endpoint).

FREEZE_ENDS=1 (tier-2 data generation): start.vasp / end.vasp are already relaxed by VASP;
they are not rattled or re-relaxed, only evaluated, and stay fixed in the NEB.

Env: STEM (req), CKPT (req), OUTROOT, RESROOT, MODEL_TAG, NEB_STEPS=250, DEGEN=1.0,
     DE_SYM=0.05, DE_MAX=0.1, PEAK_MIN=0.05, RATTLE=0.02, START_TRIES=2,
     SAVE_TRAJ=1, TRAJ_EVERY=5 (endpoint-relax frames -> *_traj.extxyz),
     ASYM_POLICY=skip|run|repro (repro: inequivalent paths pass when START and END are each
     reproducible -- two rattled relaxations within DE_SYM -- whatever dE is), FREEZE_ENDS=0|1, SELECT (csv of structure,path_id to run),
     RELAX_ONLY=0|1 (relax + gate only; passing paths get relax.json and a cached
     end_relaxed.vasp that a later NEB run reuses instead of relaxing again)
"""
import os, json, time, glob, gc, sys
import numpy as np

CKPT = os.environ["CKPT"]
OUTROOT = os.environ.get("OUTROOT", "endpoints")
RESROOT = os.environ.get("RESROOT", OUTROOT)
MODEL_TAG = os.environ.get("MODEL_TAG", os.path.basename(CKPT))
STEM = os.environ["STEM"]
SRC = os.path.join(OUTROOT, STEM)          # endpoints (read-only, shared)
OUT = os.path.join(RESROOT, STEM)          # results   (per-model)
os.makedirs(OUT, exist_ok=True)

INTERP = os.environ.get("INTERP", "idpp")
N_INTER, RELAX_FMAX, RELAX_STEPS = 9, 0.02, 500
NEB_FMAX, NEB_K = 0.05, 0.1
NEB_STEPS = int(os.environ.get("NEB_STEPS", "250"))
DEGEN = float(os.environ.get("DEGEN", "1.0"))
SYM_DE = 0.05
DE_SYM = float(os.environ.get("DE_SYM", "0.05"))
DE_MAX = float(os.environ.get("DE_MAX", "0.1"))
PEAK_MIN = float(os.environ.get("PEAK_MIN", "0.05"))
RATTLE = float(os.environ.get("RATTLE", "0.02"))
START_TRIES = int(os.environ.get("START_TRIES", "2"))
ASYM_POLICY = os.environ.get("ASYM_POLICY", "skip")
FREEZE_ENDS = os.environ.get("FREEZE_ENDS", "0") == "1"
SELECT = os.environ.get("SELECT", "")      # optional csv (structure,path_id): run only these
RELAX_ONLY = os.environ.get("RELAX_ONLY", "0") == "1"   # stop after the endpoint gate
# save every TRAJ_EVERY-th FIRE step of each endpoint relaxation (MatRIS energy + forces) next to
# its log as *_traj.extxyz -- the frame pool for committee single points / active learning
SAVE_TRAJ = os.environ.get("SAVE_TRAJ", "1") == "1"
TRAJ_EVERY = int(os.environ.get("TRAJ_EVERY", "5"))
# gated-out paths are final decisions, not failures: do not redo them on restart
DONE_STATES = {"ok", "barrierless", "OOM", "asymmetric", "endpoint_mismatch",
               "start_unstable", "end_unstable"}


def is_nform(E):
    """Interior maximum, endpoints within DE_MAX, peak >= PEAK_MIN above the higher one."""
    im = int(np.argmax(E))
    if im == 0 or im == len(E) - 1:
        return False
    if abs(E[-1] - E[0]) > DE_MAX:
        return False
    return E[im] - max(E[0], E[-1]) >= PEAK_MIN


def load_equivalence():
    """sites_equivalent per path_id from build_endpoints_v2.py (None if absent)."""
    f = os.path.join(SRC, "paths_summary.json")
    try:
        return {int(p["path_id"]): p.get("sites_equivalent") for p in json.load(open(f))["paths"]}
    except Exception:
        return {}


def min_image(cell, dr):
    cell = np.asarray(cell)
    frac = dr @ np.linalg.inv(cell); frac -= np.round(frac)
    return frac @ cell


def done_ok(pdir):
    rj = os.path.join(pdir, "result.json")
    if not os.path.exists(rj):
        return False
    try:
        return json.load(open(rj)).get("status") in DONE_STATES
    except Exception:
        return False


def patch_loader():
    """Load either a bare {config,state_dict} or a nested trainer checkpoint."""
    import torch, inspect
    from matris.model.model import MatRIS
    cache = {}

    def load(cls, model_name="matris_4m", device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in cache:
            ck = torch.load(CKPT, map_location="cpu", weights_only=False)
            if isinstance(ck, dict) and "config" not in ck:
                inner = ck.get("model")
                if isinstance(inner, dict) and "config" in inner:
                    print("trainer checkpoint: epoch=%s %s=%s"
                          % (ck.get("epoch"), ck.get("selection_metric"),
                             ck.get("best_selection_value")), flush=True)
                    ck = inner
            if not (isinstance(ck, dict) and "config" in ck and "state_dict" in ck):
                sys.exit("cannot find config/state_dict in %s" % CKPT)
            sig = inspect.signature(MatRIS.__init__)
            allowed = {k for k in sig.parameters if k != "self"}
            takes_kwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
            cfg = dict(ck["config"])
            if not takes_kwargs:
                dropped = sorted(set(cfg) - allowed)
                if dropped:
                    print("dropped unsupported config keys: %s" % dropped, flush=True)
                cfg = {k: v for k, v in cfg.items() if k in allowed}
            m = MatRIS(**cfg)
            res = m.load_state_dict(ck["state_dict"], strict=False)
            missing = list(getattr(res, "missing_keys", []))
            unexpected = list(getattr(res, "unexpected_keys", []))
            print("[%s] params=%.2fM missing=%d unexpected=%d"
                  % (MODEL_TAG, m.get_params() / 1e6, len(missing), len(unexpected)), flush=True)
            if missing:
                sys.exit("%d tensors missing from %s -- refusing to run on partial weights"
                         % (len(missing), CKPT))
            cache[device] = m.to(device)
        return cache[device]

    MatRIS.load = classmethod(load)


def is_oom(e):
    return e.__class__.__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def main():
    paths = sorted(glob.glob(os.path.join(SRC, "path_*", "end.vasp")),
                   key=lambda p: int(os.path.basename(os.path.dirname(p)).split("_")[1]))
    if SELECT:
        import csv as _csv
        want = {int(r["path_id"]) for r in _csv.DictReader(open(SELECT)) if r["structure"] == STEM}
        paths = [p for p in paths if int(os.path.basename(os.path.dirname(p)).split("_")[1]) in want]
    if not paths:
        print("%s: no paths." % STEM, flush=True); return
    todo = []
    for p in paths:
        k = int(os.path.basename(os.path.dirname(p)).split("_")[1])
        d = os.path.join(OUT, "path_%d" % k)
        os.makedirs(d, exist_ok=True)
        if done_ok(d):
            continue
        if RELAX_ONLY and os.path.exists(os.path.join(d, "relax.json")):
            continue
        todo.append((p, k, d))
    print("%s [%s]: %d paths, %d to do" % (STEM, MODEL_TAG, len(paths), len(todo)), flush=True)
    if not todo:
        return

    import torch
    from ase.io import read, write as ase_write
    from ase.optimize import FIRE
    try:
        from ase.mep import NEB
    except ImportError:
        from ase.neb import NEB
    from matris.applications import MatRISCalculator
    patch_loader()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def calc():
        return MatRISCalculator(model="matris_4m", task="efs", device=dev)

    equiv = load_equivalence()

    def relax(atoms, log, seed):
        """Rattle (unless frozen) then FIRE; returns (energy, converged)."""
        atoms.calc = calc()
        if FREEZE_ENDS:
            return float(atoms.get_potential_energy()), True
        if RATTLE > 0:
            atoms.rattle(stdev=RATTLE, seed=seed)
        o = FIRE(atoms, logfile=log)
        if SAVE_TRAJ:
            from ase.calculators.singlepoint import SinglePointCalculator
            tf = os.path.splitext(log)[0] + "_traj.extxyz"
            if os.path.exists(tf):
                os.remove(tf)

            def dump():
                fr = atoms.copy()
                fr.calc = SinglePointCalculator(fr, energy=float(atoms.get_potential_energy()),
                                                forces=atoms.get_forces().copy())
                fr.info["step"] = int(o.nsteps)
                ase_write(tf, fr, format="extxyz", append=True)
            o.attach(dump, interval=TRAJ_EVERY)
        conv = bool(o.run(fmax=RELAX_FMAX, steps=RELAX_STEPS))
        if SAVE_TRAJ and o.nsteps % TRAJ_EVERY:
            dump()                                            # always keep the final frame
        return float(atoms.get_potential_energy()), conv

    # ---- shared START: relaxed START_TRIES times from different rattles, lowest kept ----
    srx = os.path.join(OUT, "start_relaxed.vasp"); smeta = os.path.join(OUT, "start_meta.json")
    if os.path.exists(srx) and os.path.exists(smeta):
        start = read(srx); meta = json.load(open(smeta))
        e_start, cs, t_start = meta["e_start"], meta["relax_conv_start"], meta["t_start"]
        start_spread = meta.get("start_spread_eV", 0.0)
    else:
        t0 = time.perf_counter(); best = None; tries = []
        for t in range(1 if FREEZE_ENDS else START_TRIES):
            a = read(os.path.join(SRC, "start.vasp"))
            e, c = relax(a, os.path.join(OUT, "start_relax_%d.log" % t), seed=1000 + t)
            tries.append(round(e, 4))
            if best is None or e < best[0]:
                best = (e, c, a)
        e_start, cs, start = best
        start_spread = max(tries) - min(tries)
        t_start = time.perf_counter() - t0
        ase_write(srx, start, format="vasp", vasp5=True, direct=True)
        json.dump(dict(e_start=e_start, relax_conv_start=cs, t_start=round(t_start, 1),
                       start_tries=tries, start_spread_eV=round(max(tries) - min(tries), 4)),
                  open(smeta, "w"))
        if len(tries) > 1 and max(tries) - min(tries) > DE_SYM:
            print("  !! START tries disagree by %.3f eV -- a rattle escaped a non-minimum" %
                  (max(tries) - min(tries)), flush=True)
    print("%s: START E=%.4f conv=%s" % (STEM, e_start, cs), flush=True)
    pos0 = start.get_positions(); cell = start.get_cell()

    for end_file, k, sub in todo:
        try:
            same = equiv.get(k)
            erx, emeta = os.path.join(sub, "end_relaxed.vasp"), os.path.join(sub, "end_meta.json")
            if os.path.exists(erx) and os.path.exists(emeta):
                end = read(erx); m = json.load(open(emeta))
                e_end, ce, retried_cached = m["e_end"], m["relax_conv_end"], m.get("end_retried", False)
                t_relax = t_start + m.get("t_end", 0.0)
                cached = True
            else:
                end = read(end_file)
                t1 = time.perf_counter()
                e_end, ce = relax(end, os.path.join(sub, "end_relax.log"), seed=2000 + k)
                t_relax = t_start + (time.perf_counter() - t1)
                cached = False

            maxdisp = float(np.max(np.linalg.norm(
                min_image(cell, end.get_positions() - pos0), axis=1)))
            if maxdisp < DEGEN:
                res = dict(structure=STEM, path_id=k, model=MODEL_TAG, status="barrierless",
                           e_start=round(e_start, 4), e_end=round(e_end, 4),
                           barrier_eV=0.0, dE_end_eV=round(e_end - e_start, 4),
                           max_disp_A=round(maxdisp, 3), relax_conv_start=cs,
                           relax_conv_end=ce, t_relax_s=round(t_relax, 1))
                json.dump(res, open(os.path.join(sub, "result.json"), "w"), indent=2)
                print("  path %d: barrierless (max_disp=%.2f)" % (k, maxdisp), flush=True)
                del end; gc.collect()
                continue

            # ---------------- endpoint-energy gate ----------------
            dE = e_end - e_start
            retried = retried_cached if cached else False
            end_spread = m.get("end_spread_eV") if cached else None
            if same is not True and ASYM_POLICY == "repro" and not FREEZE_ENDS and not cached:
                # inequivalent sites: dE may be anything, so test that END is a reproducible
                # minimum instead -- relax it again from a new rattle and keep the lower one
                end2 = read(end_file)
                e2, c2 = relax(end2, os.path.join(sub, "end_relax_retry.log"), seed=3000 + k)
                retried = True; end_spread = abs(e2 - e_end)
                if e2 < e_end:
                    end, e_end, ce = end2, e2, c2
                dE = e_end - e_start
            if same is True and abs(dE) > DE_SYM and not FREEZE_ENDS and not cached:
                # equivalent sites must give equal energies: re-relax END from a new rattle
                end2 = read(end_file)
                e2, c2 = relax(end2, os.path.join(sub, "end_relax_retry.log"), seed=3000 + k)
                retried = True
                if e2 < e_end:
                    end, e_end, ce = end2, e2, c2
                dE = e_end - e_start
            gate = None
            if same is True and abs(dE) > DE_SYM:
                gate = ("endpoint_mismatch",
                        "START higher than an equivalent END: START is not a true minimum"
                        if dE < 0 else "END higher than START although the sites are equivalent")
            elif same is not True and ASYM_POLICY == "repro" and start_spread > DE_SYM:
                gate = ("start_unstable", "START tries disagree by %.3f eV: not a reproducible minimum" % start_spread)
            elif same is not True and ASYM_POLICY == "repro" and (end_spread or 0) > DE_SYM:
                gate = ("end_unstable", "END tries disagree by %.3f eV: not a reproducible minimum" % end_spread)
            elif same is not True and abs(dE) > DE_MAX and ASYM_POLICY == "skip":
                gate = ("asymmetric", "inequivalent sites, |dE| > %.2f eV: band cannot be N-shaped" % DE_MAX)
            if gate:
                res = dict(structure=STEM, path_id=k, model=MODEL_TAG, status=gate[0], note=gate[1],
                           sites_equivalent=same, e_start=round(e_start, 4), e_end=round(e_end, 4),
                           dE_end_eV=round(dE, 4), end_retried=retried, relax_conv_start=cs,
                           relax_conv_end=ce, t_relax_s=round(t_relax, 1),
                           start_spread_eV=round(start_spread, 4),
                           end_spread_eV=None if end_spread is None else round(end_spread, 4))
                json.dump(res, open(os.path.join(sub, "result.json"), "w"), indent=2)
                ase_write(os.path.join(sub, "end_relaxed.vasp"), end, format="vasp", vasp5=True, direct=True)
                print("  path %d: %s (dE=%+.3f eV, equiv=%s) -> NEB skipped" % (k, gate[0], dE, same), flush=True)
                del end; gc.collect()
                continue

            if not cached:
                ase_write(erx, end, format="vasp", vasp5=True, direct=True)
                json.dump(dict(e_end=e_end, relax_conv_end=ce, end_retried=retried,
                               end_spread_eV=end_spread,
                               t_end=round(t_relax - t_start, 1)), open(emeta, "w"))
            if RELAX_ONLY:
                json.dump(dict(structure=STEM, path_id=k, model=MODEL_TAG, status="gate_passed",
                               sites_equivalent=same, e_start=round(e_start, 4), e_end=round(e_end, 4),
                               dE_end_eV=round(dE, 4), end_retried=retried, relax_conv_start=cs,
                               relax_conv_end=ce, t_relax_s=round(t_relax, 1),
                               start_spread_eV=round(start_spread, 4),
                               end_spread_eV=None if end_spread is None else round(end_spread, 4)),
                          open(os.path.join(sub, "relax.json"), "w"), indent=2)
                print("  path %d: gate passed (dE=%+.4f eV) -- RELAX_ONLY, NEB not run" % (k, dE), flush=True)
                del end; gc.collect()
                continue

            images = [start.copy()] + [start.copy() for _ in range(N_INTER)] + [end]
            neb = NEB(images, climb=True, k=NEB_K)
            try:
                neb.interpolate(method="idpp" if INTERP == "idpp" else "linear")
            except Exception:
                neb.interpolate(mic=True)
            for a in images:
                a.calc = calc()
            t2 = time.perf_counter()
            o3 = FIRE(neb, logfile=os.path.join(sub, "neb.log"))
            cn = bool(o3.run(fmax=NEB_FMAX, steps=NEB_STEPS))
            t_neb = time.perf_counter() - t2
            E = [float(a.get_potential_energy()) for a in images]
            e0, eN, emax = E[0], E[-1], max(E)
            barrier = emax - min(e0, eN)

            ase_write(os.path.join(sub, "neb.traj"), images)
            with open(os.path.join(sub, "neb_energies.csv"), "w") as f:
                f.write("image,reaction_coord,E_eV,E_rel_eV\n")
                for i, e in enumerate(E):
                    f.write("%d,%.4f,%.6f,%.6f\n" % (i, i / (len(E) - 1), e, e - e0))

            res = dict(structure=STEM, path_id=k, model=MODEL_TAG, status="ok",
                       e_start=round(e_start, 4), e_end=round(e_end, 4),
                       barrier_eV=round(barrier, 4), Ea_fwd_eV=round(emax - e0, 4),
                       Ea_rev_eV=round(emax - eN, 4), dE_end_eV=round(eN - e0, 4),
                       symmetric=bool(abs(eN - e0) < SYM_DE),
                       nform=bool(is_nform(E)), sites_equivalent=same, end_retried=retried,
                       frozen_ends=FREEZE_ENDS,
                       neb_steps=int(o3.get_number_of_steps()), neb_converged=cn,
                       relax_conv_start=cs, relax_conv_end=ce,
                       t_relax_s=round(t_relax, 1), t_neb_s=round(t_neb, 1),
                       t_total_s=round(t_relax + t_neb, 1),
                       energies=[round(e, 4) for e in E])
            json.dump(res, open(os.path.join(sub, "result.json"), "w"), indent=2)
            print("  path %d: Ea=%.4f steps=%d conv=%s nform=%s (%.0fs)"
                  % (k, barrier, o3.get_number_of_steps(), cn, is_nform(E), t_neb), flush=True)
            del images, end, neb, o3; gc.collect(); torch.cuda.empty_cache()
        except Exception as ex:
            tag = "OOM" if is_oom(ex) else type(ex).__name__
            json.dump(dict(structure=STEM, path_id=k, model=MODEL_TAG, status=tag,
                           error=str(ex)[:200]),
                      open(os.path.join(sub, "result.json"), "w"), indent=2)
            print("  path %d FAILED (%s): %s" % (k, tag, ex), flush=True)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            if tag == "OOM":
                break
            continue
    print("%s: done." % STEM, flush=True)


if __name__ == "__main__":
    main()
