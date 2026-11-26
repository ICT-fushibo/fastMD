"""
Phase 1 (CPU only): build NEB path ENDPOINTS for every Na-containing structure.
No relaxation, no NEB, no GPU.

v2 changes against build_endpoints.py (HMIN=10.01 / ceil rule):

  1. SUPERCELL: atom count capped at MAXAT (default 200) instead of "every height >= 10 A"
     (which produced cells up to ~600-1100 atoms).  Under the cap, the cell is chosen to be
     as close to a cube as possible: maximise the smallest perpendicular height h_min (the
     distance that controls vacancy-image interaction -- a long thin cell is precisely a
     cell with small h_min), tie-break by cubicness q = h_min / V^(1/3) (1 = cube), then by
     fewer atoms.  Candidates are all diagonal (na,nb,nc) plus non-diagonal matrices from
     ase.build.find_optimal_cell_shape for the largest few sizes; non-diagonal wins for
     skewed (hexagonal / monoclinic) cells.  Cells with h_min < H_WARN are flagged.

  1b. SYMMETRY-PRESERVING SUPERCELL: a non-diagonal, or unevenly scaled, supercell can
     break point-group operations of the crystal (the supercell lattice is not mapped onto
     itself), which splits Na sites that are equivalent in the crystal.  A hop between two
     such sites then shows a START/END energy difference that is purely a finite-size
     artefact.  The most cube-like symmetry-preserving cell is therefore preferred; a
     symmetry-breaking one is used only if no symmetric cell reaches H_OK (10 A) and the
     best symmetric cell is below SYM_TOL * best h_min.  Recorded as sym_preserving.

  2. SITE EQUIVALENCE: for every path, record whether the vacancy site and the hopping
     Na's site are symmetry-equivalent in the pristine supercell.  If they are, the relaxed
     START and END must have the same energy; a mismatch after relaxation means one of them
     fell into a different basin (the Na4Zr5O12 failure).  If they are not, the hop is
     genuinely asymmetric and will not give an N-shaped band.  Phase 2 (run_neb_v2.py) uses
     this flag to decide before running NEB.

Per structure:
  1. supercell as above
  2. remove the Na nearest the cell centre -> central vacancy = shared START
  3. enumerate every Na within RCUT of the vacancy, deduplicated by the site symmetry of
     the vacancy; path_id = 0,1,2,...
  4. write unrelaxed START (once) and per-path END (neighbour hopped into vacancy)

Output:
  <OUTROOT>/<stem>/start.vasp
  <OUTROOT>/<stem>/path_<id>/end.vasp
  <OUTROOT>/<stem>/paths_summary.json
  <OUTROOT>/summary.csv       (master work-list for phase 2)
  <OUTROOT>/build_flags.csv   (skipped structures + reason)

Env: NACATH, OUTROOT, LIST (id file; else GLOB), SHARD/NSHARD (parallel shards, each
     writes summary_shardNNN.csv / build_flags_shardNNN.csv), MIG=Na, MAXAT=200, H_OK=10.0, SYM_TOL=0.85, H_WARN=9.0, RCUT=4.5, SYMPREC=1e-2,
     N_SHAPE=3 (how many of the largest sizes to try non-diagonal shapes for),
     LIMIT (debug), GLOB (override).
"""
import os, glob, json, csv, math, time, traceback, itertools
import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

ROOT     = os.environ.get("ROOT", ".")
NACATH   = os.environ.get("NACATH", os.path.join(ROOT, "na_cathodes", "structures"))
OUTROOT  = os.environ.get("OUTROOT", os.path.join(ROOT, "Na_v2", "neb"))
MIG      = os.environ.get("MIG", "Na")
MAXAT    = int(os.environ.get("MAXAT", "200"))
H_WARN   = float(os.environ.get("H_WARN", "9.0"))
RCUT     = float(os.environ.get("RCUT", "4.5"))
SYMPREC  = float(os.environ.get("SYMPREC", "1e-2"))
N_SHAPE  = int(os.environ.get("N_SHAPE", "3"))
SYM_TOL  = float(os.environ.get("SYM_TOL", "0.85"))
H_OK     = float(os.environ.get("H_OK", "10.0"))
LIMIT    = int(os.environ.get("LIMIT", "0"))
GLOBPAT  = os.environ.get("GLOB", os.path.join(NACATH, "**", "*.cif"))
LIST     = os.environ.get("LIST", "")          # optional: file of ids (one per line) under NACATH
SHARD    = int(os.environ.get("SHARD", "0"))
NSHARD   = int(os.environ.get("NSHARD", "1"))

_sfx     = "" if NSHARD == 1 else "_shard%03d" % SHARD   # shards never share a csv
SUMMARY  = os.path.join(OUTROOT, "summary%s.csv" % _sfx)
FLAG_CSV = os.path.join(OUTROOT, "build_flags%s.csv" % _sfx)
COLS = ["structure", "path_id", "spacegroup", "n_prim", "prim_a", "prim_b", "prim_c",
        "alpha", "beta", "gamma", "supercell", "sc_kind", "mult",
        "box_a", "box_b", "box_c", "min_height_A", "cubicness", "small_cell", "sym_preserving",
        "n_atoms", "hop_len_A", "n_equiv", "sites_equivalent", "neighbor_index",
        "start_file", "end_file",
        # --- filled in phase 2 ---
        "barrier_eV", "Ea_fwd_eV", "Ea_rev_eV", "dE_end_eV", "nform",
        "neb_steps", "neb_converged", "relax_conv_start", "relax_conv_end",
        "t_relax_s", "t_neb_s", "t_total_s", "status"]


def min_image(cell, dr):
    cell = np.asarray(cell)
    frac = dr @ np.linalg.inv(cell); frac -= np.round(frac)
    return frac @ cell


def heights(L):
    L = np.asarray(L); V = abs(np.linalg.det(L))
    return np.array([V / np.linalg.norm(np.cross(L[(i + 1) % 3], L[(i + 2) % 3])) for i in range(3)])


def _score(P, prim):
    L = np.asarray(P) @ prim
    h = heights(L); V = abs(np.linalg.det(L))
    return float(h.min()), float(h.min() / V ** (1.0 / 3.0))


def cart_rotations(prim):
    """Point-group rotations of the primitive cell, Cartesian."""
    try:
        ops = SpacegroupAnalyzer(prim, symprec=SYMPREC).get_symmetry_operations(cartesian=True)
        return [np.array(o.rotation_matrix) for o in ops]
    except Exception:
        return [np.eye(3)]


def preserves_symmetry(P, prim_matrix, rots):
    """True if the supercell lattice P @ prim is invariant under every point-group rotation.

    Only then is every symmetry of the infinite crystal also a symmetry of the periodic
    supercell.  A supercell that fails this test splits sites that are equivalent in the
    crystal into inequivalent ones, so a hop between two such sites acquires a spurious
    START/END energy difference from the vacancy-image arrangement alone.
    """
    L = np.asarray(P) @ prim_matrix                    # rows = supercell vectors
    Linv = np.linalg.inv(L)
    for R in rots:
        C = (R @ L.T).T @ Linv                         # rotated vectors in supercell basis
        if np.abs(C - np.rint(C)).max() > 1e-3:
            return False
    return True


def choose_supercell(prim_matrix, nprim, rots=None):
    """Return (P 3x3 int, kind, h_min, cubicness, symmetry_preserving). See docstring.

    Among supercells with <= MAXAT atoms, ranked by (h_min, cubicness, fewer atoms):
      1. if any symmetry-preserving cell reaches h_min >= H_OK (10 A, the old standard),
         take the best symmetry-preserving cell -- once the cell is big enough, keeping
         START and END exactly equivalent matters more than extra size;
      2. otherwise take the best symmetry-preserving cell if it is within SYM_TOL of the
         best overall h_min, else the best overall (symmetry-breaking) cell.
    """
    rots = rots if rots is not None else [np.eye(3)]
    nmax = max(1, MAXAT // nprim)
    cands = []
    for na, nb, nc in itertools.product(range(1, nmax + 1), repeat=3):
        if na * nb * nc > nmax:
            continue
        P = np.diag([na, nb, nc])
        h, q = _score(P, prim_matrix)
        cands.append((h, q, na * nb * nc, P, "diag"))
    if nmax > 1:
        try:
            from ase.build import find_optimal_cell_shape
            for N in range(nmax, max(1, nmax - N_SHAPE), -1):
                P = find_optimal_cell_shape(prim_matrix, N, "sc", verbose=False)
                if P is None:
                    continue
                P = np.rint(P).astype(int)
                if int(round(abs(np.linalg.det(P)))) != N:
                    continue
                h, q = _score(P, prim_matrix)
                cands.append((h, q, N, P, "opt"))
        except Exception:
            pass                              # diagonal candidates are always available
    key = lambda c: (round(c[0], 2), round(c[1], 3), -c[2])
    best = max(cands, key=key)
    sym = [c for c in cands if preserves_symmetry(c[3], prim_matrix, rots)]
    if sym:
        bs = max(sym, key=key)
        if bs[0] >= H_OK or bs[0] >= SYM_TOL * best[0]:
            h, q, N, P, kind = bs
            return P, kind, h, q, True
    h, q, N, P, kind = best
    return P, kind, h, q, preserves_symmetry(P, prim_matrix, rots)


def enumerate_paths(sc, vac, r_vac, prim):
    cell = np.array(sc.lattice.matrix)
    mig = [i for i, s in enumerate(sc) if s.specie.symbol == MIG and i != vac]
    near = [(i, float(np.linalg.norm(min_image(cell, sc[i].coords - r_vac)))) for i in mig]
    near = sorted([(i, d) for i, d in near if d <= RCUT], key=lambda x: x[1])
    if not near:
        return []
    Lp = np.array(prim.lattice.matrix)
    stab = []
    try:
        for op in SpacegroupAnalyzer(prim, symprec=SYMPREC).get_symmetry_operations(cartesian=True):
            if np.linalg.norm(min_image(Lp, op.operate(r_vac) - r_vac)) < 0.3:
                stab.append(np.array(op.rotation_matrix))
    except Exception:
        pass
    if not stab:
        stab = [np.eye(3)]
    groups = []
    for i, d in near:
        dv = min_image(cell, sc[i].coords - r_vac)
        placed = False
        for g in groups:
            for R in stab:
                if np.linalg.norm(R @ g[0] - dv) < 0.3:
                    g[1].append(i); placed = True; break
            if placed:
                break
        if not placed:
            groups.append([dv, [i], d])
    return [(g[1][0], round(float(g[2]), 4), len(g[1])) for g in groups]


def equivalence_labels(sc):
    """Symmetry-equivalence class of every site in the pristine supercell (or None)."""
    try:
        ds = SpacegroupAnalyzer(sc, symprec=SYMPREC).get_symmetry_dataset()
        eq = ds.equivalent_atoms if hasattr(ds, "equivalent_atoms") else ds["equivalent_atoms"]
        return list(map(int, eq))
    except Exception:
        return None


def process_one(cif):
    """Return (index_rows, flag_or_None)."""
    stem = os.path.splitext(os.path.basename(cif))[0]
    prim = Structure.from_file(cif)
    n_na = sum(1 for s in prim if s.specie.symbol == MIG)
    try:
        sg = SpacegroupAnalyzer(prim, symprec=SYMPREC).get_space_group_symbol()
    except Exception:
        sg = None
    if n_na == 0:
        return [], (stem, "no_Na", len(prim))

    P, kind, hmin, q, symok = choose_supercell(np.array(prim.lattice.matrix), len(prim),
                                               cart_rotations(prim))
    mult = int(round(abs(np.linalg.det(P))))
    nat = mult * len(prim)
    base = dict(structure=stem, spacegroup=sg, n_prim=len(prim),
                prim_a=round(prim.lattice.abc[0], 4), prim_b=round(prim.lattice.abc[1], 4),
                prim_c=round(prim.lattice.abc[2], 4),
                alpha=round(prim.lattice.angles[0], 3), beta=round(prim.lattice.angles[1], 3),
                gamma=round(prim.lattice.angles[2], 3),
                supercell=json.dumps(P.tolist()), sc_kind=kind, mult=mult, n_atoms=nat,
                cubicness=round(q, 3), small_cell=bool(hmin < H_WARN), sym_preserving=symok)

    sc = prim.copy(); sc.make_supercell(P.tolist()); sc.sort()
    box = [round(float(np.linalg.norm(sc.lattice.matrix[i])), 3) for i in range(3)]
    minh = round(float(min(heights(sc.lattice.matrix))), 3)
    center = sc.lattice.get_cartesian_coords([0.5, 0.5, 0.5])
    migs = [i for i, s in enumerate(sc) if s.specie.symbol == MIG]
    vac = migs[int(np.argmin([np.linalg.norm(sc[i].coords - center) for i in migs]))]
    r_vac = sc[vac].coords.copy()
    paths = enumerate_paths(sc, vac, r_vac, prim)
    if not paths:
        return [], (stem, "no_neighbor", nat)
    eq = equivalence_labels(sc)

    outdir = os.path.join(OUTROOT, stem); os.makedirs(outdir, exist_ok=True)
    sc_vac = sc.copy(); sc_vac.remove_sites([vac])
    start_file = os.path.join(outdir, "start.vasp")
    sc_vac.to(filename=start_file, fmt="poscar")
    cellv = np.array(sc_vac.lattice.matrix)
    coords_vac = np.array([s.coords for s in sc_vac])

    rows, psum = [], []
    for k, (nbr, hoplen, nequiv) in enumerate(paths):
        same = None if eq is None else bool(eq[nbr] == eq[vac])
        r_nbr = sc[nbr].coords.copy()
        M = int(np.argmin([np.linalg.norm(min_image(cellv, c - r_nbr)) for c in coords_vac]))
        end = sc_vac.copy()
        newpos = coords_vac[M] + min_image(cellv, r_vac - coords_vac[M])
        end.translate_sites([M], newpos - coords_vac[M], frac_coords=False, to_unit_cell=False)
        pdir = os.path.join(outdir, f"path_{k}"); os.makedirs(pdir, exist_ok=True)
        end_file = os.path.join(pdir, "end.vasp")
        end.to(filename=end_file, fmt="poscar")
        row = dict(base); row.update(path_id=k, box_a=box[0], box_b=box[1], box_c=box[2],
                                     min_height_A=minh, hop_len_A=hoplen, n_equiv=nequiv,
                                     sites_equivalent=same, neighbor_index=int(M),
                                     start_file=start_file, end_file=end_file, status="pending")
        rows.append(row)
        psum.append(dict(path_id=k, hop_len_A=hoplen, n_equiv=nequiv, sites_equivalent=same,
                         migrating_index=int(M), end_file=end_file))
    with open(os.path.join(outdir, "paths_summary.json"), "w") as f:
        json.dump(dict(structure=stem, spacegroup=sg, supercell=P.tolist(), sc_kind=kind,
                       n_atoms=nat, box=box, min_height=minh, cubicness=round(q, 3),
                       small_cell=bool(hmin < H_WARN), sym_preserving=symok,
                       vacancy_index=int(vac),
                       n_paths=len(paths), paths=psum), f, indent=2)
    return rows, None


def main():
    os.makedirs(OUTROOT, exist_ok=True)
    if LIST:
        ids = [l.strip() for l in open(LIST) if l.strip()]
        cifs = [os.path.join(NACATH, i if i.endswith(".cif") else i + ".cif") for i in ids]
    else:
        cifs = sorted(glob.glob(GLOBPAT, recursive=True))
    if LIMIT:
        cifs = cifs[:LIMIT]
    cifs = cifs[SHARD::NSHARD]
    print(f"input cifs: {len(cifs)}  ->  OUTROOT={OUTROOT}  MAXAT={MAXAT}", flush=True)

    idx_new = not os.path.exists(SUMMARY) or os.path.getsize(SUMMARY) == 0
    fidx = open(SUMMARY, "a", newline="")
    widx = csv.DictWriter(fidx, fieldnames=COLS, restval="", extrasaction="ignore")
    if idx_new:
        widx.writeheader()
    flag_new = not os.path.exists(FLAG_CSV) or os.path.getsize(FLAG_CSV) == 0
    fflag = open(FLAG_CSV, "a", newline=""); wflag = csv.writer(fflag)
    if flag_new:
        wflag.writerow(["structure", "reason", "n_atoms"])

    t0 = time.time()
    n_ok = n_paths = n_small = n_sym = n_asym = n_broke = 0
    flagct = {}
    for i, cif in enumerate(cifs):
        try:
            rows, flag = process_one(cif)
            if flag:
                wflag.writerow(list(flag))
                key = flag[1].split("_")[0]; flagct[key] = flagct.get(key, 0) + 1
            else:
                for r in rows:
                    widx.writerow(r)
                    n_sym += r["sites_equivalent"] is True
                    n_asym += r["sites_equivalent"] is False
                n_ok += 1; n_paths += len(rows); n_small += rows[0]["small_cell"]
                n_broke += not rows[0]["sym_preserving"]
        except Exception as ex:
            wflag.writerow([os.path.basename(cif), "ERROR_" + type(ex).__name__, ""])
            flagct["ERROR"] = flagct.get("ERROR", 0) + 1
            if flagct["ERROR"] <= 5:
                print("ERR", cif, ex, flush=True); traceback.print_exc()
        if (i + 1) % 100 == 0:
            fidx.flush(); fflag.flush()
            print(f"  [{i+1}/{len(cifs)}] built={n_ok} paths={n_paths} ({time.time()-t0:.0f}s)", flush=True)
    fidx.close(); fflag.close()
    print(f"\nbuilt {n_ok} structures, {n_paths} paths in {time.time()-t0:.0f}s")
    print(f"  paths with symmetry-equivalent endpoints (expect N-shape): {n_sym}")
    print(f"  paths with inequivalent endpoints (asymmetric hop):        {n_asym}")
    print(f"  structures with h_min < {H_WARN} A (small_cell flag):        {n_small}")
    print(f"  structures whose supercell breaks point symmetry:          {n_broke}")
    print(f"  skipped: {flagct}")


if __name__ == "__main__":
    main()
