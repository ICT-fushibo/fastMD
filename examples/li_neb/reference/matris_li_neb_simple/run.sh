#!/bin/bash
# MatRIS Li 迁移 NEB：扩胞 → 构建通路 → 端点弛豫 → 两端能量差检查 → CI-NEB
# 用法：CKPT=/path/to/MatRIS_4M_MPA_Prune_compliant.pth.tar bash run.sh
#      可选：PY=python 路径，CIF=cif 目录，OUT=输出目录
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
CIF=${CIF:-$HERE/cif}
OUT=${OUT:-$HERE/work}
: "${CKPT:?请设置 CKPT=MatRIS 权重路径}"

# 1-2 扩胞 + 构建通路（CPU）
rm -rf "$OUT/endpoints"; mkdir -p "$OUT/endpoints"
GLOB="$CIF/*.cif" OUTROOT="$OUT/endpoints" MIG=Li RCUT=4.5 MAXAT=200 \
  $PY "$HERE/build_endpoints_v2.py"

# 3-5 端点弛豫 + 两端能量差 + CI-NEB（GPU）
for d in "$OUT"/endpoints/*/; do
  [ -f "$d/start.vasp" ] || continue
  STEM=$(basename "$d") OUTROOT="$OUT/endpoints" RESROOT="$OUT/results" CKPT="$CKPT" \
  ASYM_POLICY=repro SAVE_TRAJ=0 $PY "$HERE/run_neb_v2.py" < /dev/null || true
done

# 汇总
$PY - "$OUT" <<'PY'
import sys, json, glob, os, csv
out = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(out, "results", "*", "path_*", "result.json"))):
    r = json.load(open(f))
    rows.append([r.get(k) for k in ("structure", "path_id", "status", "sites_equivalent",
                 "dE_end_eV", "barrier_eV", "neb_converged", "nform")])
with open(os.path.join(out, "summary.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["structure", "path_id", "status", "sites_equivalent", "dE_end_eV", "barrier_eV", "neb_converged", "nform"])
    w.writerows(rows)
for r in rows: print(*r)
print("->", os.path.join(out, "summary.csv"))
PY
