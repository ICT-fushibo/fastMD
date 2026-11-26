# MatRIS 计算 Li 迁移 NEB

流程：**扩胞 → 构建通路 → 端点弛豫 → 两端能量差检查 → CI-NEB**

## 文件

| 文件 | 作用 |
|---|---|
| `build_endpoints_v2.py` | 扩胞、构建迁移通路，生成起点和终点结构 |
| `run_neb_v2.py` | 端点弛豫、两端能量差检查、CI-NEB |
| `run.sh` | 一键运行上面两步，并汇总结果 |
| `cif/` | 5 个示例结构 |

## 运行

需要 Python 3.10 及以上，以及 `pymatgen`、`ase`、`spglib`、`torch`，另外要安装 MatRIS 并准备好它的权重文件。MatRIS 只能在 GPU 上运行。

```bash
CKPT=/path/to/MatRIS_4M_MPA_Prune_compliant.pth.tar bash run.sh
# 换成自己的结构：CIF=/path/to/cifs CKPT=... bash run.sh
```

结果在 `work/` 下：

| 位置 | 内容 |
|---|---|
| `work/endpoints/<结构>/` | `start.vasp`（超胞中心挖掉一个 Li），`path_<k>/end.vasp`，`paths_summary.json` |
| `work/results/<结构>/path_<k>/` | `result.json`（状态、两端能量差、能垒、是否收敛、各像能量），`neb.traj`（11 个像） |
| `work/summary.csv` | 所有路径的汇总 |

## 每一步做什么

1. **扩胞**
   - 原子数不超过 200；
   - 优先选保留全部对称性、且三个方向最小垂直高度 ≥ 10 Å 的超胞；
   - 达不到时，选最小高度最大、最接近立方的超胞。
2. **构建通路**
   - 在超胞中心挖掉一个 Li；
   - 4.5 Å 内的每个 Li 近邻算一条路径，对称等价的只算一次；
   - 记录两端是否对称等价（`sites_equivalent`）。
3. **端点弛豫**
   - 每个端点先随机位移 0.02 Å，再用 FIRE 弛豫，fmax 0.02 eV/Å，最多 500 步；
   - 起点由各条路径共用，弛豫两次，取能量较低的一次。
4. **两端能量差检查**
   - 两端等价时，能量差必须 ≤ 0.05 eV。不满足就重新弛豫终点；还不满足，记为 `endpoint_mismatch`，不跑 NEB。
   - 两端不等价时，起点、终点各自弛豫两次，两次结果都要相差 ≤ 0.05 eV。不满足记为 `start_unstable` 或 `end_unstable`，不跑 NEB。两端之间的能量差本身不作要求。
   - 跳跃的 Li 弛豫后实际位移小于 1 Å，记为 `barrierless`。
5. **CI-NEB**
   - 9 个中间像，IDPP 插值，climbing image，k = 0.1，FIRE 优化，fmax 0.05 eV/Å，最多 250 步；
   - `nform` 表示能垒曲线是否为 N 形：最高点在中间，两端能量差 ≤ 0.1 eV，最高点比两端中较高者至少高 0.05 eV。

## 注意

**原始 CIF 最好先做一次变胞弛豫（晶胞和原子位置一起弛豫）再运行。**生成的结构如果晶格偏离平衡较远，两端很容易对不上。

这 5 个示例结构的晶格本来就接近平衡（变胞弛豫后体积变化在 1.5% 以内），可以直接运行。
