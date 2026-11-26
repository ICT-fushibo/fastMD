# 实际 NEB 验收例子：FCC Cu 单空位最近邻迁移

一个 Cu 原子跳入相邻空位，空位随之移动到该原子的原位置。使用 3×3×3 个 FCC 常规晶胞，移除一个原子后有 107 个 Cu；晶格常数 3.6 Å，固定 10.8 Å 立方晶胞，三维周期，无原子约束。原子编号在迁移前后保持一致。

该过程有明确的物理含义，两个空位位置对称等价，因此适合检查端点等能、内部鞍点、正反向势垒一致及固定端点。Cu 单空位最近邻迁移也有公开的 DFT/CI-NEB 研究，例如 [Fotopoulos 等，Nanomaterials 13 (2023), 1464，表 1](https://www.mdpi.com/2079-4991/13/9/1464) 报告 0.65 eV。该文献值仅作物理背景，不是这里 EMT 或各 ML 模型的硬性验收值；本例没有复现该文的 DFT 设置。

## 已运行的参考结果

本地 ASE 3.29.0 + EMT 先分别弛豫两个端点至最大物理力 <0.001 eV/Å，随后用显式 `mic=True` 的 IDPP 构造 9 个中间 images。采用 CI、improvedtangent、k=0.1、全 band FIRE，以包含 CI 的最大 NEB 力 <0.01 eV/Å 为收敛条件。

| 项目 | ASE + EMT | FastMD NEB/FIRE + 同一 EMT（CPU） |
|---|---:|---:|
| 原子数 / images | 107 / 11 | 107 / 11 |
| 收敛步数 | 47 | 47 |
| 最终最大 NEB 力，eV/Å | 0.00731264 | 0.00731264 |
| 正向势垒，eV | 0.77554062 | 0.77554062 |
| 反向势垒，eV | 0.77554062 | 0.77554062 |
| 最高能量 image，0 起始编号 | 5 | 5 |

两次独立完整求解的逐步坐标最大差为 5.33e-15 Å，NEB 力最大差为 6.85e-14 eV/Å。另将 FastMD 保存的同一份 E/F 输入 ASE 独立复放，48 个状态全部通过，最大 NEB 力误差 9.84e-15 eV/Å。两个端点坐标严格不变。

相对初态的最终能量，单位 eV，舍入展示：

```text
0, 0.067413, 0.272213, 0.522360, 0.709305, 0.775541,
0.709305, 0.522360, 0.272213, 0.067413, 0
```

**本例已经验证的是实际 Cu 体系上的 FastMD NEB/FIRE 算法；本轮尚未在此 Cu 输入上运行 ML 适配器、GPU 批处理或 CUDA Graph 验收。** EMT 势垒也不是实验或 DFT 真值。此前 Li 的 GPU 验收结果应与本例分开记录。

## 复现

在 FastMD 仓库根目录运行，需要 ASE、NumPy 和 CPU Torch；参考计算不需要模型权重或 GPU。

```bash
python examples/cu_vacancy_neb/prepare.py --output /path/to/cu-case/emt
python examples/cu_vacancy_neb/validate.py \
  --reference /path/to/cu-case/emt --output /path/to/cu-case/fastmd-cpu
```

输出包括：

- `emt/initial.traj`：已经过端点弛豫和 IDPP 的固定初始路径。
- `emt/endpoints.traj`、`emt/final.traj`、`emt/reference-trace.npz`：独立 ASE 参考。
- `fastmd-cpu/trace.npz`、`fastmd-cpu/final.traj`：FastMD 算法轨迹。
- 两侧 `result.json`：未舍入势垒、力、收敛状态及比较结果。

`prepare.py` 中的 `endpoints()` 可独立导入，返回未弛豫的初末几何及迁移原子编号。默认 500 步上限只是参考计算的终止保护，不把未收敛判为通过。

## 用于各 ML 模型的 GPU 验收

1. 从 `endpoints()` 生成同一晶体和迁移映射。用待测模型的**原生 ASE 计算器**弛豫两端，检查端点最大物理力 <0.001 eV/Å、端点能量差 <0.001 eV。不能直接把 EMT 弛豫端点当作该模型的平衡端点。
2. 固定端点、原子映射和晶胞，做一次 `mic=True` IDPP，保存 11-image 初态。原生 ASE、FastMD eager、whole-step w1/w5 必须共用这份输入。
3. 运行 k=0.1、CI、improvedtangent、相同 FIRE 参数；最大 NEB 力 <0.01 eV/Å，最多 500 步。保留所有失败或未收敛结果。逐步记录使用 w1；w5 另做执行一致性检查。
4. **NEB 实现门槛**：同源 E/F 的 ASE 逐步复放通过；NEB 力 atol/rtol=1e-8，坐标/FIRE 连续状态 atol=1e-9、rtol=1e-8，离散状态和步数一致，端点不动。另覆盖反向路径、窗口终止和恢复。
5. **物理案例门槛**：端点收敛、内部 image 出现能垒、band 收敛、正反向势垒差 <0.001 eV。某个模型不能给出稳定端点或内部鞍点时，应记为该模型上的物理案例未通过；不能据此直接断言 NEB 投影实现错误。
6. 原生/优化 E/F、势垒和完整轨迹差异单独记录；不强制所有模型势垒等于 EMT 的 0.77554 eV 或文献 DFT 的 0.65 eV。

这套判据把“NEB 实现正确”“模型上的路径收敛”和“模型对真实势垒的预测精度”分开，适合替代仅凭程序成功退出或仅凭 fmax 判断的验收。
