# fastmd-@FAMILY@

FastMD 的 @FAMILY@ 独立 Python 包，包含此模型适配、共享推理算子及单点 / MD / 弛豫 / NEB 接口。无需安装 `fastmd`，也不依赖其他 `fastmd-*` 包。导入名为 `@IMPORT@`，避免与上游及已有 fastmace 冲突。

## 安装

完整环境命令见本项目自带的 [INSTALL.md](INSTALL.md)。

在具有兼容 CUDA 版 PyTorch 的 Linux 环境中：

```bash
python -m pip install '.[gpu]'
@DIST@ doctor --require-gpu
@DIST@ models
```

也可以安装本项目构建的 wheel。GPU 驱动及 PyTorch CUDA 版本由部署环境提供。上游模型依赖列在 pyproject.toml；模型权重按原许可证单独提供，不打包进 wheel。NequIP 使用 Torch 2.8–2.9；eSEN 的 fairchem 1.10 环境使用 Torch 2.6 和匹配的 PyG 扩展 wheel，详见项目交付的 qiwu 环境脚本。MACE 0.3.16 固定依赖 e3nn 0.4.4，与当前 NequIP / SevenNet 的要求不兼容；MACE 和 eSEN 分别使用独立虚拟环境。

**eSEN 的安装例外：** 上游 `fairchem-core==1.10.0` 元数据要求 Torch 2.4，而继承的 FastMD eSEN 兼容运行时使用 Torch 2.6。因此 `fastmd-esen` 不自动安装 fairchem；先按交付的 eSEN 环境说明安装匹配的 PyTorch / PyG 及运行依赖，再执行 `python -m pip install --no-deps fairchem-core==1.10.0` 和本包。不要用依赖解析器强行混装。这种组合的 `pip check` 会报告上述已知冲突，运行测试结果与元数据冲突分别记录，不修改上游元数据来隐藏它。其他六个包无此安装例外。

## 单点计算

```python
from ase.io import read
import @IMPORT@ as fm

atoms = read('structure.cif')
with fm.calc(model='@DEFAULT@', model_path='checkpoint', device='cuda',
             config=fm.InferenceConfig(execution='eager', optimization_profile='generic')) as calculator:
    atoms.calc = calculator
    print(atoms.get_potential_energy())  # 总能量 eV
    print(atoms.get_forces())           # eV/Angstrom
```

`checkpoint` 替换为此家族支持的本地权重。CHGNet 使用随上游包提供的权重名字（如 `chgnet_0_3_0`），省略 `model_path`。ORB / MACE / SevenNet 可使用各自已支持的预训练名称；NequIP 与 eSEN 必须指定本地权重。不要将其他家族的权重传入此包。

## MD

```python
result = fm.md(atoms, model_path='checkpoint', device='cuda', steps=100,
               ensemble='nve', timestep=0.25,
               config=fm.InferenceConfig(execution='whole_step', optimization_profile='generic'))
result.atoms.write('final.xyz')
print(result.steps, result.energy_eV)
```

教程显式使用已验收的 `generic` 配置；完整运行时的默认配置不变。便捷函数复制输入并在结束后释放 runner。需要分段推进、轨迹、温控或重启时，使用 `fm.GPUResidentMolecularDynamics` 上下文管理器。各家族沿用 FastMD 支持范围；旧 eSEN 环境的 NHC、部分 NequIP cuEq 配置存在已知限制。SevenNet-MF 使用下述显式模态加载方式。失败会保留原有错误和显式回退规则，不会暗中切换模型。

NequIP 的 whole-step MD 需要先显式验证固定形状 padding：`adapter = fm.load(model_path='model.nequip.zip', device='cuda', fixed_shape=True, kernel='upstream')`，然后向 `fm.md` 传 `model=adapter`，省略 `model_path`。SevenNet 多模态权重类似：`adapter = fm.load('sevennet-mf-0', model_path='checkpoint.pth', modal='PBE', device='cuda')`；使用该权重已支持的执行模式。适配器用完后调用 `adapter.close()`。

若 NequIP 权重使用 FP64 几何（例如本次 OAM-L），MD 选择 `ensemble='nvt_nhc'`，它提供 FP64 积分状态；NVE / Berendsen 的 FP32 状态不支持此权重。这是原 FastMD 的执行约束。

## 弛豫

```python
result = fm.relax(atoms, model_path='checkpoint', device='cuda',
                  fmax=0.05, steps=250, relax_cell=False, engine='auto',
                  config=fm.InferenceConfig(optimization_profile='generic'))
```

`relax_cell=True` 启用 FrechetCellFilter 变胞弛豫；固定晶胞和变胞均返回 `final_structure` 与 `trajectory`。需要 GPU FIRE 时可选 `engine='gpu'`；选择适合该权重的执行模式。`optimizer_options` 字典传入原 `.relax()` 的附加参数，其他关键字配置 `StructOptimizer`。

## NEB

```python
from ase.io import read
images = read('initial_band.traj', ':')
result = fm.neb(images, model_path='checkpoint', device='cuda', climb=True,
                k=0.1, method='improvedtangent', fmax=0.05, steps=250,
                config=fm.InferenceConfig(execution='whole_step', optimization_profile='generic'), record=True)
print(result.converged, result.barrier_forward, result.barrier_reverse)
```

输入必须已插值，包含固定端点；所有 images 的元素排列、晶胞和 PBC 一致，三维周期，无原子约束，固定晶胞。`record=True` 要求 `steps_per_launch=1`。结果通过返回值交付，未收敛势垒只能作为估计。eSEN / NequIP / SevenNet 使用 NEB 专用私有模型副本，不改变调用者原 MD 模型。

## 来源与开发

`src/@IMPORT@/_runtime` 是本包拥有的私有运行时，不是指向 FastMD 工作区的导入别名。共享引擎含 MatRIS 派生算子及兼容代码，保留原目录归属与许可证；注册表仅接受本家族，不安装其他模型的上游依赖。`extraction-manifest.json` 记录原文件及提取后文件 SHA256。

```bash
python -m pip install build
python -m build
python -m pytest tests
```

提取后的模型公式、权重和精度策略沿用源码快照。独立安装与实测范围见交付总报告；不要把短烟测当作长轨迹稳定性、路径收敛或任意硬件上的性能保证。
