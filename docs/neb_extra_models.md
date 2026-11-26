# eSEN 和 NequIP 接入 NEB

输入是已插值的 ASE `Atoms` 列表，包含两个固定端点。所有 image 必须具有相同元素顺序、原子数和晶胞，三维周期且无原子约束。输出能量为每个 image 的体系总能量，单位 eV。

NEB 对 eSEN、NequIP、SevenNet 使用独立模型副本。image 分段、批处理能力声明以及 SevenNet 的逐 image 模态处理只作用于该副本；MD/relax 保留原有计算方法、能力声明和默认执行路径，不因 NEB 自动开放新路径。传入已有适配器时，NEB 不修改其参数或模态索引。副本的额外显存与复制开销仅发生在 NEB 构造时。普通 SevenNet-MF 加载器使用长度 1 的模态索引以支持 CUDA 捕获，与原标量的单模态语义相同。

## eSEN

使用已有的 `fairchem-core==1.10.0` 环境及本地 eSEN 检查点。模型和 FastMD 的 Torch/CUDA 扩展需要匹配。

```python
from ase.io import read, write
from fastmd import NEBOptimizer, InferenceConfig

images = read('initial.traj', ':')
with NEBOptimizer(
    'esen', model_path='/path/to/esen-30m-oam.pt', device='cuda:0',
    config=InferenceConfig(execution='whole_step'),
    k=0.1, climb=True, steps_per_launch=1,
) as optimizer:
    result = optimizer.run(images, fmax=0.05, steps=250)
write('final.traj', result.images)
print(result.status, result.steps, result.fmax)
print(result.barrier_forward, result.barrier_reverse)
```

eSEN 的批处理读取 image 分段，分别添加每个体系的归一化均值，并分别处理无邻居体系。模型仍使用原来的 FP32 推理。

## NequIP

先显式加载固定形状适配器，再传给 NEB。固定形状审查验证标准 NequIP 局域网络及补边的零贡献；未经审查的自定义网络不会自动开放批处理。支持本地 `.nequip.zip` / `.ckpt`，不自动下载。

```python
from ase.io import read
from fastmd import NEBOptimizer, InferenceConfig
from fastmd.models.nequip import load_nequip

adapter = load_nequip(
    model_path='/path/to/NequIP-OAM-L-0.1.nequip.zip',
    device='cuda:0', fixed_shape=True, kernel='upstream',
)
try:
    with NEBOptimizer(
        adapter, device='cuda:0',
        config=InferenceConfig(execution='whole_step'),
        k=0.1, climb=True, steps_per_launch=1,
    ) as optimizer:
        result = optimizer.run(read('initial.traj', ':'), fmax=0.05, steps=250)
    print(result.status, result.barrier_forward, result.barrier_reverse)
finally:
    adapter.close()
```

`kernel='cueq'` 需要兼容的 cuEquivariance CUDA 扩展；也可显式选择 `kernel='upstream'`。不会静默切换后端。NequIP 保留检查点的神经网络权重精度及上游 FP64 几何计算。

`load_nequip()` 默认仍是动态过滤模式；用于 NEB 时须显式指定 `fixed_shape=True`。不应把动态模式的适配器直接传入 NEB。

## 执行与输出

- 调试可改为 `InferenceConfig(execution='eager')`。两种模式均批量计算整条路径。
- `steps_per_launch=5` 可一次执行五步；收敛后剩余窗口不移动坐标。
- 逐步审计使用 `steps_per_launch=1` 和 `run(..., record=True)`，轨迹位于 `result.trajectory`。
- `result.converged` 为假时，势垒只是当前路径的估计；不能将达到步数上限当作收敛。
- 所有 images 一次推理；显存不足会报错，不自动拆分批次。预加载适配器由调用者负责释放。
