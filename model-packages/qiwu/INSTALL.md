# qiwu 安装和运行

本次七包版本为 0.1.3。qiwu 的实际安装环境位于 `/public/home/fushibo/neb-release-20261126/envs/`；main 用于 MatRIS、SevenNet、ORB、CHGNet、NequIP，mace 和 esen 分别使用独立环境。其他机器按下面的方式从空环境安装。命令中的 wheel 路径替换为交付目录 `dist/` 中的文件路径。

## 普通模型

使用 Linux、Python 3.12，先安装与驱动匹配的 CUDA PyTorch。本次主环境是 Torch 2.9.1 / CUDA 12.6：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install 'fastmd_matris-0.1.3-py3-none-any.whl[gpu]'
fastmd-matris doctor --require-gpu
```

将 wheel 名称替换为需要的家族。MACE 单独建环境，因为 mace-torch 0.3.16 要求 e3nn 0.4.4，不能与当前 SevenNet / NequIP 混装。希望启用相应模型支持的 cuEq 后端时：

```bash
python -m pip install cuequivariance==0.9.1 cuequivariance-torch==0.9.1 cuequivariance-ops-torch-cu12==0.9.1
```

使用可信来源的旧 MACE 序列化权重及 e3nn 0.4.4 常量文件时，当前环境设置了 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`。该设置只应作用于受信任的权重加载进程。权重不随本包发布。

0.1.3 包含此前已完成的修复： cuEq 0.9.1 / Torch 2.9.1 的 DLPack 默认流捕获问题，并确保捕获失败时恢复调用方 CUDA 流。MACE 和 SevenNet 可使用 topology 后端运行 whole-step MD / NEB；generic 仍可用作 e3nn 对照：

```python
config = fm.InferenceConfig(execution='whole_step', optimization_profile='generic',
                            matmul_precision='highest', triton_dot_precision='ieee')
```

将该 `config` 传给 `fm.md` 或 `fm.neb`。其他模型的可用模式见各自教程和测试报告；安装成功不会改变上游后端原有的捕获能力。

## eSEN 兼容环境

使用单独的 Python 3.12 环境，安装顺序如下。fairchem 1.10 的元数据与当前运行时的 Torch 2.6 要求冲突，因此它单独用 `--no-deps` 安装；没有修改其上游元数据。

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install ase==3.29.0 e3nn==0.6.0 numpy==1.26.4 scipy==1.15.3 \
  pymatgen==2026.5.4 torch-geometric==2.7.0 torchtnt==0.2.4 \
  huggingface-hub hydra-core lmdb numba orjson pydantic pyyaml requests \
  submitit tensorboard tqdm wandb nvalchemi-toolkit-ops==0.4.1 warp-lang==1.16.0
python -m pip install --no-deps fairchem-core==1.10.0
python -m pip install --no-deps --only-binary=:all: \
  torch_scatter torch_sparse torch_cluster -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
python -m pip install fastmd_esen-0.1.3-py3-none-any.whl
fastmd-esen doctor --require-gpu
```

`pip check` 会显示 fairchem 要求 Torch 2.4 的已知冲突；这不是“依赖全部通过”。使用交付的版本清单定位环境差异。这个组合的 NVE 可用，NHC 的既有 Triton 限制应按实际执行结果处理。

## Slurm

GPU 操作在 Slurm 作业内运行。将 README 中的代码保存为 `run.py`，在 qiwu 用已安装的环境提交：

```bash
sbatch --account=ncic --partition=h100 --qos=u30041h100 --gres=gpu:1 \
  --cpus-per-task=8 --mem=32G --time=01:00:00 \
  --wrap='/public/home/fushibo/neb-release-20261126/envs/main/bin/python run.py'
```

MACE / eSEN 将 `envs/main` 分别替换成 `envs/mace` / `envs/esen`。MACE 如需上述兼容加载设置，在作业中设置 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`。Slurm 负责排队；登录节点不执行 GPU 计算。

NequIP OAM-L 的 whole-step MD 用 `fixed_shape=True` 加载适配器，并选择 `ensemble='nvt_nhc'`。具体代码见各包 README。
