# numba2tilelang

> 当前维护位置：本总仓的 `components/numba2tilelang`。计算源码与原独立仓库保持一致；历史发布记录按原日期理解。

Numba CUDA Python → TileLang 源码转换器，研究原型，支持范围由入口、模式、dtype 和布局共同限定。

**[总项目：tilelang-riscv](../../README.md) · [下游项目：tilelang2rvv](../tilelang2rvv/README.md)**

## 在整体中的位置

```text
Numba CUDA Python → 公共 convert → TileLang
                                  ├─ threads：CUDA 线程映射 → NVIDIA GPU
                                  └─ 可移植 tile 子集 → tilelang2rvv → RVV C → ELF
```

不是任意 Numba CUDA 程序的通用转换器。线程级生成物可能依赖 `threadIdx`，不能直接当作 RVV 后端支持的可移植 IR。源码接受、生成、设备编译、数值正确和性能是不同的验证层。

## 快速开始：无需 GPU

Python 3.10+，从本组件目录 `components/numba2tilelang` 运行：

```sh
python -B demo_convert.py
```

它通过公共 `convert` 静态解析一个本项目编写的二维加法 kernel，输出 TileLang Python 源码。源文本中的 Numba import 不会执行；本演示不需要安装 Numba、TileLang、PyTorch，也不会编译或启动 GPU。

```python
from convert import convert

source = '''from numba import cuda
@cuda.jit
def add(A, B, C):
    i, j = cuda.grid(2)
    if i < C.shape[0] and j < C.shape[1]:
        C[i, j] = A[i, j] + B[i, j]
'''
print(convert(source))
```

默认调用演示 tile 级路径。`execution='threads'` 是另一条线程语义路径，其类型分析部分按需依赖 Numba；生成物运行还需要 PyTorch、兼容 TileLang/CUDA 和设备，不由纯 CPU 演示覆盖。

## 文件与版本

- `convert.py`：公共源码转换入口。
- `semantic.py`、`capture.py`、`lowering.py` 等：tile 级分析与发射。
- `thread_*.py`、`flat_*.py`、`lowering_flat.py`：线程路径及相关分析/发射。
- `release-manifest.json`：2026-10-31 发布，**189 基线 31 件核心原字节**，另列 5 件辅助、演示和旧诊断文件。
- [验证与范围](docs/validation.md)：本次实际测试及未覆盖项。

旧诊断测试保留用于查看已知不一致，不是全绿回归承诺：

```sh
python -B -m unittest -v test_convert test_acceptance
```

不随仓库发布内部研究账本、历史候选、第三方语料、模型权重、VLM 实验大产物或私有设备配置。**本版不是完整 VLM 实验的可复现发布包。**

## 研究边界

189 包含已合入的受限 `create_grid` 路径及线程映射修订；支持条件以源码为准，不承诺任意输入域或任意 block 布局。历史局部验证不替代当前发布副本的全量测试，更不能据此推导完整 CUDA→RVV 链路或真实 RISC-V 硬件性能。

## 许可

项目尚未选择额外开源许可证；公开可读不等于 MIT/Apache 授权。本次发布不改变既有权利状态。Numba、TileLang/TVM、PyTorch 等依赖遵守各自许可证，本仓库不打包这些依赖、不代表上游项目。代码及发布文档整理使用了 AI 辅助。
