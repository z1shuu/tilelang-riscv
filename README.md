# TileLang → RISC-V：AI 算子编译研究

**一个仓库，两个组件。** 本仓库统一维护 Numba CUDA Python → TileLang 转换器，以及受限 TileLang/TVM PrimFunc → RVV C 消费器。原独立组件的提交历史已完整接入，不需要 submodule，也不再需要分别克隆三个仓库。

> 这是受限研究原型，不是生产级通用编译器或 TileLang 官方后端。仓库合并不等于两段任意输入都已端到端贯通；既有测试失败和验证边界仍保留。

## 项目结构

```text
tilelang-riscv/
├── components/
│   ├── numba2tilelang/   # 源码静态转换、示例与旧诊断测试
│   └── tilelang2rvv/     # PrimFunc → RVV C、运行支持与测试
├── docs/                # 复现、版本、验证与发布范围
└── components.json      # 原组件提交和本仓库位置
```

| 组件 | 职责 | 入口 |
|---|---|---|
| numba2tilelang | Numba CUDA Python → TileLang 源码 | [说明与源码](components/numba2tilelang/README.md) |
| tilelang2rvv | 受限 PrimFunc → RVV intrinsic C → RV64GCV ELF | [说明与工具链](components/tilelang2rvv/README.md) |

## 快速开始：无需 GPU

Python 3.10+；演示静态解析 kernel 源码、生成 TileLang 文本，不执行输入 kernel，也不需要安装 Numba、TileLang 或 PyTorch。

```sh
git clone https://github.com/z1shuu/tilelang-riscv.git
cd tilelang-riscv/components/numba2tilelang
python -B demo_convert.py
```

RVV 路径需要额外准备 TileLang、Clang 和 QEMU，从 `components/tilelang2rvv` 执行。详见 [复现导航](docs/reproduction.md)。各组件保留原有扁平 Python import，因此不要把其目录里的文件全部搬到仓库根目录运行。

## 编译关系

```text
Numba CUDA Python（源码静态解析）
  └─ numba2tilelang / convert
       ├─ CUDA 线程级 TileLang → NVIDIA GPU
       └─ 可移植 tile 级子集
            └─ 真实 tvm.tirx.PrimFunc
                 └─ tilelang2rvv / generate
                      └─ RVV intrinsic C → Clang → RV64GCV ELF
                           └─ QEMU virt / 单 hart / RVV 1.0
```

RVV 消费器拒绝依赖 `threadIdx` 的寻址；不能把任意 CUDA 线程级生成物直接作为可移植 tile IR。两个组件同仓不代表全部能力已串联验证。

## 验证状态

- 本次合并不改计算源码，保留组件 release manifest 与原提交历史。检查结果见 [合并验证](docs/consolidation.md)。
- 转换器历史旧诊断：22 tests、7 failures、3 errors，**不是全绿套件**；不删测试或修改断言来掩盖失败。
- 本次不重跑 GPU、Clang/QEMU 或物理硬件测试，不把旧结果冒充新验证。
- QEMU 单 hart 功能记录不代表多核、真实硬件性能或 VCIX；本项目 VCIX 未实现或验证。

[验证详情](docs/validation.md) · [版本与历史](docs/versions.md) · [发布范围](docs/release-scope.md)

## 仓库迁移与上游贡献

以后以本仓库为当前开发入口。原 `numba2tilelang`、`tilelang2rvv` 仓库保留历史和迁移指引，不再作为新的功能开发入口；本次不删除、归档或改写其历史。

`z1shuu/tilelang` 是上游贡献 fork，不是本项目组件，未合并、未改动；其 PR 继续按原流程维护。

## 许可与依赖

未新增项目开源许可证；公开可读不等同于 MIT/Apache 授权。合并不改变既有权利状态。Numba、TileLang/TVM、PyTorch、LLVM/Clang、QEMU 是独立第三方项目，须遵守各自许可证，不随本仓库打包。代码及文档整理使用了 AI 辅助。
