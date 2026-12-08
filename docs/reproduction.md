# 复现导航

只克隆总仓一次；两个组件从各自子目录运行，不需要 submodule。

## 1. Numba CUDA → TileLang：CPU 源码演示

```sh
git clone https://github.com/z1shuu/tilelang-riscv.git
cd tilelang-riscv/components/numba2tilelang
python -B demo_convert.py
```

要求 Python 3.10+。静态解析、生成文本，不导入或运行输入 kernel，不需要 GPU。生成成功不等于设备编译或数值正确。

[转换器说明](../components/numba2tilelang/README.md) · [历史验证](../components/numba2tilelang/docs/validation.md)

旧诊断入口（存在已知失败，不是全绿验收）：

```sh
python -B -m unittest -v test_convert test_acceptance
```

## 2. TileLang PrimFunc → RVV

从总仓根目录开始：

```sh
cd components/tilelang2rvv
python -m pip install -r requirements.txt
```

按 [RVV 说明](../components/tilelang2rvv/README.md) 配置 `RVV_CLANG`、`RVV_QEMU`，再执行：

```sh
python -B verify_demo.py
```

它会生成 IR、C、汇编、ELF 并运行 QEMU，不是纯 Python 测试。工具缺失不是通过；本次仓库合并没有运行或重验这条路径。

## 3. 两段如何衔接

先检查上游是否生成可移植 tile 子集，而非 CUDA 线程寻址；RVV 消费器拒绝依赖 `threadIdx` 的程序。同仓管理没有新增任意输入一键串接功能。

[版本表](versions.md) 固定来源提交与文件清单。当前 Python 模块使用组件内扁平 import，保持从对应目录运行，不承诺根目录统一 pip 包。
