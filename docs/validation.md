# 验证状态

## 当前仓库整理

本次仅合并目录和历史、调整入口与文档，不修改计算源码。

实际合并检查见 [consolidation.md](consolidation.md)。只把本次执行的身份、语法、路径/链接检查与 CPU 文本演示计为新结果；不把历史 GPU/QEMU/硬件结果改称本次通过。

## 保留的历史结果：2026-10-31

| 对象 | 历史实际检查 | 不代表什么 |
|---|---|---|
| 转换器 189 的 31 核心 + 5 辅助/演示/旧诊断文件 | SHA、AST、静态 import；CPU 演示 rc0；旧诊断 22 tests，7 failures、3 errors | 非全绿回归，非 GPU/VLM 数值或性能验收 |
| RVV 8 件既有公开文件 | 旧公开字节、SHA、AST、静态 import | 当次未跑 Clang/QEMU 或实物 |
| 原三仓发布关系 | 链接、固定 commit、分支身份 | 非整链兼容性认证 |

详情：[转换器历史记录](../components/numba2tilelang/docs/validation.md) · [RVV 历史记录](../components/tilelang2rvv/docs/validation.md)。

旧诊断未为发布删除或放宽断言，也未把所有失败统称为实现缺陷。RVV 副本去掉默认 OpenMP 绕过后的数值复验仍未完成。此次同仓不自动补齐这些缺口。

## 更早历史

2026-10-29 首次总仓使用转换器 183：CPU 演示 rc0，诊断首轮 7F2E，补辅助依赖后 7F3E；RVV 发布副本未重跑。见 [历史文档](https://github.com/z1shuu/tilelang-riscv/blob/3058b8046098b2ff64fab26ba23a0a5f4a40fe8a/docs/validation.md)。不将其当作当前版本新结果。
