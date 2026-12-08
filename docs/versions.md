# 版本与来源

当前为单仓结构，组件位于 `components/`。以下是导入前固定的公开来源，不是新增整链兼容性认证。

| 组件 | 当前目录 | 原独立仓库提交 | 原清单 |
|---|---|---|---|
| numba2tilelang | [转换器](../components/numba2tilelang/README.md) | `939ba1b994ad3e5b92c6a8d53a64228a5d0f8032` | [31 核心 + 5 辅助](../components/numba2tilelang/release-manifest.json) |
| tilelang2rvv | [RVV 消费器](../components/tilelang2rvv/README.md) | `dd3edbb74df837df33198fe1512f6c9a9c6504c6` | [8 件源码/支持文件](../components/tilelang2rvv/release-manifest.json) |

机器可读关系见 [components.json](../components.json)。源码和原 release manifest 保持字节身份；README 调整为同仓导航。导入采用保留完整历史的 subtree merge，不使用 squash、rebase 或 force push。

## 历史节点

- 初始总仓 `3058b8046098b2ff64fab26ba23a0a5f4a40fe8a`：183 转换器与 RVV 首次公开快照。
- 拆分后总入口 `41d7c578911875d068085d4c009d3dbc9c70b03c`：只有导航，组件独立维护。
- 本次合并：两个组件原提交成为总仓 main 的祖先。导入节点见 `components.json`，后续导航和验证文档单独提交。

旧提交仍可检出。既有公开历史不删除、不重写；旧组件仓库仍保留，但当前开发入口只有本总仓。获取现在的完整源码只需普通 clone，无需递归初始化 submodule。
