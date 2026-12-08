# 合并验证记录

## 本次实际检查

- 原总仓和两个组件的完整提交历史均保留；未 squash、rebase、force push，不使用 submodule。
- 转换器 39 件非 Markdown 文件与原组件逐字节相同，其中原 release manifest 列出的 36 件逐件通过 SHA-256/长度检查。
- RVV 12 件非 Markdown 文件与原组件逐字节相同，其中原 release manifest 列出的 8 件逐件通过 SHA-256/长度检查。
- 两套源码位置共 84 次 Python AST 检查（含旧仓与新目录的重复副本，不是 84 个独立模块）；JSON 可解析。
- CPU 演示分别从旧组件、新子目录、总仓根目录指定脚本执行，三次退出码均为 0、stderr 均为 0，输出字节完全一致。
- 这三次 Linux 演示的 stdout 均为 1559 字节，SHA-256 为 `dbf00cb7ea10e6995fc9264442eb332135168c9de177f4977bf999a07fc4c10c`。这是本次同环境对照，不替代历史记录，也不宣称与历史不同平台输出逐字节相同。
- RVV runner 的 `ROOT` 仍指向组件目录；`start.S` 和 `baremetal.ld` 相对路径可解析。检查没有调用编译器或 QEMU。
- 当前 Markdown 中旧用户名项目链接已更新。常见 token、私钥、带凭据 URL 和私有工程标识模式未命中；这不是完整安全审计。

## 本次没有执行

没有运行旧诊断套件、GPU、Clang/QEMU、VLM、数值性能测试或实物验证。旧转换器诊断 7 failures / 3 errors 的记录继续有效，未因本次源码目录整理改称全绿。

## 历史与后续维护

来源 commit、导入节点和 release manifest 在 [components.json](../components.json)。计算实现、原始数据清单和权利声明均保留。当前维护位置是本总仓两个子目录；旧独立仓库保留迁移提示，不删除或归档。

仓库合并是代码组织方式变化，不是新增算子、设备能力或通用 CUDA→RVV 整链保证。
