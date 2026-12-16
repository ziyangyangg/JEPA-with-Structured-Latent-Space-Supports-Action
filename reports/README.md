# 证据索引

所有诊断均在 CPU 上执行，未做参数更新。这里只保留汇总、检查记录和可复算程序，不分发原图、训练指令之外的输入、权重或访问凭据。不同检查的分母如下。

| 证据 | 覆盖与解释 |
|---|---|
| [运行环境](test_environment.json) · [源码检查](lint.txt) | Python 3.11，Darwin arm64，CPU。Ruff 检查公开工程、装配、示例、基准、工具和测试，原封存模型另用哈希核验 |
| [不接私有数据](no_private_data_tests.txt) · [完整测试](tests.txt) | 无签发原件 47 通过、5 跳过。有本机签发原件 52 通过。保留 PyTorch JIT 弃用警告，去除机器绝对路径 |
| [数据入口](data_check.json) · [全量统计](fit_stats.json) | 按源哈希和训练资格复算。抽查入口每种时长 4 个根，全量统计独立遍历所有合格窗口 |
| [原件与便携包往返](pack_roundtrip.json) | 30 个镜像文件，1,361,595,864 字节。内存中逐分片核对 RGB、数值、时钟和掩码。再用便携读取器每种时长对照 16 条标签及三份机器人与双视角历史 |
| [接收者路径检查](portable_check.json) | 便携读取器重算全量统计一致。随机初始化 GC0 动力学，真实预训练视觉与文本，H2 和 H8 各取一个真实根，四组逐一前反向检查 61 个可训练张量梯度存在且有限，并用最终提案滚动物理状态，M10、M11 还执行同权重关闭未来读取的测评。不能由此断言每个张量都有非零梯度 |
| [最初前端检查](real_frontend.json) · [含导数的复查](real_check.json) | 真实双视角与任务文本，g09 第 128 步部分诊断权重，联合头未训练。后者为主要记录。仅一个根，含相机消融、命令与语言交换、不变性和 H2 三个模型导数方向 |
| [训练折小面板](fit_panel.json) | 12 母，四组各 3 个 H8 根。保留逐根与均值，用于定位，不独立选型 |
| [GC0 梯度检查](cold_start.json) | 单根、无优化器。几何有梯度张量 123/145，动力学两种时长各 69/79。部分路径未获有效监督，不能称全部参数学会 |
| [信息流检查](information_flow.json) | 1024 维合成文本与随机初始化，检查两条路径的梯度开关。这里 1,168,711 个参数。真实 512 维文本见便携检查的 1,069,383，两者不能混作同一配置 |
| [实验参数](arm_flags.txt) | 四个主组与十个辅助对照的命令参数，不是启动日志 |

[公开 LIBERO 时钟报告](libero_clock.json)覆盖三个套件的原生状态和关节数组。它的来源与 D293 训练视图分开，见[来源与标注](../docs/DATA.md)。[CPU 示例输出](example.txt)可用 `python -m examples.quickstart` 复现。首次交接时的真实前端和诊断权重记录保留为历史依据。公开版另行复算了测试、模型摘要与便携包检查。

## 复算

在仓库根配置[操作手册](../docs/RUNBOOK.md)中的环境。以下前两条不需要私有源。其余命令供持有原件的核查者复算，使用 `EXWM_TRANSFER`、`EXWM_PHYSICAL`、`EXWM_VAE`、`EXWM_TEXT` 和可选的 `EXWM_BDDL`。`DIAGNOSTIC_OVERLAY` 只接受脚本内固定摘要的部分权重。

```bash
python -m exwm_joint.plan
python tests/probe_routes.py
python -m exwm_joint.statistics --physical-dir "$EXWM_PHYSICAL"
EXWM_CHECK_PORTABLE=1 python tools/verify_pack.py
python tools/audit_cold_start.py
python tools/audit_frontend.py --diagnostic-overlay "$DIAGNOSTIC_OVERLAY"
python tools/audit_panel.py --diagnostic-overlay "$DIAGNOSTIC_OVERLAY"
```

仅持有便携训练视图的接收者用 `python tools/check_portable.py --fit-pack "$DATA/fit" --text-dir "$DATA/base/text"`。不同 CPU 数学库可能引起浮点末位差异，时长与软件警告也可能变化。模型、数据与固定来源文件以 SHA-256 为准，测试集未经开放不在检查范围内。基础权重在本机通过已有副本核验，外网下载在该环境遇到 TLS 失败，未完成裸机联网安装或四卡分布式验收。
