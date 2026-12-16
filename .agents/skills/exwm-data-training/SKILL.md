---
name: exwm-data-training
description: Prepare and independently verify EX-WM V9 D293 fit data, WC1 task and motion labels, Trajectory, causal and Jacobian eligibility, pinned visual and language assets, and training or comparison commands. Use for EX-WM data handoff and ablation setup. Preparation alone never launches jobs or publishes data.
---

# EX-WM 数据、标注与训练准备

以本技能文件所在目录的上三级目录为仓库根，运行其中的 Python 模块。若技能单独安装，先确认项目有 exwm_joint/fit_files.json 和 configs/experiments.json。使用项目独立环境，令 PYTHONPATH 指向仓库根。检查当前授权和可读分折，不使用未开放任务做预检。

1. 先读 [数据和准入](references/data.md)。区分已验签原件、仅训练折便携包、尚无许可或执行凭据的外部来源。优先复用验签合格文件。不能用公开 LIBERO 演示替代项目实发回执。
2. 根据任务走一条获取路径。验证后先运行数据检查，再核对文本和模型。下载目标必须在仓库外，源地址由数据持有方提供。没有镜像时报告缺少哪个入口，不创建虚构地址。禁止上传数据或把训练包加入源码提交。
3. 复核 [四项标注和五类用途](references/labels.md)。在本机原项目正式新增或修订数据时，按五类监督数据目录的原规则登记新版本。单纯经过读取器产生的临时视图不改动原目录。保留原始身份、单位、缺测掩码、拒绝理由及分折。
4. 按 [训练操作](../../../docs/RUNBOOK.md) 选择已发布 GC1 或独立 GC0 路径。运行 python -m exwm_joint.plan 核对消融组。先报告资金和设备需求、样本覆盖、准入缺口及将要运行的精确命令。只有当前任务明确要求启动时才提交，先排查同一世界指纹、模式、种子与断点的在途作业。恢复必须从同一实验最近验签通过的断点开始。
5. 按 [消融约定](../../../docs/ABLATIONS.md) 对齐样本、训练时长和测试输入。榜单核查读 [外部评测](../../../docs/BENCHMARKS.md)。交付时单列真实执行与未运行项目。训练折调试、导数数值一致和实际控制成功分开报告。
