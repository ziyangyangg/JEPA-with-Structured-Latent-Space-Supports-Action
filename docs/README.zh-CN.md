# EX-WM · 结构化世界表征与机器人动作

[English](../README.md)　/　[模型架构](ARCHITECTURE.md)　/　[科研主稿](RESEARCH.md)　/　[训练手册](RUNBOOK.md)　/　[逐文件接口](api/README.md)

我们想验证，机器人在发令前读到预测的物体运动和接触变化，能否更准确地移动、闭爪和恢复。本版只聚焦 LIBERO 与 LIBERO-Plus。

## 第一次拿到仓库

在仓库根目录，用 Python 3.11 创建独立环境。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m examples.quickstart
python -m pytest -q
```

示例使用合成表征，执行真实模型计算。检查两个动作候选是否共享初态，外部动作能否串入策略，随后读取九个物理边界、十九个刚体、每体六个附着点的轨迹，最后用 JVP 检查第二拍未来表征对第一拍微小动作的响应。运行示例无需权重或数据。

## 代码从哪里读

| 你要弄清的问题 | 推荐顺序 |
|---|---|
| 图片怎么变成 latent | [双相机历史](../exwm_core/bridge/routes.py) → [视觉与机器人编码](../exwm_core/model/encoder.py) → [32 行结构化 Z](../exwm_core/model/latent_formation.py) |
| 语言和动作怎么进入 | [文本编码](../exwm_core/model/instruction.py) → [多精度条件](../exwm_joint/conditions.py) → [Joint.forward](../exwm_joint/model.py) |
| 如何预测未来与物理后果 | [可微递推](../exwm_core/model/predictor_v9.py) → [结构化 Code](../exwm_joint/code.py) → [切映射](../exwm_core/model/predictor_linear.py) |
| 怎样构造和使用标签 | [来源与时钟](DATA.md) → [四项标注](../.agents/skills/exwm-data-training/references/labels.md) → [五类读取](../exwm_joint/annotation.py) → [损失](../exwm_joint/loss.py) |
| 训练怎样分阶段 | [阶段与消融](ABLATIONS.md) → [GC0 世界](../exwm_joint/foundation.py) → [联合训练](../exwm_joint/train.py) → [配对测评](../exwm_joint/evaluate.py) |

**策略直接读取语言和当前、历史 Z。** M10 与 M11 还会读取自己预测的未来 Z。上游机器人状态编码使用已经发生的控制历史。当前专家命令只在发令条件预测和训练教师侧使用。

**世界支持三种条件。** 只有语言时产生目标世界与动作草案。只有动作时给出该命令的物理后果。两者都有时分路输出，并度量同一起点的目标差异。评估最终生成的动作时，记得重新调用命令分支。

## 当前证据与局限

- [原生数据时钟](../reports/libero_clock.json)检查了三个公开套件中的 1,500 条演示、198,985 对相邻状态。关节观测对应下一行仿真状态。相机同步和控制回执仍需独立核验。
- [正式训练视图](DATA_ANALYSIS.md)仅覆盖 LIBERO Spatial 的一个任务和 100 个母组。不能把全部目录项当作已准入训练数据。实测物理 Jacobian A/B 教师在此视图中缺失。
- [LIBERO 与 Plus](BENCHMARKS.md)提供任务枚举、指令接入、策略回调和结果配对。在线运行还依赖官方环境和相机、控制器的实机型适配。当前没有正式榜单成绩。
- [验证记录](../reports/README.md)区分了拟合折、合成输入、真实前端和数值微分检查。所有训练指令单独列于[操作手册](RUNBOOK.md)。
