# 接收者操作手册

以下命令在仓库根执行，使用 Bash。只有明确带 `--train` 的段落更新训练参数。先完成第 1–2 节，确认设备、数据许可和没有同名运行后再进入相应的训练阶段。无需原工程的绝对路径。私有镜像地址和正式世界权重由数据持有者另行提供。公开入口见[中文导航](README.zh-CN.md)。

## 1　从干净机器开始

当前入口为 main，记录实际提交号以便复现。已有源码时从校验开始。建议 Linux、Python 3.11、支持硬链接的本地文件系统。先按[官方安装说明](https://pytorch.org/get-started/locally/)选用相容的 PyTorch、torchvision 和 CUDA。不要在另一训练进程占用的环境中原地升级。

```bash
git clone https://github.com/ziyangyangg/JEPA-with-Structured-Latent-Space-Supports-Action.git exwm
cd exwm
git rev-parse HEAD
sha256sum -c SHA256SUMS
python3.11 -m venv .venv
source .venv/bin/activate
# 在虚拟环境内安装与 GPU 匹配的 torch / torchvision，再装其余依赖
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD"
export DATA="$HOME/exwm-private"
export RUNS="$HOME/exwm-runs"
umask 077
mkdir -p "$DATA" "$RUNS"
python -m pip freeze > "$RUNS/environment.txt"
python -m pytest -q -p no:cacheprovider tests
python -m exwm_joint.plan
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())'
```

macOS 用 `shasum -a 256 -c SHA256SUMS`。无原始训练目录时部分本机测试会显示 skip，后面 `check_portable.py` 专测便携视图。依赖表为候选安装范围，本机运行环境记录在[证据索引](../reports/README.md)。四进程命令预期看到四台空闲可用 GPU，避免在 CPU 主机上误跑。若使用离线镜像，先按本地系统配置可信证书和访问权限，不关闭 TLS 验证。

## 2　训练数据与基础权重

**数据持有者**使用[获取技能](../.agents/skills/exwm-data-training/references/data.md)从签发原件导出专用的私有训练视图。仅向有权限的接收者提供训练视图。持有者也可独立复算读出与统计，无需导出。接收者将 `FIT_MIRROR` 设为包含 `index.npz` 等 30 个文件的挂载目录或 HTTPS 前缀。已有合格便携包可以直接指定本地路径并只验签。

```bash
python -m exwm_joint.acquire fit --mirror "$FIT_MIRROR" --out "$DATA/fit"
python -m exwm_joint.acquire fit --verify-only --out "$DATA/fit"
python -m exwm_joint.train --check-data --fit-pack "$DATA/fit"
python -m exwm_joint.statistics --fit-pack "$DATA/fit" > "$RUNS/fit_stats.json"
python -c 'import json,sys; assert json.load(open(sys.argv[1]))==json.load(open("reports/fit_stats.json"))' "$RUNS/fit_stats.json"
```

入口只接收签发的 D293 视图，lag=2。预期 100 母、744 个短窗、11,076 个长窗、13 个 RGB 分片。读取器在内存里直接生成 BC、运动、事件、意图和命令 Code 等教师。`signed_views` 提供逐条查看接口。没有实测 Jacobian 或原生奖励时返回缺失。训练包的读取无需额外手工标注。新增来源必须遵守[四项标注约定](../.agents/skills/exwm-data-training/references/labels.md)。

**路径 A**　没有 GC1 时先取公开基础组件。自动下载也支持 `--mirror` 指定已有的同布局本地或 HTTPS 镜像。每次新开终端须重新设置以下两个环境变量，再启动模块。

```bash
python -m exwm_joint.acquire base --out "$DATA/base"
python -m exwm_joint.acquire base --verify-only --out "$DATA/base"
export EXWM_TRANSFER="$DATA/base/transfer"
export EXWM_VAE="$DATA/base/vae"
python tools/check_portable.py --fit-pack "$DATA/fit" --text-dir "$DATA/base/text"
```

最后一条在 CPU 上复算统计，检查真实两种前缀的四组梯度、物理读出、最终动作回代和动作快捷路径，不创建训练权重。要求所有统计与签发报告一致。GC0 检查点省略冻结视觉参数，部署与恢复仍需同版本基础权重。

**路径 B**　已有合格 GC1 时只需 `python -m exwm_joint.acquire text --out "$DATA/base"`，准备同目录下的 `world.pt` 及 `world.pt.sha256`，跳至第 4 节。加载器检查非诊断标志、来源模型、权重摘要、分折、时钟、标定、事件、历史证据、至少 24,576 次更新和完整状态。不要用部分断点替代。公开演示和未经核实的镜像不能通过本版数据准入。

## 3　从公开基础组件训练独立 GC0

以下仅为接收者获准执行时的命令。`--out` 指向外部父目录，脚本自行创建阶段目录，拒绝覆盖。默认每卡 4 个窗口，4 个进程，种子 71。每阶段使用新进程，阶段切换先人工审阅。

```bash
torchrun --standalone --nproc_per_node=4 -m exwm_joint.foundation \
  --train --phase geometry --fit-pack "$DATA/fit" --out "$RUNS" --seed 71
GEOM="$RUNS/d293_gc0/seed-71/geometry/step-00004096.pt"
```

确认几何阶段末次权重和摘要齐全，再进行动力学。前 8,192 步与几何阶段合计为世界预算的一半。

```bash
torchrun --standalone --nproc_per_node=4 -m exwm_joint.foundation \
  --train --phase dynamics --geometry "$GEOM" --fit-pack "$DATA/fit" \
  --out "$RUNS" --seed 71 --stop-at 8192
```

同一实验检查日志后，从前一段断点恢复。`--resume` 传实际已落盘的断点文件。中断在其他位置时选择同目录最新有配套摘要的完整检查点。不得同时保留两个写入进程。

```bash
torchrun --standalone --nproc_per_node=4 -m exwm_joint.foundation \
  --train --phase dynamics --geometry "$GEOM" --fit-pack "$DATA/fit" \
  --out "$RUNS" --seed 71 \
  --resume "$RUNS/d293_gc0/seed-71/dynamics/step-00008192.pt"
GC0="$RUNS/d293_gc0/seed-71/dynamics/step-00020480.pt"
```

本版独立 GC0 要求阶段完整后方能作为世界加载。半程检查只看来源明确的分项损失与训练运行情况。`evaluate` 不会接收半程世界或把它当正式发布。完整世界先独立审查，再放行动作实验。

## 4　世界验收和四组动作实验

路径 A 使用以下变量。路径 B 将这两行换成 `BASE=(--world "$WORLD")`、`FAMILY=released_GC1`，其中 `WORLD` 指向正式 world.pt。以下命令使用 Bash 数组。

```bash
BASE=(--foundation "$GC0")
FAMILY=D293_GC0
python -m exwm_joint.train --check-model --fit-pack "$DATA/fit" \
  "${BASE[@]}" --text-dir "$DATA/base/text"
python -m exwm_joint.evaluate --fit-pack "$DATA/fit" "${BASE[@]}" \
  --per-parent 1 --device cuda:0 > "$RUNS/world_fit.json"
```

先核对 H0 和 FDE、相对位移与静止/匀速、未来视觉与复制、事件误差。`--per-parent 1` 选择每母每时长一窗，`0` 为全量。固定抽样种子 71。任何拟合折结果都不能代替独立验收。选择组别时只改 `MODE`、`SEED` 与注册的 `VARIANT`。下例为第一组，其他三组分别用 M10、M01、M11，三种子为 71、73、79。

```bash
MODE=M00
SEED=71
VARIANT=main
ARGS=(--train --fit-pack "$DATA/fit" "${BASE[@]}" --text-dir "$DATA/base/text"
      --mode "$MODE" --variant "$VARIANT" --steps 24576 --batch-size 4
      --seed "$SEED" --out "$RUNS")
torchrun --standalone --nproc_per_node=4 -m exwm_joint.train "${ARGS[@]}" --stop-at 12288
```

核对同组 `experiment.json` 和检查点后再继续。恢复时保持 `--steps 24576`，它表示总步数。半程联合头可以用下一节单头命令单独检查。

```bash
DIR="$RUNS/$FAMILY/$VARIANT/$MODE/seed-$SEED"
torchrun --standalone --nproc_per_node=4 -m exwm_joint.train \
  "${ARGS[@]}" --resume "$DIR/step-00012288.pt"
```

## 5　离线测评

每次使用完整冻结权重，不与在途训练争抢设备。`--device cpu` 可作离线检查。只提供一个头时报告绝对误差，提供四个头时按母组做配对分析。独立辅助消融使用各自单头输出，禁止混作主矩阵。

```bash
python -m exwm_joint.evaluate --fit-pack "$DATA/fit" "${BASE[@]}" \
  --text-dir "$DATA/base/text" --head "$DIR/step-00024576.pt" \
  --per-parent 1 --device cuda:0 > "$DIR/fit_final.json"

HEADS=()
for m in M00 M10 M01 M11; do
  HEADS+=(--head "$RUNS/$FAMILY/main/$m/seed-$SEED/step-00024576.pt")
done
python -m exwm_joint.evaluate --fit-pack "$DATA/fit" "${BASE[@]}" \
  --text-dir "$DATA/base/text" "${HEADS[@]}" --per-parent 0 \
  --device cuda:0 > "$RUNS/$FAMILY/main/paired-seed-$SEED.json"
```

保存每组日志、代码版本、依赖、数据摘要、启动命令、硬件、检查点和配对输出。`--check-model` 在当前底座上新建随机头用于查接线。训练后效果要用 `evaluate --head`。官方模拟器需另行配置。独立留出集不在当前训练视图中，见[对标说明](BENCHMARKS.md)。

对已训练的 M10 使用同一份权重关闭读取，M11 可按相同方式另测。只接受 main 的对应训练头。

```bash
python tools/frozen_query.py --fit-pack "$DATA/fit" "${BASE[@]}" \
  --text-dir "$DATA/base/text" --device cuda:0 --per-parent 0 \
  --head "$RUNS/$FAMILY/main/M10/seed-$SEED/step-00024576.pt" \
  > "$RUNS/$FAMILY/main/frozen-M10-seed-$SEED.json"
```

## 6　取一条真实记录检查预测

下面 Python 示例在仓库根执行，先按路径 A 配好环境，并导出 `DATA`、`GC0`、`DIR`。它只读一个 H8 拟合根，检查三种条件、Code、最终动作后果和模型自身的方向响应。只向策略传入语言及观测。记录中的实发动作只送往独立的命令分支。

```python
import os
from pathlib import Path
import torch
from exwm_joint.annotation import signed_views
from exwm_joint.fitpack import PortableFit
from exwm_joint.inference import Session
from exwm_joint.task import TASK

data = Path(os.environ["DATA"])
fit = PortableFit(data / "fit")
s = Session.load(os.environ["GC0"], Path(os.environ["DIR"]) / "step-00024576.pt",
                 data / "base/text", device="cpu", foundation=True)
root, past, rec, future = fit.batch(s.world, 8, fit.pools[8][:1], "cpu")
labels = signed_views(root, rec)
words = s.words([TASK["instruction"]])
goal = s.predict(root, words=words, history=past)
issued = s.predict(root, query=rec.query)
both = s.predict(root, words=words, query=rec.query, history=past)
checked = s.predict(root, query=goal.proposal.query(8))
torch.testing.assert_close(goal.proposal.commands, both.proposal.commands)
torch.testing.assert_close(issued.physical.latent(8), both.physical.latent(8))
print(both.export_code(8)["blocks"].keys(), checked.physical.trajectory().shape)
lin = issued.physical.tangent(s.world.predictor, field="U", start=0, end=2)
v = torch.zeros_like(lin.point)
v[:, 0, 0] = 0.01
print(lin.jvp(v).norm().item())
```

`checked` 是用模型滚动最终草案得到的预测，不能填入物理执行回执。真实方向监督须回到同根仿真或已核实的实测分支。

## 7　常见阻断

- 下载失败先检查源地址、授权、TLS、磁盘和上游版本。摘要不匹配时保留失败记录并换全新目录，禁止修改本地清单使其通过。传输按文件续作。
- 缺少私有 D293 镜像只能做代码测试和公开组件检查。仅提供原始 LIBERO 不能重建项目签发的机器人控制、历史和物理标签。
- 训练目录已存在时先核查运行和摘要，不直接删除。断点的代码、模型、种子、实验配置或数据来源不匹配时按新版本另建实验。
- 样本统计相同不证明跨 GPU 数值逐比特相同。另记 CUDA、驱动、cuDNN、GPU 数、随机种子和完整软件版本，首次上机先核验一步的实际资源需求。
